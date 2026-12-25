#!/usr/bin/env python3
"""
The 1-Hour Trade Phase 4 Active Position Manager (Alpaca Paper Trading).
Monitors active 1hr_ positions and pending entry orders during 09:46-10:30 ET:
- Never modifies unfilled parent Stop-Limit orders; cancels stale unfilled
  1hr_ entries at/after --cancel-stale-after (default 10:15 ET).
- Advances protective child STOP orders monotonically via ReplaceOrderRequest
  to break-even after a post-entry pullback resumes, trails upward on new HOD
  breaks, and tightens or exits when major daily resistance is reached.
- Leaves active DAY protective stop orders open after 10:30 ET.
"""

import argparse
import json
import math
import os
import sqlite3
import sys
from datetime import datetime, time as dt_time
from zoneinfo import ZoneInfo

import pandas as pd
from alpaca.data.enums import DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import (
    GetOrdersRequest,
    MarketOrderRequest,
    ReplaceOrderRequest,
    StopOrderRequest,
)

CLIENT_ORDER_PREFIX = "1hr_"
DEFAULT_DB_PATH = "/workspace/logs/one-hour-trade/one_hour_logs.db"
DEFAULT_CANCEL_STALE_AFTER = "10:15"
DEFAULT_RESISTANCE_ACTION = "tighten"
MIN_BREAKEVEN_PROFIT_BUFFER = 0.02
STOP_TICK_BUFFER = 0.01
RESISTANCE_PROXIMITY_PCT = 0.995
RESISTANCE_TIGHTEN_PCT = 0.985
ET_TZ = ZoneInfo("America/New_York")

_TERMINAL_ORDER_STATUSES = {
    "filled",
    "canceled",
    "expired",
    "rejected",
    "replaced",
    "done_for_day",
}
_INACTIVE_DB_STATES = {
    "CLOSED",
    "CANCELED",
    "CANCELLED",
    "EXPIRED",
    "REJECTED",
}

TRADES_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    entry_order_id TEXT,
    stop_order_id TEXT,
    client_order_id TEXT,
    qty INTEGER,
    entry_price REAL,
    initial_stop REAL,
    current_stop REAL,
    be_moved INTEGER DEFAULT 0,
    highest_hod REAL,
    next_resistance REAL,
    state TEXT NOT NULL,
    last_action TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
)
"""


def _enum_str(value: object) -> str:
    raw = getattr(value, "value", value)
    return str(raw or "").strip().lower()


def _parse_optional_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _parse_hhmm(value: str) -> dt_time:
    parts = str(value or "").strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid HH:MM time format: {value!r}")
    hour, minute = int(parts[0]), int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Invalid HH:MM time value: {value!r}")
    return dt_time(hour, minute)


def _normalize_et(dt_val: datetime) -> datetime:
    if dt_val.tzinfo is None:
        return dt_val.replace(tzinfo=ET_TZ)
    return dt_val.astimezone(ET_TZ)


def _parse_iso_et(value: object, fallback: datetime) -> datetime:
    if isinstance(value, datetime):
        return _normalize_et(value)
    if isinstance(value, str) and value.strip():
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            return _normalize_et(datetime.fromisoformat(text))
        except ValueError:
            return fallback
    return fallback


def get_clients() -> tuple[TradingClient, StockHistoricalDataClient]:
    """Creates Alpaca Paper Trading and market data clients from environment credentials."""
    api_key = os.environ.get("ALPACA_API_KEY") or os.environ.get("APCA_API_KEY_ID")
    secret_key = os.environ.get("ALPACA_SECRET_KEY") or os.environ.get("APCA_API_SECRET_KEY")

    if not api_key or not secret_key:
        print(
            "Error: Set ALPACA_API_KEY and ALPACA_SECRET_KEY environment variables.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Strictly locked to Alpaca Paper Trading
    trading_client = TradingClient(api_key, secret_key, paper=True)
    data_client = StockHistoricalDataClient(api_key, secret_key)
    return trading_client, data_client


def init_trades_db(db_path: str) -> sqlite3.Connection:
    """Initializes SQLite WAL connection with the shared trades table schema."""
    if db_path != ":memory:":
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(TRADES_SCHEMA_SQL)
    conn.commit()
    return conn


def _order_timestamp_et(order: object) -> datetime | None:
    for attr in ("filled_at", "created_at", "submitted_at"):
        val = getattr(order, attr, None)
        if isinstance(val, datetime):
            return _normalize_et(val)
        if isinstance(val, str) and val.strip():
            text = val.strip()
            if text.endswith("Z"):
                text = text[:-1] + "+00:00"
            try:
                return _normalize_et(datetime.fromisoformat(text))
            except ValueError:
                continue
    return None


def _load_active_db_trades(conn: sqlite3.Connection, run_date: str) -> dict[str, dict]:
    rows = conn.execute("SELECT * FROM trades ORDER BY id ASC").fetchall()
    active: dict[str, dict] = {}
    for row in rows:
        item = dict(row)
        sym = str(item.get("symbol") or "").strip().upper()
        state = str(item.get("state") or "").strip().upper()
        row_date = str(item.get("run_date") or "").strip()
        if sym and row_date == run_date and state not in _INACTIVE_DB_STATES:
            item["symbol"] = sym
            active[sym] = item
    return active


def _flatten_orders(orders: list) -> list:
    flattened: list = []
    seen_ids: set[str] = set()

    def _visit(order_list: list) -> None:
        for order in order_list or []:
            oid = str(getattr(order, "id", "") or "")
            if oid:
                if oid in seen_ids:
                    continue
                seen_ids.add(oid)
            flattened.append(order)
            legs = getattr(order, "legs", None)
            if legs:
                _visit(list(legs))

    _visit(orders)
    return flattened


def _extract_symbol_bars(bars_response: object, symbol: str) -> pd.DataFrame:
    df = getattr(bars_response, "df", None)
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame()

    if isinstance(df.index, pd.MultiIndex):
        level0 = df.index.get_level_values(0)
        if symbol not in level0:
            return pd.DataFrame()
        sym_df = df.xs(symbol, level=0).copy()
    else:
        sym_df = df.copy()

    return sym_df.sort_index()


def evaluate_stop_action(
    trade: dict,
    bars_1m: pd.DataFrame,
    current_price: float,
    next_resistance: float | None,
    resistance_action: str = DEFAULT_RESISTANCE_ACTION,
) -> dict:
    """Evaluates monotonic stop-advancing rules for an active long 1hr_ trade."""
    if resistance_action not in ("tighten", "exit"):
        raise ValueError(
            f"Invalid resistance_action {resistance_action!r}; expected 'tighten' or 'exit'."
        )

    entry_price = float(trade["entry_price"])
    current_stop = float(trade["current_stop"])
    be_moved = bool(trade.get("be_moved", False))
    prev_highest = _parse_optional_float(trade.get("highest_hod"))
    if prev_highest is None or prev_highest <= 0:
        prev_highest = entry_price

    price = _parse_optional_float(current_price)
    if price is None or price <= 0:
        raise ValueError(f"current_price must be a finite positive number, got {current_price!r}.")

    opens: list[float] = []
    highs: list[float] = []
    lows: list[float] = []
    closes: list[float] = []
    ordered = pd.DataFrame()
    if bars_1m is not None and not bars_1m.empty:
        ordered = bars_1m.sort_index()
        opens = [float(x) for x in ordered["open"].tolist()]
        highs = [float(x) for x in ordered["high"].tolist()]
        lows = [float(x) for x in ordered["low"].tolist()]
        closes = [float(x) for x in ordered["close"].tolist()]

    bar_high_max = max(highs) if highs else price
    reached_high = max(bar_high_max, price)
    new_highest_hod = round(max(prev_highest, reached_high), 2)
    max_safe_stop = round(price - STOP_TICK_BUFFER, 2)

    def _result(
        action: str,
        new_stop: float | None,
        new_be_moved: bool,
        reason: str,
    ) -> dict:
        return {
            "action": action,
            "new_stop": new_stop,
            "new_highest_hod": new_highest_hod,
            "be_moved": new_be_moved,
            "reason": reason,
        }

    # Rule C: Daily resistance reached
    res_level = _parse_optional_float(next_resistance)
    if res_level is not None and res_level > 0 and reached_high >= res_level * RESISTANCE_PROXIMITY_PCT:
        if resistance_action == "exit":
            return _result(
                "exit_resistance",
                None,
                be_moved,
                f"Reached resistance ${res_level:.2f} (high ${reached_high:.2f}); exiting position.",
            )
        prev_1m_low = lows[-2] if len(lows) >= 2 else (lows[-1] if lows else current_stop)
        candidate = round(
            min(
                max(prev_1m_low - STOP_TICK_BUFFER, price * RESISTANCE_TIGHTEN_PCT),
                max_safe_stop,
            ),
            2,
        )
        if candidate > current_stop and candidate > 0:
            return _result(
                "tighten_resistance",
                candidate,
                be_moved or (candidate >= round(entry_price, 2)),
                f"Reached resistance ${res_level:.2f} (high ${reached_high:.2f}); tightening stop to ${candidate:.2f}.",
            )

    # Rule A: Advance to break-even after post-entry pullback and upward resumption
    if not be_moved and len(highs) >= 2:
        be_stop = round(entry_price, 2)
        if (
            be_stop > current_stop
            and be_stop <= max_safe_stop
            and price >= entry_price + MIN_BREAKEVEN_PROFIT_BUFFER
        ):
            for pb_idx in range(1, len(highs)):
                push_high = max(highs[:pb_idx])
                is_pullback = lows[pb_idx] > current_stop and (
                    closes[pb_idx] < opens[pb_idx]
                    or closes[pb_idx] < closes[pb_idx - 1]
                )
                if is_pullback and price > push_high and price > highs[pb_idx]:
                    return _result(
                        "move_breakeven",
                        be_stop,
                        True,
                        f"Post-entry pullback held above stop (${lows[pb_idx]:.2f}) and resumed above prior high (${price:.2f} > ${push_high:.2f}); moving stop to break-even ${be_stop:.2f}.",
                    )

    # Rule B: Incremental HOD trailing stop after break-even (5-minute swing lows)
    bars_5m = pd.DataFrame()
    if not ordered.empty:
        ordered_ts = ordered.copy()
        if isinstance(ordered_ts.index, pd.MultiIndex):
            ts_level = "timestamp" if "timestamp" in ordered_ts.index.names else -1
            ordered_ts.index = pd.DatetimeIndex(ordered_ts.index.get_level_values(ts_level))
        if isinstance(ordered_ts.index, pd.DatetimeIndex):
            bars_5m = ordered_ts.resample("5min", label="left", closed="left").agg(
                {"open": "first", "high": "max", "low": "min", "close": "last"}
            ).dropna(subset=["open", "high", "low", "close"])

    if be_moved and new_highest_hod > round(prev_highest, 2) and len(bars_5m) >= 2:
        h5 = [float(x) for x in bars_5m["high"].tolist()]
        l5 = [float(x) for x in bars_5m["low"].tolist()]
        c5 = [float(x) for x in bars_5m["close"].tolist()]
        hod_idx = max(range(len(h5)), key=lambda idx: h5[idx])
        for idx in range(hod_idx - 1, -1, -1):
            if l5[idx] >= price or l5[idx] > l5[idx + 1]:
                continue
            is_swing_or_pullback = idx == 0 or (
                l5[idx] <= l5[idx - 1]
                or h5[idx] <= h5[idx - 1]
                or c5[idx] < c5[idx - 1]
            )
            if not is_swing_or_pullback:
                continue
            candidate = round(l5[idx] - STOP_TICK_BUFFER, 2)
            if candidate > current_stop and candidate <= max_safe_stop and candidate > 0:
                return _result(
                    "trail_hod",
                    candidate,
                    True,
                    f"New HOD ${new_highest_hod:.2f} (prior ${prev_highest:.2f}); trailing stop below 5m pullback low ${l5[idx]:.2f} to ${candidate:.2f}.",
                )
            break

    return _result("none", None, be_moved, "No stop adjustment triggered.")


def _upsert_trade_row(
    conn: sqlite3.Connection,
    existing_id: int | None,
    fields: dict,
    now_iso: str,
) -> None:
    if existing_id is not None:
        assignments = ", ".join(f"{col} = ?" for col in fields)
        values = list(fields.values()) + [now_iso, existing_id]
        conn.execute(
            f"UPDATE trades SET {assignments}, updated_at = ? WHERE id = ?",
            values,
        )
    else:
        record = dict(fields)
        record.setdefault("created_at", now_iso)
        record["updated_at"] = now_iso
        columns = ", ".join(record.keys())
        placeholders = ", ".join("?" for _ in record)
        conn.execute(
            f"INSERT INTO trades ({columns}) VALUES ({placeholders})",
            list(record.values()),
        )
    conn.commit()


def run_management_cycle(
    trading_client,
    data_client,
    db_path: str,
    now_et: datetime,
    feed: DataFeed,
    cancel_stale_after: str = DEFAULT_CANCEL_STALE_AFTER,
    resistance_action: str = DEFAULT_RESISTANCE_ACTION,
    execute: bool = False,
) -> dict:
    """Runs one Phase 4 management pass across active 1hr_ positions and pending orders."""
    now_local = _normalize_et(now_et)
    now_iso = now_local.isoformat()
    run_date = now_local.strftime("%Y-%m-%d")
    stale_cutoff = _parse_hhmm(cancel_stale_after)
    if resistance_action not in ("tighten", "exit"):
        raise ValueError(
            f"Invalid resistance_action {resistance_action!r}; expected 'tighten' or 'exit'."
        )

    actions: list[dict] = []
    unchanged: list[dict] = []
    skipped: list[dict] = []
    errors: list[dict] = []

    conn = init_trades_db(db_path)
    try:
        db_trades = _load_active_db_trades(conn, run_date)
        positions = trading_client.get_all_positions() or []
        day_start_et = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
        today_compact = now_local.strftime("%Y%m%d")
        raw_orders = (
            trading_client.get_orders(
                GetOrdersRequest(
                    status=QueryOrderStatus.ALL,
                    limit=200,
                    after=day_start_et,
                    nested=True,
                )
            )
            or []
        )
        all_orders = _flatten_orders(raw_orders)

        positions_by_symbol: dict[str, object] = {}
        for pos in positions:
            sym = str(getattr(pos, "symbol", "") or "").strip().upper()
            if sym:
                positions_by_symbol[sym] = pos

        filled_1hr_entries: dict[str, object] = {}
        filled_1hr_ts: dict[str, datetime | None] = {}
        open_1hr_entries: list = []
        open_sell_stops: dict[str, list] = {}

        def _record_filled_entry(sym: str, order: object, order_ts: datetime | None) -> None:
            if sym not in filled_1hr_entries:
                filled_1hr_entries[sym] = order
                filled_1hr_ts[sym] = order_ts
                return
            prev_ts = filled_1hr_ts.get(sym)
            if order_ts is not None and (prev_ts is None or order_ts > prev_ts):
                filled_1hr_entries[sym] = order
                filled_1hr_ts[sym] = order_ts

        for order in all_orders:
            sym = str(getattr(order, "symbol", "") or "").strip().upper()
            if not sym:
                continue
            cid = str(getattr(order, "client_order_id", "") or "")
            side = _enum_str(getattr(order, "side", None))
            order_type = _enum_str(getattr(order, "order_type", None))
            status = _enum_str(getattr(order, "status", None))
            is_1hr = cid.startswith(CLIENT_ORDER_PREFIX)
            filled_qty = _parse_optional_float(getattr(order, "filled_qty", None)) or 0.0
            order_ts = _order_timestamp_et(order)
            is_today_order = (
                order_ts is not None and order_ts.strftime("%Y-%m-%d") == run_date
            ) or (order_ts is None and f"_{today_compact}_" in cid)

            if status not in _TERMINAL_ORDER_STATUSES:
                if side == "buy" and is_1hr:
                    if filled_qty > 0 and is_today_order:
                        _record_filled_entry(sym, order, order_ts)
                    elif filled_qty <= 0 and is_today_order:
                        open_1hr_entries.append(order)
                elif side == "sell" and order_type == "stop":
                    open_sell_stops.setdefault(sym, []).append(order)
            elif status == "filled" and side == "buy" and is_1hr and is_today_order:
                _record_filled_entry(sym, order, order_ts)

        # 1. Handle unfilled 1hr_ parent entry orders (never call replace_order_by_id)
        for entry_order in open_1hr_entries:
            sym = str(getattr(entry_order, "symbol", "") or "").strip().upper()
            order_id = str(getattr(entry_order, "id", "") or "")
            if now_local.time() < stale_cutoff:
                skipped.append(
                    {
                        "symbol": sym,
                        "order_id": order_id,
                        "reason": f"Unfilled 1hr_ entry left untouched before {cancel_stale_after} ET.",
                    }
                )
                continue

            try:
                if execute:
                    trading_client.cancel_order_by_id(order_id)
                    db_row = db_trades.get(sym)
                    if db_row is not None:
                        _upsert_trade_row(
                            conn,
                            db_row["id"],
                            {"state": "CANCELED", "last_action": "cancel_stale_entry"},
                            now_iso,
                        )
                actions.append(
                    {
                        "symbol": sym,
                        "action": "cancel_stale_entry",
                        "order_id": order_id,
                        "old_stop": None,
                        "new_stop": None,
                        "executed": execute,
                        "reason": f"Unfilled 1hr_ entry order stale at/after {cancel_stale_after} ET.",
                    }
                )
            except Exception as exc:
                errors.append({"symbol": sym, "order_id": order_id, "error": str(exc)})

        # 2. Evaluate open 1hr_ positions with active child SELL STOP orders
        for sym, pos in positions_by_symbol.items():
            db_row = db_trades.get(sym)
            filled_entry = filled_1hr_entries.get(sym)
            if db_row is None and filled_entry is None:
                continue

            candidates = open_sell_stops.get(sym, [])
            if not candidates:
                skipped.append(
                    {
                        "symbol": sym,
                        "reason": "No open SELL STOP child order found.",
                    }
                )
                continue

            stop_order = candidates[0]
            if db_row and db_row.get("stop_order_id"):
                for cand in candidates:
                    if str(getattr(cand, "id", "") or "") == str(db_row["stop_order_id"]):
                        stop_order = cand
                        break

            stop_order_id = str(getattr(stop_order, "id", "") or "")
            live_stop = _parse_optional_float(getattr(stop_order, "stop_price", None))
            db_stop = _parse_optional_float(db_row.get("current_stop")) if db_row else None
            if live_stop is None and db_stop is None:
                skipped.append(
                    {
                        "symbol": sym,
                        "order_id": stop_order_id,
                        "reason": "Missing stop_price on open SELL STOP order and DB record.",
                    }
                )
                continue
            current_stop = max(v for v in (live_stop, db_stop) if v is not None)

            entry_price = _parse_optional_float(db_row.get("entry_price")) if db_row else None
            if entry_price is None or entry_price <= 0:
                entry_price = _parse_optional_float(getattr(pos, "avg_entry_price", None))
            if (entry_price is None or entry_price <= 0) and filled_entry is not None:
                entry_price = _parse_optional_float(getattr(filled_entry, "filled_avg_price", None))
            if entry_price is None or entry_price <= 0:
                skipped.append({"symbol": sym, "reason": "Missing entry_price."})
                continue

            qty_raw = _parse_optional_float(getattr(pos, "qty", None))
            qty = int(abs(qty_raw)) if qty_raw is not None else int(db_row.get("qty") or 0)
            if qty <= 0:
                skipped.append({"symbol": sym, "reason": "Position quantity is zero."})
                continue

            default_start = now_local.replace(hour=9, minute=30, second=0, microsecond=0)
            entry_dt = _parse_iso_et(
                getattr(filled_entry, "filled_at", None) if filled_entry is not None else None,
                _parse_iso_et(db_row.get("created_at") if db_row else None, default_start),
            )
            if entry_dt > now_local:
                entry_dt = default_start

            try:
                bars_req = StockBarsRequest(
                    symbol_or_symbols=sym,
                    timeframe=TimeFrame.Minute,
                    start=entry_dt,
                    end=now_local,
                    feed=feed,
                )
                bars_resp = data_client.get_stock_bars(bars_req)
                bars_1m = _extract_symbol_bars(bars_resp, sym)

                current_price = _parse_optional_float(getattr(pos, "current_price", None))
                if (current_price is None or current_price <= 0) and not bars_1m.empty:
                    current_price = _parse_optional_float(bars_1m["close"].iloc[-1])
                if current_price is None or current_price <= 0:
                    skipped.append({"symbol": sym, "reason": "Could not determine current price."})
                    continue

                next_resistance = (
                    _parse_optional_float(db_row.get("next_resistance")) if db_row else None
                )
                trade_state = {
                    "symbol": sym,
                    "entry_price": entry_price,
                    "current_stop": current_stop,
                    "be_moved": bool(db_row.get("be_moved", 0)) if db_row else False,
                    "highest_hod": (
                        _parse_optional_float(db_row.get("highest_hod")) if db_row else None
                    )
                    or entry_price,
                }
                decision = evaluate_stop_action(
                    trade=trade_state,
                    bars_1m=bars_1m,
                    current_price=current_price,
                    next_resistance=next_resistance,
                    resistance_action=resistance_action,
                )
                action_name = decision["action"]

                base_fields = {
                    "run_date": db_row["run_date"] if db_row else run_date,
                    "symbol": sym,
                    "entry_order_id": (
                        db_row.get("entry_order_id")
                        if db_row and db_row.get("entry_order_id")
                        else (str(getattr(filled_entry, "id", "") or "") if filled_entry else None)
                    ),
                    "stop_order_id": stop_order_id,
                    "client_order_id": (
                        db_row.get("client_order_id")
                        if db_row and db_row.get("client_order_id")
                        else (
                            str(getattr(filled_entry, "client_order_id", "") or "")
                            if filled_entry
                            else None
                        )
                    ),
                    "qty": qty,
                    "entry_price": round(entry_price, 2),
                    "initial_stop": (
                        db_row.get("initial_stop")
                        if db_row and db_row.get("initial_stop") is not None
                        else round(current_stop, 2)
                    ),
                    "current_stop": round(current_stop, 2),
                    "be_moved": int(decision["be_moved"]),
                    "highest_hod": decision["new_highest_hod"],
                    "next_resistance": next_resistance,
                }

                if action_name in ("move_breakeven", "trail_hod", "tighten_resistance"):
                    new_stop = decision["new_stop"]
                    max_safe_stop = round(current_price - STOP_TICK_BUFFER, 2)
                    if new_stop is None or new_stop <= current_stop or new_stop > max_safe_stop:
                        unchanged.append(
                            {
                                "symbol": sym,
                                "current_stop": current_stop,
                                "highest_hod": decision["new_highest_hod"],
                                "reason": "Proposed stop rejected by monotonic/ceiling safety guard.",
                            }
                        )
                        continue

                    new_stop_order_id = stop_order_id
                    if execute:
                        replaced = trading_client.replace_order_by_id(
                            stop_order_id, ReplaceOrderRequest(stop_price=new_stop)
                        )
                        new_stop_order_id = str(getattr(replaced, "id", "") or stop_order_id)
                        base_fields["stop_order_id"] = new_stop_order_id
                        base_fields["current_stop"] = new_stop
                        base_fields["state"] = "OPEN"
                        base_fields["last_action"] = action_name
                        _upsert_trade_row(
                            conn,
                            db_row["id"] if db_row else None,
                            base_fields,
                            now_iso,
                        )

                    actions.append(
                        {
                            "symbol": sym,
                            "action": action_name,
                            "order_id": new_stop_order_id,
                            "old_stop": round(current_stop, 2),
                            "new_stop": new_stop,
                            "highest_hod": decision["new_highest_hod"],
                            "be_moved": decision["be_moved"],
                            "executed": execute,
                            "reason": decision["reason"],
                        }
                    )
                elif action_name == "exit_resistance":
                    exit_order_id = None
                    if execute:
                        trading_client.cancel_order_by_id(stop_order_id)
                        mkt_req = MarketOrderRequest(
                            symbol=sym,
                            qty=qty,
                            side=OrderSide.SELL,
                            time_in_force=TimeInForce.DAY,
                        )
                        try:
                            submitted = trading_client.submit_order(order_data=mkt_req)
                        except Exception as submit_exc:
                            restored_stop_id = None
                            restore_error = None
                            try:
                                restore_req = StopOrderRequest(
                                    symbol=sym,
                                    qty=qty,
                                    side=OrderSide.SELL,
                                    stop_price=round(current_stop, 2),
                                    time_in_force=TimeInForce.DAY,
                                )
                                restored = trading_client.submit_order(order_data=restore_req)
                                restored_stop_id = str(getattr(restored, "id", "") or "")
                            except Exception as r_exc:
                                restore_error = str(r_exc)

                            if restored_stop_id:
                                msg = (
                                    f"UNPROTECTED POSITION ALERT (recovered): {sym} market exit failed "
                                    f"({submit_exc}) after canceling stop {stop_order_id}; "
                                    f"restored stop {restored_stop_id} at {round(current_stop, 2)}."
                                )
                                print(msg, file=sys.stderr)
                                base_fields["stop_order_id"] = restored_stop_id
                                base_fields["state"] = "OPEN"
                                base_fields["last_action"] = "exit_resistance_failed_stop_restored"
                            else:
                                msg = (
                                    f"UNPROTECTED POSITION: {sym} market exit failed ({submit_exc}) "
                                    f"after canceling stop {stop_order_id}; "
                                    f"stop restoration also failed ({restore_error or 'empty order id'})."
                                )
                                print(msg, file=sys.stderr)
                                base_fields["stop_order_id"] = None
                                base_fields["state"] = "UNPROTECTED"
                                base_fields["last_action"] = "exit_resistance_failed_unprotected"

                            _upsert_trade_row(
                                conn,
                                db_row["id"] if db_row else None,
                                base_fields,
                                now_iso,
                            )
                            errors.append(
                                {
                                    "symbol": sym,
                                    "order_id": restored_stop_id or stop_order_id,
                                    "error": msg,
                                }
                            )
                            continue

                        exit_order_id = str(getattr(submitted, "id", "") or "")
                        base_fields["state"] = "CLOSED"
                        base_fields["last_action"] = action_name
                        _upsert_trade_row(
                            conn,
                            db_row["id"] if db_row else None,
                            base_fields,
                            now_iso,
                        )

                    actions.append(
                        {
                            "symbol": sym,
                            "action": action_name,
                            "order_id": exit_order_id or stop_order_id,
                            "old_stop": round(current_stop, 2),
                            "new_stop": None,
                            "highest_hod": decision["new_highest_hod"],
                            "be_moved": decision["be_moved"],
                            "executed": execute,
                            "reason": decision["reason"],
                        }
                    )
                else:
                    if (
                        execute
                        and db_row is not None
                        and decision["new_highest_hod"]
                        > (_parse_optional_float(db_row.get("highest_hod")) or 0.0)
                    ):
                        _upsert_trade_row(
                            conn,
                            db_row["id"],
                            {"highest_hod": decision["new_highest_hod"]},
                            now_iso,
                        )
                    unchanged.append(
                        {
                            "symbol": sym,
                            "current_stop": round(current_stop, 2),
                            "highest_hod": decision["new_highest_hod"],
                            "reason": decision["reason"],
                        }
                    )
            except Exception as exc:
                errors.append({"symbol": sym, "order_id": stop_order_id, "error": str(exc)})
    finally:
        conn.close()

    return {
        "timestamp_et": now_iso,
        "execute": execute,
        "feed": feed.value if hasattr(feed, "value") else str(feed),
        "cancel_stale_after": cancel_stale_after,
        "resistance_action": resistance_action,
        "actions": actions,
        "unchanged": unchanged,
        "skipped": skipped,
        "errors": errors,
        "has_updates": len(actions) > 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Manage open 1-Hour Trade Alpaca Paper positions and stale entry orders"
    )
    parser.add_argument(
        "--db",
        default=os.environ.get("ONE_HOUR_DB_PATH") or os.environ.get("LOG_DB_PATH") or DEFAULT_DB_PATH,
        help=f"SQLite DB path for active trade state (default: {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--feed",
        choices=["iex", "sip"],
        default="iex",
        help="Alpaca market data feed (default: iex)",
    )
    parser.add_argument(
        "--cancel-stale-after",
        default=DEFAULT_CANCEL_STALE_AFTER,
        help=f"ET HH:MM cutoff to cancel unfilled 1hr_ entry orders (default: {DEFAULT_CANCEL_STALE_AFTER})",
    )
    parser.add_argument(
        "--resistance-action",
        choices=["tighten", "exit"],
        default=DEFAULT_RESISTANCE_ACTION,
        help=f"Action when daily resistance is reached (default: {DEFAULT_RESISTANCE_ACTION})",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Apply stop replacements, stale cancellations, and resistance exits on Alpaca Paper",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Output structured JSON to stdout",
    )
    args = parser.parse_args()

    feed = DataFeed.SIP if args.feed == "sip" else DataFeed.IEX
    trading_client, data_client = get_clients()
    now_et = datetime.now(ET_TZ)

    result = run_management_cycle(
        trading_client=trading_client,
        data_client=data_client,
        db_path=args.db,
        now_et=now_et,
        feed=feed,
        cancel_stale_after=args.cancel_stale_after,
        resistance_action=args.resistance_action,
        execute=args.execute,
    )

    if args.json_output:
        print(json.dumps(result, indent=2, allow_nan=False))
        return

    mode = "EXECUTE" if args.execute else "DRY-RUN"
    print(f"=== 1-HOUR TRADE POSITION MANAGER ({mode}) | {result['timestamp_et']} ===")
    for item in result["actions"]:
        print(
            f"  [{item['action']}] {item['symbol']}: "
            f"old_stop={item['old_stop']} -> new_stop={item['new_stop']} | {item['reason']}"
        )
    if not result["actions"]:
        print("  No stop updates, exits, or stale cancellations.")
    for err in result["errors"]:
        print(f"  [error] {err.get('symbol')}: {err.get('error')}", file=sys.stderr)


if __name__ == "__main__":
    main()
