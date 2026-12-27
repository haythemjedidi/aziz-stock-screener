#!/usr/bin/env python3
"""
Pass 1 (16:05 ET) Daily Evaluator & Reconciler for the FBPA Swing n8n Pipeline.

Reconciles open `fbpa_`-managed positions against Alpaca Paper, expires stale
PENDING orders, fetches trailing daily bars and bounded 72h Alpaca news, runs
held-first and ranked fresh-news candidate evaluations via `fbpa_engine.py`,
persists `positions` state updates and `PENDING` `orders` in SQLite, and emits
structured JSON for `log_run.py log-eval` and Telegram reporting.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import sys
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from typing import Any

import pandas as pd
from alpaca.data.enums import DataFeed
from alpaca.data.historical import NewsClient, StockHistoricalDataClient
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import GetCalendarRequest, GetOrdersRequest, StopOrderRequest

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.backtest import (
    _ATR_PERIOD,
    _BAR_COLUMNS,
    _MAX_RVOL,
    _MIN_RVOL,
    _PRIOR_VOL_WINDOW,
    DEFAULT_DEEPSEEK_MODEL,
    DEFAULT_FEE_BPS,
    DEFAULT_MAX_CANDIDATES_PER_DAY,
    DEFAULT_MAX_NEWS_SYMBOLS,
    DEFAULT_WARMUP_DAYS,
    _classify_exit_reason,
    _compute_stop_price,
    _filter_fresh_news,
    _normalize_bar_frame,
    _slice_news_window,
    _to_date,
    _to_et_datetime,
    fetch_bounded_news,
    fetch_daily_bars_batched,
    rank_daily_candidates,
)
from scripts.fbpa_engine import (
    DEFAULT_FINBERT_MODEL,
    DEFAULT_HF_LLM_MODEL,
    ET_TZ,
    DecisionCard,
    FinbertScorer,
    LLMCaller,
    PolicyConfig,
    _parse_finbert_model_names,
    build_causal_snapshot,
    evaluate_snapshot,
    load_finbert_scorer,
    load_hf_llm_caller,
)
from scripts.log_run import (
    CLIENT_ORDER_PREFIX,
    DEFAULT_DB_PATH,
    close_position,
    fetch_open_positions,
    init_db,
    insert_pending_order,
    upsert_position_open,
)
from scripts.universe import resolve_universe

DEFAULT_STOP_LOSS_PCT = 15.0
_VALID_MODES = frozenset({"fbpa", "no-news", "finbert", "hybrid"})
_CALENDAR_LOOKAHEAD_DAYS = 10
_STOP_TICK_BUFFER = 0.01
_TERMINAL_UNFILLED_STATUSES = frozenset(
    {"canceled", "cancelled", "expired", "rejected", "replaced", "done_for_day"}
)
_TERMINAL_ERROR_STATUSES = frozenset({"rejected"})
_INACTIVE_STOP_STATUSES = frozenset(
    {"canceled", "cancelled", "expired", "rejected", "replaced", "filled"}
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _enum_str(value: Any) -> str:
    return str(getattr(value, "value", value) or "").strip().lower()


def _safe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _serialize_decision_card(card: DecisionCard) -> str:
    return json.dumps(
        {
            "symbol": card.symbol,
            "as_of_date": card.as_of_date.isoformat(),
            "entry_date": card.entry_date.isoformat() if card.entry_date else None,
            "days_held": int(card.days_held),
            "q_t": card.q_t,
            "p_mkt_t": card.p_mkt_t,
            "delta_misprice": card.delta_misprice,
            "u_tilde": card.u_tilde,
            "e_hat": card.e_hat,
            "target_weight": float(card.target_weight),
            "action": card.action,
            "rationale": card.rationale,
        }
    )


def _deserialize_decision_card(raw_json: str | None) -> DecisionCard | None:
    if not raw_json or not str(raw_json).strip():
        return None
    try:
        data = json.loads(str(raw_json))
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    try:
        as_of = _to_date(data["as_of_date"])
        entry_raw = data.get("entry_date")
        entry_d = _to_date(entry_raw) if entry_raw else None
        return DecisionCard(
            symbol=str(data.get("symbol") or "").strip().upper(),
            as_of_date=as_of,
            entry_date=entry_d,
            days_held=int(data.get("days_held") or 0),
            q_t=_safe_float(data.get("q_t")),
            p_mkt_t=_safe_float(data.get("p_mkt_t")),
            delta_misprice=_safe_float(data.get("delta_misprice")),
            u_tilde=_safe_float(data.get("u_tilde")),
            e_hat=_safe_float(data.get("e_hat")),
            target_weight=float(data.get("target_weight") or 0.0),
            action=str(data.get("action") or "Hold"),
            rationale=str(data.get("rationale") or ""),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _compute_latest_atr(df: pd.DataFrame, period: int = _ATR_PERIOD) -> float:
    """Compute simple ATR(period) from bars <= eval_date (matching D+1 prior ATR)."""
    if df.empty or len(df) < period + 1:
        return 0.0
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    val = float(tr.rolling(period).mean().iloc[-1])
    return val if math.isfinite(val) and val > 0.0 else 0.0


def _compute_bar_stats(
    df: pd.DataFrame,
    spy_df: pd.DataFrame,
    eval_date: date,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Return (close_px, r_1d_pct, r_spy_1d_pct, rvol) for eval_date."""
    norm_s = _normalize_bar_frame(df, max_date=eval_date)
    close_px: float | None = None
    r_1d_pct: float | None = None
    rvol: float | None = None
    if not norm_s.empty:
        close_px = float(norm_s["close"].iloc[-1])
        prior_s = norm_s[norm_s["date"] < norm_s["date"].iloc[-1]]
        if not prior_s.empty:
            prev_close = float(prior_s["close"].iloc[-1])
            if prev_close > 0.0 and math.isfinite(prev_close):
                r_1d_pct = round(((close_px / prev_close) - 1.0) * 100.0, 4)
            avg_vol = float(prior_s.tail(_PRIOR_VOL_WINDOW)["volume"].mean())
            vol_d = float(norm_s["volume"].iloc[-1])
            if avg_vol > 0.0 and math.isfinite(avg_vol) and math.isfinite(vol_d):
                rvol = round(min(max(vol_d / avg_vol, _MIN_RVOL), _MAX_RVOL), 4)

    r_spy_1d_pct: float | None = None
    norm_spy = _normalize_bar_frame(spy_df, max_date=eval_date)
    if len(norm_spy) >= 2:
        spy_prev = float(norm_spy["close"].iloc[-2])
        spy_last = float(norm_spy["close"].iloc[-1])
        if spy_prev > 0.0 and math.isfinite(spy_prev) and math.isfinite(spy_last):
            r_spy_1d_pct = round(((spy_last / spy_prev) - 1.0) * 100.0, 4)

    return close_px, r_1d_pct, r_spy_1d_pct, rvol


def _resolve_universe_label(
    tickers: list[str] | None,
    check: str | None,
    universe_file: str | None,
) -> str:
    if tickers:
        return ",".join(s.strip().upper() for s in tickers if s.strip())
    if universe_file:
        return os.path.basename(universe_file)
    return (check or "spus").strip().lower()


def _build_skipped_result(
    eval_date_str: str,
    mode_key: str,
    universe_label: str,
    reason: str = "market_closed",
) -> dict[str, Any]:
    msg = f"Skipped {eval_date_str}: {reason}."
    return {
        "skipped": True,
        "reason": reason,
        "run_date": eval_date_str,
        "target_exec_date": None,
        "mode": mode_key,
        "universe": universe_label,
        "universe_count": 0,
        "held_count": 0,
        "candidates_evaluated": 0,
        "pending_orders": [],
        "has_pending_orders": False,
        "rows": [],
        "reconciled_closures": [],
        "expired_stale_orders": 0,
        "summary": msg,
        "telegram_text": f"FBPA Swing {eval_date_str}: {reason}, evaluation skipped.",
    }


def resolve_eval_calendar(trading_client, eval_date: date) -> tuple[bool, date | None]:
    """Check whether eval_date is a US trading day and resolve the exact next trading day."""
    req = GetCalendarRequest(
        start=eval_date,
        end=eval_date + timedelta(days=_CALENDAR_LOOKAHEAD_DAYS),
    )
    entries = trading_client.get_calendar(req) or []
    cal_dates = sorted({_to_date(getattr(item, "date")) for item in entries})
    if eval_date not in cal_dates:
        return False, None
    next_dates = [d for d in cal_dates if d > eval_date]
    if not next_dates:
        raise RuntimeError(
            f"Could not resolve next trading day after {eval_date.isoformat()} from Alpaca calendar."
        )
    return True, next_dates[0]


def _pick_reconcile_order(
    symbol: str,
    stop_order_id: str,
    entry_date: date,
    orders_by_id: dict[str, Any],
    fbpa_sells_by_symbol: dict[str, list[Any]],
) -> tuple[Any | None, str]:
    if stop_order_id:
        stop_order = orders_by_id.get(stop_order_id)
        if stop_order is not None and _enum_str(getattr(stop_order, "status", None)) == "filled":
            return stop_order, "stop_loss"

    candidates = fbpa_sells_by_symbol.get(symbol, [])
    for order in candidates:
        filled_et = _to_et_datetime(getattr(order, "filled_at", None))
        if filled_et is not None and filled_et.date() < entry_date:
            continue
        order_type = _enum_str(getattr(order, "type", None) or getattr(order, "order_type", None))
        coid = str(getattr(order, "client_order_id", "") or "").lower()
        reason = "stop_loss" if ("stop" in order_type or "_stop_" in coid or "_rec_" in coid) else "reconciled_close"
        return order, reason

    return None, ("stop_loss" if stop_order_id else "reconciled_close")


def _parse_numeric_field(obj: Any, attr: str) -> float | None:
    if obj is None:
        return None
    val = getattr(obj, attr, None)
    if not isinstance(val, (int, float, str)):
        return None
    return _safe_float(val)


def _clamp_stop(raw_stop: float | None, ref_px: float) -> float | None:
    if raw_stop is None or not math.isfinite(raw_stop) or raw_stop <= 0.0:
        return None
    clamped = round(float(raw_stop), 2)
    if ref_px > _STOP_TICK_BUFFER and clamped >= ref_px:
        clamped = round(ref_px - _STOP_TICK_BUFFER, 2)
    return clamped if clamped > 0.0 else None


def _fetch_alpaca_order(
    alpaca_oid: str,
    client_oid: str,
    orders_by_id: dict[str, Any],
    orders_by_coid: dict[str, Any],
    trading_client: Any,
) -> Any | None:
    if alpaca_oid and alpaca_oid in orders_by_id:
        return orders_by_id[alpaca_oid]
    if client_oid and client_oid in orders_by_coid:
        return orders_by_coid[client_oid]
    if not alpaca_oid:
        return None
    try:
        order = trading_client.get_order_by_id(alpaca_oid)
    except Exception:
        return None
    if order is None:
        return None
    status = _enum_str(getattr(order, "status", None))
    if not status or status.startswith("<magicmock"):
        return None
    return order


def _ensure_position_gtc_stop(
    trading_client: Any,
    symbol: str,
    order_id: int,
    total_shares: int,
    existing_stop_id: str | None,
    existing_stop_px: float | None,
    stop_price: float | None,
    today_compact: str,
    orders_by_id: dict[str, Any],
    force_replace: bool = False,
) -> tuple[str | None, float | None, str | None]:
    if stop_price is None or total_shares <= 0:
        return existing_stop_id, existing_stop_px, None

    if existing_stop_id:
        stop_order = orders_by_id.get(existing_stop_id)
        if stop_order is None:
            try:
                candidate = trading_client.get_order_by_id(existing_stop_id)
                if candidate is not None and not _enum_str(getattr(candidate, "status", None)).startswith("<magicmock"):
                    stop_order = candidate
            except Exception:
                stop_order = None

        stop_status = _enum_str(getattr(stop_order, "status", None)) if stop_order is not None else ""
        stop_is_inactive = stop_status in _INACTIVE_STOP_STATUSES
        stop_qty = _parse_numeric_field(stop_order, "qty") if stop_order is not None else None

        if not stop_is_inactive and not force_replace and stop_qty is not None and int(stop_qty) >= total_shares:
            return existing_stop_id, existing_stop_px, None

        if not stop_is_inactive:
            try:
                trading_client.cancel_order_by_id(existing_stop_id)
            except Exception as exc:
                return (
                    existing_stop_id,
                    existing_stop_px,
                    f"Failed to cancel undersized GTC stop {existing_stop_id} for {symbol}: {exc}",
                )

    stop_coid = f"{CLIENT_ORDER_PREFIX}{today_compact}_{symbol}_rec_{order_id}"[:48]
    stop_req = StopOrderRequest(
        symbol=symbol,
        qty=int(total_shares),
        side=OrderSide.SELL,
        time_in_force=TimeInForce.GTC,
        stop_price=float(stop_price),
        client_order_id=stop_coid,
    )
    try:
        resp = trading_client.submit_order(order_data=stop_req)
        new_stop_id = str(getattr(resp, "id", "") or "").strip() or None
        return new_stop_id, float(stop_price), None
    except Exception as exc:
        return None, None, f"GTC stop placement failed for {symbol} during reconciliation: {exc}"


def _update_submitted_order_row(
    conn: sqlite3.Connection,
    order_id: int,
    status: str,
    detail: str,
    filled_shares: int | None = None,
    fill_price: float | None = None,
    stop_price: float | None = None,
    stop_order_id: str | None = None,
) -> None:
    conn.execute(
        """
        UPDATE orders
        SET status = ?,
            filled_shares = COALESCE(?, filled_shares),
            fill_price = COALESCE(?, fill_price),
            stop_price = COALESCE(?, stop_price),
            stop_order_id = COALESCE(?, stop_order_id),
            detail = ?,
            updated_at = ?
        WHERE id = ?
        """,
        (status, filled_shares, fill_price, stop_price, stop_order_id, detail, _now_iso(), order_id),
    )


def _reconcile_submitted_orders(
    conn: sqlite3.Connection,
    trading_client: Any,
    submitted_orders: list[sqlite3.Row],
    alpaca_by_symbol: dict[str, Any],
    orders_by_id: dict[str, Any],
    orders_by_coid: dict[str, Any],
    bars_by_symbol: dict[str, pd.DataFrame],
    spy_dates: list[date],
    eval_date: date,
    fee_rate: float,
    closures: list[dict[str, Any]],
    warnings: list[str],
) -> None:
    eval_date_str = eval_date.isoformat()
    today_compact = eval_date_str.replace("-", "")

    for ord_row in submitted_orders:
        order_id = int(ord_row["id"])
        sym = str(ord_row["symbol"]).strip().upper()
        action = str(ord_row["action"])
        alpaca_oid = str(ord_row["alpaca_order_id"] or "").strip()
        client_oid = str(ord_row["client_order_id"] or "").strip()

        alpaca_order = _fetch_alpaca_order(
            alpaca_oid, client_oid, orders_by_id, orders_by_coid, trading_client
        )
        if alpaca_order is None:
            warnings.append(
                f"Could not fetch Alpaca order for SUBMITTED {action} {sym} (order_id={order_id})."
            )
            continue

        alp_status = _enum_str(getattr(alpaca_order, "status", None))
        filled_qty_f = _parse_numeric_field(alpaca_order, "filled_qty")
        filled_qty = int(filled_qty_f) if filled_qty_f is not None else 0
        fill_px = _parse_numeric_field(alpaca_order, "filled_avg_price")
        if fill_px is None or fill_px <= 0.0:
            fill_px = _safe_float(ord_row["fill_price"])

        prev_filled = int(ord_row["filled_shares"] or 0)
        delta_filled = max(0, filled_qty - prev_filled)
        is_terminal_filled = alp_status == "filled"
        is_terminal_unfilled = alp_status in _TERMINAL_UNFILLED_STATUSES
        is_terminal = is_terminal_filled or is_terminal_unfilled

        pos = conn.execute(
            "SELECT * FROM positions WHERE symbol = ? AND state = 'OPEN' ORDER BY id DESC LIMIT 1",
            (sym,),
        ).fetchone()

        if action == "Buy":
            if filled_qty > 0:
                if fill_px is None or fill_px <= 0.0:
                    sym_df = bars_by_symbol.get(sym)
                    if sym_df is not None and not sym_df.empty:
                        fill_px = float(sym_df["close"].iloc[-1])
                if fill_px is None or fill_px <= 0.0:
                    warnings.append(
                        f"Missing fill price for SUBMITTED Buy {sym} (order_id={order_id})."
                    )
                    continue

                total_cost = round(filled_qty * fill_px * (1.0 + fee_rate), 6)
                stop_loss_pct = float(ord_row["stop_loss_pct"] or 0.0)
                stop_atr_mult = float(ord_row["stop_atr_mult"] or 0.0)
                trailing_stop = bool(ord_row["trailing_stop"])

                entry_atr = float(pos["entry_atr"] or 0.0) if pos is not None else 0.0
                if entry_atr <= 0.0 and stop_atr_mult > 0.0:
                    sym_df = bars_by_symbol.get(sym)
                    if sym_df is not None and not sym_df.empty:
                        entry_atr = _compute_latest_atr(sym_df)

                stop_px: float | None = None
                if stop_loss_pct > 0.0 or stop_atr_mult > 0.0:
                    raw_stop = _compute_stop_price(fill_px, entry_atr, stop_loss_pct, stop_atr_mult)
                    if raw_stop is None and ord_row["stop_price"] is not None:
                        raw_stop = float(ord_row["stop_price"])
                    stop_px = _clamp_stop(raw_stop, fill_px)

                filled_et = _to_et_datetime(getattr(alpaca_order, "filled_at", None))
                entry_date_val = (
                    str(pos["entry_date"])
                    if pos is not None
                    else (
                        filled_et.date().isoformat()
                        if filled_et is not None
                        else str(ord_row["target_exec_date"] or eval_date_str)
                    )
                )
                existing_stop_id = (
                    str(pos["stop_order_id"] or "").strip() or None
                    if pos is not None
                    else (str(ord_row["stop_order_id"] or "").strip() or None)
                )
                existing_stop_px = _safe_float(pos["current_stop"]) if pos is not None else None
                prev_shares = int(pos["shares"]) if pos is not None else 0
                force_replace = (filled_qty > prev_shares) and bool(existing_stop_id)

                new_stop_id, final_stop_px, stop_warn = _ensure_position_gtc_stop(
                    trading_client=trading_client,
                    symbol=sym,
                    order_id=order_id,
                    total_shares=filled_qty,
                    existing_stop_id=existing_stop_id,
                    existing_stop_px=existing_stop_px,
                    stop_price=stop_px,
                    today_compact=today_compact,
                    orders_by_id=orders_by_id,
                    force_replace=force_replace,
                )
                if stop_warn:
                    warnings.append(stop_warn)

                pos_id = upsert_position_open(
                    conn,
                    symbol=sym,
                    entry_date=entry_date_val,
                    shares=filled_qty,
                    entry_avg_price=fill_px,
                    entry_cost_total=total_cost,
                    entry_atr=entry_atr or None,
                    peak_close=fill_px,
                    stop_order_id=new_stop_id,
                    current_stop=final_stop_px,
                    stop_loss_pct=stop_loss_pct,
                    stop_atr_mult=stop_atr_mult,
                    trailing_stop=trailing_stop,
                    days_held=int(pos["days_held"] or 0) if pos is not None else 0,
                )
                if new_stop_id is None:
                    conn.execute(
                        "UPDATE positions SET stop_order_id = NULL, current_stop = NULL, updated_at = ? WHERE id = ?",
                        (_now_iso(), pos_id),
                    )
                next_status = "FILLED" if is_terminal else "SUBMITTED"
                detail = f"Reconciled {next_status} Buy {sym} x{filled_qty} @ ${fill_px:.2f}"
                _update_submitted_order_row(
                    conn,
                    order_id,
                    next_status,
                    detail,
                    filled_shares=filled_qty,
                    fill_price=fill_px,
                    stop_price=stop_px,
                    stop_order_id=new_stop_id,
                )
            elif is_terminal_unfilled:
                next_status = "ERROR" if alp_status in _TERMINAL_ERROR_STATUSES else "EXPIRED"
                _update_submitted_order_row(
                    conn,
                    order_id,
                    next_status,
                    f"Reconciled {next_status} Buy {sym} (alpaca_status={alp_status}, filled=0)",
                    filled_shares=0,
                )
            continue

        if action == "TopUp":
            if pos is None:
                warnings.append(f"SUBMITTED TopUp {sym} (order_id={order_id}) has no OPEN position in SQLite.")
                if is_terminal:
                    next_status = "ERROR" if (alp_status in _TERMINAL_ERROR_STATUSES or filled_qty > 0) else "EXPIRED"
                    _update_submitted_order_row(
                        conn,
                        order_id,
                        next_status,
                        f"Reconciled {next_status} TopUp {sym} without OPEN position",
                        filled_shares=filled_qty,
                        fill_price=fill_px,
                    )
                continue

            old_shares = int(pos["shares"])
            old_avg = float(pos["entry_avg_price"])
            old_cost = _safe_float(pos["entry_cost_total"])
            if old_cost is None:
                old_cost = old_shares * old_avg
            pos_stop_pct = float(pos["stop_loss_pct"] or 0.0)
            pos_stop_atr = float(pos["stop_atr_mult"] or 0.0)
            pos_trailing = bool(pos["trailing_stop"])
            pos_entry_atr = float(pos["entry_atr"] or 0.0)

            if delta_filled > 0:
                if fill_px is None or fill_px <= 0.0:
                    sym_df = bars_by_symbol.get(sym)
                    if sym_df is not None and not sym_df.empty:
                        fill_px = float(sym_df["close"].iloc[-1])
                if fill_px is None or fill_px <= 0.0:
                    warnings.append(f"Missing fill price for SUBMITTED TopUp {sym} (order_id={order_id}).")
                    continue
                total_shares = old_shares + delta_filled
                total_cost = round(old_cost + delta_filled * fill_px * (1.0 + fee_rate), 6)
                new_avg_px = (old_shares * old_avg + delta_filled * fill_px) / total_shares
                peak_val = max(float(pos["peak_close"] or fill_px), fill_px)
            else:
                total_shares = old_shares
                total_cost = old_cost
                new_avg_px = old_avg
                peak_val = float(pos["peak_close"] or old_avg)

            stop_px = None
            if pos_stop_pct > 0.0 or pos_stop_atr > 0.0:
                ref_px = max(new_avg_px, peak_val) if pos_trailing else new_avg_px
                raw_stop = _compute_stop_price(ref_px, pos_entry_atr, pos_stop_pct, pos_stop_atr)
                ceiling_px = fill_px if (fill_px is not None and fill_px > 0.0) else peak_val
                stop_px = _clamp_stop(raw_stop, ceiling_px)

            existing_stop_id = str(pos["stop_order_id"] or "").strip() or None
            existing_stop_px = _safe_float(pos["current_stop"])
            if delta_filled > 0 or (existing_stop_id is None and stop_px is not None):
                new_stop_id, final_stop_px, stop_warn = _ensure_position_gtc_stop(
                    trading_client=trading_client,
                    symbol=sym,
                    order_id=order_id,
                    total_shares=total_shares,
                    existing_stop_id=existing_stop_id,
                    existing_stop_px=existing_stop_px,
                    stop_price=stop_px,
                    today_compact=today_compact,
                    orders_by_id=orders_by_id,
                    force_replace=(delta_filled > 0 and bool(existing_stop_id)),
                )
                if stop_warn:
                    warnings.append(stop_warn)
            else:
                new_stop_id, final_stop_px = existing_stop_id, existing_stop_px

            pos_id = upsert_position_open(
                conn,
                symbol=sym,
                entry_date=str(pos["entry_date"]),
                shares=total_shares,
                entry_avg_price=new_avg_px,
                entry_cost_total=total_cost,
                entry_atr=pos_entry_atr or None,
                peak_close=peak_val,
                stop_order_id=new_stop_id,
                current_stop=final_stop_px,
                stop_loss_pct=pos_stop_pct,
                stop_atr_mult=pos_stop_atr,
                trailing_stop=pos_trailing,
                days_held=int(pos["days_held"] or 0),
            )
            if new_stop_id is None:
                conn.execute(
                    "UPDATE positions SET stop_order_id = NULL, current_stop = NULL, updated_at = ? WHERE id = ?",
                    (_now_iso(), pos_id),
                )

            if filled_qty > 0:
                next_status = "FILLED" if is_terminal else "SUBMITTED"
            elif is_terminal_unfilled:
                next_status = "ERROR" if alp_status in _TERMINAL_ERROR_STATUSES else "EXPIRED"
            else:
                next_status = "SUBMITTED"

            _update_submitted_order_row(
                conn,
                order_id,
                next_status,
                f"Reconciled {next_status} TopUp {sym} fill={filled_qty} (held={total_shares})",
                filled_shares=filled_qty,
                fill_price=fill_px,
                stop_price=stop_px,
                stop_order_id=new_stop_id,
            )
            continue

        if action == "Sell":
            if pos is None:
                if is_terminal:
                    next_status = (
                        "FILLED"
                        if (is_terminal_filled or filled_qty > 0)
                        else ("ERROR" if alp_status in _TERMINAL_ERROR_STATUSES else "EXPIRED")
                    )
                    _update_submitted_order_row(
                        conn,
                        order_id,
                        next_status,
                        f"Reconciled {next_status} Sell {sym} (position already closed)",
                        filled_shares=filled_qty,
                        fill_price=fill_px,
                    )
                continue

            pos_id = int(pos["id"])
            pos_shares = int(pos["shares"])
            pos_avg = float(pos["entry_avg_price"])
            pos_cost = _safe_float(pos["entry_cost_total"])
            if pos_cost is None:
                pos_cost = pos_shares * pos_avg
            entry_date = _to_date(pos["entry_date"])
            alpaca_pos = alpaca_by_symbol.get(sym)
            alpaca_qty = int(float(getattr(alpaca_pos, "qty", 0) or 0)) if alpaca_pos is not None else 0

            if is_terminal_filled or delta_filled >= pos_shares or (filled_qty > 0 and alpaca_qty == 0):
                eff_px = fill_px
                if eff_px is None or eff_px <= 0.0:
                    sym_df = bars_by_symbol.get(sym)
                    eff_px = float(sym_df["close"].iloc[-1]) if (sym_df is not None and not sym_df.empty) else pos_avg
                raw_detail = str(ord_row["detail"] or "").strip()
                exit_reason = (
                    raw_detail
                    if (raw_detail and not raw_detail.startswith("SUBMITTED "))
                    else "reconciled_sell"
                )
                filled_et = _to_et_datetime(getattr(alpaca_order, "filled_at", None))
                exit_date_str = filled_et.date().isoformat() if filled_et is not None else eval_date_str
                exit_d = _to_date(exit_date_str)
                holding_days = sum(1 for d in spy_dates if entry_date <= d <= exit_d)
                proceeds = (eff_px * pos_shares) * (1.0 - fee_rate)
                net_pnl = round(proceeds - pos_cost, 6)
                close_position(
                    conn,
                    position_id=pos_id,
                    exit_date=exit_date_str,
                    exit_price=eff_px,
                    exit_reason=exit_reason,
                    net_pnl=net_pnl,
                    days_held=holding_days,
                )
                closures.append(
                    {
                        "position_id": pos_id,
                        "symbol": sym,
                        "exit_date": exit_date_str,
                        "exit_price": eff_px,
                        "exit_reason": exit_reason,
                        "net_pnl": net_pnl,
                    }
                )
                _update_submitted_order_row(
                    conn,
                    order_id,
                    "FILLED",
                    f"Reconciled FILLED Sell {sym} x{filled_qty or pos_shares} @ ${eff_px:.2f} pnl=${net_pnl:+.2f}",
                    filled_shares=filled_qty or pos_shares,
                    fill_price=eff_px,
                )
            else:
                remaining_shares = pos_shares
                if 0 < delta_filled < pos_shares:
                    remaining_shares = pos_shares - delta_filled
                    remaining_cost = round(pos_cost * (remaining_shares / pos_shares), 6)
                    conn.execute(
                        "UPDATE positions SET shares = ?, entry_cost_total = ?, updated_at = ? WHERE id = ?",
                        (remaining_shares, remaining_cost, _now_iso(), pos_id),
                    )
                if is_terminal_unfilled and alpaca_qty > 0:
                    existing_stop_id = str(pos["stop_order_id"] or "").strip() or None
                    pos_stop_pct = float(pos["stop_loss_pct"] or 0.0)
                    pos_stop_atr = float(pos["stop_atr_mult"] or 0.0)
                    if existing_stop_id is None and (pos_stop_pct > 0.0 or pos_stop_atr > 0.0):
                        ref_px = (
                            max(pos_avg, float(pos["peak_close"] or pos_avg))
                            if bool(pos["trailing_stop"])
                            else pos_avg
                        )
                        raw_stop = _compute_stop_price(
                            ref_px, float(pos["entry_atr"] or 0.0), pos_stop_pct, pos_stop_atr
                        )
                        ceiling_px = float(pos["peak_close"] or pos_avg)
                        stop_px = _clamp_stop(raw_stop, ceiling_px)
                        new_stop_id, final_stop_px, stop_warn = _ensure_position_gtc_stop(
                            trading_client=trading_client,
                            symbol=sym,
                            order_id=order_id,
                            total_shares=remaining_shares,
                            existing_stop_id=None,
                            existing_stop_px=None,
                            stop_price=stop_px,
                            today_compact=today_compact,
                            orders_by_id=orders_by_id,
                        )
                        if stop_warn:
                            warnings.append(stop_warn)
                        elif new_stop_id is not None:
                            conn.execute(
                                "UPDATE positions SET stop_order_id = ?, current_stop = ?, updated_at = ? WHERE id = ?",
                                (new_stop_id, final_stop_px, _now_iso(), pos_id),
                            )

                next_status = (
                    ("ERROR" if alp_status in _TERMINAL_ERROR_STATUSES else "EXPIRED")
                    if is_terminal_unfilled
                    else "SUBMITTED"
                )
                _update_submitted_order_row(
                    conn,
                    order_id,
                    next_status,
                    f"Reconciled {next_status} Sell {sym} (alpaca_status={alp_status}, filled={filled_qty})",
                    filled_shares=filled_qty,
                    fill_price=fill_px,
                )


def reconcile_positions(
    conn: sqlite3.Connection,
    trading_client,
    bars_by_symbol: dict[str, pd.DataFrame],
    spy_dates: list[date],
    eval_date: date,
    fee_bps: float,
) -> tuple[list[sqlite3.Row], set[str], list[dict[str, Any]], list[str]]:
    """Reconcile SUBMITTED orders and OPEN SQLite FBPA positions against Alpaca."""
    open_rows = fetch_open_positions(conn)
    cur = conn.cursor()
    cur.row_factory = sqlite3.Row
    submitted_orders = cur.execute(
        """
        SELECT * FROM orders
        WHERE status = 'SUBMITTED'
        ORDER BY CASE WHEN action = 'Sell' THEN 0 ELSE 1 END ASC, id ASC
        """
    ).fetchall()

    alpaca_raw = trading_client.get_all_positions() or []
    alpaca_by_symbol: dict[str, Any] = {}
    for pos in alpaca_raw:
        sym = str(getattr(pos, "symbol", "") or "").strip().upper()
        if sym:
            alpaca_by_symbol[sym] = pos

    if not open_rows and not submitted_orders:
        external_held_symbols = set(alpaca_by_symbol.keys())
        return [], external_held_symbols, [], []

    raw_orders = trading_client.get_orders(
        GetOrdersRequest(status=QueryOrderStatus.CLOSED, limit=500)
    ) or []
    orders_by_id: dict[str, Any] = {}
    orders_by_coid: dict[str, Any] = {}
    fbpa_sells_by_symbol: dict[str, list[Any]] = {}
    for order in raw_orders:
        oid = str(getattr(order, "id", "") or "").strip()
        if oid:
            orders_by_id[oid] = order
        coid = str(getattr(order, "client_order_id", "") or "").strip()
        if coid:
            orders_by_coid[coid] = order
        side = _enum_str(getattr(order, "side", None))
        status = _enum_str(getattr(order, "status", None))
        sym = str(getattr(order, "symbol", "") or "").strip().upper()
        if sym and coid.startswith(CLIENT_ORDER_PREFIX) and side == "sell" and status == "filled":
            fbpa_sells_by_symbol.setdefault(sym, []).append(order)

    for sym_orders in fbpa_sells_by_symbol.values():
        sym_orders.sort(
            key=lambda o: str(getattr(o, "filled_at", "") or ""),
            reverse=True,
        )

    fee_rate = float(fee_bps) / 10_000.0
    eval_date_str = eval_date.isoformat()
    active_rows: list[sqlite3.Row] = []
    closures: list[dict[str, Any]] = []
    warnings: list[str] = []

    if submitted_orders:
        _reconcile_submitted_orders(
            conn=conn,
            trading_client=trading_client,
            submitted_orders=submitted_orders,
            alpaca_by_symbol=alpaca_by_symbol,
            orders_by_id=orders_by_id,
            orders_by_coid=orders_by_coid,
            bars_by_symbol=bars_by_symbol,
            spy_dates=spy_dates,
            eval_date=eval_date,
            fee_rate=fee_rate,
            closures=closures,
            warnings=warnings,
        )
        open_rows = fetch_open_positions(conn)

    open_fbpa_symbols = {str(row["symbol"]).strip().upper() for row in open_rows}
    external_held_symbols = {sym for sym in alpaca_by_symbol if sym not in open_fbpa_symbols}
    if not open_rows:
        return [], external_held_symbols, closures, warnings

    for row in open_rows:
        sym = str(row["symbol"]).strip().upper()
        pos_id = int(row["id"])
        shares = int(row["shares"])
        entry_date = _to_date(row["entry_date"])
        entry_avg = float(row["entry_avg_price"])
        entry_cost = (
            float(row["entry_cost_total"])
            if row["entry_cost_total"] is not None
            else shares * entry_avg
        )
        stop_order_id = str(row["stop_order_id"] or "").strip()

        alpaca_pos = alpaca_by_symbol.get(sym)
        alpaca_qty = int(float(getattr(alpaca_pos, "qty", 0) or 0)) if alpaca_pos is not None else 0

        if alpaca_pos is None or alpaca_qty <= 0:
            matched_order, exit_reason = _pick_reconcile_order(
                symbol=sym,
                stop_order_id=stop_order_id,
                entry_date=entry_date,
                orders_by_id=orders_by_id,
                fbpa_sells_by_symbol=fbpa_sells_by_symbol,
            )
            exit_price: float | None = None
            exit_date_str = eval_date_str
            if matched_order is not None:
                exit_price = _safe_float(getattr(matched_order, "filled_avg_price", None))
                filled_et = _to_et_datetime(getattr(matched_order, "filled_at", None))
                if filled_et is not None:
                    exit_date_str = filled_et.date().isoformat()

            if exit_price is None or exit_price <= 0.0:
                sym_df = bars_by_symbol.get(sym)
                if sym_df is not None and not sym_df.empty:
                    exit_price = float(sym_df["close"].iloc[-1])
                elif row["current_stop"] is not None:
                    exit_price = float(row["current_stop"])
                else:
                    exit_price = entry_avg

            exit_d = _to_date(exit_date_str)
            holding_days = sum(1 for d in spy_dates if entry_date <= d <= exit_d)
            proceeds = (exit_price * shares) * (1.0 - fee_rate)
            net_pnl = round(proceeds - entry_cost, 6)
            close_position(
                conn,
                position_id=pos_id,
                exit_date=exit_date_str,
                exit_price=exit_price,
                exit_reason=exit_reason,
                net_pnl=net_pnl,
                days_held=holding_days,
            )
            closures.append(
                {
                    "position_id": pos_id,
                    "symbol": sym,
                    "exit_date": exit_date_str,
                    "exit_price": exit_price,
                    "exit_reason": exit_reason,
                    "net_pnl": net_pnl,
                }
            )
            continue

        if alpaca_qty != shares:
            new_cost = entry_cost * (alpaca_qty / shares) if shares > 0 else alpaca_qty * entry_avg
            conn.execute(
                "UPDATE positions SET shares = ?, entry_cost_total = ?, updated_at = ? WHERE id = ?",
                (alpaca_qty, new_cost, _now_iso(), pos_id),
            )
            warnings.append(f"Synced {sym} shares from {shares} to {alpaca_qty} from Alpaca.")

        active_rows.append(row)

    # Refresh active rows if any qty was synced so callers see current shares/cost.
    if warnings:
        active_ids = {int(r["id"]) for r in active_rows}
        active_rows = [r for r in fetch_open_positions(conn) if int(r["id"]) in active_ids]

    return active_rows, external_held_symbols, closures, warnings


def _validate_policy_params(
    mode: str,
    equity: float | None,
    compound: bool,
    cfg: PolicyConfig,
    stop_loss_pct: float,
    stop_atr_mult: float,
    trailing_stop: bool,
    max_candidates_per_day: int,
    max_news_symbols: int,
    finbert_model: str,
    hf_llm_model: str = DEFAULT_HF_LLM_MODEL,
) -> str:
    mode_key = str(mode).strip().lower()
    if mode_key not in _VALID_MODES:
        raise ValueError(
            f"Unsupported mode '{mode}'. Expected one of 'fbpa', 'no-news', 'finbert', or 'hybrid'."
        )
    if not compound and equity is None:
        raise ValueError("--no-compound requires an explicit --equity > 0.")
    if equity is not None and (not math.isfinite(equity) or equity <= 0.0):
        raise ValueError("equity must be a positive finite number.")
    if cfg.horizon < 1:
        raise ValueError("horizon must be >= 1.")
    if cfg.max_positions < 1:
        raise ValueError("max_positions must be >= 1.")
    if cfg.fee_bps < 0.0 or not math.isfinite(cfg.fee_bps):
        raise ValueError("fee_bps must be a non-negative finite number.")
    if not math.isfinite(stop_loss_pct) or stop_loss_pct < 0.0 or stop_loss_pct >= 100.0:
        raise ValueError("stop_loss_pct must be in [0, 100).")
    if not math.isfinite(stop_atr_mult) or stop_atr_mult < 0.0:
        raise ValueError("stop_atr_mult must be a non-negative finite number.")
    if stop_loss_pct > 0.0 and stop_atr_mult > 0.0:
        raise ValueError("Cannot specify both stop_loss_pct and stop_atr_mult.")
    if trailing_stop and stop_loss_pct <= 0.0 and stop_atr_mult <= 0.0:
        raise ValueError("trailing_stop requires stop_loss_pct > 0 or stop_atr_mult > 0.")
    if max_candidates_per_day < 1:
        raise ValueError("max_candidates_per_day must be >= 1.")
    if max_news_symbols < 1:
        raise ValueError("max_news_symbols must be >= 1.")
    _parse_finbert_model_names(finbert_model)
    if not isinstance(hf_llm_model, str) or not hf_llm_model.strip():
        raise ValueError("hf_llm_model must be a non-empty string.")
    return mode_key


def _format_row(
    symbol: str,
    role: str,
    rank: int | None,
    close_px: float | None,
    r_1d_pct: float | None,
    r_spy_1d_pct: float | None,
    rvol: float | None,
    r_exc_5d: float,
    ar_t: float,
    card: DecisionCard,
    planned_shares: int,
    days_held: int,
    used_fallback: bool,
) -> dict[str, Any]:
    return {
        "symbol": symbol,
        "role": role,
        "rank": rank,
        "close_px": round(close_px, 4) if close_px is not None else None,
        "r_1d_pct": r_1d_pct,
        "r_spy_1d_pct": r_spy_1d_pct,
        "rvol": rvol,
        "r_exc_5d": round(r_exc_5d, 6),
        "ar_t": round(ar_t, 6),
        "q_t": card.q_t,
        "source_role": None,
        "specificity": None,
        "p_mkt_t": card.p_mkt_t,
        "delta_misprice": card.delta_misprice,
        "u_hat": None,
        "u_tilde": card.u_tilde,
        "e_hat": card.e_hat,
        "e_min": None,
        "action": card.action,
        "target_weight": float(card.target_weight),
        "planned_shares": int(planned_shares),
        "days_held": int(days_held),
        "used_fallback": 1 if used_fallback else 0,
        "rationale": card.rationale,
        "claims_json": None,
    }


def _expire_missed_orders(conn: sqlite3.Connection, eval_date_str: str) -> int:
    reason = f"Expired: missed target_exec_date (eval_date={eval_date_str})"
    cur = conn.execute(
        """
        UPDATE orders
        SET status = 'EXPIRED',
            detail = CASE
                WHEN detail IS NULL OR detail = '' THEN ?
                ELSE detail || ' | ' || ?
            END,
            updated_at = ?
        WHERE status = 'PENDING'
          AND (target_exec_date IS NULL OR target_exec_date <= ?)
        """,
        (reason, reason, _now_iso(), eval_date_str),
    )
    return int(cur.rowcount)


def _expire_superseded_orders(
    conn: sqlite3.Connection, eval_date_str: str, target_exec_str: str
) -> int:
    reason = f"Expired: superseded by re-evaluation on {eval_date_str}"
    cur = conn.execute(
        """
        UPDATE orders
        SET status = 'EXPIRED',
            detail = CASE
                WHEN detail IS NULL OR detail = '' THEN ?
                ELSE detail || ' | ' || ?
            END,
            updated_at = ?
        WHERE status = 'PENDING'
          AND target_exec_date = ?
        """,
        (reason, reason, _now_iso(), target_exec_str),
    )
    return int(cur.rowcount)


def _queue_pending_order(
    conn: sqlite3.Connection,
    run_date: str,
    target_exec_date: str,
    symbol: str,
    action: str,
    side: str,
    planned_shares: int,
    rank: int,
    stop_price: float | None,
    stop_loss_pct: float,
    stop_atr_mult: float,
    trailing_stop: bool,
    detail: str,
) -> dict[str, Any]:
    coid = f"{CLIENT_ORDER_PREFIX}{target_exec_date}_{symbol}_{action.lower()}"
    order_id = insert_pending_order(
        conn,
        run_date=run_date,
        target_exec_date=target_exec_date,
        symbol=symbol,
        action=action,
        side=side,
        planned_shares=planned_shares,
        rank=rank,
        run_id=None,
        stop_price=stop_price,
        trailing_stop=trailing_stop,
        stop_loss_pct=stop_loss_pct,
        stop_atr_mult=stop_atr_mult,
        client_order_id=coid,
        detail=detail,
    )
    return {
        "order_id": order_id,
        "symbol": symbol,
        "action": action,
        "side": side,
        "rank": rank,
        "planned_shares": planned_shares,
        "stop_price": stop_price,
        "stop_loss_pct": stop_loss_pct,
        "stop_atr_mult": stop_atr_mult,
        "trailing_stop": trailing_stop,
        "target_exec_date": target_exec_date,
        "client_order_id": coid,
        "detail": detail,
    }


def _build_telegram_text(
    eval_date_str: str,
    target_exec_str: str,
    mode_key: str,
    held_count: int,
    candidates_evaluated: int,
    pending_orders: list[dict[str, Any]],
    reconciled_closures: list[dict[str, Any]],
    expired_count: int,
    sizing_equity: float,
) -> str:
    lines = [
        f"FBPA Swing Post-Close ({eval_date_str} -> {target_exec_str})",
        f"Mode: {mode_key} | Sizing Equity: ${sizing_equity:,.2f}",
        f"Held: {held_count} | Candidates Evaluated: {candidates_evaluated} | Pending Orders: {len(pending_orders)}",
    ]
    if expired_count > 0:
        lines.append(f"Expired stale orders: {expired_count}")
    for closed in reconciled_closures:
        lines.append(
            f"Reconciled CLOSED {closed['symbol']} ({closed['exit_reason']}) @ ${closed['exit_price']:.2f} PnL=${closed['net_pnl']:+.2f}"
        )
    if pending_orders:
        lines.append("Queued Next-Open Orders:")
        for ord_item in pending_orders:
            stop_txt = (
                f" stop=${ord_item['stop_price']:.2f}"
                if ord_item.get("stop_price") is not None
                else ""
            )
            lines.append(
                f"- {ord_item['action']} {ord_item['symbol']} x{ord_item['planned_shares']} (rank {ord_item['rank']}){stop_txt}"
            )
    else:
        lines.append("No pending orders for next open.")
    return "\n".join(lines)


def run_daily_evaluation(
    db_path: str,
    trading_client,
    data_client,
    news_client=None,
    eval_date: date | None = None,
    tickers: list[str] | None = None,
    check: str | None = None,
    universe_file: str | None = None,
    mode: str = "fbpa",
    feed: DataFeed = DataFeed.IEX,
    config: PolicyConfig | None = None,
    equity: float | None = None,
    compound: bool = True,
    stop_loss_pct: float = DEFAULT_STOP_LOSS_PCT,
    stop_atr_mult: float = 0.0,
    trailing_stop: bool = False,
    max_candidates_per_day: int = DEFAULT_MAX_CANDIDATES_PER_DAY,
    max_news_symbols: int = DEFAULT_MAX_NEWS_SYMBOLS,
    deidentify: bool = False,
    deepseek_api_key: str = "",
    deepseek_model: str = DEFAULT_DEEPSEEK_MODEL,
    finbert_model: str = DEFAULT_FINBERT_MODEL,
    finbert_device: str = "auto",
    hf_llm_model: str = DEFAULT_HF_LLM_MODEL,
    hf_llm_device: str = "auto",
    fee_bps: float = DEFAULT_FEE_BPS,
    llm_caller: LLMCaller | None = None,
    finbert_scorer: FinbertScorer | None = None,
    hf_llm_caller: LLMCaller | None = None,
) -> dict[str, Any]:
    """Run Pass 1 post-close evaluation, reconcile positions, and queue PENDING orders."""
    cfg = config if config is not None else PolicyConfig(fee_bps=fee_bps)
    mode_key = _validate_policy_params(
        mode=mode,
        equity=equity,
        compound=compound,
        cfg=cfg,
        stop_loss_pct=stop_loss_pct,
        stop_atr_mult=stop_atr_mult,
        trailing_stop=trailing_stop,
        max_candidates_per_day=max_candidates_per_day,
        max_news_symbols=max_news_symbols,
        finbert_model=finbert_model,
        hf_llm_model=hf_llm_model,
    )
    eff_eval_date = _to_date(eval_date) if eval_date is not None else datetime.now(ET_TZ).date()
    eval_date_str = eff_eval_date.isoformat()
    eff_check = check if (check or tickers or universe_file) else "spus"
    universe_label = _resolve_universe_label(tickers, eff_check, universe_file)

    is_trading_day, target_exec_date = resolve_eval_calendar(trading_client, eff_eval_date)
    if not is_trading_day or target_exec_date is None:
        return _build_skipped_result(eval_date_str, mode_key, universe_label, reason="market_closed")

    bars_start = eff_eval_date - timedelta(days=DEFAULT_WARMUP_DAYS)
    spy_bars_map = fetch_daily_bars_batched(data_client, ["SPY"], bars_start, eff_eval_date, feed)
    spy_df = _normalize_bar_frame(
        spy_bars_map.get("SPY", pd.DataFrame(columns=_BAR_COLUMNS)),
        max_date=eff_eval_date,
    )
    if spy_df.empty or spy_df["date"].iloc[-1] != eff_eval_date:
        return _build_skipped_result(eval_date_str, mode_key, universe_label, reason="market_closed")

    if mode_key in ("fbpa", "no-news") and llm_caller is None and not deepseek_api_key.strip():
        raise ValueError("DEEPSEEK_API_KEY is required for --mode fbpa and --mode no-news.")

    active_finbert_scorer: FinbertScorer | None = None
    if mode_key in ("finbert", "hybrid"):
        active_finbert_scorer = (
            finbert_scorer
            if finbert_scorer is not None
            else load_finbert_scorer(finbert_model, finbert_device)
        )

    active_hf_llm_caller: LLMCaller | None = None
    if mode_key == "hybrid":
        active_hf_llm_caller = (
            hf_llm_caller
            if hf_llm_caller is not None
            else load_hf_llm_caller(hf_llm_model, hf_llm_device)
        )

    spy_dates = sorted({d for d in spy_df["date"].tolist() if d <= eff_eval_date})
    target_exec_str = target_exec_date.isoformat()

    universe_symbols = resolve_universe(
        check=eff_check,
        tickers=tickers or None,
        universe_file=universe_file,
        trading_client=trading_client,
    )

    conn = init_db(db_path)
    try:
        initial_open_symbols = [
            str(r["symbol"]).strip().upper() for r in fetch_open_positions(conn)
        ]
        submitted_rows = conn.execute(
            "SELECT DISTINCT symbol FROM orders WHERE status = 'SUBMITTED'"
        ).fetchall()
        initial_submitted_symbols = [
            str(r["symbol"]).strip().upper() for r in submitted_rows if r["symbol"]
        ]
    finally:
        conn.close()

    bar_symbols = list(
        dict.fromkeys([*universe_symbols, *initial_open_symbols, *initial_submitted_symbols])
    )
    fetch_syms = [s for s in bar_symbols if s != "SPY"]
    raw_bars = (
        fetch_daily_bars_batched(data_client, fetch_syms, bars_start, eff_eval_date, feed)
        if fetch_syms
        else {}
    )
    norm_bars: dict[str, pd.DataFrame] = {}
    for sym in bar_symbols:
        src_df = spy_df if sym == "SPY" else raw_bars.get(sym, pd.DataFrame(columns=_BAR_COLUMNS))
        df = _normalize_bar_frame(src_df, max_date=eff_eval_date)
        if not df.empty:
            norm_bars[sym] = df

    # Commit Alpaca ground-truth reconciliations and past/missed order expiry before inference.
    conn = init_db(db_path)
    try:
        active_open_rows_raw, external_held_symbols, reconciled_closures, recon_warnings = (
            reconcile_positions(
                conn=conn,
                trading_client=trading_client,
                bars_by_symbol=norm_bars,
                spy_dates=spy_dates,
                eval_date=eff_eval_date,
                fee_bps=cfg.fee_bps,
            )
        )
        active_open_rows = [dict(r) for r in active_open_rows_raw]
        stale_expired = _expire_missed_orders(conn, eval_date_str)
        conn.commit()
    finally:
        conn.close()

    active_open_symbols = {str(r["symbol"]).strip().upper() for r in active_open_rows}
    news_symbols = list(dict.fromkeys([*universe_symbols, *sorted(active_open_symbols)]))
    window_end_et = datetime(
        eff_eval_date.year, eff_eval_date.month, eff_eval_date.day, 16, 0, tzinfo=ET_TZ
    )
    window_start_et = window_end_et - timedelta(days=3)
    fresh_start_et = window_end_et - timedelta(days=1)
    prefetched_news = fetch_bounded_news(
        news_client,
        news_symbols,
        window_start_et,
        window_end_et,
        max_news_symbols=max_news_symbols,
    )
    bounded_news = _slice_news_window(prefetched_news, window_start_et, window_end_et)
    include_news = mode_key in ("fbpa", "finbert", "hybrid")

    account = trading_client.get_account()
    alpaca_equity = float(getattr(account, "equity"))
    if not math.isfinite(alpaca_equity) or alpaca_equity <= 0.0:
        raise ValueError(f"Invalid Alpaca account equity: {alpaca_equity!r}")
    if equity is None:
        sizing_equity = alpaca_equity
    elif not compound:
        sizing_equity = float(equity)
    else:
        sizing_equity = min(alpaca_equity, float(equity))

    rows: list[dict[str, Any]] = []
    position_updates: list[tuple[float, int, str, int]] = []
    pending_order_specs: list[dict[str, Any]] = []
    pending_sells_count = 0
    fact_cache: dict[tuple[Any, ...], Any] = {}

    # Step A: Evaluate held FBPA positions first so Sells free slots for new entries.
    # All DB writes are buffered in memory so no SQLite write lock is held across LLM/network calls.
    sorted_open = sorted(active_open_rows, key=lambda r: str(r["symbol"]).strip().upper())
    for pos_row in sorted_open:
        pos_id = int(pos_row["id"])
        sym = str(pos_row["symbol"]).strip().upper()
        shares = int(pos_row["shares"])
        entry_date = _to_date(pos_row["entry_date"])
        entry_avg = float(pos_row["entry_avg_price"])
        pos_df = norm_bars.get(sym, pd.DataFrame(columns=_BAR_COLUMNS))
        close_d, r_1d_pct, r_spy_1d_pct, rvol = _compute_bar_stats(pos_df, spy_df, eff_eval_date)
        if close_d is None or close_d <= 0.0:
            close_d = float(pos_row["peak_close"] or entry_avg)
        prev_peak = float(pos_row["peak_close"]) if pos_row["peak_close"] is not None else entry_avg
        next_peak = max(prev_peak, close_d)
        days_held = sum(1 for d in spy_dates if entry_date < d <= eff_eval_date)

        prior_card = _deserialize_decision_card(pos_row["last_card_json"])
        if prior_card is not None and prior_card.entry_date is None:
            prior_card = replace(prior_card, entry_date=entry_date)
        current_weight = (shares * close_d / sizing_equity) if sizing_equity > 0.0 else 0.0

        snap = build_causal_snapshot(
            symbol=sym,
            as_of_date=eff_eval_date,
            stock_bars=pos_df,
            spy_bars=spy_df,
            raw_news=bounded_news.get(sym, []),
            prior_card=prior_card,
            current_weight=current_weight,
            deidentify=deidentify,
            include_news=include_news,
            days_held=days_held,
        )
        action, target_weight, card, used_fallback = evaluate_snapshot(
            snapshot=snap,
            api_key=deepseek_api_key,
            model=finbert_model if mode_key in ("finbert", "hybrid") else deepseek_model,
            mode=mode_key,
            config=cfg,
            open_positions=len(sorted_open) - pending_sells_count,
            llm_caller=llm_caller,
            finbert_scorer=active_finbert_scorer,
            fact_cache=fact_cache,
            hf_llm_caller=active_hf_llm_caller,
            hf_llm_model=hf_llm_model,
        )
        if action == "TopUp" and entry_avg > 0.0 and close_d < entry_avg:
            action = "Hold"
            target_weight = current_weight
            anchored_card = replace(
                card,
                entry_date=entry_date,
                days_held=days_held,
                action="Hold",
                target_weight=current_weight,
            )
        else:
            anchored_card = replace(card, entry_date=entry_date, days_held=days_held)
        position_updates.append(
            (next_peak, days_held, _serialize_decision_card(anchored_card), pos_id)
        )

        planned_shares = 0
        order_rank: int | None = None
        if action == "Sell":
            exit_reason = _classify_exit_reason(anchored_card, days_held, cfg)
            pending_sells_count += 1
            planned_shares = shares
            order_rank = 0
            pending_order_specs.append(
                {
                    "symbol": sym,
                    "action": "Sell",
                    "side": "sell",
                    "planned_shares": shares,
                    "rank": order_rank,
                    "stop_price": None,
                    "stop_loss_pct": float(pos_row["stop_loss_pct"] or 0.0),
                    "stop_atr_mult": float(pos_row["stop_atr_mult"] or 0.0),
                    "trailing_stop": bool(pos_row["trailing_stop"]),
                    "detail": exit_reason,
                }
            )
        elif action == "TopUp" and close_d > 0.0:
            target_shares = math.floor((target_weight * sizing_equity) / close_d)
            shortfall = target_shares - shares
            if shortfall >= 1:
                planned_shares = shortfall
                order_rank = len(pending_order_specs)
                pos_stop_pct = float(pos_row["stop_loss_pct"] or 0.0)
                pos_stop_atr = float(pos_row["stop_atr_mult"] or 0.0)
                pos_trailing = bool(pos_row["trailing_stop"])
                ref_px = max(entry_avg, next_peak) if pos_trailing else entry_avg
                est_stop = _compute_stop_price(
                    ref_px, float(pos_row["entry_atr"] or 0.0), pos_stop_pct, pos_stop_atr
                )
                stop_price = round(est_stop, 2) if est_stop is not None else None
                pending_order_specs.append(
                    {
                        "symbol": sym,
                        "action": "TopUp",
                        "side": "buy",
                        "planned_shares": shortfall,
                        "rank": order_rank,
                        "stop_price": stop_price,
                        "stop_loss_pct": pos_stop_pct,
                        "stop_atr_mult": pos_stop_atr,
                        "trailing_stop": pos_trailing,
                        "detail": "TopUp anchored to initial entry_date",
                    }
                )

        rows.append(
            _format_row(
                symbol=sym,
                role="held",
                rank=order_rank,
                close_px=close_d,
                r_1d_pct=r_1d_pct,
                r_spy_1d_pct=r_spy_1d_pct,
                rvol=rvol,
                r_exc_5d=snap.r_exc_5d,
                ar_t=snap.ar_t,
                card=anchored_card,
                planned_shares=planned_shares,
                days_held=days_held,
                used_fallback=used_fallback,
            )
        )

    # Step B: Evaluate fresh-news unheld candidates (excluding FBPA and external Alpaca holdings).
    fresh_news = _filter_fresh_news(bounded_news, fresh_start_et)
    excluded_symbols = active_open_symbols | external_held_symbols
    ranked_candidates = rank_daily_candidates(
        day_d=eff_eval_date,
        bars_by_symbol=norm_bars,
        spy_bars=spy_df,
        news_by_symbol=fresh_news,
        held_symbols=excluded_symbols,
        max_candidates_per_day=max_candidates_per_day,
    )
    projected_open = len(sorted_open) - pending_sells_count
    candidates_evaluated = 0

    for rank_idx, sym in enumerate(ranked_candidates):
        cand_df = norm_bars.get(sym)
        if cand_df is None or cand_df.empty or cand_df["date"].iloc[-1] != eff_eval_date:
            continue
        close_d, r_1d_pct, r_spy_1d_pct, rvol = _compute_bar_stats(cand_df, spy_df, eff_eval_date)
        if close_d is None or close_d <= 0.0:
            continue
        candidates_evaluated += 1
        snap = build_causal_snapshot(
            symbol=sym,
            as_of_date=eff_eval_date,
            stock_bars=cand_df,
            spy_bars=spy_df,
            raw_news=bounded_news.get(sym, []),
            prior_card=None,
            current_weight=0.0,
            deidentify=deidentify,
            include_news=include_news,
            days_held=0,
        )
        action, target_weight, card, used_fallback = evaluate_snapshot(
            snapshot=snap,
            api_key=deepseek_api_key,
            model=finbert_model if mode_key in ("finbert", "hybrid") else deepseek_model,
            mode=mode_key,
            config=cfg,
            open_positions=projected_open,
            llm_caller=llm_caller,
            finbert_scorer=active_finbert_scorer,
            fact_cache=fact_cache,
            hf_llm_caller=active_hf_llm_caller,
            hf_llm_model=hf_llm_model,
        )
        planned_shares = 0
        if action == "Buy":
            qty = math.floor((target_weight * sizing_equity) / close_d)
            if qty >= 1:
                planned_shares = qty
                projected_open += 1
                order_rank = 100 + rank_idx
                entry_atr = _compute_latest_atr(cand_df, _ATR_PERIOD) if stop_atr_mult > 0.0 else 0.0
                est_stop = _compute_stop_price(close_d, entry_atr, stop_loss_pct, stop_atr_mult)
                stop_price = round(est_stop, 2) if est_stop is not None else None
                pending_order_specs.append(
                    {
                        "symbol": sym,
                        "action": "Buy",
                        "side": "buy",
                        "planned_shares": qty,
                        "rank": order_rank,
                        "stop_price": stop_price,
                        "stop_loss_pct": stop_loss_pct,
                        "stop_atr_mult": stop_atr_mult,
                        "trailing_stop": trailing_stop,
                        "detail": f"Rank {rank_idx + 1} candidate",
                    }
                )

        rows.append(
            _format_row(
                symbol=sym,
                role="candidate",
                rank=100 + rank_idx,
                close_px=close_d,
                r_1d_pct=r_1d_pct,
                r_spy_1d_pct=r_spy_1d_pct,
                rvol=rvol,
                r_exc_5d=snap.r_exc_5d,
                ar_t=snap.ar_t,
                card=card,
                planned_shares=planned_shares,
                days_held=0,
                used_fallback=used_fallback,
            )
        )

    # Commit position updates, superseded D+1 order expiry, and new PENDING orders atomically.
    pending_orders: list[dict[str, Any]] = []
    conn = init_db(db_path)
    try:
        now_iso = _now_iso()
        for next_peak, days_held, card_json, pos_id in position_updates:
            conn.execute(
                """
                UPDATE positions
                SET peak_close = ?, days_held = ?, last_card_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (next_peak, days_held, card_json, now_iso, pos_id),
            )
        replaced_expired = _expire_superseded_orders(conn, eval_date_str, target_exec_str)
        for spec in pending_order_specs:
            pending_orders.append(
                _queue_pending_order(
                    conn=conn,
                    run_date=eval_date_str,
                    target_exec_date=target_exec_str,
                    **spec,
                )
            )
        conn.commit()
    finally:
        conn.close()

    expired_count = stale_expired + replaced_expired

    summary = (
        f"Evaluated {len(sorted_open)} held and {candidates_evaluated} candidate(s) "
        f"for {eval_date_str} -> {target_exec_str}; queued {len(pending_orders)} pending order(s)"
        f" ({len(reconciled_closures)} reconciled close(s), {expired_count} expired)."
    )
    if recon_warnings:
        summary = f"{summary} Warnings: {' | '.join(recon_warnings)}"

    telegram_text = _build_telegram_text(
        eval_date_str=eval_date_str,
        target_exec_str=target_exec_str,
        mode_key=mode_key,
        held_count=len(sorted_open),
        candidates_evaluated=candidates_evaluated,
        pending_orders=pending_orders,
        reconciled_closures=reconciled_closures,
        expired_count=expired_count,
        sizing_equity=sizing_equity,
    )

    return {
        "skipped": False,
        "run_date": eval_date_str,
        "target_exec_date": target_exec_str,
        "mode": mode_key,
        "universe": universe_label,
        "universe_count": len(universe_symbols),
        "held_count": len(sorted_open),
        "candidates_evaluated": candidates_evaluated,
        "pending_orders": pending_orders,
        "has_pending_orders": bool(pending_orders),
        "rows": rows,
        "reconciled_closures": reconciled_closures,
        "expired_stale_orders": expired_count,
        "sizing_equity": sizing_equity,
        "alpaca_equity": alpaca_equity,
        "summary": summary,
        "telegram_text": telegram_text,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for Pass 1 daily evaluation."""
    parser = argparse.ArgumentParser(
        description="Pass 1 (16:05 ET) daily evaluator for the FBPA swing pipeline."
    )
    parser.add_argument("tickers", nargs="*", help="Optional explicit ticker symbols.")
    parser.add_argument("--check", choices=("spus", "sp500"), default=None, help="Universe preset.")
    parser.add_argument("--universe-file", default=None, help="Optional CSV file for universe constituents.")
    parser.add_argument(
        "--mode",
        choices=("fbpa", "no-news", "finbert", "hybrid"),
        default="fbpa",
        help="Evaluation mode.",
    )
    parser.add_argument("--feed", choices=("sip", "iex"), default="iex", help="Alpaca bar data feed.")
    parser.add_argument("--horizon", type=int, default=5, help="Maximum holding horizon in trading days.")
    parser.add_argument("--max-positions", type=int, default=5, help="Maximum concurrent FBPA positions.")
    parser.add_argument("--equity", type=float, default=None, help="Optional equity cap (or fixed base with --no-compound).")
    parser.add_argument("--no-compound", action="store_true", help="Size strictly off --equity (requires --equity).")
    parser.add_argument("--fee-bps", type=float, default=DEFAULT_FEE_BPS, help="One-sided fee in bps.")
    parser.add_argument(
        "--stop-loss-pct",
        type=float,
        default=DEFAULT_STOP_LOSS_PCT,
        help="Protective stop-loss %% in [0, 100); 0 disables.",
    )
    parser.add_argument(
        "--stop-atr-mult",
        type=float,
        default=0.0,
        help="14-day ATR stop multiplier (> 0; mutually exclusive with --stop-loss-pct).",
    )
    parser.add_argument("--trailing-stop", action="store_true", help="Trail stop from peak prior close.")
    parser.add_argument(
        "--max-candidates-per-day",
        type=int,
        default=DEFAULT_MAX_CANDIDATES_PER_DAY,
        help="Max fresh-news candidates evaluated per day.",
    )
    parser.add_argument(
        "--max-news-symbols",
        type=int,
        default=DEFAULT_MAX_NEWS_SYMBOLS,
        help="Max tagged symbols allowed per news article.",
    )
    parser.add_argument("--deidentify", action="store_true", help="Mask ticker symbols in news text.")
    parser.add_argument("--deepseek-model", default=DEFAULT_DEEPSEEK_MODEL, help="DeepSeek model ID.")
    parser.add_argument("--finbert-model", default=DEFAULT_FINBERT_MODEL, help="FinBERT model ID(s), comma-separated.")
    parser.add_argument(
        "--finbert-device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help="Device for local FinBERT inference.",
    )
    parser.add_argument("--hf-llm-model", default=DEFAULT_HF_LLM_MODEL, help="HuggingFace causal instruct model ID for --mode hybrid.")
    parser.add_argument(
        "--hf-llm-device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help="Device for local HuggingFace LLM inference in --mode hybrid.",
    )
    parser.add_argument("--date", type=date.fromisoformat, default=None, help="Evaluation date (YYYY-MM-DD ET).")
    parser.add_argument(
        "--db",
        default=os.environ.get("FBPA_DB_PATH") or os.environ.get("LOG_DB_PATH") or DEFAULT_DB_PATH,
        help="Path to SQLite database file.",
    )
    parser.add_argument("--json", action="store_true", help="Emit strict JSON payload to stdout.")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    """Validate CLI flags and bounds before contacting Alpaca or DeepSeek."""
    if bool(args.check) and bool(args.tickers):
        raise ValueError("Cannot specify both --check and positional TICKERS.")
    if bool(args.tickers) and bool(args.universe_file):
        raise ValueError("Cannot specify both positional TICKERS and --universe-file.")

    cfg = PolicyConfig(
        horizon=args.horizon,
        max_positions=args.max_positions,
        fee_bps=args.fee_bps,
    )
    _validate_policy_params(
        mode=args.mode,
        equity=args.equity,
        compound=not args.no_compound,
        cfg=cfg,
        stop_loss_pct=args.stop_loss_pct,
        stop_atr_mult=args.stop_atr_mult,
        trailing_stop=args.trailing_stop,
        max_candidates_per_day=args.max_candidates_per_day,
        max_news_symbols=args.max_news_symbols,
        finbert_model=args.finbert_model,
        hf_llm_model=args.hf_llm_model,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Pass 1 daily evaluation."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        validate_args(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    alpaca_key = os.environ.get("ALPACA_API_KEY") or os.environ.get("APCA_API_KEY_ID")
    alpaca_secret = os.environ.get("ALPACA_SECRET_KEY") or os.environ.get("APCA_API_SECRET_KEY")
    if not alpaca_key or not alpaca_secret:
        print("Error: Set ALPACA_API_KEY and ALPACA_SECRET_KEY environment variables.", file=sys.stderr)
        return 2

    trading_client = TradingClient(alpaca_key, alpaca_secret, paper=True)
    data_client = StockHistoricalDataClient(alpaca_key, alpaca_secret)
    news_client = NewsClient(alpaca_key, alpaca_secret)
    feed = DataFeed.SIP if args.feed == "sip" else DataFeed.IEX

    cfg = PolicyConfig(
        horizon=args.horizon,
        max_positions=args.max_positions,
        fee_bps=args.fee_bps,
    )
    try:
        result = run_daily_evaluation(
            db_path=args.db,
            trading_client=trading_client,
            data_client=data_client,
            news_client=news_client,
            eval_date=args.date,
            tickers=args.tickers or None,
            check=args.check,
            universe_file=args.universe_file,
            mode=args.mode,
            feed=feed,
            config=cfg,
            equity=args.equity,
            compound=not args.no_compound,
            stop_loss_pct=args.stop_loss_pct,
            stop_atr_mult=args.stop_atr_mult,
            trailing_stop=args.trailing_stop,
            max_candidates_per_day=args.max_candidates_per_day,
            max_news_symbols=args.max_news_symbols,
            deidentify=args.deidentify,
            deepseek_api_key=(os.environ.get("DEEPSEEK_API_KEY") or "").strip(),
            deepseek_model=args.deepseek_model,
            finbert_model=args.finbert_model,
            finbert_device=args.finbert_device,
            hf_llm_model=args.hf_llm_model,
            hf_llm_device=args.hf_llm_device,
            fee_bps=args.fee_bps,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print(result["telegram_text"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
