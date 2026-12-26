#!/usr/bin/env python3
"""
Pass 2 (09:31 ET) Open Order & GTC Stop Executor for the FBPA Swing n8n Pipeline.

Executes today's queued PENDING orders from `fbpa_logs.db` on Alpaca Paper
(`paper=True`):
- Expires stale PENDING orders whose `target_exec_date != today_et` unless `--force`.
- Executes Sell orders first (cancelling open GTC protective stops before selling).
- Executes Buy and TopUp orders clamped to 1x `min(effective_buying_power,
  non_marginable_buying_power)` and attaches/replaces native `TimeInForce.GTC`
  protective stop orders.
- Advances trailing stops monotonically on remaining OPEN positions strictly
  within `(current_stop + 0.01, live_px - 0.01)`.
- Defaults to `--dry-run` on the CLI; pass `--execute` for live Alpaca Paper orders.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import date, datetime
from typing import Any

from alpaca.data.enums import DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockLatestTradeRequest
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import (
    MarketOrderRequest,
    ReplaceOrderRequest,
    StopOrderRequest,
)

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.backtest import DEFAULT_FEE_BPS, _compute_stop_price
from scripts.log_run import (
    CLIENT_ORDER_PREFIX,
    DEFAULT_DB_PATH,
    ET_TZ,
    _now_iso,
    close_position,
    expire_stale_orders,
    fetch_open_positions,
    init_db,
    upsert_position_open,
)

DEFAULT_FILL_TIMEOUT_SEC = 15.0
DEFAULT_POLL_INTERVAL_SEC = 0.5
STOP_TICK_BUFFER = 0.01

_CANCELLED_TERMINAL_STATUSES = frozenset({"canceled", "cancelled", "expired", "rejected", "replaced"})
_ERROR_TERMINAL_STATUSES = frozenset({"canceled", "cancelled", "expired", "rejected"})


def _enum_str(value: Any) -> str:
    return str(getattr(value, "value", value) or "").strip().lower()


def _parse_optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _resolve_today_et(today_et: str | date | None) -> str:
    if today_et is None:
        return datetime.now(ET_TZ).strftime("%Y-%m-%d")
    if isinstance(today_et, date):
        return today_et.isoformat()
    text = str(today_et).strip()
    date.fromisoformat(text)
    return text


def get_effective_buying_power(acct: Any) -> float:
    """Return 1x non-leveraged buying power: min(effective_bp, non_marginable_bp) with cash fallback."""
    cash = _parse_optional_float(getattr(acct, "cash", None))
    eff_bp = _parse_optional_float(getattr(acct, "effective_buying_power", None))
    if eff_bp is None:
        eff_bp = _parse_optional_float(getattr(acct, "buying_power", None))
    if eff_bp is None:
        eff_bp = cash if cash is not None else 0.0

    non_marg_bp = _parse_optional_float(getattr(acct, "non_marginable_buying_power", None))
    if non_marg_bp is None:
        non_marg_bp = cash if cash is not None else eff_bp

    return max(0.0, min(eff_bp, non_marg_bp))


def _get_live_price(data_client: Any, symbol: str, feed: DataFeed) -> float:
    req = StockLatestTradeRequest(symbol_or_symbols=symbol, feed=feed)
    trades = data_client.get_stock_latest_trade(req)
    trade = trades.get(symbol) if isinstance(trades, dict) else None
    if trade is None:
        raise RuntimeError(f"Could not fetch latest trade price for {symbol}.")
    px = _parse_optional_float(getattr(trade, "price", None))
    if px is None or px <= 0.0:
        raise RuntimeError(f"Invalid latest trade price for {symbol}: {px!r}")
    return px


def _clamp_stop_below_price(raw_stop: float | None, ref_ceiling_px: float) -> float | None:
    if raw_stop is None or not math.isfinite(raw_stop):
        return None
    max_stop = math.floor((ref_ceiling_px - STOP_TICK_BUFFER) * 100.0) / 100.0
    stop_px = round(min(raw_stop, max_stop), 2)
    return stop_px if stop_px > STOP_TICK_BUFFER else None


def _cancel_gtc_stop(
    trading_client: Any,
    stop_order_id: str,
    fill_timeout_sec: float,
    poll_interval_sec: float,
) -> tuple[bool, str]:
    if not stop_order_id:
        return True, ""

    try:
        trading_client.cancel_order_by_id(stop_order_id)
    except Exception as exc:
        try:
            order = trading_client.get_order_by_id(stop_order_id)
            status = _enum_str(getattr(order, "status", None))
        except Exception:
            return False, f"Failed to cancel stop {stop_order_id}: {exc}"
        if status == "filled":
            return False, f"GTC stop {stop_order_id} already filled"
        if status in _CANCELLED_TERMINAL_STATUSES:
            return True, ""
        return False, f"Failed to cancel stop {stop_order_id} (status={status or 'unknown'}): {exc}"

    deadline = time.monotonic() + max(0.0, fill_timeout_sec)
    while True:
        order = trading_client.get_order_by_id(stop_order_id)
        status = _enum_str(getattr(order, "status", None))
        if status == "filled":
            return False, f"GTC stop {stop_order_id} filled during cancel"
        if status in _CANCELLED_TERMINAL_STATUSES:
            return True, ""
        remaining = deadline - time.monotonic()
        if remaining <= 0.0 or poll_interval_sec <= 0.0:
            return False, f"Timed out waiting for stop {stop_order_id} cancel (status={status or 'unknown'})"
        time.sleep(min(poll_interval_sec, remaining))


def _poll_order_fill(
    trading_client: Any,
    order: Any,
    fill_timeout_sec: float,
    poll_interval_sec: float,
) -> tuple[str, int | None, float | None, str]:
    order_id = str(getattr(order, "id", "") or "").strip()
    status = _enum_str(getattr(order, "status", None))
    filled_qty = _parse_optional_float(getattr(order, "filled_qty", None))
    filled_px = _parse_optional_float(getattr(order, "filled_avg_price", None))

    if status == "filled" or status in _ERROR_TERMINAL_STATUSES or not order_id:
        return (
            status,
            int(filled_qty) if filled_qty and filled_qty > 0 else None,
            filled_px if filled_px and filled_px > 0 else None,
            order_id,
        )

    if poll_interval_sec <= 0.0 or fill_timeout_sec <= 0.0:
        return (
            status,
            int(filled_qty) if filled_qty and filled_qty > 0 else None,
            filled_px if filled_px and filled_px > 0 else None,
            order_id,
        )

    deadline = time.monotonic() + fill_timeout_sec
    while time.monotonic() < deadline:
        remaining = deadline - time.monotonic()
        time.sleep(min(poll_interval_sec, remaining))
        polled = trading_client.get_order_by_id(order_id)
        status = _enum_str(getattr(polled, "status", None))
        filled_qty = _parse_optional_float(getattr(polled, "filled_qty", None))
        filled_px = _parse_optional_float(getattr(polled, "filled_avg_price", None))
        if status == "filled" or status in _ERROR_TERMINAL_STATUSES:
            break

    return (
        status,
        int(filled_qty) if filled_qty and filled_qty > 0 else None,
        filled_px if filled_px and filled_px > 0 else None,
        order_id,
    )


def _restore_gtc_stop(
    trading_client: Any,
    symbol: str,
    qty: int,
    stop_price: float | None,
    today_compact: str,
    order_id: int,
) -> tuple[str | None, str]:
    if stop_price is None or stop_price <= STOP_TICK_BUFFER or qty < 1:
        return None, "No prior stop price available to restore"
    coid = f"{CLIENT_ORDER_PREFIX}{today_compact}_{symbol}_stop_r{order_id}"
    req = StopOrderRequest(
        symbol=symbol,
        qty=qty,
        side=OrderSide.SELL,
        time_in_force=TimeInForce.GTC,
        stop_price=round(stop_price, 2),
        client_order_id=coid,
    )
    try:
        restored = trading_client.submit_order(order_data=req)
        restored_id = str(getattr(restored, "id", "") or "").strip() or None
        if not restored_id:
            return None, "Restored stop returned empty order id"
        return restored_id, ""
    except Exception as exc:
        return None, f"Failed to restore stop for {symbol}: {exc}"


def _build_client_order_id(today_compact: str, symbol: str, tag: str, order_id: int) -> str:
    return f"{CLIENT_ORDER_PREFIX}{today_compact}_{symbol}_{tag}_{order_id}"


def _load_execution_state(
    db_path: str, today_et_str: str, force: bool, execute: bool = True
) -> tuple[
    int,
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[tuple[str, str], float],
]:
    conn = init_db(db_path)
    try:
        if execute:
            expired_count = expire_stale_orders(conn, today_et_str, strict=not force)
            would_expire_rows: list[dict[str, Any]] = []
        elif not force:
            stale_rows = conn.execute(
                """
                SELECT * FROM orders
                WHERE status = 'PENDING'
                  AND (target_exec_date IS NULL OR target_exec_date != ?)
                ORDER BY id ASC
                """,
                (today_et_str,),
            ).fetchall()
            would_expire_rows = [dict(row) for row in stale_rows]
            expired_count = len(would_expire_rows)
        else:
            would_expire_rows = []
            expired_count = 0

        order_sql = """
            SELECT * FROM orders
            WHERE status = 'PENDING' AND target_exec_date = ?
            ORDER BY CASE WHEN action = 'Sell' THEN 0 ELSE 1 END ASC, rank ASC, id ASC
        """
        if force:
            latest = conn.execute(
                """
                SELECT target_exec_date FROM orders
                WHERE status = 'PENDING'
                ORDER BY target_exec_date DESC, run_date DESC
                LIMIT 1
                """
            ).fetchone()
            pending_rows = (
                conn.execute(order_sql, (latest["target_exec_date"],)).fetchall()
                if latest is not None
                else []
            )
        else:
            pending_rows = conn.execute(order_sql, (today_et_str,)).fetchall()

        pending = [dict(row) for row in pending_rows]
        open_positions = {
            str(row["symbol"]).strip().upper(): dict(row)
            for row in fetch_open_positions(conn)
        }

        eval_closes: dict[tuple[str, str], float] = {}
        buy_keys = {
            (str(ord_row["run_date"]), str(ord_row["symbol"]).strip().upper())
            for ord_row in pending
            if str(ord_row["action"]) == "Buy" and float(ord_row["stop_atr_mult"] or 0.0) > 0.0
        }
        for run_d, sym in buy_keys:
            row = conn.execute(
                """
                SELECT close_px FROM evaluations
                WHERE run_date = ? AND symbol = ? AND close_px IS NOT NULL
                ORDER BY id DESC LIMIT 1
                """,
                (run_d, sym),
            ).fetchone()
            if row is not None:
                px = _parse_optional_float(row["close_px"])
                if px is not None and px > 0.0:
                    eval_closes[(run_d, sym)] = px

        if execute:
            conn.commit()
        return expired_count, would_expire_rows, pending, open_positions, eval_closes
    finally:
        conn.close()


def _persist_order_update(
    db_path: str,
    order_id: int,
    status: str,
    detail: str,
    filled_shares: int | None = None,
    fill_price: float | None = None,
    stop_price: float | None = None,
    client_order_id: str | None = None,
    alpaca_order_id: str | None = None,
    stop_order_id: str | None = None,
) -> None:
    conn = init_db(db_path)
    try:
        conn.execute(
            """
            UPDATE orders
            SET status = ?,
                filled_shares = COALESCE(?, filled_shares),
                fill_price = COALESCE(?, fill_price),
                stop_price = COALESCE(?, stop_price),
                client_order_id = COALESCE(?, client_order_id),
                alpaca_order_id = COALESCE(?, alpaca_order_id),
                stop_order_id = COALESCE(?, stop_order_id),
                detail = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                status,
                filled_shares,
                fill_price,
                stop_price,
                client_order_id,
                alpaca_order_id,
                stop_order_id,
                detail,
                _now_iso(),
                order_id,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def _persist_position_stop(
    db_path: str,
    position_id: int,
    stop_order_id: str | None,
    current_stop: float | None = None,
) -> None:
    conn = init_db(db_path)
    try:
        if current_stop is not None:
            conn.execute(
                """
                UPDATE positions
                SET stop_order_id = ?, current_stop = ?, updated_at = ?
                WHERE id = ?
                """,
                (stop_order_id, current_stop, _now_iso(), position_id),
            )
        else:
            conn.execute(
                "UPDATE positions SET stop_order_id = ?, updated_at = ? WHERE id = ?",
                (stop_order_id, _now_iso(), position_id),
            )
        conn.commit()
    finally:
        conn.close()


def _build_order_summary(
    order_row: dict[str, Any],
    status: str,
    detail: str,
    filled_shares: int | None = None,
    fill_price: float | None = None,
    stop_price: float | None = None,
    client_order_id: str | None = None,
    alpaca_order_id: str | None = None,
    stop_order_id: str | None = None,
) -> dict[str, Any]:
    return {
        "order_id": int(order_row["id"]),
        "symbol": str(order_row["symbol"]).strip().upper(),
        "action": str(order_row["action"]),
        "side": str(order_row["side"]).lower(),
        "rank": int(order_row["rank"] or 0),
        "planned_shares": int(order_row["planned_shares"]),
        "filled_shares": filled_shares,
        "fill_price": round(fill_price, 4) if fill_price is not None else None,
        "stop_price": round(stop_price, 2) if stop_price is not None else None,
        "client_order_id": client_order_id,
        "alpaca_order_id": alpaca_order_id,
        "stop_order_id": stop_order_id,
        "status": status,
        "detail": detail,
    }


def _compute_buy_stop(
    order_row: dict[str, Any],
    fill_px: float,
    eval_closes: dict[tuple[str, str], float],
) -> tuple[float | None, float]:
    stop_loss_pct = float(order_row["stop_loss_pct"] or 0.0)
    stop_atr_mult = float(order_row["stop_atr_mult"] or 0.0)
    entry_atr = 0.0
    raw_stop: float | None = None

    if stop_loss_pct > 0.0:
        raw_stop = _compute_stop_price(fill_px, 0.0, stop_loss_pct, 0.0)
    elif stop_atr_mult > 0.0:
        sym = str(order_row["symbol"]).strip().upper()
        close_px = eval_closes.get((str(order_row["run_date"]), sym))
        queued_stop = _parse_optional_float(order_row["stop_price"])
        if close_px is not None and queued_stop is not None and close_px > queued_stop:
            entry_atr = (close_px - queued_stop) / stop_atr_mult
            raw_stop = _compute_stop_price(fill_px, entry_atr, 0.0, stop_atr_mult)
        else:
            raw_stop = queued_stop

    return _clamp_stop_below_price(raw_stop, fill_px), entry_atr


def _build_telegram_text(
    today_et_str: str,
    dry_run: bool,
    executed_count: int,
    expired_count: int,
    orders_out: list[dict[str, Any]],
    trailing_updates: list[dict[str, Any]],
    errors: list[dict[str, Any]],
) -> str:
    mode_label = "DRY-RUN" if dry_run else "EXECUTE"
    lines = [
        f"FBPA Swing Open Execution ({today_et_str} | {mode_label})",
        f"Executed: {executed_count} | Expired: {expired_count} | Trailing Updates: {len(trailing_updates)} | Errors: {len(errors)}",
    ]
    for item in orders_out:
        qty_txt = item["filled_shares"] if item["filled_shares"] is not None else item["planned_shares"]
        px_txt = f" @ ${item['fill_price']:.2f}" if item["fill_price"] is not None else ""
        stop_txt = f" stop=${item['stop_price']:.2f}" if item["stop_price"] is not None else ""
        lines.append(
            f"- [{item['status']}] {item['action']} {item['symbol']} x{qty_txt}{px_txt}{stop_txt}"
        )
    for upd in trailing_updates:
        lines.append(
            f"- [TRAIL] {upd['symbol']}: ${upd['old_stop']:.2f} -> ${upd['new_stop']:.2f} (live=${upd['live_price']:.2f})"
        )
    for err in errors:
        lines.append(f"- [ERROR] {err.get('symbol', '?')}: {err.get('error', '')}")
    if not orders_out and not trailing_updates and not errors:
        lines.append("No pending orders or trailing stop updates.")
    return "\n".join(lines)


def _build_skipped_result(today_et_str: str, dry_run: bool, reason: str) -> dict[str, Any]:
    msg = f"Skipped {today_et_str}: {reason}."
    return {
        "skipped": True,
        "reason": reason,
        "run_date": today_et_str,
        "dry_run": dry_run,
        "executed_count": 0,
        "expired_count": 0,
        "trailing_updates": [],
        "orders": [],
        "errors": [],
        "summary": msg,
        "telegram_text": f"FBPA Swing Open Execution ({today_et_str}): {reason}, skipped.",
    }


def _execute_sell(
    db_path: str,
    trading_client: Any,
    data_client: Any,
    order_row: dict[str, Any],
    pos: dict[str, Any] | None,
    alpaca_pos_by_symbol: dict[str, Any],
    today_et_str: str,
    today_compact: str,
    feed: DataFeed,
    fee_rate: float,
    fill_timeout_sec: float,
    poll_interval_sec: float,
    execute: bool,
) -> tuple[dict[str, Any], str | None]:
    order_id = int(order_row["id"])
    sym = str(order_row["symbol"]).strip().upper()
    coid = _build_client_order_id(today_compact, sym, "sell", order_id)
    if pos is None:
        detail = f"No OPEN FBPA position in SQLite for {sym}"
        if execute:
            _persist_order_update(db_path, order_id, "ERROR", detail, client_order_id=coid)
        return _build_order_summary(order_row, "ERROR", detail, client_order_id=coid), detail

    alpaca_pos = alpaca_pos_by_symbol.get(sym)
    alpaca_qty = int(float(getattr(alpaca_pos, "qty", 0) or 0)) if alpaca_pos is not None else 0
    pos_shares = int(pos["shares"])
    actual_qty = min(alpaca_qty, pos_shares)
    if alpaca_pos is None or actual_qty < 1:
        detail = f"No matching OPEN position on Alpaca for {sym} (alpaca_qty={alpaca_qty})"
        if execute:
            _persist_order_update(db_path, order_id, "ERROR", detail, client_order_id=coid)
        return _build_order_summary(order_row, "ERROR", detail, client_order_id=coid), detail

    live_px = _get_live_price(data_client, sym, feed)
    if not execute:
        detail = f"DRY_RUN Sell preview qty={actual_qty} @ ${live_px:.2f}"
        return (
            _build_order_summary(
                order_row, "DRY_RUN", detail, filled_shares=actual_qty, fill_price=live_px, client_order_id=coid
            ),
            None,
        )

    old_stop_id = str(pos.get("stop_order_id") or "").strip()
    old_stop_px = _parse_optional_float(pos.get("current_stop"))
    stop_cancelled = False
    if old_stop_id:
        ok, cancel_err = _cancel_gtc_stop(
            trading_client, old_stop_id, fill_timeout_sec, poll_interval_sec
        )
        if not ok:
            _persist_order_update(db_path, order_id, "ERROR", cancel_err, client_order_id=coid)
            return _build_order_summary(order_row, "ERROR", cancel_err, client_order_id=coid), cancel_err
        stop_cancelled = True

    sell_req = MarketOrderRequest(
        symbol=sym,
        qty=actual_qty,
        side=OrderSide.SELL,
        time_in_force=TimeInForce.DAY,
        client_order_id=coid,
    )
    try:
        submitted = trading_client.submit_order(order_data=sell_req)
        fill_status, filled_qty, filled_px, alpaca_oid = _poll_order_fill(
            trading_client, submitted, fill_timeout_sec, poll_interval_sec
        )
    except Exception as exc:
        detail = f"Sell submit failed for {sym}: {exc}"
        if stop_cancelled:
            restored_id, restore_err = _restore_gtc_stop(
                trading_client, sym, actual_qty, old_stop_px, today_compact, order_id
            )
            _persist_position_stop(db_path, int(pos["id"]), restored_id)
            if restore_err:
                detail = f"{detail} | UNPROTECTED: {restore_err}"
            else:
                detail = f"{detail} | Restored stop {restored_id}"
        _persist_order_update(db_path, order_id, "ERROR", detail, client_order_id=coid)
        return _build_order_summary(order_row, "ERROR", detail, client_order_id=coid), detail

    if fill_status in _ERROR_TERMINAL_STATUSES:
        detail = f"Sell order {alpaca_oid} ended with status={fill_status}"
        if stop_cancelled:
            restored_id, restore_err = _restore_gtc_stop(
                trading_client, sym, actual_qty, old_stop_px, today_compact, order_id
            )
            _persist_position_stop(db_path, int(pos["id"]), restored_id)
            if restore_err:
                detail = f"{detail} | UNPROTECTED: {restore_err}"
            else:
                detail = f"{detail} | Restored stop {restored_id}"
        _persist_order_update(
            db_path, order_id, "ERROR", detail, client_order_id=coid, alpaca_order_id=alpaca_oid
        )
        return (
            _build_order_summary(order_row, "ERROR", detail, client_order_id=coid, alpaca_order_id=alpaca_oid),
            detail,
        )

    eff_px = filled_px if filled_px is not None else live_px
    pos_cost = _parse_optional_float(pos.get("entry_cost_total"))
    if pos_cost is None:
        pos_cost = pos_shares * float(pos["entry_avg_price"])

    if fill_status != "filled":
        ord_status = "SUBMITTED"
        actual_filled = int(filled_qty or 0)
        if 0 < actual_filled < pos_shares:
            remaining_shares = pos_shares - actual_filled
            remaining_cost = round(pos_cost * (remaining_shares / pos_shares), 6)
        else:
            remaining_shares = pos_shares
            remaining_cost = pos_cost
        detail = (
            f"SUBMITTED Sell {sym} fill {actual_filled}/{actual_qty} @ ${eff_px:.2f} "
            f"(remaining={remaining_shares}); awaiting EOD reconciliation"
        )
        conn = init_db(db_path)
        try:
            if stop_cancelled:
                conn.execute(
                    """
                    UPDATE positions
                    SET shares = ?, entry_cost_total = ?, stop_order_id = NULL,
                        current_stop = NULL, updated_at = ?
                    WHERE id = ?
                    """,
                    (remaining_shares, remaining_cost, _now_iso(), int(pos["id"])),
                )
            else:
                conn.execute(
                    """
                    UPDATE positions
                    SET shares = ?, entry_cost_total = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (remaining_shares, remaining_cost, _now_iso(), int(pos["id"])),
                )
            conn.execute(
                """
                UPDATE orders
                SET status = ?, filled_shares = ?, fill_price = ?, client_order_id = ?,
                    alpaca_order_id = ?, detail = ?, updated_at = ?
                WHERE id = ?
                """,
                (ord_status, actual_filled, eff_px, coid, alpaca_oid, detail, _now_iso(), order_id),
            )
            conn.commit()
        finally:
            conn.close()

        return (
            _build_order_summary(
                order_row,
                ord_status,
                detail,
                filled_shares=actual_filled,
                fill_price=eff_px,
                client_order_id=coid,
                alpaca_order_id=alpaca_oid,
            ),
            None,
        )

    eff_qty = filled_qty if filled_qty is not None else actual_qty
    ord_status = "FILLED"
    exit_reason = str(order_row.get("detail") or "").strip() or "signal_sell"

    alloc_cost = pos_cost * (eff_qty / pos_shares) if pos_shares > 0 else pos_cost
    proceeds = (eff_qty * eff_px) * (1.0 - fee_rate)
    net_pnl = round(proceeds - alloc_cost, 6)
    detail = f"{ord_status} Sell {sym} x{eff_qty} @ ${eff_px:.2f} pnl=${net_pnl:+.2f}"

    conn = init_db(db_path)
    try:
        close_position(
            conn,
            position_id=int(pos["id"]),
            exit_date=today_et_str,
            exit_price=eff_px,
            exit_reason=exit_reason,
            net_pnl=net_pnl,
            days_held=int(pos.get("days_held") or 0),
        )
        conn.execute(
            """
            UPDATE orders
            SET status = ?, filled_shares = ?, fill_price = ?, client_order_id = ?,
                alpaca_order_id = ?, detail = ?, updated_at = ?
            WHERE id = ?
            """,
            (ord_status, eff_qty, eff_px, coid, alpaca_oid, detail, _now_iso(), order_id),
        )
        conn.commit()
    finally:
        conn.close()

    return (
        _build_order_summary(
            order_row,
            ord_status,
            detail,
            filled_shares=eff_qty,
            fill_price=eff_px,
            client_order_id=coid,
            alpaca_order_id=alpaca_oid,
        ),
        None,
    )


def _execute_buy_or_topup(
    db_path: str,
    trading_client: Any,
    data_client: Any,
    order_row: dict[str, Any],
    pos: dict[str, Any] | None,
    available_bp: float,
    eval_closes: dict[tuple[str, str], float],
    today_et_str: str,
    today_compact: str,
    feed: DataFeed,
    fee_rate: float,
    fill_timeout_sec: float,
    poll_interval_sec: float,
    execute: bool,
) -> tuple[dict[str, Any], float, bool, str | None]:
    """Execute one Buy or TopUp; returns (summary, next_available_bp, was_expired, error_msg)."""
    order_id = int(order_row["id"])
    sym = str(order_row["symbol"]).strip().upper()
    action = str(order_row["action"])
    is_topup = action == "TopUp"
    coid = _build_client_order_id(today_compact, sym, "topup" if is_topup else "buy", order_id)

    if is_topup and pos is None:
        detail = f"No OPEN FBPA position in SQLite for TopUp {sym}"
        if execute:
            _persist_order_update(db_path, order_id, "ERROR", detail, client_order_id=coid)
        return _build_order_summary(order_row, "ERROR", detail, client_order_id=coid), available_bp, False, detail

    live_px = _get_live_price(data_client, sym, feed)
    unit_cost = live_px * (1.0 + fee_rate)
    max_affordable = math.floor(available_bp / unit_cost) if unit_cost > 0.0 else 0
    qty = min(int(order_row["planned_shares"]), max_affordable)

    if qty < 1:
        if not execute:
            detail = f"DRY_RUN insufficient buying power (bp=${available_bp:.2f}, live=${live_px:.2f})"
            return (
                _build_order_summary(order_row, "DRY_RUN", detail, filled_shares=0, fill_price=live_px, client_order_id=coid),
                available_bp,
                False,
                None,
            )
        detail = f"Insufficient buying power (bp=${available_bp:.2f}, live=${live_px:.2f})"
        _persist_order_update(db_path, order_id, "EXPIRED", detail, client_order_id=coid)
        return _build_order_summary(order_row, "EXPIRED", detail, client_order_id=coid), available_bp, True, None

    if not execute:
        est_cost = qty * unit_cost
        est_stop, _ = _compute_buy_stop(order_row, live_px, eval_closes)
        if is_topup and pos is not None:
            pos_stop_pct = float(pos.get("stop_loss_pct") or 0.0)
            pos_stop_atr = float(pos.get("stop_atr_mult") or 0.0)
            pos_trailing = bool(pos.get("trailing_stop"))
            old_shares = int(pos["shares"])
            new_avg = (old_shares * float(pos["entry_avg_price"]) + qty * live_px) / (old_shares + qty)
            ref_px = max(new_avg, float(pos.get("peak_close") or new_avg)) if pos_trailing else new_avg
            est_stop = _clamp_stop_below_price(
                _compute_stop_price(ref_px, float(pos.get("entry_atr") or 0.0), pos_stop_pct, pos_stop_atr),
                live_px,
            )
        detail = f"DRY_RUN {action} preview qty={qty} @ ${live_px:.2f}"
        return (
            _build_order_summary(
                order_row,
                "DRY_RUN",
                detail,
                filled_shares=qty,
                fill_price=live_px,
                stop_price=est_stop,
                client_order_id=coid,
            ),
            max(0.0, available_bp - est_cost),
            False,
            None,
        )

    old_stop_id = str(pos.get("stop_order_id") or "").strip() if (is_topup and pos is not None) else ""
    old_stop_px = _parse_optional_float(pos.get("current_stop")) if (is_topup and pos is not None) else None
    stop_cancelled = False
    if is_topup and old_stop_id:
        ok, cancel_err = _cancel_gtc_stop(
            trading_client, old_stop_id, fill_timeout_sec, poll_interval_sec
        )
        if not ok:
            _persist_order_update(db_path, order_id, "ERROR", cancel_err, client_order_id=coid)
            return _build_order_summary(order_row, "ERROR", cancel_err, client_order_id=coid), available_bp, False, cancel_err
        stop_cancelled = True

    buy_req = MarketOrderRequest(
        symbol=sym,
        qty=qty,
        side=OrderSide.BUY,
        time_in_force=TimeInForce.DAY,
        client_order_id=coid,
    )
    try:
        submitted = trading_client.submit_order(order_data=buy_req)
        fill_status, filled_qty, filled_px, alpaca_oid = _poll_order_fill(
            trading_client, submitted, fill_timeout_sec, poll_interval_sec
        )
    except Exception as exc:
        detail = f"{action} submit failed for {sym}: {exc}"
        if stop_cancelled and pos is not None:
            restored_id, restore_err = _restore_gtc_stop(
                trading_client, sym, int(pos["shares"]), old_stop_px, today_compact, order_id
            )
            _persist_position_stop(db_path, int(pos["id"]), restored_id)
            detail = f"{detail} | {'UNPROTECTED: ' + restore_err if restore_err else 'Restored stop ' + str(restored_id)}"
        _persist_order_update(db_path, order_id, "ERROR", detail, client_order_id=coid)
        return _build_order_summary(order_row, "ERROR", detail, client_order_id=coid), available_bp, False, detail

    if fill_status in _ERROR_TERMINAL_STATUSES:
        detail = f"{action} order {alpaca_oid} ended with status={fill_status}"
        if stop_cancelled and pos is not None:
            restored_id, restore_err = _restore_gtc_stop(
                trading_client, sym, int(pos["shares"]), old_stop_px, today_compact, order_id
            )
            _persist_position_stop(db_path, int(pos["id"]), restored_id)
            detail = f"{detail} | {'UNPROTECTED: ' + restore_err if restore_err else 'Restored stop ' + str(restored_id)}"
        _persist_order_update(
            db_path, order_id, "ERROR", detail, client_order_id=coid, alpaca_order_id=alpaca_oid
        )
        return (
            _build_order_summary(order_row, "ERROR", detail, client_order_id=coid, alpaca_order_id=alpaca_oid),
            available_bp,
            False,
            detail,
        )

    is_non_terminal = fill_status != "filled"
    actual_filled = int(filled_qty or 0) if is_non_terminal else (
        int(filled_qty) if filled_qty is not None else qty
    )
    eff_px = filled_px if filled_px is not None else live_px
    reserved_qty = qty if is_non_terminal else actual_filled
    next_bp = max(0.0, available_bp - (reserved_qty * eff_px * (1.0 + fee_rate)))
    add_cost = actual_filled * eff_px * (1.0 + fee_rate)
    ord_status = "SUBMITTED" if is_non_terminal else "FILLED"

    # Non-terminal Buy with 0 fills: do not insert a phantom OPEN position or SELL stop.
    if is_non_terminal and not is_topup and actual_filled == 0:
        detail = (
            f"SUBMITTED Buy {sym} fill 0/{qty} @ ${eff_px:.2f} "
            "(no position/stop opened); awaiting EOD reconciliation"
        )
        _persist_order_update(
            db_path,
            order_id,
            ord_status,
            detail,
            filled_shares=0,
            fill_price=eff_px,
            client_order_id=coid,
            alpaca_order_id=alpaca_oid,
        )
        return (
            _build_order_summary(
                order_row,
                ord_status,
                detail,
                filled_shares=0,
                fill_price=eff_px,
                client_order_id=coid,
                alpaca_order_id=alpaca_oid,
            ),
            next_bp,
            False,
            None,
        )

    if is_topup and pos is not None:
        old_shares = int(pos["shares"])
        old_avg = float(pos["entry_avg_price"])
        old_cost = _parse_optional_float(pos.get("entry_cost_total"))
        if old_cost is None:
            old_cost = old_shares * old_avg
        total_shares = old_shares + actual_filled
        if actual_filled > 0:
            total_cost = old_cost + add_cost
            new_avg_px = (old_shares * old_avg + actual_filled * eff_px) / total_shares
        else:
            total_cost = old_cost
            new_avg_px = old_avg
        pos_stop_pct = float(pos.get("stop_loss_pct") or 0.0)
        pos_stop_atr = float(pos.get("stop_atr_mult") or 0.0)
        pos_trailing = bool(pos.get("trailing_stop"))
        pos_entry_atr = float(pos.get("entry_atr") or 0.0)
        ref_px = max(new_avg_px, float(pos.get("peak_close") or new_avg_px)) if pos_trailing else new_avg_px
        raw_stop = _compute_stop_price(ref_px, pos_entry_atr, pos_stop_pct, pos_stop_atr)
        stop_px = _clamp_stop_below_price(raw_stop, eff_px)
        entry_date_val = str(pos["entry_date"])
        days_held_val = int(pos.get("days_held") or 0)
        peak_val = max(float(pos.get("peak_close") or eff_px), eff_px)
        save_entry_atr = pos_entry_atr or None
        save_stop_pct = pos_stop_pct
        save_stop_atr = pos_stop_atr
        save_trailing = pos_trailing
    else:
        total_shares = actual_filled
        total_cost = add_cost
        new_avg_px = eff_px
        stop_px, entry_atr = _compute_buy_stop(order_row, eff_px, eval_closes)
        entry_date_val = today_et_str
        days_held_val = 0
        peak_val = eff_px
        save_entry_atr = entry_atr or None
        save_stop_pct = float(order_row["stop_loss_pct"] or 0.0)
        save_stop_atr = float(order_row["stop_atr_mult"] or 0.0)
        save_trailing = bool(order_row["trailing_stop"])

    new_stop_id: str | None = None
    stop_err = ""
    if (save_stop_pct > 0.0 or save_stop_atr > 0.0) and stop_px is not None and total_shares > 0:
        stop_coid = _build_client_order_id(today_compact, sym, "stop", order_id)
        stop_req = StopOrderRequest(
            symbol=sym,
            qty=total_shares,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.GTC,
            stop_price=stop_px,
            client_order_id=stop_coid,
        )
        try:
            stop_resp = trading_client.submit_order(order_data=stop_req)
            new_stop_id = str(getattr(stop_resp, "id", "") or "").strip() or None
        except Exception as exc:
            stop_err = f"GTC stop placement failed for {sym}: {exc}"

    if is_non_terminal:
        detail = (
            f"{ord_status} {action} {sym} fill {actual_filled}/{qty} @ ${eff_px:.2f} "
            f"(held_now={total_shares}); awaiting EOD reconciliation"
        )
    else:
        detail = f"{ord_status} {action} {sym} x{actual_filled} @ ${eff_px:.2f}"
    if stop_px is not None and new_stop_id:
        detail = f"{detail} | stop=${stop_px:.2f} ({new_stop_id})"
    elif stop_err:
        detail = f"{detail} | UNPROTECTED: {stop_err}"

    conn = init_db(db_path)
    try:
        pos_id = upsert_position_open(
            conn,
            symbol=sym,
            entry_date=entry_date_val,
            shares=total_shares,
            entry_avg_price=new_avg_px,
            entry_cost_total=total_cost,
            entry_atr=save_entry_atr,
            peak_close=peak_val,
            stop_order_id=new_stop_id,
            current_stop=stop_px if new_stop_id else None,
            stop_loss_pct=save_stop_pct,
            stop_atr_mult=save_stop_atr,
            trailing_stop=save_trailing,
            days_held=days_held_val,
        )
        if stop_cancelled and new_stop_id is None:
            conn.execute(
                "UPDATE positions SET stop_order_id = NULL, current_stop = NULL, updated_at = ? WHERE id = ?",
                (_now_iso(), pos_id),
            )
        conn.execute(
            """
            UPDATE orders
            SET status = ?, filled_shares = ?, fill_price = ?, stop_price = ?,
                client_order_id = ?, alpaca_order_id = ?, stop_order_id = ?,
                detail = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                ord_status,
                actual_filled,
                eff_px,
                stop_px,
                coid,
                alpaca_oid,
                new_stop_id,
                detail,
                _now_iso(),
                order_id,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    return (
        _build_order_summary(
            order_row,
            ord_status,
            detail,
            filled_shares=actual_filled,
            fill_price=eff_px,
            stop_price=stop_px,
            client_order_id=coid,
            alpaca_order_id=alpaca_oid,
            stop_order_id=new_stop_id,
        ),
        next_bp,
        False,
        stop_err or None,
    )


def _advance_trailing_stops(
    db_path: str,
    trading_client: Any,
    data_client: Any,
    open_positions: dict[str, dict[str, Any]],
    touched_symbols: set[str],
    today_compact: str,
    feed: DataFeed,
    execute: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    updates: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    for sym in sorted(open_positions):
        if sym in touched_symbols:
            continue
        pos = open_positions[sym]
        if not bool(pos.get("trailing_stop")):
            continue
        old_stop_id = str(pos.get("stop_order_id") or "").strip()
        if not old_stop_id:
            continue
        stop_loss_pct = float(pos.get("stop_loss_pct") or 0.0)
        stop_atr_mult = float(pos.get("stop_atr_mult") or 0.0)
        if stop_loss_pct <= 0.0 and stop_atr_mult <= 0.0:
            continue

        entry_avg = float(pos["entry_avg_price"])
        peak_close = float(pos.get("peak_close") or entry_avg)
        ref_px = max(entry_avg, peak_close)
        raw_new_stop = _compute_stop_price(
            ref_px, float(pos.get("entry_atr") or 0.0), stop_loss_pct, stop_atr_mult
        )
        if raw_new_stop is None:
            continue
        new_stop = round(raw_new_stop, 2)
        current_stop = float(pos.get("current_stop") or 0.0)
        if new_stop <= current_stop + STOP_TICK_BUFFER:
            continue

        try:
            live_px = _get_live_price(data_client, sym, feed)
            if new_stop >= live_px - STOP_TICK_BUFFER:
                continue

            new_stop_id = old_stop_id
            if execute:
                trail_coid = f"{CLIENT_ORDER_PREFIX}{today_compact}_{sym}_trail_{pos['id']}"[:48]
                replaced = trading_client.replace_order_by_id(
                    old_stop_id,
                    ReplaceOrderRequest(stop_price=new_stop, client_order_id=trail_coid),
                )
                new_stop_id = str(getattr(replaced, "id", "") or old_stop_id)
                _persist_position_stop(db_path, int(pos["id"]), new_stop_id, current_stop=new_stop)

            updates.append(
                {
                    "symbol": sym,
                    "old_stop": round(current_stop, 2),
                    "new_stop": new_stop,
                    "live_price": round(live_px, 4),
                    "old_stop_order_id": old_stop_id,
                    "new_stop_order_id": new_stop_id,
                    "executed": execute,
                }
            )
        except Exception as exc:
            errors.append({"symbol": sym, "order_id": old_stop_id, "error": str(exc)})

    return updates, errors


def execute_pending_orders(
    db_path: str,
    trading_client: Any,
    data_client: Any,
    today_et: str | date | None = None,
    feed: DataFeed = DataFeed.IEX,
    fee_bps: float = DEFAULT_FEE_BPS,
    fill_timeout_sec: float = DEFAULT_FILL_TIMEOUT_SEC,
    execute: bool = False,
    force: bool = False,
    poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC,
) -> dict[str, Any]:
    """Execute or dry-run today's pending FBPA orders and monotonic trailing stops."""
    if not math.isfinite(fee_bps) or fee_bps < 0.0:
        raise ValueError("fee_bps must be a non-negative finite number.")
    if not math.isfinite(fill_timeout_sec) or fill_timeout_sec < 0.0:
        raise ValueError("fill_timeout_sec must be a non-negative finite number.")

    today_et_str = _resolve_today_et(today_et)
    today_compact = today_et_str.replace("-", "")
    dry_run = not execute
    fee_rate = float(fee_bps) / 10_000.0

    if execute and not force:
        clock = trading_client.get_clock()
        if not bool(getattr(clock, "is_open", False)):
            return _build_skipped_result(today_et_str, dry_run=False, reason="market_closed")

    expired_count, would_expire_rows, pending_orders, open_positions, eval_closes = _load_execution_state(
        db_path, today_et_str, force, execute
    )

    sells = [row for row in pending_orders if str(row["action"]) == "Sell"]
    buys = [row for row in pending_orders if str(row["action"]) in ("Buy", "TopUp")]

    orders_out: list[dict[str, Any]] = [
        _build_order_summary(
            row,
            "WOULD_EXPIRE",
            f"Would expire: missed target_exec_date (today={today_et_str})",
        )
        for row in would_expire_rows
    ]
    errors: list[dict[str, Any]] = []
    touched_symbols: set[str] = set()
    executed_count = 0

    alpaca_pos_by_symbol: dict[str, Any] = {}
    if sells:
        for pos in trading_client.get_all_positions() or []:
            sym = str(getattr(pos, "symbol", "") or "").strip().upper()
            if sym:
                alpaca_pos_by_symbol[sym] = pos

    # 1. Execute Sell orders first so stops are cancelled and cash/slots are freed.
    for row in sells:
        sym = str(row["symbol"]).strip().upper()
        touched_symbols.add(sym)
        try:
            summary_row, err_msg = _execute_sell(
                db_path=db_path,
                trading_client=trading_client,
                data_client=data_client,
                order_row=row,
                pos=open_positions.get(sym),
                alpaca_pos_by_symbol=alpaca_pos_by_symbol,
                today_et_str=today_et_str,
                today_compact=today_compact,
                feed=feed,
                fee_rate=fee_rate,
                fill_timeout_sec=fill_timeout_sec,
                poll_interval_sec=poll_interval_sec,
                execute=execute,
            )
            orders_out.append(summary_row)
            if err_msg:
                errors.append({"symbol": sym, "order_id": int(row["id"]), "error": err_msg})
            elif summary_row["status"] in ("FILLED", "SUBMITTED"):
                executed_count += 1
                touched_symbols.add(sym)
        except Exception as exc:
            err_txt = str(exc)
            errors.append({"symbol": sym, "order_id": int(row["id"]), "error": err_txt})
            if execute:
                _persist_order_update(db_path, int(row["id"]), "ERROR", err_txt)
            orders_out.append(_build_order_summary(row, "ERROR", err_txt))

    # 2. Execute Buy and TopUp orders in rank order clamped to 1x non-leveraged buying power.
    if buys:
        acct = trading_client.get_account()
        available_bp = get_effective_buying_power(acct)
        for row in buys:
            sym = str(row["symbol"]).strip().upper()
            if str(row["action"]) == "TopUp":
                touched_symbols.add(sym)
            try:
                summary_row, available_bp, was_expired, err_msg = _execute_buy_or_topup(
                    db_path=db_path,
                    trading_client=trading_client,
                    data_client=data_client,
                    order_row=row,
                    pos=open_positions.get(sym),
                    available_bp=available_bp,
                    eval_closes=eval_closes,
                    today_et_str=today_et_str,
                    today_compact=today_compact,
                    feed=feed,
                    fee_rate=fee_rate,
                    fill_timeout_sec=fill_timeout_sec,
                    poll_interval_sec=poll_interval_sec,
                    execute=execute,
                )
                orders_out.append(summary_row)
                if was_expired:
                    expired_count += 1
                if err_msg:
                    errors.append({"symbol": sym, "order_id": int(row["id"]), "error": err_msg})
                if summary_row["status"] in ("FILLED", "SUBMITTED"):
                    executed_count += 1
                    touched_symbols.add(sym)
            except Exception as exc:
                err_txt = str(exc)
                errors.append({"symbol": sym, "order_id": int(row["id"]), "error": err_txt})
                if execute:
                    _persist_order_update(db_path, int(row["id"]), "ERROR", err_txt)
                orders_out.append(_build_order_summary(row, "ERROR", err_txt))

    # 3. Monotonically advance trailing stops on remaining OPEN positions.
    trailing_updates, trail_errors = _advance_trailing_stops(
        db_path=db_path,
        trading_client=trading_client,
        data_client=data_client,
        open_positions=open_positions,
        touched_symbols=touched_symbols,
        today_compact=today_compact,
        feed=feed,
        execute=execute,
    )
    errors.extend(trail_errors)

    mode_label = "DRY-RUN" if dry_run else "EXECUTE"
    summary = (
        f"{mode_label} {today_et_str}: executed {executed_count}, expired {expired_count}, "
        f"trailing updates {len(trailing_updates)}, errors {len(errors)}."
    )
    telegram_text = _build_telegram_text(
        today_et_str=today_et_str,
        dry_run=dry_run,
        executed_count=executed_count,
        expired_count=expired_count,
        orders_out=orders_out,
        trailing_updates=trailing_updates,
        errors=errors,
    )

    return {
        "skipped": False,
        "run_date": today_et_str,
        "dry_run": dry_run,
        "executed_count": executed_count,
        "expired_count": expired_count,
        "trailing_updates": trailing_updates,
        "orders": orders_out,
        "errors": errors,
        "summary": summary,
        "telegram_text": telegram_text,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for Pass 2 open order execution."""
    parser = argparse.ArgumentParser(
        description="Pass 2 (09:31 ET) Alpaca Paper order and GTC stop executor for FBPA swing."
    )
    parser.add_argument("--feed", choices=("iex", "sip"), default="iex", help="Alpaca bar/trade data feed.")
    parser.add_argument("--fee-bps", type=float, default=DEFAULT_FEE_BPS, help="One-sided fee in bps.")
    parser.add_argument(
        "--fill-timeout-sec",
        type=float,
        default=DEFAULT_FILL_TIMEOUT_SEC,
        help="Seconds to poll submitted market orders for fill price.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Submit live Alpaca Paper orders and GTC stop updates (default is --dry-run).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Bypass market-open check and execute the latest PENDING batch.",
    )
    parser.add_argument(
        "--db",
        default=os.environ.get("FBPA_DB_PATH") or os.environ.get("LOG_DB_PATH") or DEFAULT_DB_PATH,
        help="Path to SQLite database file.",
    )
    parser.add_argument("--json", action="store_true", help="Emit strict JSON payload to stdout.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Pass 2 order execution."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    alpaca_key = os.environ.get("ALPACA_API_KEY") or os.environ.get("APCA_API_KEY_ID")
    alpaca_secret = os.environ.get("ALPACA_SECRET_KEY") or os.environ.get("APCA_API_SECRET_KEY")
    if not alpaca_key or not alpaca_secret:
        print("Error: Set ALPACA_API_KEY and ALPACA_SECRET_KEY environment variables.", file=sys.stderr)
        return 2

    # Strictly locked to Alpaca Paper Trading.
    trading_client = TradingClient(alpaca_key, alpaca_secret, paper=True)
    data_client = StockHistoricalDataClient(alpaca_key, alpaca_secret)
    feed = DataFeed.SIP if args.feed == "sip" else DataFeed.IEX

    try:
        result = execute_pending_orders(
            db_path=args.db,
            trading_client=trading_client,
            data_client=data_client,
            feed=feed,
            fee_bps=args.fee_bps,
            fill_timeout_sec=args.fill_timeout_sec,
            execute=args.execute,
            force=args.force,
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
