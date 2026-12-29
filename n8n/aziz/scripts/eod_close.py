#!/usr/bin/env python3
"""
End-of-Day Liquidation & Fill Reconciliation (15:59 ET) for ZBA 2024 ORB.

Cancels unfilled `aziz_orb_` entry triggers AND open child OTO stop-loss legs
before closing open positions opened by today's `aziz_orb_` entries (leaving
unrelated positions untouched). Also reconciles intraday realized P&L from
same-day stopped-out OTO legs. Defaults to dry-run without `--execute`.
"""

import argparse
import json
import os
import sys
from datetime import date, datetime, time
from zoneinfo import ZoneInfo

from alpaca.trading.enums import QueryOrderStatus
from alpaca.trading.requests import GetOrdersRequest

if __package__:
    from .place_order import get_clients
else:
    from place_order import get_clients  # type: ignore[no-redef]

ET_TZ = ZoneInfo("America/New_York")
DEFAULT_EOD_PATH = "/tmp/aziz_orb_eod.json"
OPEN_ORDER_STATUSES = ("new", "accepted", "pending_new", "partially_filled", "held")


def _to_float(val, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _enum_str(val, default: str = "") -> str:
    if val is None:
        return default
    return str(getattr(val, "value", val) or default).lower()


def run_eod_close(
    trading_client,
    run_date: date,
    execute: bool = False,
    prefix: str = "aziz_orb_",
) -> dict:
    """Cancels open Aziz ORB entries/OTO child legs, closes Aziz positions, and reconciles P&L."""
    after_dt = datetime.combine(run_date, time(0, 0), tzinfo=ET_TZ)

    orders = trading_client.get_orders(
        GetOrdersRequest(status=QueryOrderStatus.ALL, after=after_dt, nested=True, limit=500)
    )

    cancelled_orders: list[str] = []
    cancelled_legs: list[str] = []
    aziz_filled_symbols: set[str] = set()
    realized_intraday_trades: list[dict] = []
    realized_intraday_pnl = 0.0
    errors: list[str] = []

    for ord_obj in orders:
        cid = str(getattr(ord_obj, "client_order_id", "") or "")
        sym = str(getattr(ord_obj, "symbol", "") or "").upper()
        if not cid.startswith(prefix):
            continue

        status_str = _enum_str(getattr(ord_obj, "status", None))
        entry_side = _enum_str(getattr(ord_obj, "side", None), "buy")
        filled_qty = _to_float(getattr(ord_obj, "filled_qty", 0.0))
        entry_avg = _to_float(getattr(ord_obj, "filled_avg_price", 0.0))

        is_parent_filled = filled_qty > 0 or status_str == "filled"
        if is_parent_filled and sym:
            aziz_filled_symbols.add(sym)

        if status_str in OPEN_ORDER_STATUSES:
            cancelled_orders.append(sym)
            if execute:
                try:
                    trading_client.cancel_order_by_id(str(ord_obj.id))
                except Exception as exc:
                    errors.append(f"Cancel {sym} ({ord_obj.id}): {exc}")

        for leg in getattr(ord_obj, "legs", None) or []:
            leg_status = _enum_str(getattr(leg, "status", None))
            leg_filled_qty = _to_float(getattr(leg, "filled_qty", 0.0))
            leg_avg = _to_float(getattr(leg, "filled_avg_price", 0.0))

            if leg_status in OPEN_ORDER_STATUSES:
                cancelled_legs.append(f"{sym}:{leg.id}")
                if execute:
                    try:
                        trading_client.cancel_order_by_id(str(leg.id))
                    except Exception as exc:
                        errors.append(f"Cancel leg {sym} ({leg.id}): {exc}")
            elif (leg_filled_qty > 0 or leg_status == "filled") and is_parent_filled and entry_avg > 0 and leg_avg > 0:
                trade_qty = min(filled_qty, leg_filled_qty) if leg_filled_qty > 0 else filled_qty
                is_long_entry = entry_side in ("buy", "long")
                trade_pnl = ((leg_avg - entry_avg) if is_long_entry else (entry_avg - leg_avg)) * trade_qty
                realized_intraday_pnl += trade_pnl
                realized_intraday_trades.append(
                    {
                        "symbol": sym,
                        "qty": abs(trade_qty),
                        "side": "long" if is_long_entry else "short",
                        "avg_entry": round(entry_avg, 4),
                        "exit_price": round(leg_avg, 4),
                        "pnl": round(trade_pnl, 2),
                        "order_id": str(getattr(leg, "id", "") or ""),
                        "status": "stopped_out",
                    }
                )

    positions = trading_client.get_all_positions()
    closed_positions: list[dict] = []
    total_unrealized_pnl = 0.0

    for pos in positions:
        sym = str(getattr(pos, "symbol", "") or "").upper()
        if sym not in aziz_filled_symbols:
            continue
        qty = abs(_to_float(getattr(pos, "qty", 0.0)))
        side = _enum_str(getattr(pos, "side", "long"), "long")
        avg_entry = _to_float(getattr(pos, "avg_entry_price", 0.0))
        exit_px = _to_float(getattr(pos, "current_price", 0.0))
        unrealized_pl = _to_float(getattr(pos, "unrealized_pl", 0.0))
        total_unrealized_pnl += unrealized_pl

        close_id = ""
        close_status = "dry_run"
        if execute:
            try:
                resp = trading_client.close_position(sym)
                close_id = str(getattr(resp, "id", "") or "")
                close_status = _enum_str(getattr(resp, "status", "submitted"), "submitted")
            except Exception as exc:
                close_status = "error"
                errors.append(f"Close {sym}: {exc}")

        closed_positions.append(
            {
                "symbol": sym,
                "qty": qty,
                "side": side,
                "avg_entry": round(avg_entry, 4),
                "exit_price": round(exit_px, 4),
                "pnl": round(unrealized_pl, 2),
                "order_id": close_id,
                "status": close_status,
            }
        )

    total_pnl = round(total_unrealized_pnl + realized_intraday_pnl, 2)
    mode = "executed" if execute else "dry_run"
    summary = (
        f"EoD ({run_date}) [{mode}]: cancelled={len(cancelled_orders)} "
        f"legs={len(cancelled_legs)} closed={len(closed_positions)} "
        f"stopped={len(realized_intraday_trades)} | Total P&L: ${total_pnl:+,.2f}"
    )
    return {
        "run_date": run_date.isoformat(),
        "mode": mode,
        "cancelled_orders": cancelled_orders,
        "cancelled_legs": cancelled_legs,
        "closed_positions": closed_positions,
        "realized_intraday_trades": realized_intraday_trades,
        "realized_intraday_pnl": round(realized_intraday_pnl, 2),
        "total_unrealized_pnl": round(total_unrealized_pnl, 2),
        "total_pnl": total_pnl,
        "errors": errors,
        "summary": summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="15:59 ET EoD Close for Aziz ZBA ORB Strategy")
    parser.add_argument("--date", default=None, help="Run date YYYY-MM-DD ET (default: today ET).")
    parser.add_argument("--execute", action="store_true", help="Execute cancellations and position closes.")
    parser.add_argument("--allow-live", action="store_true", help="Confirm live execution if PAPER_MODE=false.")
    parser.add_argument("--output", default=DEFAULT_EOD_PATH, help="Output JSON summary path.")
    parser.add_argument("--json", action="store_true", dest="json_output", help="Print JSON payload to stdout.")
    args = parser.parse_args(argv)

    run_date = date.fromisoformat(args.date) if args.date else datetime.now(ET_TZ).date()
    trading_client, _data_client = get_clients(allow_live=args.allow_live)
    result = run_eod_close(trading_client=trading_client, run_date=run_date, execute=args.execute)

    parent = os.path.dirname(os.path.abspath(args.output))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    if args.json_output:
        print(json.dumps(result))
    else:
        print(result["summary"])
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
