#!/usr/bin/env python3
"""
End-of-Day Liquidation & Fill Reconciliation (15:59 ET) for ZBA 2024 ORB.

Cancels unfilled `aziz_orb_` entry triggers, closes only open positions opened by
today's `aziz_orb_` entries (leaving unrelated positions untouched), and outputs
JSON P&L summary for n8n and SQLite logging. Defaults to dry-run without `--execute`.
"""

import argparse
import json
import os
import sys
from datetime import date, datetime, time
from zoneinfo import ZoneInfo

from alpaca.trading.enums import QueryOrderStatus
from alpaca.trading.requests import GetOrdersRequest

try:
    from n8n.aziz.scripts.place_order import get_clients
except ImportError:
    from place_order import get_clients  # type: ignore[no-redef]

ET_TZ = ZoneInfo("America/New_York")
DEFAULT_EOD_PATH = "/tmp/aziz_orb_eod.json"


def _to_float(val, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def run_eod_close(
    trading_client,
    run_date: date,
    execute: bool = False,
    prefix: str = "aziz_orb_",
) -> dict:
    """Cancels open Aziz ORB orders and liquidates open Aziz ORB positions."""
    date_prefix = f"{prefix}{run_date.strftime('%Y%m%d')}_"
    after_dt = datetime.combine(run_date, time(0, 0), tzinfo=ET_TZ)

    orders = trading_client.get_orders(
        GetOrdersRequest(status=QueryOrderStatus.ALL, after=after_dt, limit=500)
    )

    cancelled_orders: list[str] = []
    aziz_filled_symbols: set[str] = set()
    errors: list[str] = []

    for ord_obj in orders:
        cid = str(getattr(ord_obj, "client_order_id", "") or "")
        sym = str(getattr(ord_obj, "symbol", "") or "").upper()
        if not cid.startswith(date_prefix) and not cid.startswith(prefix):
            continue
        status_str = str(getattr(getattr(ord_obj, "status", None), "value", getattr(ord_obj, "status", ""))).lower()
        filled_qty = _to_float(getattr(ord_obj, "filled_qty", 0.0))
        if filled_qty > 0 or status_str == "filled":
            if sym:
                aziz_filled_symbols.add(sym)
        if status_str in ("new", "accepted", "pending_new", "partially_filled", "held"):
            cancelled_orders.append(sym)
            if execute:
                try:
                    trading_client.cancel_order_by_id(str(ord_obj.id))
                except Exception as exc:
                    errors.append(f"Cancel {sym} ({ord_obj.id}): {exc}")

    positions = trading_client.get_all_positions()
    closed_positions: list[dict] = []
    total_pnl = 0.0

    for pos in positions:
        sym = str(getattr(pos, "symbol", "") or "").upper()
        if sym not in aziz_filled_symbols:
            continue
        qty = _to_float(getattr(pos, "qty", 0.0))
        side = str(getattr(pos, "side", "long")).lower()
        avg_entry = _to_float(getattr(pos, "avg_entry_price", 0.0))
        exit_px = _to_float(getattr(pos, "current_price", 0.0))
        unrealized_pl = _to_float(getattr(pos, "unrealized_pl", 0.0))
        total_pnl += unrealized_pl

        close_id = ""
        close_status = "dry_run"
        if execute:
            try:
                resp = trading_client.close_position(sym)
                close_id = str(getattr(resp, "id", "") or "")
                close_status = str(getattr(getattr(resp, "status", None), "value", getattr(resp, "status", "submitted")))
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

    mode = "executed" if execute else "dry_run"
    summary = (
        f"EoD ({run_date}) [{mode}]: cancelled={len(cancelled_orders)} "
        f"closed={len(closed_positions)} | Est P&L: ${total_pnl:+,.2f}"
    )
    return {
        "run_date": run_date.isoformat(),
        "mode": mode,
        "cancelled_orders": cancelled_orders,
        "closed_positions": closed_positions,
        "total_unrealized_pnl": round(total_pnl, 2),
        "total_pnl": round(total_pnl, 2),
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
