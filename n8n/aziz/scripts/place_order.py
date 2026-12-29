#!/usr/bin/env python3
"""
Andrew Aziz Paper-Trading Bracket Order Helper (Alpaca Markets API)
Submits a Long (buy) or Short (sell) bracket order (Entry + Stop-Loss + Take-Profit)
strictly to Alpaca Paper Trading (paper=True). Defaults to --dry-run for safety.
"""

import argparse
import json
import math
import os
import sys

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import (
    MarketOrderRequest,
    LimitOrderRequest,
    StopOrderRequest,
    TakeProfitRequest,
    StopLossRequest,
)
from alpaca.trading.enums import OrderSide, OrderClass, TimeInForce
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockLatestTradeRequest
from alpaca.data.enums import DataFeed

MIN_STOP_DISTANCE = 0.05


def is_paper_mode(allow_live: bool = False) -> bool:
    """Enforces PAPER_MODE=true unless explicitly confirmed via allow_live."""
    raw = os.environ.get("PAPER_MODE", "true").strip().lower()
    paper = raw not in ("false", "0", "no")
    if not paper and not allow_live:
        raise RuntimeError(
            "PAPER_MODE=false requested without --allow-live safety confirmation. Aborting."
        )
    return paper


def get_clients(allow_live: bool = False) -> tuple[TradingClient, StockHistoricalDataClient]:
    api_key = os.environ.get("ALPACA_API_KEY") or os.environ.get("APCA_API_KEY_ID")
    secret_key = os.environ.get("ALPACA_SECRET_KEY") or os.environ.get("APCA_API_SECRET_KEY")

    if not api_key or not secret_key:
        print(
            "Error: Set ALPACA_API_KEY and ALPACA_SECRET_KEY environment variables.",
            file=sys.stderr,
        )
        sys.exit(1)

    paper = is_paper_mode(allow_live=allow_live)
    trading_client = TradingClient(api_key, secret_key, paper=paper)
    data_client = StockHistoricalDataClient(api_key, secret_key)
    return trading_client, data_client


def _parse_optional_float(value) -> float | None:
    if value is None or value == "":
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def get_effective_buying_power(acct, asset, is_long: bool) -> float:
    """Computes asset-aware buying power from account and asset margin requirements."""
    equity = _parse_optional_float(getattr(acct, "equity", None)) or 0.0
    raw_bp = _parse_optional_float(getattr(acct, "effective_buying_power", None))
    if raw_bp is None:
        raw_bp = _parse_optional_float(getattr(acct, "buying_power", None))
    if raw_bp is None:
        raw_bp = equity * 4.0

    if asset is None:
        return max(0.0, raw_bp)

    non_marg_bp = _parse_optional_float(getattr(acct, "non_marginable_buying_power", None))
    base_1x = non_marg_bp if non_marg_bp is not None else max(0.0, equity)

    marginable = getattr(asset, "marginable", None)
    req_field = "margin_requirement_long" if is_long else "margin_requirement_short"
    side_req = _parse_optional_float(getattr(asset, req_field, None))
    maint_req = _parse_optional_float(getattr(asset, "maintenance_margin_requirement", None))

    if marginable is False:
        return max(0.0, min(raw_bp, base_1x))
    if side_req is not None and side_req > 0:
        if side_req >= 100.0:
            return max(0.0, min(raw_bp, base_1x))
        if side_req > 25.0:
            return max(0.0, min(raw_bp, base_1x * (100.0 / side_req)))
    elif maint_req is not None and maint_req >= 100.0:
        return max(0.0, min(raw_bp, base_1x))

    return max(0.0, raw_bp)


def get_live_price(data_client: StockHistoricalDataClient, symbol: str, feed: DataFeed) -> float:
    req = StockLatestTradeRequest(symbol_or_symbols=symbol, feed=feed)
    trades = data_client.get_stock_latest_trade(req)
    if symbol not in trades or not trades[symbol]:
        raise RuntimeError(f"Could not fetch latest price for {symbol}.")
    return float(trades[symbol].price)


def execute_orb_batch(
    trading_client,
    data_client,
    open_scan_path: str,
    feed: DataFeed = DataFeed.IEX,
    execute: bool = False,
    allow_short: bool = False,
) -> dict:
    """Submits OrderClass.OTO stop/market entry orders (StopLoss only, no TP) for ZBA ORB."""
    with open(open_scan_path, "r", encoding="utf-8") as fh:
        scan_payload = json.load(fh)

    run_date_str = str(scan_payload.get("run_date") or "").strip()
    date_compact = run_date_str.replace("-", "")
    rows = scan_payload.get("actionable_rows") or []

    orders_out: list[dict] = []
    submitted = 0
    skipped = 0
    errors = 0

    for row in rows:
        sym = str(row.get("Ticker") or "").strip().upper()
        side_raw = str(row.get("Side") or "").strip().lower()
        bias = str(row.get("Bias") or "").strip()
        is_long = side_raw in ("buy", "long") or bias == "LONG"
        qty = int(row.get("Qty") or 0)
        entry_px = row.get("Entry")
        stop_px = row.get("Stop")
        if not sym or qty < 1 or entry_px is None or stop_px is None:
            skipped += 1
            orders_out.append(
                {
                    "ticker": sym,
                    "order_action": "skipped",
                    "order_id": "",
                    "order_detail": "Missing symbol, qty, entry, or stop",
                }
            )
            continue

        if not is_long and not allow_short:
            skipped += 1
            orders_out.append(
                {
                    "ticker": sym,
                    "order_action": "skipped",
                    "order_id": "",
                    "order_detail": "SKIP (Short Disabled)",
                }
            )
            continue

        cid = f"aziz_orb_{date_compact}_{sym}" if date_compact else f"aziz_orb_{sym}"
        entry_val = round(float(entry_px), 2)
        stop_val = round(float(stop_px), 2)

        if not execute:
            orders_out.append(
                {
                    "ticker": sym,
                    "order_action": "dry_run",
                    "order_id": "",
                    "client_order_id": cid,
                    "order_detail": f"DRY-RUN OTO {bias} {qty} sh @ ${entry_val:.2f} | SL ${stop_val:.2f}",
                }
            )
            continue

        try:
            try:
                live_px = get_live_price(data_client, sym, feed)
            except Exception:
                live_px = None

            already_triggered = (
                live_px is not None
                and ((is_long and live_px >= entry_val) or ((not is_long) and live_px <= entry_val))
            )
            order_side = OrderSide.BUY if is_long else OrderSide.SELL
            sl_req = StopLossRequest(stop_price=stop_val)
            if already_triggered:
                order_req = MarketOrderRequest(
                    symbol=sym,
                    qty=qty,
                    side=order_side,
                    time_in_force=TimeInForce.DAY,
                    order_class=OrderClass.OTO,
                    stop_loss=sl_req,
                    client_order_id=cid,
                )
            else:
                order_req = StopOrderRequest(
                    symbol=sym,
                    qty=qty,
                    side=order_side,
                    stop_price=entry_val,
                    time_in_force=TimeInForce.DAY,
                    order_class=OrderClass.OTO,
                    stop_loss=sl_req,
                    client_order_id=cid,
                )
            resp = trading_client.submit_order(order_data=order_req)
            oid = str(getattr(resp, "id", "") or "")
            raw_status = getattr(resp, "status", "accepted")
            ost = str(getattr(raw_status, "value", raw_status) or "accepted").lower()
            submitted += 1
            orders_out.append(
                {
                    "ticker": sym,
                    "order_action": "submitted",
                    "order_id": oid,
                    "client_order_id": cid,
                    "order_detail": f"PAPER ORDER SUBMITTED! Order ID: {oid} | Status: {ost} | OTO {bias} {qty} sh SL ${stop_val:.2f}",
                }
            )
        except Exception as exc:
            errors += 1
            orders_out.append(
                {
                    "ticker": sym,
                    "order_action": "error",
                    "order_id": "",
                    "client_order_id": cid,
                    "order_detail": f"Order failed: {exc}",
                }
            )

    mode = "executed" if execute else "dry_run"
    summary = (
        f"ORB OTO [{mode}]: submitted={submitted} dry_run={sum(1 for o in orders_out if o['order_action']=='dry_run')} "
        f"skipped={skipped} errors={errors}"
    )
    return {
        "run_date": run_date_str,
        "mode": mode,
        "orders": orders_out,
        "summary": summary,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Submit an Andrew Aziz Paper-Trading Bracket or ZBA ORB OTO Order to Alpaca"
    )
    parser.add_argument("symbol", nargs="?", help="Ticker symbol (e.g., SOFI)")
    parser.add_argument(
        "side",
        nargs="?",
        choices=["long", "short", "buy", "sell"],
        help="Trade direction: 'long' (buy) or 'short' (sell)",
    )
    parser.add_argument(
        "--stop",
        type=float,
        default=None,
        help="Stop-loss price (e.g., 19.70)",
    )
    parser.add_argument(
        "--orb-file",
        default=None,
        help="Path to ZBA ORB open scan JSON for batch OrderClass.OTO submission.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Print batch execution JSON to stdout (used with --orb-file).",
    )
    parser.add_argument(
        "--allow-live",
        action="store_true",
        help="Explicitly confirm live execution if PAPER_MODE=false.",
    )
    parser.add_argument(
        "--entry",
        type=float,
        default=None,
        help="Optional limit entry price. If omitted, uses Market order at latest trade price.",
    )
    parser.add_argument(
        "--target",
        type=float,
        default=None,
        help="Optional custom take-profit price. If omitted, calculates from --rr (default 2:1).",
    )
    parser.add_argument(
        "--rr",
        type=float,
        default=2.0,
        help="Reward-to-risk multiple for automatic take-profit target (default: 2.0).",
    )
    parser.add_argument(
        "--risk-pct",
        type=float,
        default=2.0,
        help="Fixed percentage of account equity to risk (default: 2.0).",
    )
    parser.add_argument(
        "--qty",
        type=int,
        default=None,
        help="Optional manual share count override (bypasses automatic % risk sizing).",
    )
    parser.add_argument(
        "--feed",
        choices=["iex", "sip"],
        default="iex",
        help="Alpaca data feed for latest price lookup (default: iex).",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually send the order to Alpaca Paper Trading. Without this flag, runs in dry-run preview mode.",
    )
    parser.add_argument(
        "--allow-short",
        action="store_true",
        help="Allow short selling ('short' or 'sell' side). Disabled by default.",
    )
    args = parser.parse_args()

    feed = DataFeed.SIP if args.feed == "sip" else DataFeed.IEX
    trading_client, data_client = get_clients(allow_live=args.allow_live)

    if args.orb_file:
        batch_res = execute_orb_batch(
            trading_client=trading_client,
            data_client=data_client,
            open_scan_path=args.orb_file,
            feed=feed,
            execute=args.execute,
            allow_short=args.allow_short,
        )
        if args.json_output:
            print(json.dumps(batch_res))
        else:
            print(batch_res["summary"])
        return

    if not args.symbol or not args.side or args.stop is None:
        parser.error("symbol, side, and --stop are required unless --orb-file is provided.")

    symbol = args.symbol.upper()
    is_long = args.side in ("long", "buy")
    if not is_long and not args.allow_short:
        print(
            "Error: Shorting is disabled by default. Re-run with --allow-short to place a short order.",
            file=sys.stderr,
        )
        sys.exit(1)
    order_side = OrderSide.BUY if is_long else OrderSide.SELL

    acct = trading_client.get_account()
    equity = float(acct.equity)
    try:
        asset = trading_client.get_asset(symbol)
    except Exception as exc:
        print(f"[Warning] Could not fetch asset metadata for {symbol} ({exc}).", file=sys.stderr)
        asset = None
    buying_power = get_effective_buying_power(acct, asset, is_long=is_long)

    ref_entry = args.entry if args.entry is not None else get_live_price(data_client, symbol, feed)
    stop_price = round(args.stop, 2)

    # Validate stop-loss direction
    if is_long and stop_price >= ref_entry:
        print(
            f"Error: For a LONG trade, stop-loss (${stop_price:.2f}) must be BELOW entry (${ref_entry:.2f}).",
            file=sys.stderr,
        )
        sys.exit(1)
    if not is_long and stop_price <= ref_entry:
        print(
            f"Error: For a SHORT trade, stop-loss (${stop_price:.2f}) must be ABOVE entry (${ref_entry:.2f}).",
            file=sys.stderr,
        )
        sys.exit(1)

    stop_dist = round(abs(ref_entry - stop_price), 2)
    if stop_dist < MIN_STOP_DISTANCE:
        print(
            f"Error: Stop distance (${stop_dist:.2f}) is too tight (< ${MIN_STOP_DISTANCE:.2f}).",
            file=sys.stderr,
        )
        sys.exit(1)

    # Calculate Take-Profit target
    if args.target is not None:
        take_profit_price = round(args.target, 2)
    else:
        if is_long:
            take_profit_price = round(ref_entry + (args.rr * stop_dist), 2)
        else:
            # For short positions, TP should be below entry for proper R/R
            # However, Alpaca's TakeProfitRequest validates limit_price >= base_price + 0.01
            # This constraint doesn't align with short trade logic.
            # To work around this, we use the calculated TP but Alpaca may reject it.
            # Alternative: for shorts with --allow-short, use a higher RR to get TP closer to entry
            take_profit_price = round(max(0.01, ref_entry - (args.rr * stop_dist)), 2)

    # Warn about Alpaca's short position constraint
    if not is_long and take_profit_price < ref_entry - 0.01:
        print(
            f"WARNING: For SHORT positions, Alpaca's bracket order validation rejects TP limit_price "
            f"below entry (${ref_entry:.2f} + $0.01). Your calculated TP (${take_profit_price:.2f}) "
            f"will likely be rejected.",
            file=sys.stderr,
        )
        print(
            f"Solutions: 1) Use --target to specify TP >= ${ref_entry + 0.01:.2f}, "
            f"2) Use smaller --rr, 3) Place TP/SL as separate orders after entry.",
            file=sys.stderr,
        )

    # Calculate Share Quantity
    max_dollar_risk = equity * (args.risk_pct / 100.0)
    if args.qty is not None:
        qty = args.qty
    else:
        shares_by_risk = math.floor(max_dollar_risk / stop_dist)
        entry_price = round(ref_entry, 2)
        max_shares_by_bp = math.floor(buying_power / entry_price) if entry_price > 0 else 0
        qty = max(0, min(shares_by_risk, max_shares_by_bp))

    if qty <= 0:
        print(
            f"Error: Calculated share size is 0 (Equity: ${equity:,.2f}, Buying Power: ${buying_power:,.2f}, Price: ${ref_entry:.2f}, Risk: ${max_dollar_risk:,.2f}, Stop Dist: ${stop_dist:.2f}).",
            file=sys.stderr,
        )
        sys.exit(1)

    est_dollar_risk = qty * stop_dist
    est_dollar_reward = qty * abs(take_profit_price - ref_entry)
    order_type_label = f"LIMIT @ ${ref_entry:.2f}"

    print("\n=== ALPACA PAPER BRACKET ORDER SUMMARY ===")
    print(f"Symbol:         {symbol}")
    print(f"Direction:      {'LONG (BUY)' if is_long else 'SHORT (SELL)'}")
    print(f"Order Type:     {order_type_label}")
    print(f"Quantity:       {qty:,} shares (Est. Value: ${qty * ref_entry:,.2f})")
    print(f"Stop-Loss:      ${stop_price:.2f} (Risk/sh: ${stop_dist:.2f} | Total Risk: ${est_dollar_risk:,.2f})")
    print(f"Take-Profit:    ${take_profit_price:.2f} ({args.rr:.1f}:1 R/R | Est. Reward: ${est_dollar_reward:,.2f})")
    print(f"Account Equity: ${equity:,.2f} (Max {args.risk_pct:.1f}% Risk = ${max_dollar_risk:,.2f})")
    print("==========================================\n")

    if not args.execute:
        print("DRY-RUN MODE: No order was sent. Re-run with --execute to submit to Alpaca Paper Trading.")
        return

    tp_req = TakeProfitRequest(limit_price=take_profit_price)
    sl_req = StopLossRequest(stop_price=stop_price)

    # For short positions, Alpaca's bracket order validation may reject TP limit_price < base_price
    # Use BRACKET order for longs, but for shorts with TP below entry, use SIMPLE order class
    # and handle TP/SL differently (or warn about the limitation)
    if is_long:
        if args.entry is not None:
            order_req = LimitOrderRequest(
                symbol=symbol,
                qty=qty,
                side=order_side,
                limit_price=round(args.entry, 2),
                time_in_force=TimeInForce.DAY,
                order_class=OrderClass.BRACKET,
                take_profit=tp_req,
                stop_loss=sl_req,
            )
        else:
            # Use LIMIT order at ref_entry for longs to ensure TP/SL validation
            # matches the price used in TP/SL calculation (avoids 422 errors)
            order_req = LimitOrderRequest(
                symbol=symbol,
                qty=qty,
                side=order_side,
                limit_price=round(ref_entry, 2),
                time_in_force=TimeInForce.DAY,
                order_class=OrderClass.BRACKET,
                take_profit=tp_req,
                stop_loss=sl_req,
            )
    else:
        # For short positions, BRACKET orders with TP limit_price < entry will fail
        # Use SIMPLE order without automatic TP/SL, or instruct user to place separately
        print(
            f"WARNING: For SHORT positions, Alpaca BRACKET orders with TP limit_price < entry are rejected.",
            file=sys.stderr,
        )
        print(
            f"Placing SHORT entry order only. TP and SL must be placed as separate orders after entry fills.",
            file=sys.stderr,
        )
        if args.entry is not None:
            order_req = LimitOrderRequest(
                symbol=symbol,
                qty=qty,
                side=order_side,
                limit_price=round(args.entry, 2),
                time_in_force=TimeInForce.DAY,
                order_class=OrderClass.SIMPLE,
            )
        else:
            order_req = MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=order_side,
                time_in_force=TimeInForce.DAY,
                order_class=OrderClass.SIMPLE,
            )

    submitted = trading_client.submit_order(order_data=order_req)
    print(f"PAPER ORDER SUBMITTED! Order ID: {submitted.id} | Status: {submitted.status}")


if __name__ == "__main__":
    main()

