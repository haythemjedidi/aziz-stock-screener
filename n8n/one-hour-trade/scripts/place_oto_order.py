#!/usr/bin/env python3
"""
The 1-Hour Trade Phase 3 Stop-Limit OTO Order Placer (Alpaca Paper Trading).
Validates 15m ORB entry/stop levels, position risk sizing (1-3% equity),
no-chasing gate (live_price < entry_stop), 3:1 R:R defense-in-depth gate,
and max-open-positions cap across active 1hr_ positions and pending orders.
"""

import argparse
import json
import math
import os
import sqlite3
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

from alpaca.data.enums import DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockLatestTradeRequest
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderClass, OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import GetOrdersRequest, StopLimitOrderRequest, StopLossRequest

CLIENT_ORDER_PREFIX = "1hr_"
MIN_STOP_DISTANCE = 0.05
MIN_RISK_PCT = 1.0
MAX_RISK_PCT = 3.0
DEFAULT_RISK_PCT = 2.0
MIN_RR = 3.0
ENTRY_TICK_BUFFER = 0.01
STOP_TICK_BUFFER = 0.01
PDT_EQUITY_THRESHOLD = 25_000.0
DEFAULT_MAX_OPEN_POSITIONS = 2
DEFAULT_DB_PATH = "/workspace/logs/one-hour-trade/one_hour_logs.db"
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


def _parse_optional_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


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


def get_effective_buying_power(acct, asset, is_long: bool = True) -> float:
    """Computes asset-aware buying power from account and asset margin requirements."""
    equity = _parse_optional_float(getattr(acct, "equity", None)) or 0.0
    raw_bp = _parse_optional_float(getattr(acct, "effective_buying_power", None))
    if raw_bp is None:
        raw_bp = _parse_optional_float(getattr(acct, "buying_power", None))
    if raw_bp is None:
        raw_bp = equity * 4.0

    non_marg_bp = _parse_optional_float(getattr(acct, "non_marginable_buying_power", None))
    base_1x = non_marg_bp if non_marg_bp is not None else max(0.0, equity)

    if asset is None:
        return max(0.0, min(raw_bp, base_1x))

    marginable = getattr(asset, "marginable", None)
    req_field = "margin_requirement_long" if is_long else "margin_requirement_short"
    side_req = _parse_optional_float(getattr(asset, req_field, None))

    if marginable is False:
        return max(0.0, min(raw_bp, base_1x))
    if side_req is not None and side_req > 0:
        if side_req >= 100.0:
            return max(0.0, min(raw_bp, base_1x))
        if side_req > 25.0:
            return max(0.0, min(raw_bp, base_1x * (100.0 / side_req)))
    elif side_req is None:
        maint_req = _parse_optional_float(getattr(asset, "maintenance_margin_requirement", None))
        if maint_req is not None and maint_req >= 100.0:
            return max(0.0, min(raw_bp, base_1x))

    return max(0.0, raw_bp)


def get_live_price(data_client: StockHistoricalDataClient, symbol: str, feed: DataFeed) -> float:
    """Fetches latest trade price for symbol on the requested Alpaca feed."""
    req = StockLatestTradeRequest(symbol_or_symbols=symbol, feed=feed)
    trades = data_client.get_stock_latest_trade(req)
    if symbol not in trades or not trades[symbol]:
        raise RuntimeError(f"Could not fetch latest price for {symbol}.")
    return float(trades[symbol].price)


def _load_sqlite_active_symbols(db_path: str | None = None) -> set[str]:
    """Reads active 1-Hour Trade symbols from SQLite trades table if present."""
    resolved = db_path or os.environ.get("ONE_HOUR_DB_PATH") or DEFAULT_DB_PATH
    if not resolved or not os.path.isfile(resolved):
        return set()

    conn = None
    try:
        conn = sqlite3.connect(resolved)
        rows = conn.execute("SELECT symbol, state FROM trades").fetchall()
    except sqlite3.Error:
        return set()
    finally:
        if conn is not None:
            conn.close()

    active: set[str] = set()
    for sym, state in rows:
        if not sym:
            continue
        state_norm = str(state or "").strip().upper()
        if state_norm not in _INACTIVE_DB_STATES:
            active.add(str(sym).strip().upper())
    return active


def count_active_1hr_exposure(
    trading_client, db_path: str | None = None
) -> tuple[int, set[str]]:
    """Counts union of open positions and pending open orders matching 1hr_ or SQLite active symbols."""
    positions = trading_client.get_all_positions() or []
    open_pos_symbols = {
        str(getattr(pos, "symbol", "")).strip().upper()
        for pos in positions
        if getattr(pos, "symbol", None)
    }

    orders = (
        trading_client.get_orders(
            GetOrdersRequest(status=QueryOrderStatus.ALL, limit=200, nested=True)
        )
        or []
    )
    sqlite_active = _load_sqlite_active_symbols(db_path)

    active_symbols: set[str] = set()
    filled_1hr_symbols: set[str] = set()

    for order in orders:
        sym = str(getattr(order, "symbol", "") or "").strip().upper()
        if not sym:
            continue
        cid = str(getattr(order, "client_order_id", "") or "")
        status_raw = getattr(order, "status", None)
        status_val = str(getattr(status_raw, "value", status_raw) or "").strip().lower()
        is_1hr = cid.startswith(CLIENT_ORDER_PREFIX)

        if status_val not in _TERMINAL_ORDER_STATUSES:
            if is_1hr or sym in sqlite_active:
                active_symbols.add(sym)
        elif status_val == "filled" and is_1hr:
            filled_1hr_symbols.add(sym)

    for sym in open_pos_symbols:
        if sym in filled_1hr_symbols or sym in sqlite_active or sym in active_symbols:
            active_symbols.add(sym)

    return len(active_symbols), active_symbols


def build_oto_plan(
    symbol: str,
    hod_15m: float,
    pullback_low: float,
    live_price: float,
    equity: float,
    buying_power: float,
    risk_pct: float = DEFAULT_RISK_PCT,
    limit_offset: float = 0.0,
    next_resistance: float | None = None,
    open_1hr_symbols: set[str] | None = None,
    active_1hr_count: int = 0,
    max_open_positions: int = DEFAULT_MAX_OPEN_POSITIONS,
) -> dict:
    """Validates strategy gates and builds an OTO Stop-Limit entry + Stop-Loss plan."""
    norm_symbol = str(symbol or "").strip().upper()
    if not norm_symbol:
        raise ValueError("Symbol must be a non-empty ticker.")

    for label, val in (
        ("hod_15m", hod_15m),
        ("pullback_low", pullback_low),
        ("live_price", live_price),
        ("equity", equity),
        ("buying_power", buying_power),
        ("risk_pct", risk_pct),
        ("limit_offset", limit_offset),
    ):
        if not _is_finite_number(val):
            raise ValueError(f"{label} must be a finite number.")

    if equity <= 0 or buying_power <= 0:
        raise ValueError("Account equity and buying power must be positive.")
    if hod_15m <= 0 or pullback_low <= 0 or live_price <= 0:
        raise ValueError("Prices (hod_15m, pullback_low, live_price) must be positive.")
    if limit_offset < 0:
        raise ValueError("limit_offset must be non-negative.")

    if not (MIN_RISK_PCT <= risk_pct <= MAX_RISK_PCT):
        raise ValueError(
            f"risk_pct ({risk_pct:.2f}%) must be between {MIN_RISK_PCT:.1f}% and {MAX_RISK_PCT:.1f}%."
        )
    if max_open_positions < 1:
        raise ValueError("max_open_positions must be at least 1.")

    held_symbols = {str(s).strip().upper() for s in (open_1hr_symbols or set()) if s}
    if norm_symbol in held_symbols:
        raise ValueError(
            f"Duplicate symbol rejected: {norm_symbol} already has an open 1hr_ position or pending order."
        )
    if active_1hr_count >= max_open_positions:
        raise ValueError(
            f"Max open positions reached ({active_1hr_count}/{max_open_positions})."
        )

    entry_stop = round(float(hod_15m) + ENTRY_TICK_BUFFER, 2)
    entry_limit = round(entry_stop + float(limit_offset), 2)
    stop_loss = round(float(pullback_low) - STOP_TICK_BUFFER, 2)

    if stop_loss <= 0 or stop_loss >= entry_stop:
        raise ValueError(
            f"Invalid levels: stop_loss (${stop_loss:.2f}) must be > $0.00 and below entry_stop (${entry_stop:.2f})."
        )

    risk_per_share = round(entry_limit - stop_loss, 2)
    if round(entry_stop - stop_loss, 2) < MIN_STOP_DISTANCE or risk_per_share < MIN_STOP_DISTANCE:
        raise ValueError(
            f"Stop distance (${risk_per_share:.2f}) is below minimum ${MIN_STOP_DISTANCE:.2f}."
        )

    if float(live_price) >= entry_stop:
        raise ValueError(
            f"Already extended: live price (${live_price:.2f}) >= entry_stop (${entry_stop:.2f}). Never chase breakouts."
        )

    rr_ratio: float | None = None
    if next_resistance is not None:
        if not _is_finite_number(next_resistance) or next_resistance <= 0:
            raise ValueError("next_resistance must be a finite positive number.")
        raw_rr = (float(next_resistance) - entry_limit) / risk_per_share
        rr_ratio = round(raw_rr, 2)
        if raw_rr < MIN_RR:
            raise ValueError(
                f"Reward-to-risk ({rr_ratio:.2f}:1) against next_resistance (${next_resistance:.2f}) is below {MIN_RR:.1f}:1."
            )

    max_dollar_risk = float(equity) * (float(risk_pct) / 100.0)
    shares_by_risk = math.floor(max_dollar_risk / risk_per_share)
    max_shares_by_bp = math.floor(float(buying_power) / entry_limit)
    qty = max(0, min(shares_by_risk, max_shares_by_bp))

    if qty <= 0:
        raise ValueError(
            f"Calculated share size is 0 (equity=${equity:,.2f}, buying_power=${buying_power:,.2f}, entry_limit=${entry_limit:.2f}, risk_per_share=${risk_per_share:.2f})."
        )

    pdt_warning = ""
    if float(equity) < PDT_EQUITY_THRESHOLD:
        pdt_warning = (
            f"PDT / 3-day cash-settlement warning: equity (${equity:,.2f}) is under $25,000. "
            "Pattern Day Trader rules limit margin day trades and 3-day cash-settlement rules may restrict cash reuse."
        )

    return {
        "symbol": norm_symbol,
        "qty": qty,
        "hod_15m": round(float(hod_15m), 2),
        "pullback_low": round(float(pullback_low), 2),
        "live_price": round(float(live_price), 4),
        "entry_stop": entry_stop,
        "entry_limit": entry_limit,
        "stop_loss": stop_loss,
        "risk_per_share": risk_per_share,
        "risk_pct": float(risk_pct),
        "risk_dollars": round(qty * risk_per_share, 2),
        "est_position_value": round(qty * entry_limit, 2),
        "next_resistance": round(float(next_resistance), 2) if next_resistance is not None else None,
        "rr_ratio": rr_ratio,
        "equity": round(float(equity), 2),
        "buying_power": round(float(buying_power), 2),
        "pdt_warning": pdt_warning,
    }


def _build_client_order_id(symbol: str, now_et: datetime | None = None) -> str:
    ref = now_et or datetime.now(ET_TZ)
    return f"{CLIENT_ORDER_PREFIX}{symbol}_{ref.strftime('%Y%m%d_%H%M%S')}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Submit a 1-Hour Trade Phase 3 Stop-Limit OTO Order to Alpaca Paper Trading"
    )
    parser.add_argument("symbol", help="Ticker symbol (e.g., DGLY)")
    parser.add_argument("--hod-15m", type=float, required=True, help="15m Opening Range high of day")
    parser.add_argument("--pullback-low", type=float, required=True, help="Opening-range pullback low")
    parser.add_argument(
        "--limit-offset",
        type=float,
        default=0.0,
        help="Optional offset above entry stop for limit price (default: 0.00)",
    )
    parser.add_argument(
        "--risk-pct",
        type=float,
        default=DEFAULT_RISK_PCT,
        help="Fixed percentage of account equity to risk (1.0 to 3.0, default: 2.0)",
    )
    parser.add_argument(
        "--next-resistance",
        type=float,
        default=None,
        help="Optional next daily resistance level for defense-in-depth 3:1 R:R validation",
    )
    parser.add_argument(
        "--max-open-positions",
        type=int,
        default=DEFAULT_MAX_OPEN_POSITIONS,
        help="Maximum concurrent open 1hr_ positions plus pending orders (default: 2)",
    )
    parser.add_argument(
        "--feed",
        choices=["iex", "sip"],
        default="iex",
        help="Alpaca market data feed (default: iex)",
    )
    parser.add_argument(
        "--db",
        default=None,
        help="Optional SQLite DB path for checking active 1-Hour Trade positions",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually submit the OTO order to Alpaca Paper Trading (default: dry-run)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Output structured JSON to stdout",
    )
    args = parser.parse_args()

    symbol = args.symbol.strip().upper()
    feed = DataFeed.SIP if args.feed == "sip" else DataFeed.IEX

    trading_client, data_client = get_clients()
    acct = trading_client.get_account()
    equity = float(acct.equity)
    try:
        asset = trading_client.get_asset(symbol)
    except Exception as exc:
        print(f"Warning: Could not fetch asset metadata for {symbol} ({exc}).", file=sys.stderr)
        asset = None

    buying_power = get_effective_buying_power(acct, asset, is_long=True)
    live_price = get_live_price(data_client, symbol, feed)
    active_count, open_symbols = count_active_1hr_exposure(trading_client, db_path=args.db)

    try:
        plan = build_oto_plan(
            symbol=symbol,
            hod_15m=args.hod_15m,
            pullback_low=args.pullback_low,
            live_price=live_price,
            equity=equity,
            buying_power=buying_power,
            risk_pct=args.risk_pct,
            limit_offset=args.limit_offset,
            next_resistance=args.next_resistance,
            open_1hr_symbols=open_symbols,
            active_1hr_count=active_count,
            max_open_positions=args.max_open_positions,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    if plan["pdt_warning"]:
        print(f"WARNING: {plan['pdt_warning']}", file=sys.stderr)

    client_order_id = _build_client_order_id(symbol)
    result = {
        "order_id": None,
        "client_order_id": client_order_id,
        "symbol": plan["symbol"],
        "qty": plan["qty"],
        "live_price": plan["live_price"],
        "entry_stop": plan["entry_stop"],
        "entry_limit": plan["entry_limit"],
        "stop_loss": plan["stop_loss"],
        "risk_per_share": plan["risk_per_share"],
        "risk_dollars": plan["risk_dollars"],
        "next_resistance": plan["next_resistance"],
        "rr_ratio": plan["rr_ratio"],
        "pdt_warning": plan["pdt_warning"],
        "executed": False,
        "status": "dry_run",
    }

    if args.execute:
        order_req = StopLimitOrderRequest(
            symbol=plan["symbol"],
            qty=plan["qty"],
            side=OrderSide.BUY,
            stop_price=plan["entry_stop"],
            limit_price=plan["entry_limit"],
            time_in_force=TimeInForce.DAY,
            order_class=OrderClass.OTO,
            stop_loss=StopLossRequest(stop_price=plan["stop_loss"]),
            client_order_id=client_order_id,
        )
        submitted = trading_client.submit_order(order_data=order_req)
        raw_status = getattr(submitted, "status", "submitted")
        result["order_id"] = str(getattr(submitted, "id", ""))
        result["status"] = str(getattr(raw_status, "value", raw_status))
        result["executed"] = True

    if args.json_output:
        print(json.dumps(result, indent=2, allow_nan=False))
        return

    print("\n=== 1-HOUR TRADE ALPACA PAPER OTO ORDER SUMMARY ===")
    print(f"Symbol:          {plan['symbol']}")
    print(f"Client Order ID: {client_order_id}")
    print(f"Live Price:      ${plan['live_price']:.2f}")
    print(f"Entry Trigger:   STOP-LIMIT BUY @ stop ${plan['entry_stop']:.2f} / limit ${plan['entry_limit']:.2f}")
    print(f"Stop-Loss Leg:   STOP SELL @ ${plan['stop_loss']:.2f}")
    print(
        f"Quantity:        {plan['qty']:,} shares (Est. Value: ${plan['est_position_value']:,.2f} | Risk: ${plan['risk_dollars']:,.2f})"
    )
    if plan["next_resistance"] is not None:
        print(f"Next Resistance: ${plan['next_resistance']:.2f} ({plan['rr_ratio']:.2f}:1 R:R)")
    print(f"Account Equity:  ${plan['equity']:,.2f} | Effective BP: ${plan['buying_power']:,.2f}")
    print("===================================================\n")

    if not args.execute:
        print("DRY-RUN MODE: No order was sent. Re-run with --execute to submit to Alpaca Paper Trading.")
    else:
        print(f"PAPER OTO ORDER SUBMITTED. Order ID: {result['order_id']} | Status: {result['status']}")


if __name__ == "__main__":
    main()
