#!/usr/bin/env python3
"""
The 1-Hour Trade High Volume Runner Scanner (Alpaca Markets + pandas).
Phase 1: Universe filtering, $1-$10 / 30k+ vol / +4%+ prefilter,
30x Time-of-Day RVOL calculation, and Primary/Secondary classification.
"""

import math
from datetime import datetime, time
from zoneinfo import ZoneInfo

import pandas as pd
from alpaca.trading.enums import AssetClass, AssetStatus
from alpaca.trading.requests import GetAssetsRequest

MIN_PRICE = 1.0
MAX_PRICE = 10.0
MIN_TODAY_VOL = 30_000
PRIMARY_GAIN_PCT = 4.0
PRIMARY_RVOL = 30.0
SECONDARY_GAIN_PCT = 6.0
ALLOWED_EXCHANGES = ("NYSE", "AMEX", "NASDAQ")
DEFAULT_RVOL_DAYS = 20
ET_TZ = ZoneInfo("America/New_York")


def _normalize_et(dt: datetime | None) -> datetime:
    """Normalizes a naive or aware datetime to US/Eastern."""
    if dt is None:
        return datetime.now(ET_TZ)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=ET_TZ)
    return dt.astimezone(ET_TZ)


def _is_finite_number(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def get_runner_universe(trading_client) -> list[str]:
    """Fetches active, tradable US equity alpha symbols on NYSE, AMEX, and NASDAQ."""
    req = GetAssetsRequest(status=AssetStatus.ACTIVE, asset_class=AssetClass.US_EQUITY)
    assets = trading_client.get_all_assets(req)

    symbols: list[str] = []
    for asset in assets:
        if not getattr(asset, "tradable", False):
            continue

        status = getattr(asset, "status", None)
        if isinstance(status, (str, AssetStatus)) and getattr(status, "value", status) != AssetStatus.ACTIVE.value:
            continue

        asset_class = getattr(asset, "asset_class", None)
        if (
            isinstance(asset_class, (str, AssetClass))
            and getattr(asset_class, "value", asset_class) != AssetClass.US_EQUITY.value
        ):
            continue

        exchange = getattr(asset, "exchange", None)
        exchange_val = getattr(exchange, "value", exchange)
        if exchange_val not in ALLOWED_EXCHANGES:
            continue

        symbol = getattr(asset, "symbol", None)
        if isinstance(symbol, str) and symbol and symbol.isalpha():
            symbols.append(symbol)

    return symbols


def prefilter_snapshots(snapshots: dict, now_et: datetime | None = None) -> list[dict]:
    """Filters snapshot map to $1-$10 equities with >= 30,000 volume today and >= +4% gain."""
    ref_et = _normalize_et(now_et)
    today_date = ref_et.date()
    candidates: list[dict] = []

    for sym, snap in snapshots.items():
        if not snap or not getattr(snap, "latest_trade", None) or not getattr(snap, "previous_daily_bar", None):
            continue

        daily_bar = getattr(snap, "daily_bar", None)
        if daily_bar is None:
            continue

        bar_ts = getattr(daily_bar, "timestamp", None)
        if isinstance(bar_ts, datetime) and _normalize_et(bar_ts).date() != today_date:
            continue

        raw_price = getattr(snap.latest_trade, "price", None)
        raw_prev_close = getattr(snap.previous_daily_bar, "close", None)
        raw_vol = getattr(daily_bar, "volume", None)

        if not (_is_finite_number(raw_price) and _is_finite_number(raw_prev_close) and _is_finite_number(raw_vol)):
            continue

        current_price = float(raw_price)
        prev_close = float(raw_prev_close)
        today_vol = int(raw_vol)

        if prev_close <= 0:
            continue
        if not (MIN_PRICE <= current_price <= MAX_PRICE):
            continue
        if today_vol < MIN_TODAY_VOL:
            continue

        pct_change = ((current_price - prev_close) / prev_close) * 100.0
        if pct_change < PRIMARY_GAIN_PCT - 1e-9:
            continue

        raw_open = getattr(daily_bar, "open", None)
        if _is_finite_number(raw_open) and float(raw_open) > 0:
            gap_pct = ((float(raw_open) - prev_close) / prev_close) * 100.0
        else:
            gap_pct = pct_change

        candidates.append(
            {
                "symbol": sym,
                "price": round(current_price, 4),
                "prev_close": round(prev_close, 4),
                "today_vol": today_vol,
                "pct_change": round(pct_change, 4),
                "gap_pct": round(gap_pct, 4),
            }
        )

    return candidates


def compute_tod_rvol(
    today_vol: int,
    hist_bars_df: pd.DataFrame,
    now_et: datetime,
    lookback_days: int = DEFAULT_RVOL_DAYS,
) -> float | None:
    """Computes Time-of-Day Relative Volume against trailing prior trading days (09:30 ET to now_et)."""
    if today_vol is None or today_vol < 0 or lookback_days <= 0:
        return None
    if hist_bars_df is None or hist_bars_df.empty or "volume" not in hist_bars_df.columns:
        return None

    ref_et = _normalize_et(now_et)
    cutoff_time = ref_et.time()
    if cutoff_time < time(9, 30):
        return None

    df = hist_bars_df.copy()
    if isinstance(df.index, pd.MultiIndex):
        ts_level = "timestamp" if "timestamp" in df.index.names else -1
        df.index = pd.DatetimeIndex(df.index.get_level_values(ts_level))
    elif not isinstance(df.index, pd.DatetimeIndex):
        if "timestamp" not in df.columns:
            return None
        df.index = pd.DatetimeIndex(pd.to_datetime(df["timestamp"]))

    if df.index.tz is None:
        df.index = df.index.tz_localize(ET_TZ)
    else:
        df.index = df.index.tz_convert(ET_TZ)

    df = df[df.index.date < ref_et.date()]
    if df.empty:
        return None

    prior_dates = sorted(set(df.index.date))[-lookback_days:]
    if not prior_dates:
        return None

    df = df[pd.Series(df.index.date, index=df.index).isin(prior_dates)]
    tod_mask = (df.index.time >= time(9, 30)) & (df.index.time <= cutoff_time)
    tod_df = df[tod_mask]
    if tod_df.empty:
        return None

    total_tod_vol = float(tod_df["volume"].fillna(0).sum())
    avg_tod_vol = total_tod_vol / len(prior_dates)
    if not math.isfinite(avg_tod_vol) or avg_tod_vol <= 0:
        return None

    rvol = float(today_vol) / avg_tod_vol
    if not math.isfinite(rvol):
        return None
    return rvol


def classify_scan_match(pct_change: float, tod_rvol: float | None) -> str | None:
    """Classifies a prefiltered runner into PRIMARY (30x RVOL), SECONDARY (+6%), both, or None."""
    has_primary_rvol = (
        tod_rvol is not None
        and math.isfinite(tod_rvol)
        and tod_rvol >= PRIMARY_RVOL
    )
    is_primary = pct_change >= PRIMARY_GAIN_PCT - 1e-9 and has_primary_rvol
    is_secondary = pct_change >= SECONDARY_GAIN_PCT - 1e-9

    if is_primary and is_secondary:
        return "PRIMARY+SECONDARY"
    if is_primary:
        return "PRIMARY (30x RVOL)"
    if is_secondary:
        return "SECONDARY (+6%)"
    return None
