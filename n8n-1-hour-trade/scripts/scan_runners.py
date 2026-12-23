#!/usr/bin/env python3
"""
The 1-Hour Trade High Volume Runner Scanner (Alpaca Markets + pandas).
Phase 1: Universe filtering, $1-$10 / 30k+ vol / +4%+ prefilter,
30x Time-of-Day RVOL calculation, and Primary/Secondary classification.
Phase 2: Multi-timeframe Green/Red flag qualification, candlestick signals,
15-minute Opening Range Breakout (ORB) levels, 3:1 R:R check, ranking, and CLI.
"""

import argparse
import json
import math
import os
import sys
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
from alpaca.data.enums import DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockSnapshotRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import AssetClass, AssetStatus
from alpaca.trading.requests import GetAssetsRequest

MIN_PRICE = 1.0
MAX_PRICE = 10.0
MIN_TODAY_VOL = 30_000
PRIMARY_GAIN_PCT = 4.0
PRIMARY_RVOL = 30.0
SECONDARY_GAIN_PCT = 6.0
SECONDARY_MIN_RVOL = 3.0
ALLOWED_EXCHANGES = ("NYSE", "AMEX", "NASDAQ")
DEFAULT_RVOL_DAYS = 20
ET_TZ = ZoneInfo("America/New_York")

MIN_RISK_PCT = 1.0
MAX_RISK_PCT = 3.0
DEFAULT_RISK_PCT = 2.0
MIN_RR = 3.0
MIN_STOP_DISTANCE = 0.05
MIN_STRUCTURAL_STOP_PCT = 0.02
LARGE_GAP_UP_PCT = 25.0

BATCH_SIZE = 500
ENTRY_TICK_BUFFER = 0.01
STOP_TICK_BUFFER = 0.01
OR_OPEN_TIME = time(9, 30)
OR_END_TIME = time(9, 44, 59)
OR_READY_TIME = time(9, 45)
SWING_WINDOW = 2
LEVEL_CLUSTER_PCT = 0.03
SUPPORT_PROXIMITY_PCT = 0.05
CONSOLIDATION_RANGE_RATIO = 0.35
CONSOLIDATION_VOL_MULT = 1.1
ABRUPT_SELLOFF_LOOKBACK = 20
ABRUPT_SELLOFF_PCT = 25.0
MIN_OPEN_SKY_WEEKLY_BARS = 52
MIN_OPEN_SKY_DAILY_BARS = 252
OPEN_SKY_RR = 99.0

OUTPUT_COLUMNS = [
    "Ticker",
    "Scan Match",
    "Price",
    "Gain %",
    "Gap %",
    "Today Vol",
    "TOD RVOL",
    "OR Ready",
    "15m HOD",
    "Pullback Low",
    "Entry Stop",
    "Entry Limit",
    "Stop Loss",
    "Risk/Share",
    "Next Resistance",
    "R:R",
    "Green Flags",
    "Red Flags",
    "Candles",
    "Size",
    "Status",
    "Rejection Reasons",
]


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
        if isinstance(symbol, str) and symbol and symbol.isascii() and symbol.isalpha():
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
    has_secondary_rvol = (
        tod_rvol is None
        or (math.isfinite(tod_rvol) and tod_rvol >= SECONDARY_MIN_RVOL)
    )
    is_primary = pct_change >= PRIMARY_GAIN_PCT - 1e-9 and has_primary_rvol
    is_secondary = pct_change >= SECONDARY_GAIN_PCT - 1e-9 and has_secondary_rvol

    if is_primary and is_secondary:
        return "PRIMARY+SECONDARY"
    if is_primary:
        return "PRIMARY (30x RVOL)"
    if is_secondary:
        return "SECONDARY (+6%)"
    return None


def validate_risk_pct(risk_pct: float) -> float:
    """Validates that risk percentage stays within [1.0, 3.0]."""
    if not _is_finite_number(risk_pct):
        raise ValueError(f"risk_pct must be finite, got {risk_pct!r}")
    val = float(risk_pct)
    if not (MIN_RISK_PCT <= val <= MAX_RISK_PCT):
        raise ValueError(
            f"risk_pct {val:.2f} out of bounds; must be between {MIN_RISK_PCT:.1f} and {MAX_RISK_PCT:.1f}"
        )
    return val


def _to_et_bars(bars_df: pd.DataFrame | None) -> pd.DataFrame:
    """Returns a time-sorted copy with DatetimeIndex converted to US/Eastern."""
    if bars_df is None or bars_df.empty:
        return pd.DataFrame()
    df = bars_df.copy()
    if isinstance(df.index, pd.MultiIndex):
        ts_level = "timestamp" if "timestamp" in df.index.names else -1
        df.index = pd.DatetimeIndex(df.index.get_level_values(ts_level))
    elif not isinstance(df.index, pd.DatetimeIndex):
        if "timestamp" not in df.columns:
            return pd.DataFrame()
        df.index = pd.DatetimeIndex(pd.to_datetime(df["timestamp"]))

    if df.index.tz is None:
        df.index = df.index.tz_localize(ET_TZ)
    else:
        df.index = df.index.tz_convert(ET_TZ)
    return df.sort_index()


def _extract_symbol_df(bars_df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Extracts a single ticker's bars from an Alpaca MultiIndex DataFrame."""
    if bars_df is None or bars_df.empty:
        return pd.DataFrame()
    if isinstance(bars_df.index, pd.MultiIndex):
        level0 = bars_df.index.get_level_values(0)
        if symbol not in level0:
            return pd.DataFrame()
        return bars_df.loc[symbol].sort_index()
    return bars_df.sort_index()


def _find_swing_levels(df: pd.DataFrame, window: int = SWING_WINDOW) -> tuple[list[float], list[float]]:
    """Extracts local swing highs and swing lows using a symmetric pivot window."""
    if df is None or df.empty or len(df) < (2 * window + 1):
        return [], []
    if "high" not in df.columns or "low" not in df.columns:
        return [], []

    highs = df["high"].astype(float).tolist()
    lows = df["low"].astype(float).tolist()
    swing_highs: list[float] = []
    swing_lows: list[float] = []

    for i in range(window, len(df) - window):
        h_val = highs[i]
        l_val = lows[i]
        h_slice = highs[i - window : i + window + 1]
        l_slice = lows[i - window : i + window + 1]

        if math.isfinite(h_val) and h_val > 0 and h_val == max(h_slice) and h_val > min(h_slice):
            swing_highs.append(h_val)
        if math.isfinite(l_val) and l_val > 0 and l_val == min(l_slice) and l_val < max(l_slice):
            swing_lows.append(l_val)

    return swing_highs, swing_lows


def _cluster_levels(levels: list[float], cluster_pct: float = LEVEL_CLUSTER_PCT) -> list[float]:
    """Clusters nearby price levels within cluster_pct tolerance into averaged zones."""
    clean = sorted(float(x) for x in levels if _is_finite_number(x) and float(x) > 0)
    if not clean:
        return []

    clusters: list[list[float]] = [[clean[0]]]
    for lvl in clean[1:]:
        anchor = sum(clusters[-1]) / len(clusters[-1])
        if anchor > 0 and (lvl - anchor) / anchor <= cluster_pct:
            clusters[-1].append(lvl)
        else:
            clusters.append([lvl])

    return [round(sum(group) / len(group), 2) for group in clusters]


def detect_candlestick_signals(bars_df: pd.DataFrame) -> list[str]:
    """Detects Doji/Spinning Top, Hammer, Hanging Man, Inverted Hammer, and Shooting Star on the latest bar."""
    required_cols = {"open", "high", "low", "close"}
    if bars_df is None or bars_df.empty or not required_cols.issubset(bars_df.columns):
        return []

    last = bars_df.iloc[-1]
    vals = (float(last["open"]), float(last["high"]), float(last["low"]), float(last["close"]))
    if not all(math.isfinite(v) for v in vals):
        return []

    o, h, l, c = vals
    total_range = h - l
    if total_range <= 0:
        return []

    body = abs(c - o)
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l

    is_uptrend = False
    if len(bars_df) >= 2:
        prior = bars_df.iloc[max(0, len(bars_df) - 6) : -1]
        if len(prior) >= 2:
            trend = float(prior["close"].iloc[-1]) - float(prior["close"].iloc[0])
        else:
            trend = float(prior["close"].iloc[0]) - float(prior["open"].iloc[0])
        if trend == 0:
            trend = ((h + l) / 2.0) - float(prior["close"].mean())
        is_uptrend = trend > 0

    if body > 0 and lower_wick >= 2.0 * body and lower_wick >= 0.55 * total_range and upper_wick <= 0.15 * total_range:
        return ["Hanging Man" if is_uptrend else "Hammer"]

    if body > 0 and upper_wick >= 2.0 * body and upper_wick >= 0.55 * total_range and lower_wick <= 0.15 * total_range:
        return ["Shooting Star" if is_uptrend else "Inverted Hammer"]

    if body <= 0.10 * total_range or (
        body <= 0.30 * total_range
        and upper_wick >= 0.25 * total_range
        and lower_wick >= 0.25 * total_range
    ):
        return ["Doji / Spinning Top"]

    return []


def extract_opening_range(bars_1m_today: pd.DataFrame, now_et: datetime) -> dict:
    """Extracts 15-minute Opening Range HOD, pullback low, stop-limit entry, and stop-loss levels."""
    empty_result = {
        "or_ready": False,
        "hod_15m": 0.0,
        "pullback_low": 0.0,
        "entry_stop": 0.0,
        "entry_limit": 0.0,
        "stop_loss": 0.0,
        "risk_per_share": 0.0,
    }
    ref_et = _normalize_et(now_et)
    df = _to_et_bars(bars_1m_today)
    if df.empty or "high" not in df.columns or "low" not in df.columns:
        return empty_result

    df = df[df.index.date == ref_et.date()]
    if df.empty:
        return empty_result

    or_ready = ref_et.time() >= OR_READY_TIME
    window_end = OR_END_TIME if or_ready else min(ref_et.time(), OR_END_TIME)
    or_bars = df[(df.index.time >= OR_OPEN_TIME) & (df.index.time <= window_end)]
    if or_bars.empty:
        return empty_result

    hod_raw = float(or_bars["high"].max())
    hod_ts = or_bars["high"].idxmax()
    post_peak = or_bars[or_bars.index > hod_ts]
    lod_raw = float(or_bars["low"].min())
    min_structural_dist = max(MIN_STOP_DISTANCE, round((hod_raw + ENTRY_TICK_BUFFER) * MIN_STRUCTURAL_STOP_PCT, 2))
    if not post_peak.empty:
        post_low = float(post_peak["low"].min())
        post_dist = (round(hod_raw, 2) + ENTRY_TICK_BUFFER) - max(0.01, round(post_low, 2) - STOP_TICK_BUFFER)
        pullback_raw = post_low if post_dist >= min_structural_dist - 1e-9 else lod_raw
    else:
        pullback_raw = lod_raw

    if not (math.isfinite(hod_raw) and math.isfinite(pullback_raw) and hod_raw > 0 and pullback_raw > 0):
        return empty_result

    hod_15m = round(hod_raw, 2)
    pullback_low = round(pullback_raw, 2)
    entry_stop = round(hod_15m + ENTRY_TICK_BUFFER, 2)
    entry_limit = round(entry_stop, 2)
    stop_loss = round(max(0.01, pullback_low - STOP_TICK_BUFFER), 2)
    risk_per_share = round(entry_stop - stop_loss, 2)

    return {
        "or_ready": or_ready,
        "hod_15m": hod_15m,
        "pullback_low": pullback_low,
        "entry_stop": entry_stop,
        "entry_limit": entry_limit,
        "stop_loss": stop_loss,
        "risk_per_share": risk_per_share,
    }


def evaluate_flags_and_levels(
    weekly_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    intraday_5m_df: pd.DataFrame,
    current_price: float,
    gap_pct: float,
    or_levels: dict,
) -> dict:
    """Evaluates multi-timeframe Green/Red flags, SMAs, S/R zones, candles, 3:1 R:R, and qualification gate."""
    daily = daily_df.sort_index() if daily_df is not None and not daily_df.empty else pd.DataFrame()
    weekly = weekly_df.sort_index() if weekly_df is not None and not weekly_df.empty else pd.DataFrame()
    intraday = intraday_5m_df.sort_index() if intraday_5m_df is not None and not intraday_5m_df.empty else pd.DataFrame()

    entry_stop = float(or_levels.get("entry_stop") or 0.0)
    risk_per_share = float(or_levels.get("risk_per_share") or 0.0)
    entry_ref = entry_stop if entry_stop > 0 else float(current_price)

    smas: dict[str, float | None] = {"sma_30": None, "sma_50": None, "sma_200": None}
    if not daily.empty and "close" in daily.columns:
        closes = daily["close"].astype(float)
        for period in (30, 50, 200):
            if len(closes) >= period:
                val = float(closes.rolling(period).mean().iloc[-1])
                if math.isfinite(val):
                    smas[f"sma_{period}"] = round(val, 4)

    daily_highs, daily_lows = _find_swing_levels(daily, window=SWING_WINDOW)
    weekly_highs, weekly_lows = _find_swing_levels(weekly, window=SWING_WINDOW)

    raw_support_pivots = [
        lvl for lvl in (daily_lows + weekly_lows) if _is_finite_number(lvl) and float(lvl) <= current_price
    ]
    raw_resistance_pivots = [
        lvl for lvl in (daily_highs + weekly_highs) if _is_finite_number(lvl) and float(lvl) > entry_ref
    ]
    supports = sorted(_cluster_levels(raw_support_pivots), reverse=True)
    resistances = sorted(_cluster_levels(raw_resistance_pivots))

    daily_has_high = not daily.empty and "high" in daily.columns
    weekly_has_high = not weekly.empty and "high" in weekly.columns
    has_history = daily_has_high or weekly_has_high
    has_open_sky_history = (
        (weekly_has_high and len(weekly) >= MIN_OPEN_SKY_WEEKLY_BARS)
        or (daily_has_high and len(daily) >= MIN_OPEN_SKY_DAILY_BARS)
    )
    hist_max_candidates: list[float] = []
    if daily_has_high:
        d_max = float(daily["high"].astype(float).max())
        if math.isfinite(d_max):
            hist_max_candidates.append(d_max)
    if weekly_has_high:
        w_max = float(weekly["high"].astype(float).max())
        if math.isfinite(w_max):
            hist_max_candidates.append(w_max)
    hist_max = max(hist_max_candidates) if hist_max_candidates else 0.0

    next_resistance: float | None = resistances[0] if resistances else None
    if next_resistance is None and has_history and hist_max > entry_ref:
        next_resistance = round(hist_max, 2)
        resistances = [next_resistance]

    rr_ratio: float | None = None
    if risk_per_share > 0 and has_history:
        if next_resistance is not None:
            rr_ratio = round((next_resistance - entry_ref) / risk_per_share, 2)
        elif has_open_sky_history:
            rr_ratio = OPEN_SKY_RR

    green_flags: list[str] = []
    red_flags: list[str] = []

    # Green Flag 1: Longer-term support immediately below price
    for s_lvl in supports:
        if current_price > 0 and (current_price - s_lvl) / current_price <= SUPPORT_PROXIMITY_PCT:
            green_flags.append(f"Support below (${s_lvl:.2f})")
            break

    # Green Flag 2: Tight, low-volume 3-12 month consolidation range
    cons_df = pd.DataFrame()
    if len(daily) >= 60:
        cons_df = daily.iloc[-min(252, len(daily)) :]
    elif len(weekly) >= 13:
        cons_df = weekly.iloc[-min(52, len(weekly)) :]
    if not cons_df.empty and {"high", "low"}.issubset(cons_df.columns):
        c_high = float(cons_df["high"].astype(float).max())
        c_low = float(cons_df["low"].astype(float).min())
        range_ratio = (c_high - c_low) / c_high if c_high > 0 else 1.0
        vol_ok = True
        if "volume" in cons_df.columns and len(cons_df) >= 20:
            full_avg_vol = float(cons_df["volume"].astype(float).mean())
            recent_avg_vol = float(cons_df["volume"].iloc[-20:].astype(float).mean())
            if full_avg_vol > 0:
                vol_ok = recent_avg_vol <= full_avg_vol * CONSOLIDATION_VOL_MULT
        if range_ratio <= CONSOLIDATION_RANGE_RATIO and vol_ok:
            green_flags.append("Tight low-volume consolidation")

    # Green Flag 3: New long-term high (requires >= 60 daily or >= 13 weekly bars)
    has_long_term_window = len(daily) >= 60 or len(weekly) >= 13
    if has_long_term_window and hist_max > 0 and max(current_price, entry_ref) >= hist_max:
        green_flags.append("New long-term high")

    # Green Flag 4: Breaking above 50-day or 200-day SMA
    if not daily.empty and "close" in daily.columns:
        recent_min_close = float(daily["close"].iloc[-5:].astype(float).min())
        for period in (50, 200):
            sma_val = smas[f"sma_{period}"]
            if sma_val is not None and current_price > sma_val and recent_min_close <= sma_val * 1.02:
                green_flags.append(f"Break above {period}-SMA")

    # Red Flag 1: Overhead resistance closer than 3 * risk
    if next_resistance is not None and rr_ratio is not None and rr_ratio < MIN_RR:
        red_flags.append(
            f"Overhead resistance (${next_resistance:.2f}) gives {rr_ratio:.2f}:1 R:R (< {MIN_RR:.1f}:1)"
        )

    # Red Flag 2: Major SMA (30, 50, 200) immediately above price within 1R
    r_buffer = max(risk_per_share, MIN_STOP_DISTANCE)
    for period in (30, 50, 200):
        sma_val = smas[f"sma_{period}"]
        if sma_val is not None and current_price < sma_val <= entry_ref + r_buffer:
            red_flags.append(f"Overhead {period}-SMA (${sma_val:.2f}) within 1R")

    # Red Flag 3: Large, abrupt recent selloff (trapped buyers overhead)
    if not daily.empty and {"high", "low"}.issubset(daily.columns):
        recent = daily.iloc[-ABRUPT_SELLOFF_LOOKBACK:]
        highs = recent["high"].astype(float).tolist()
        lows = recent["low"].astype(float).tolist()
        running_peak = 0.0
        max_drop_pct = 0.0
        for h_val, l_val in zip(highs, lows):
            if math.isfinite(h_val) and h_val > running_peak:
                running_peak = h_val
            if running_peak > current_price and running_peak > 0 and math.isfinite(l_val):
                drop_pct = ((running_peak - l_val) / running_peak) * 100.0
                if drop_pct > max_drop_pct:
                    max_drop_pct = drop_pct
        if max_drop_pct > ABRUPT_SELLOFF_PCT:
            red_flags.append(f"Abrupt recent selloff (-{max_drop_pct:.1f}%)")

    # Red Flag 4: Large fade-prone gap up
    if _is_finite_number(gap_pct) and float(gap_pct) >= LARGE_GAP_UP_PCT:
        red_flags.append(f"Large gap up (+{float(gap_pct):.1f}% >= {LARGE_GAP_UP_PCT:.0f}%)")

    candles: list[str] = []
    for sig in detect_candlestick_signals(intraday):
        candles.append(f"5m: {sig}")
    for sig in detect_candlestick_signals(daily):
        candles.append(f"1D: {sig}")

    rejection_reasons: list[str] = []
    min_structural_dist = max(MIN_STOP_DISTANCE, round(entry_ref * MIN_STRUCTURAL_STOP_PCT, 2))
    if entry_stop <= 0 or risk_per_share <= 0:
        rejection_reasons.append("Missing/invalid opening range levels")
    elif risk_per_share < MIN_STOP_DISTANCE - 1e-9:
        rejection_reasons.append(f"Risk/share ${risk_per_share:.2f} < ${MIN_STOP_DISTANCE:.2f} minimum")
    elif risk_per_share < min_structural_dist - 1e-9:
        rejection_reasons.append(
            f"Structural stop distance ${risk_per_share:.2f} < ${min_structural_dist:.2f} ({MIN_STRUCTURAL_STOP_PCT * 100:.0f}% minimum)"
        )

    if entry_stop > 0 and current_price >= entry_stop - 1e-9:
        rejection_reasons.append(
            f"Already Extended (price ${current_price:.2f} >= entry stop ${entry_stop:.2f})"
        )

    if not green_flags:
        rejection_reasons.append("Missing Green Flags (0 found)")

    rejection_reasons.extend(red_flags)

    if rr_ratio is None:
        rejection_reasons.append("Insufficient history for R:R calculation")
    elif rr_ratio < MIN_RR and not any("R:R" in r for r in rejection_reasons):
        rejection_reasons.append(f"R:R {rr_ratio:.2f}:1 < {MIN_RR:.1f}:1 minimum")

    status = "QUALIFIED" if not rejection_reasons else "FILTERED OUT"

    return {
        "green_flags": green_flags,
        "red_flags": red_flags,
        "smas": smas,
        "supports": supports,
        "resistances": resistances,
        "next_resistance": next_resistance,
        "rr_ratio": rr_ratio,
        "candles": candles,
        "status": status,
        "rejection_reasons": rejection_reasons,
    }


def get_clients() -> tuple[TradingClient, StockHistoricalDataClient]:
    """Builds Alpaca Paper trading and market data clients from env vars."""
    api_key = os.environ.get("ALPACA_API_KEY") or os.environ.get("APCA_API_KEY_ID")
    secret_key = os.environ.get("ALPACA_SECRET_KEY") or os.environ.get("APCA_API_SECRET_KEY")

    if not api_key or not secret_key:
        print(
            "Error: Set ALPACA_API_KEY and ALPACA_SECRET_KEY environment variables.",
            file=sys.stderr,
        )
        sys.exit(1)

    trading_client = TradingClient(api_key, secret_key, paper=True)
    data_client = StockHistoricalDataClient(api_key, secret_key)
    return trading_client, data_client


def get_account_equity_and_bp(
    trading_client: TradingClient, override_equity: float | None
) -> tuple[float, float]:
    """Fetches live Alpaca equity & non-marginable buying power unless overridden."""
    if override_equity is not None:
        return float(override_equity), float(override_equity)

    try:
        acct = trading_client.get_account()
        equity = float(acct.equity)
        bp = float(
            getattr(acct, "non_marginable_buying_power", None)
            or getattr(acct, "buying_power", None)
            or equity
        )
        return equity, bp
    except Exception as exc:
        print(f"[Warning] Could not fetch Alpaca equity ({exc}). Defaulting to $25,000.", file=sys.stderr)
        return 25_000.0, 25_000.0


def _fetch_bars_safe(data_client, request: StockBarsRequest, label: str) -> pd.DataFrame:
    try:
        return data_client.get_stock_bars(request).df
    except Exception as exc:
        print(f"[Warning] Failed to fetch {label} bars ({exc}).", file=sys.stderr)
        return pd.DataFrame()


def _snapshot_to_candidate(sym: str, snap) -> dict | None:
    """Converts a snapshot object into a candidate dict for manual ticker scans."""
    if not snap or not getattr(snap, "latest_trade", None) or not getattr(snap, "previous_daily_bar", None):
        return None
    daily_bar = getattr(snap, "daily_bar", None)
    raw_price = getattr(snap.latest_trade, "price", None)
    raw_prev_close = getattr(snap.previous_daily_bar, "close", None)
    raw_vol = getattr(daily_bar, "volume", 0) if daily_bar is not None else 0
    if not (_is_finite_number(raw_price) and _is_finite_number(raw_prev_close) and _is_finite_number(raw_vol)):
        return None
    price = float(raw_price)
    prev_close = float(raw_prev_close)
    if prev_close <= 0:
        return None
    pct_change = ((price - prev_close) / prev_close) * 100.0
    raw_open = getattr(daily_bar, "open", None) if daily_bar is not None else None
    gap_pct = ((float(raw_open) - prev_close) / prev_close) * 100.0 if _is_finite_number(raw_open) and float(raw_open) > 0 else pct_change
    return {
        "symbol": sym,
        "price": round(price, 4),
        "prev_close": round(prev_close, 4),
        "today_vol": int(raw_vol),
        "pct_change": round(pct_change, 4),
        "gap_pct": round(gap_pct, 4),
    }


def scan_market(
    trading_client,
    data_client,
    feed: DataFeed = DataFeed.IEX,
    equity: float = 25_000.0,
    risk_pct: float = DEFAULT_RISK_PCT,
    max_rvol_days: int = DEFAULT_RVOL_DAYS,
    custom_symbols: list[str] | None = None,
    buying_power: float | None = None,
    now_et: datetime | None = None,
) -> pd.DataFrame:
    """Runs Phase 1 runner scanning and Phase 2 multi-timeframe qualification."""
    validated_risk_pct = validate_risk_pct(risk_pct)
    ref_et = _normalize_et(now_et)
    today_date = ref_et.date()
    effective_bp = float(buying_power) if buying_power is not None else float(equity)

    symbols = [s.upper() for s in custom_symbols] if custom_symbols else get_runner_universe(trading_client)
    print(f"Scanning {len(symbols)} symbols via Alpaca ({feed.value.upper()} feed)...", file=sys.stderr)
    if not symbols:
        return pd.DataFrame()

    candidates: list[dict] = []
    for i in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[i : i + BATCH_SIZE]
        try:
            snapshots = data_client.get_stock_snapshot(
                StockSnapshotRequest(symbol_or_symbols=batch, feed=feed)
            )
        except Exception as exc:
            print(f"[Warning] Snapshot batch {i} failed: {exc}", file=sys.stderr)
            continue

        if custom_symbols:
            for sym, snap in snapshots.items():
                cand = _snapshot_to_candidate(sym, snap)
                if cand is not None:
                    candidates.append(cand)
        else:
            candidates.extend(prefilter_snapshots(snapshots, now_et=ref_et))

    if not candidates:
        return pd.DataFrame()

    cand_syms = [c["symbol"] for c in candidates]
    hist_start = ref_et - timedelta(days=int(max_rvol_days * 1.6) + 7)
    minute_bars = _fetch_bars_safe(
        data_client,
        StockBarsRequest(
            symbol_or_symbols=cand_syms,
            timeframe=TimeFrame.Minute,
            start=hist_start,
            feed=feed,
        ),
        "1m RVOL/ORB",
    )

    shortlisted: list[dict] = []
    today_1m_map: dict[str, pd.DataFrame] = {}
    for cand in candidates:
        sym = cand["symbol"]
        sym_1m = _to_et_bars(_extract_symbol_df(minute_bars, sym))
        tod_rvol = compute_tod_rvol(cand["today_vol"], sym_1m, ref_et, lookback_days=max_rvol_days)
        scan_match = classify_scan_match(cand["pct_change"], tod_rvol)
        if not custom_symbols and scan_match is None:
            continue
        if scan_match is None:
            scan_match = "MANUAL"

        cand_copy = dict(cand)
        cand_copy["tod_rvol"] = round(tod_rvol, 2) if (tod_rvol is not None and math.isfinite(tod_rvol)) else None
        cand_copy["scan_match"] = scan_match
        shortlisted.append(cand_copy)
        today_1m_map[sym] = sym_1m[sym_1m.index.date == today_date] if not sym_1m.empty else pd.DataFrame()

    if not shortlisted:
        return pd.DataFrame()

    short_syms = [c["symbol"] for c in shortlisted]
    today_open_et = ref_et.replace(hour=9, minute=30, second=0, microsecond=0)
    weekly_bars = _fetch_bars_safe(
        data_client,
        StockBarsRequest(
            symbol_or_symbols=short_syms,
            timeframe=TimeFrame.Week,
            start=ref_et - timedelta(days=730),
            feed=feed,
        ),
        "weekly",
    )
    daily_bars = _fetch_bars_safe(
        data_client,
        StockBarsRequest(
            symbol_or_symbols=short_syms,
            timeframe=TimeFrame.Day,
            start=ref_et - timedelta(days=380),
            feed=feed,
        ),
        "daily",
    )
    if ref_et >= today_open_et:
        intraday_5m_bars = _fetch_bars_safe(
            data_client,
            StockBarsRequest(
                symbol_or_symbols=short_syms,
                timeframe=TimeFrame(5, TimeFrameUnit.Minute),
                start=today_open_et,
                feed=feed,
            ),
            "5m intraday",
        )
    else:
        intraday_5m_bars = pd.DataFrame()

    max_dollar_risk = float(equity) * (validated_risk_pct / 100.0)
    rows: list[dict] = []
    week_start = today_date - timedelta(days=today_date.weekday())
    for cand in shortlisted:
        sym = cand["symbol"]
        sym_weekly = _to_et_bars(_extract_symbol_df(weekly_bars, sym))
        if not sym_weekly.empty:
            sym_weekly = sym_weekly[sym_weekly.index.date < week_start]

        sym_daily = _to_et_bars(_extract_symbol_df(daily_bars, sym))
        if not sym_daily.empty:
            sym_daily = sym_daily[sym_daily.index.date < today_date]

        sym_5m = _to_et_bars(_extract_symbol_df(intraday_5m_bars, sym))
        or_levels = extract_opening_range(today_1m_map.get(sym, pd.DataFrame()), ref_et)
        eval_res = evaluate_flags_and_levels(
            weekly_df=sym_weekly,
            daily_df=sym_daily,
            intraday_5m_df=sym_5m,
            current_price=cand["price"],
            gap_pct=cand["gap_pct"],
            or_levels=or_levels,
        )

        shares = 0
        if or_levels["risk_per_share"] > 0 and or_levels["entry_limit"] > 0:
            by_risk = math.floor(max_dollar_risk / or_levels["risk_per_share"])
            by_bp = math.floor(effective_bp / or_levels["entry_limit"])
            shares = max(0, min(by_risk, by_bp))

        rows.append(
            {
                "Ticker": sym,
                "Scan Match": cand["scan_match"],
                "Price": round(cand["price"], 2),
                "Gain %": round(cand["pct_change"], 2),
                "Gap %": round(cand["gap_pct"], 2),
                "Today Vol": cand["today_vol"],
                "TOD RVOL": cand["tod_rvol"],
                "OR Ready": or_levels["or_ready"],
                "15m HOD": or_levels["hod_15m"],
                "Pullback Low": or_levels["pullback_low"],
                "Entry Stop": or_levels["entry_stop"],
                "Entry Limit": or_levels["entry_limit"],
                "Stop Loss": or_levels["stop_loss"],
                "Risk/Share": or_levels["risk_per_share"],
                "Next Resistance": eval_res["next_resistance"],
                "R:R": eval_res["rr_ratio"],
                "Green Flags": "; ".join(eval_res["green_flags"]),
                "Red Flags": "; ".join(eval_res["red_flags"]),
                "Candles": "; ".join(eval_res["candles"]),
                "Size": f"{shares:,} sh",
                "Status": eval_res["status"],
                "Rejection Reasons": "; ".join(eval_res["rejection_reasons"]),
                "_is_qualified": 1 if eval_res["status"] == "QUALIFIED" else 0,
                "_green_count": len(eval_res["green_flags"]),
                "_is_primary": 1 if "PRIMARY" in cand["scan_match"] else 0,
                "_rr_sort": float(eval_res["rr_ratio"]) if eval_res["rr_ratio"] is not None else 0.0,
                "_rvol_sort": float(cand["tod_rvol"]) if cand["tod_rvol"] is not None else 0.0,
            }
        )

    df = pd.DataFrame(rows)
    df = df.sort_values(
        by=["_is_qualified", "_green_count", "_is_primary", "_rr_sort", "_rvol_sort"],
        ascending=[False, False, False, False, False],
    ).drop(columns=["_is_qualified", "_green_count", "_is_primary", "_rr_sort", "_rvol_sort"])
    return df.reset_index(drop=True)


def _sanitize_json_value(val: object) -> object:
    if isinstance(val, float) and not math.isfinite(val):
        return None
    return val


def format_dataframe_table(df: pd.DataFrame) -> str:
    """Formats a DataFrame as Markdown when tabulate is available, or plain text otherwise."""
    try:
        return df.to_markdown(index=False)
    except ImportError:
        return df.to_string(index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="The 1-Hour Trade High Volume Runner Scanner (Alpaca Markets + pandas)"
    )
    parser.add_argument(
        "tickers",
        nargs="*",
        help="Optional specific tickers to scan. Scans NYSE/AMEX/NASDAQ if omitted.",
    )
    parser.add_argument(
        "--feed",
        choices=["iex", "sip"],
        default="iex",
        help="Alpaca data feed: 'iex' (default free tier) or 'sip' (paid).",
    )
    parser.add_argument(
        "--risk-pct",
        type=float,
        default=DEFAULT_RISK_PCT,
        help="Fixed percentage of account equity to risk per trade (1.0 to 3.0, default: 2.0).",
    )
    parser.add_argument(
        "--equity",
        type=float,
        default=None,
        help="Optional account equity override in USD. Defaults to live Alpaca paper account equity.",
    )
    parser.add_argument(
        "--max-rvol-days",
        type=int,
        default=DEFAULT_RVOL_DAYS,
        help="Trailing trading days for Time-of-Day RVOL baseline (default: 20).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Output all shortlisted runners, including FILTERED OUT rows.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Output scan results as strict JSON (no NaN/Infinity).",
    )
    args = parser.parse_args()

    try:
        risk_pct = validate_risk_pct(args.risk_pct)
    except ValueError as exc:
        parser.error(str(exc))

    if args.max_rvol_days <= 0:
        parser.error("--max-rvol-days must be a positive integer")

    trading_client, data_client = get_clients()
    equity, buying_power = get_account_equity_and_bp(trading_client, args.equity)
    max_dollar_risk = equity * (risk_pct / 100.0)
    print(
        f"Account Equity: ${equity:,.2f} | Fixed Risk: {risk_pct:.2f}% (${max_dollar_risk:,.2f}/trade)",
        file=sys.stderr,
    )

    feed = DataFeed.SIP if args.feed == "sip" else DataFeed.IEX
    custom_syms = [t.upper() for t in args.tickers] if args.tickers else None

    df = scan_market(
        trading_client=trading_client,
        data_client=data_client,
        feed=feed,
        equity=equity,
        risk_pct=risk_pct,
        max_rvol_days=args.max_rvol_days,
        custom_symbols=custom_syms,
        buying_power=buying_power,
    )

    if df.empty:
        print("[]" if args.json_output else "No matching high-volume runners found.")
        return

    if not args.all and "Status" in df.columns:
        df = df[df["Status"] == "QUALIFIED"]
        if df.empty:
            print("[]" if args.json_output else "No runners met all strict qualification gates.")
            return

    ordered_cols = [c for c in OUTPUT_COLUMNS if c in df.columns] + [
        c for c in df.columns if c not in OUTPUT_COLUMNS
    ]
    out_df = df[ordered_cols]

    if args.json_output:
        records = [
            {k: _sanitize_json_value(v) for k, v in row.items()}
            for row in out_df.to_dict(orient="records")
        ]
        print(json.dumps(records, indent=2, allow_nan=False))
    else:
        print(format_dataframe_table(out_df))


if __name__ == "__main__":
    main()
