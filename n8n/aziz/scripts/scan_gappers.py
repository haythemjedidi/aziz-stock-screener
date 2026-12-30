#!/usr/bin/env python3
"""
Andrew Aziz "Stocks in Play" Screener (Alpaca Markets + Benzinga News API)
Captures:
  1. Day 1 Fresh Pre-Market Gappers (>= ±2% gap, >= 50k PM volume)
  2. Day 2-3 Continuation Movers (>= ±10% 3-day move, >= 1.5x recent relative volume)
Filters for $10-$100 price, >500k avg daily volume, >=$0.50 ATR, VWAP bias,
fetches 72-hour news catalysts, calculates exact share size from fixed % risk,
and outputs 2:1 and 3:1 profit targets with an ATR realism check.
"""

import argparse
import csv
import io
import json
import math
import os
import re
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import pandas as pd

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetAssetsRequest
from alpaca.trading.enums import AssetClass, AssetStatus
from alpaca.data.historical import StockHistoricalDataClient, NewsClient
from alpaca.data.requests import StockSnapshotRequest, StockBarsRequest, NewsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

# Andrew Aziz's baseline thresholds
MIN_PRICE = 10.0
MAX_PRICE = 100.0
MIN_GAP_PCT = 2.0
MIN_PREMARKET_VOL = 50_000
MIN_AVG_DAILY_VOL = 500_000
MIN_ATR = 0.50

# Three-Day Rule (Day 2-3 Continuation) thresholds
MIN_3D_MOVE_PCT = 10.0
MIN_RECENT_RVOL = 1.5

# Risk & Stop-loss defaults
DEFAULT_RISK_PCT = 2.0
STOP_BUFFER = 0.05        # $0.05 buffer past VWAP
MIN_STOP_DISTANCE = 0.10  # Floor to avoid oversized positions right on VWAP

BATCH_SIZE = 500

SPUS_HOLDINGS_URL = "https://www.sp-funds.com/wp-content/uploads/data/TidalFG_Holdings_SPUS.csv"
SPUS_CACHE_TTL_SECONDS = 86_400
DEFAULT_SPUS_CACHE_PATH = os.environ.get("SPUS_CACHE_PATH", "/tmp/spus_holdings.csv")


def get_clients() -> tuple[TradingClient, StockHistoricalDataClient, NewsClient]:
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
    news_client = NewsClient(api_key, secret_key)
    return trading_client, data_client, news_client


def get_account_equity_and_bp(
    trading_client: TradingClient, override_equity: float | None
) -> tuple[float, float]:
    """Fetches live Alpaca equity & day-trading buying power unless overridden."""
    if override_equity is not None:
        return override_equity, override_equity * 4.0

    try:
        acct = trading_client.get_account()
        equity = float(acct.equity)
        bp = float(getattr(acct, "daytrading_buying_power", None) or acct.buying_power or equity * 4.0)
        return equity, bp
    except Exception as exc:
        print(f"[Warning] Could not fetch Alpaca equity ({exc}). Defaulting to $25,000.", file=sys.stderr)
        return 25_000.0, 100_000.0


_ETF_EXCHANGES = {"ARCA", "BATS"}
_ETF_NAME_RE = re.compile(
    r"\b(?:etfs?|etns?|etps?|ultrashort|ultrapro)\b"
    r"|exchange[- ]traded\s+(?:fund|note|product)s?"
    r"|^(?:ishares|spdr|proshares|direxion|graniteshares|microsectors|yieldmax|defiance|rex shares|vaneck|wisdomtree|global x|kraneshares|ipath)\b"
    r"|^invesco\s+qqq\b"
    r"|^(?:vanguard|schwab|fidelity|first trust|pimco|ark)\b.*\b(?:etf|etn|etp|trust|fund|index|shares)\b"
    r"|\bdaily\s+(?:bull|bear)\s+[23]x\b",
    re.IGNORECASE,
)


def is_etf_or_etn(asset) -> bool:
    """Returns True when Alpaca asset metadata indicates an ETF, ETN, or ETP."""
    raw_ex = getattr(asset, "exchange", None)
    exchange = str(getattr(raw_ex, "value", raw_ex) or "").upper()
    if exchange in _ETF_EXCHANGES:
        return True
    attrs = [str(x).lower() for x in (getattr(asset, "attributes", None) or [])]
    if any(a in ("etf", "etn", "etp") for a in attrs):
        return True
    name = str(getattr(asset, "name", "") or "")
    return bool(name and _ETF_NAME_RE.search(name))


def get_tradable_us_symbols(
    trading_client: TradingClient, exclude_etfs: bool = True
) -> list[str]:
    """Fetches active, tradable US common stock tickers, excluding ETFs/ETNs by default."""
    req = GetAssetsRequest(status=AssetStatus.ACTIVE, asset_class=AssetClass.US_EQUITY)
    assets = trading_client.get_all_assets(req)
    allowed_exchanges = ("NASDAQ", "NYSE") if exclude_etfs else ("NASDAQ", "NYSE", "ARCA", "BATS")
    results: list[str] = []
    for a in assets:
        if not getattr(a, "tradable", False):
            continue
        raw_ex = getattr(a, "exchange", None)
        exchange = str(getattr(raw_ex, "value", raw_ex) or "").upper()
        if exchange not in allowed_exchanges:
            continue
        sym = getattr(a, "symbol", "") or ""
        if not (sym.isalpha() and len(sym) <= 4):
            continue
        if exclude_etfs and is_etf_or_etn(a):
            continue
        results.append(sym)
    return results


def parse_spus_csv(csv_text: str) -> list[str]:
    """Parses SP Funds SPUS holdings CSV text into unique valid equity ticker symbols."""
    if not csv_text or "StockTicker" not in csv_text:
        return []
    reader = csv.DictReader(io.StringIO(csv_text))
    if not reader.fieldnames or "StockTicker" not in reader.fieldnames or "Price" not in reader.fieldnames:
        return []

    seen: set[str] = set()
    tickers: list[str] = []
    for row in reader:
        sym = str(row.get("StockTicker") or "").strip().upper()
        if not sym or not sym.isalpha() or len(sym) > 5 or sym in seen:
            continue
        raw_price = row.get("Price")
        if raw_price is None or str(raw_price).strip() == "":
            continue
        try:
            price = float(raw_price)
        except ValueError:
            continue
        if not math.isfinite(price) or price <= 0:
            continue
        seen.add(sym)
        tickers.append(sym)
    return tickers


def _read_cached_spus(cache_path: str) -> list[str]:
    try:
        with open(cache_path, "r", encoding="utf-8", errors="replace") as fh:
            return parse_spus_csv(fh.read())
    except OSError:
        return []


def _write_spus_cache(cache_path: str, csv_text: str) -> None:
    tmp_path = ""
    try:
        parent = os.path.dirname(os.path.abspath(cache_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=parent or None,
            prefix=".spus_holdings.",
            suffix=".tmp",
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            fh.write(csv_text)
        os.replace(tmp_path, cache_path)
    except OSError as exc:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        print(f"[Warning] Could not write SPUS cache ({exc}).", file=sys.stderr)


def fetch_spus_symbols(
    cache_path: str = DEFAULT_SPUS_CACHE_PATH,
    ttl_seconds: int = SPUS_CACHE_TTL_SECONDS,
    url: str = SPUS_HOLDINGS_URL,
) -> list[str]:
    """Fetches SPUS ETF constituent tickers with 24h local cache and stale-cache fallback."""
    try:
        age = time.time() - os.path.getmtime(cache_path)
        if age < ttl_seconds:
            cached = _read_cached_spus(cache_path)
            if cached:
                return cached
    except OSError:
        pass

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            csv_text = resp.read().decode("utf-8", errors="replace")
        tickers = parse_spus_csv(csv_text)
        if not tickers:
            raise ValueError("SPUS holdings response did not contain valid CSV tickers")
    except Exception as exc:
        stale = _read_cached_spus(cache_path)
        if stale:
            print(
                f"[Warning] Failed to refresh SPUS holdings ({exc}); using cached list ({len(stale)} tickers).",
                file=sys.stderr,
            )
            return stale
        raise RuntimeError(f"Failed to fetch SPUS holdings and no cached list is available: {exc}") from exc

    _write_spus_cache(cache_path, csv_text)
    return tickers


def resolve_scan_symbols(
    trading_client: TradingClient,
    custom_symbols: list[str] | None,
    spus_only: bool,
    exclude_etfs: bool = True,
) -> list[str]:
    """Resolves the ticker list from Alpaca US equities or SPUS ETF holdings."""
    if not spus_only:
        return (
            custom_symbols
            if custom_symbols
            else get_tradable_us_symbols(trading_client, exclude_etfs=exclude_etfs)
        )
    spus_symbols = fetch_spus_symbols()
    if not custom_symbols:
        return spus_symbols
    spus_set = set(spus_symbols)
    return [sym for sym in custom_symbols if sym in spus_set]


def calculate_daily_metrics(bars_df: pd.DataFrame, period: int = 14) -> dict:
    """Calculates 14-day ATR, 14-day Avg Volume, 3-day cumulative move %, and prior-day RVOL."""
    if len(bars_df) < period + 1:
        return {"atr": 0.0, "avg_vol": 0.0, "move_3d_pct": 0.0, "prev_rvol": 0.0}

    high = bars_df["high"]
    low = bars_df["low"]
    close = bars_df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)

    atr = float(tr.rolling(period).mean().iloc[-1])
    avg_vol = float(bars_df["volume"].iloc[-(period + 1) : -1].mean())

    lookback_idx = -4 if len(bars_df) >= 4 else 0
    base_close = float(close.iloc[lookback_idx])
    last_close = float(close.iloc[-1])
    move_3d_pct = ((last_close - base_close) / base_close) * 100.0 if base_close > 0 else 0.0

    prev_vol = float(bars_df["volume"].iloc[-1])
    prev_rvol = (prev_vol / avg_vol) if avg_vol > 0 else 0.0

    return {
        "atr": atr,
        "avg_vol": avg_vol,
        "move_3d_pct": move_3d_pct,
        "prev_rvol": prev_rvol,
    }


def calculate_trade_plan(
    price: float,
    vwap: float,
    bias: str,
    atr_14: float,
    today_move_used: float,
    max_dollar_risk: float,
    buying_power: float,
) -> tuple[str, str, str]:
    """Calculates VWAP stop-loss, share count, and 2:1 / 3:1 targets with ATR sanity check."""
    if "LONG" in bias:
        stop_price = round(vwap - STOP_BUFFER, 2)
        raw_dist = price - stop_price
        stop_dist = max(raw_dist, MIN_STOP_DISTANCE)
        target_2r = round(price + (2.0 * stop_dist), 2)
        target_3r = round(price + (3.0 * stop_dist), 2)
    elif "SHORT" in bias:
        stop_price = round(vwap + STOP_BUFFER, 2)
        raw_dist = stop_price - price
        stop_dist = max(raw_dist, MIN_STOP_DISTANCE)
        target_2r = round(max(0.01, price - (2.0 * stop_dist)), 2)
        target_3r = round(max(0.01, price - (3.0 * stop_dist)), 2)
    else:
        return "-", "-", "-"

    shares_by_risk = math.floor(max_dollar_risk / stop_dist)
    max_shares_by_bp = math.floor(buying_power / price) if price > 0 else 0
    shares = max(0, min(shares_by_risk, max_shares_by_bp))

    # ATR Sanity Check: compare 2R and 3R reward distances against full 14-day ATR & remaining ATR
    reward_2r = 2.0 * stop_dist
    reward_3r = 3.0 * stop_dist
    remaining_atr = max(0.0, atr_14 - today_move_used)

    atr_warning = ""
    if atr_14 > 0:
        if reward_2r > atr_14:
            atr_warning = " [⚠️ 2R & 3R > Full ATR]"
        elif reward_3r > atr_14:
            atr_warning = " [⚠️ 3R > Full ATR]"
        elif reward_3r > remaining_atr and today_move_used > 0:
            atr_warning = f" [⚠️ 3R > Rem ATR ${remaining_atr:.2f}]"

    stop_str = f"${stop_price:.2f} (${stop_dist:.2f})"
    size_str = f"{shares:,} sh"
    targets_str = f"${target_2r:.2f} / ${target_3r:.2f}{atr_warning}"
    return stop_str, size_str, targets_str


def fetch_72h_news(news_client: NewsClient, symbols: list[str], max_per_ticker: int = 2) -> dict[str, str]:
    """Fetches the top headlines from the last 72 hours for a list of tickers."""
    if not symbols:
        return {}

    print(f"Fetching 72-hour news catalysts for {len(symbols)} tickers...", file=sys.stderr)
    start_utc = datetime.now(timezone.utc) - timedelta(hours=72)
    headlines_by_sym: dict[str, list[str]] = {sym: [] for sym in symbols}

    try:
        req = NewsRequest(
            symbols=",".join(symbols),
            start=start_utc,
            limit=50,
            sort="desc",
        )
        news_set = news_client.get_news(req)
        articles = (
            news_set.data.get("news", [])
            if hasattr(news_set, "data") and isinstance(news_set.data, dict)
            else getattr(news_set, "news", [])
        )

        for article in articles:
            art_symbols = getattr(article, "symbols", []) or []
            headline = (getattr(article, "headline", "") or "").strip().replace("|", "-")
            created_at = getattr(article, "created_at", None)
            time_tag = created_at.strftime("%m/%d %H:%M") if created_at else ""

            if not headline:
                continue

            formatted = f"[{time_tag} UTC] {headline}" if time_tag else headline
            for sym in art_symbols:
                if sym in headlines_by_sym and len(headlines_by_sym[sym]) < max_per_ticker:
                    if formatted not in headlines_by_sym[sym]:
                        headlines_by_sym[sym].append(formatted)

    except Exception as exc:
        print(f"[Warning] Alpaca News fetch failed: {exc}", file=sys.stderr)

    return {
        sym: (" // ".join(items) if items else "No 72h Alpaca headline")
        for sym, items in headlines_by_sym.items()
    }


def scan_market(
    trading_client: TradingClient,
    data_client: StockHistoricalDataClient,
    feed: DataFeed,
    max_dollar_risk: float,
    buying_power: float,
    custom_symbols: list[str] | None = None,
    allow_short: bool = False,
    spus_only: bool = False,
) -> pd.DataFrame:
    et_tz = ZoneInfo("America/New_York")
    now_et = datetime.now(et_tz)
    today_date = now_et.date()

    symbols = resolve_scan_symbols(trading_client, custom_symbols, spus_only)
    universe_label = "SPUS ETF" if spus_only else "US"
    print(f"Scanning {len(symbols)} {universe_label} equities via Alpaca ({feed.value.upper()} feed)...", file=sys.stderr)
    if not symbols:
        return pd.DataFrame()

    price_candidates = {}

    for i in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[i : i + BATCH_SIZE]
        try:
            snapshots = data_client.get_stock_snapshot(
                StockSnapshotRequest(symbol_or_symbols=batch, feed=feed)
            )
        except Exception as exc:
            print(f"[Warning] Snapshot batch {i} failed: {exc}", file=sys.stderr)
            continue

        for sym, snap in snapshots.items():
            if not snap or not snap.latest_trade or not snap.previous_daily_bar:
                continue

            current_price = float(snap.latest_trade.price)
            prev_close = float(snap.previous_daily_bar.close)

            if prev_close <= 0:
                continue

            if not custom_symbols and not (MIN_PRICE <= current_price <= MAX_PRICE):
                continue

            use_today_open = (
                snap.daily_bar
                and snap.daily_bar.timestamp.astimezone(et_tz).date() == today_date
                and now_et.hour >= 9
                and (now_et.hour > 9 or now_et.minute >= 30)
            )
            gap_ref = float(snap.daily_bar.open) if use_today_open else current_price
            gap_pct = ((gap_ref - prev_close) / prev_close) * 100.0

            vwap = float(snap.minute_bar.vwap) if snap.minute_bar and snap.minute_bar.vwap else current_price
            if snap.daily_bar and snap.daily_bar.timestamp.astimezone(et_tz).date() == today_date and snap.daily_bar.vwap:
                vwap = float(snap.daily_bar.vwap)

            price_candidates[sym] = {
                "Price": round(current_price, 2),
                "Prev Close": round(prev_close, 2),
                "Gap %": round(gap_pct, 2),
                "VWAP": round(vwap, 2),
            }

    if not price_candidates:
        return pd.DataFrame()

    candidate_syms = list(price_candidates.keys())
    print(f"Checking 3-day momentum, ATR & volume across {len(candidate_syms)} $10-$100 tickers...", file=sys.stderr)

    start_daily = now_et - timedelta(days=30)
    daily_bars = data_client.get_stock_bars(
        StockBarsRequest(
            symbol_or_symbols=candidate_syms,
            timeframe=TimeFrame.Day,
            start=start_daily,
            feed=feed,
        )
    ).df

    shortlisted_syms = []
    daily_metrics_map = {}

    for sym, info in price_candidates.items():
        if daily_bars.empty or sym not in daily_bars.index.get_level_values(0):
            continue

        sym_daily = daily_bars.loc[sym].sort_index()
        completed_daily = sym_daily[sym_daily.index.tz_convert(et_tz).date < today_date]
        metrics = calculate_daily_metrics(completed_daily, 14)
        daily_metrics_map[sym] = metrics

        is_day1_gapper = abs(info["Gap %"]) >= MIN_GAP_PCT
        is_day23_mover = (
            abs(metrics["move_3d_pct"]) >= MIN_3D_MOVE_PCT
            and metrics["prev_rvol"] >= MIN_RECENT_RVOL
        )

        if custom_symbols or is_day1_gapper or is_day23_mover:
            shortlisted_syms.append(sym)

    if not shortlisted_syms:
        return pd.DataFrame()

    print(f"Fetching 1-minute pre-market & opening range bars for {len(shortlisted_syms)} candidates...", file=sys.stderr)

    market_open_4am = now_et.replace(hour=4, minute=0, second=0, microsecond=0)
    if now_et < market_open_4am:
        market_open_4am -= timedelta(days=1)

    minute_bars = data_client.get_stock_bars(
        StockBarsRequest(
            symbol_or_symbols=shortlisted_syms,
            timeframe=TimeFrame.Minute,
            start=market_open_4am,
            feed=feed,
        )
    ).df

    rows = []
    for sym in shortlisted_syms:
        info = price_candidates[sym]
        metrics = daily_metrics_map[sym]

        atr_14 = metrics["atr"]
        avg_vol = metrics["avg_vol"]
        move_3d = metrics["move_3d_pct"]
        prev_rvol = metrics["prev_rvol"]

        pm_vol = 0
        or_5m_str = "Pre-Open"
        or_range = 0.0
        today_move_used = 0.0
        vwap = info["VWAP"]

        if not minute_bars.empty and sym in minute_bars.index.get_level_values(0):
            sym_min = minute_bars.loc[sym].sort_index()
            sym_min.index = sym_min.index.tz_convert(et_tz)

            pm_slice = sym_min.between_time("04:00", "09:29")
            pm_vol = int(pm_slice["volume"].sum()) if not pm_slice.empty else 0

            if not sym_min.empty and sym_min["volume"].sum() > 0:
                tp = (sym_min["high"] + sym_min["low"] + sym_min["close"]) / 3.0
                vwap = round(float((tp * sym_min["volume"]).sum() / sym_min["volume"].sum()), 2)

            reg_slice = sym_min.between_time("09:30", "16:00")
            if not reg_slice.empty:
                today_move_used = float(reg_slice["high"].max() - reg_slice["low"].min())

            or_slice = sym_min.between_time("09:30", "09:34")
            if not or_slice.empty:
                or_high = float(or_slice["high"].max())
                or_low = float(or_slice["low"].min())
                or_range = or_high - or_low
                or_5m_str = f"{or_low:.2f}-{or_high:.2f}"

        price = info["Price"]
        gap_pct = info["Gap %"]

        qualifies_day1 = abs(gap_pct) >= MIN_GAP_PCT and pm_vol >= MIN_PREMARKET_VOL
        qualifies_day23 = abs(move_3d) >= MIN_3D_MOVE_PCT and prev_rvol >= MIN_RECENT_RVOL

        reasons = []
        if not (MIN_PRICE <= price <= MAX_PRICE):
            reasons.append(f"Price ${price:.2f} outside $10-$100")
        if avg_vol < MIN_AVG_DAILY_VOL:
            reasons.append(f"Avg Vol {avg_vol:,.0f} < {MIN_AVG_DAILY_VOL:,}")
        if atr_14 < MIN_ATR:
            reasons.append(f"ATR ${atr_14:.2f} < ${MIN_ATR:.2f}")
        if not qualifies_day1 and not qualifies_day23:
            reasons.append(
                f"Neither Day 1 Gapper (Gap {gap_pct:+.1f}%, PM {pm_vol:,}) "
                f"nor Day 2-3 Mover (3d {move_3d:+.1f}%, RVOL {prev_rvol:.1f}x)"
            )

        if qualifies_day1 and qualifies_day23:
            track = "Day 1 + Day 2-3"
        elif qualifies_day1:
            track = "Day 1 Gapper"
        elif qualifies_day23:
            track = "Day 2-3 Cont."
        else:
            track = "None"

        above_vwap = price > vwap
        vwap_pos = "ABOVE" if above_vwap else "BELOW"
        directional_driver = gap_pct if qualifies_day1 else move_3d

        if reasons:
            bias = "FILTERED OUT"
        elif or_range > atr_14:
            bias = "SKIP (ATR Exhausted)"
        elif gap_pct >= 15.0 and not above_vwap:
            bias = "EXTREME REVERSAL SHORT"
        elif directional_driver > 0 and above_vwap:
            bias = "LONG (Buy)"
        elif directional_driver < 0 and not above_vwap:
            bias = "SHORT"
        else:
            bias = "WATCH / WAIT"

        if not allow_short and "SHORT" in bias:
            bias = "FILTERED OUT"
            reasons.append("Shorting disabled (pass --allow-short to enable)")

        stop_str, size_str, targets_str = calculate_trade_plan(
            price=price,
            vwap=vwap,
            bias=bias,
            atr_14=atr_14,
            today_move_used=today_move_used,
            max_dollar_risk=max_dollar_risk,
            buying_power=buying_power,
        )

        rows.append(
            {
                "Ticker": sym,
                "Track": track,
                "Price": price,
                "Gap %": gap_pct,
                "3D Move %": round(move_3d, 2),
                "PM Vol": pm_vol,
                "ATR": round(atr_14, 2),
                "VWAP": vwap,
                "vs VWAP": vwap_pos,
                "5m OR": or_5m_str,
                "Bias": bias,
                "VWAP Stop (Risk/sh)": stop_str,
                "Size": size_str,
                "2:1 / 3:1 Targets": targets_str,
                "Notes": "; ".join(reasons) if reasons else "In Play",
            }
        )

    return pd.DataFrame(rows)


def format_dataframe_table(df: pd.DataFrame) -> str:
    """Formats a DataFrame as Markdown when tabulate is available, or plain text otherwise."""
    try:
        return df.to_markdown(index=False)
    except ImportError:
        return df.to_string(index=False)


def main():
    parser = argparse.ArgumentParser(description="Andrew Aziz Alpaca Screener with 72h News, % Risk & ATR Check")
    parser.add_argument(
        "tickers",
        nargs="*",
        help="Optional specific tickers to scan. Scans the full US market if omitted.",
    )
    parser.add_argument(
        "--feed",
        choices=["iex", "sip"],
        default="iex",
        help="Alpaca data feed: 'iex' (free tier) or 'sip' (paid Algo Trader Plus).",
    )
    parser.add_argument(
        "--risk-pct",
        type=float,
        default=DEFAULT_RISK_PCT,
        help="Fixed percentage of account equity to risk per trade (default: 2.0).",
    )
    parser.add_argument(
        "--equity",
        type=float,
        default=None,
        help="Optional account equity override in USD. Defaults to live Alpaca account equity.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Show all shortlisted candidates, even if filtered out.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Output scan results as JSON instead of a Markdown table.",
    )
    parser.add_argument(
        "--allow-short",
        action="store_true",
        help="Include short setups (SHORT and EXTREME REVERSAL SHORT). Disabled by default.",
    )
    parser.add_argument(
        "--spus",
        action="store_true",
        help="Restrict scan universe to SPUS ETF (Sharia-compliant S&P 500) holdings. Disabled by default.",
    )
    args = parser.parse_args()

    trading_client, data_client, news_client = get_clients()
    equity, buying_power = get_account_equity_and_bp(trading_client, args.equity)
    max_dollar_risk = equity * (args.risk_pct / 100.0)

    print(
        f"Account Equity: ${equity:,.2f} | Fixed Risk: {args.risk_pct:.2f}% (${max_dollar_risk:,.2f}/trade)",
        file=sys.stderr,
    )

    feed = DataFeed.SIP if args.feed == "sip" else DataFeed.IEX
    custom_syms = [t.upper() for t in args.tickers] if args.tickers else None

    df = scan_market(
        trading_client,
        data_client,
        feed,
        max_dollar_risk,
        buying_power,
        custom_syms,
        allow_short=args.allow_short,
        spus_only=args.spus,
    )

    if df.empty:
        if args.json_output:
            print("[]")
        else:
            print("No matching Day 1 gappers or Day 2-3 movers found.")
        return

    df["_sort_key"] = df[["Gap %", "3D Move %"]].abs().max(axis=1)
    df = df.sort_values(by="_sort_key", ascending=False).drop(columns=["_sort_key"])

    if not args.all:
        in_play = df[df["Bias"] != "FILTERED OUT"]
        if in_play.empty:
            if not args.json_output:
                print("No tickers met all strict filters. Showing top price/momentum movers:\n")
        else:
            df = in_play

    news_map = fetch_72h_news(news_client, df["Ticker"].tolist())
    df["72h Catalyst Headlines"] = df["Ticker"].map(news_map)

    cols = [
        "Ticker", "Track", "Price", "Gap %", "3D Move %",
        "PM Vol", "ATR", "VWAP", "vs VWAP", "5m OR",
        "Bias", "VWAP Stop (Risk/sh)", "Size", "2:1 / 3:1 Targets", "72h Catalyst Headlines"
    ]
    if args.all:
        cols.append("Notes")

    if args.json_output:
        print(json.dumps(df[cols].to_dict(orient="records"), indent=2))
    else:
        print(format_dataframe_table(df[cols]))


if __name__ == "__main__":
    main()

