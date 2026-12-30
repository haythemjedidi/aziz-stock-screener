#!/usr/bin/env python3
"""
Zarattini, Barbon, & Aziz (2024) 5-Minute ORB Screener (SSRN 4729284).

Implements the strict two-pass systematic workflow:
  1. `premarket` (before 09:30 ET): Uses strictly the prior 14 completed trading
     days (< run_date) to filter Close > $5.00, 14d Avg Vol >= 1,000,000, and
     ATR(14) > $0.50, and pre-computes each eligible ticker's trailing 14-day
     average 09:30-09:35 ET 5-minute volume baseline (DST-aware).
  2. `open` (at/after 09:35 ET): Fetches today's 09:30-09:35 ET 5-minute candle,
     computes RVOL >= 1.0, ranks descending Top 20, applies the 5m candle
     direction filter (bullish -> long above OR high, bearish -> short below
     OR low, doji -> skip), logs skipped shorts explicitly when shorting is
     disabled/unavailable, and computes 0.10 * ATR(14) stops with 1.0% risk
     and 1.0x max leverage sizing (no fixed take-profit).
"""

import argparse
import json
import math
import os
import sys
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

if __package__:
    from .scan_gappers import (
        get_account_equity_and_bp,
        get_clients,
        resolve_scan_symbols,
    )
else:
    from scan_gappers import (  # type: ignore[no-redef]
        get_account_equity_and_bp,
        get_clients,
        resolve_scan_symbols,
    )

ET_TZ = ZoneInfo("America/New_York")

MIN_PRICE_ZBA = 5.0
MIN_AVG_DAILY_VOL_ZBA = 1_000_000.0
MIN_ATR_ZBA = 0.50
LOOKBACK_DAYS = 14
MIN_RVOL = 1.0
TOP_N_IN_PLAY = 20

ATR_STOP_MULT = 0.10
DEFAULT_RISK_PCT = 1.0
DEFAULT_MAX_LEVERAGE = 1.0
MIN_STOP_DISTANCE = 0.01

DAILY_BATCH_SIZE = 500
INTRADAY_BATCH_SIZE = 100
DEFAULT_BASELINE_PATH = "/tmp/aziz_orb_baseline.json"
DEFAULT_OPEN_PATH = "/tmp/aziz_orb_open.json"


def _et_date(ts) -> date:
    stamp = pd.Timestamp(ts)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    return stamp.tz_convert(ET_TZ).date()


def _et_datetime(ts) -> datetime:
    stamp = pd.Timestamp(ts)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    return stamp.tz_convert(ET_TZ).to_pydatetime()


def _slice_symbol_df(df: pd.DataFrame, symbol: str) -> pd.DataFrame | None:
    if df is None or df.empty:
        return None
    if isinstance(df.index, pd.MultiIndex):
        if symbol not in df.index.get_level_values(0):
            return None
        return df.loc[symbol].sort_index()
    return df.sort_index()


def calculate_zba_daily_stats(bars_df: pd.DataFrame, run_date: date, period: int = LOOKBACK_DAYS) -> dict | None:
    """Computes prior-14 completed day close, avg volume, and ATR(14) strictly < run_date."""
    if bars_df is None or bars_df.empty:
        return None

    bar_dates = [_et_date(ts) for ts in bars_df.index]
    completed = bars_df[[d < run_date for d in bar_dates]].sort_index()
    if len(completed) < period:
        return None

    window_for_tr = completed.iloc[-(period + 1) :] if len(completed) >= period + 1 else completed
    high = window_for_tr["high"].astype(float)
    low = window_for_tr["low"].astype(float)
    close = window_for_tr["close"].astype(float)
    prev_close_series = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close_series).abs(),
            (low - prev_close_series).abs(),
        ],
        axis=1,
    ).max(axis=1)

    last_period = completed.iloc[-period:]
    tr_tail = tr.iloc[-period:]

    prev_close_val = float(last_period["close"].iloc[-1])
    avg_daily_vol = float(last_period["volume"].astype(float).mean())
    atr_14 = float(tr_tail.mean())
    if not (math.isfinite(prev_close_val) and math.isfinite(avg_daily_vol) and math.isfinite(atr_14)):
        return None

    return {
        "prev_close": prev_close_val,
        "avg_daily_vol_14": avg_daily_vol,
        "atr_14": atr_14,
    }


def _extract_0930_bar(bars_df: pd.DataFrame, target_date: date | None = None, before_date: date | None = None) -> pd.DataFrame:
    if bars_df is None or bars_df.empty:
        return pd.DataFrame()
    keep_mask = []
    for ts in bars_df.index:
        dt_et = _et_datetime(ts)
        if dt_et.hour != 9 or dt_et.minute != 30:
            keep_mask.append(False)
            continue
        if target_date is not None and dt_et.date() != target_date:
            keep_mask.append(False)
            continue
        if before_date is not None and dt_et.date() >= before_date:
            keep_mask.append(False)
            continue
        keep_mask.append(True)
    return bars_df[keep_mask].sort_index()


def _fetch_bars_chunked(data_client, req_factory, symbols: list[str], batch_size: int) -> pd.DataFrame:
    frames = []
    for i in range(0, len(symbols), batch_size):
        chunk = symbols[i : i + batch_size]
        req = req_factory(chunk)
        resp = data_client.get_stock_bars(req)
        df = getattr(resp, "df", None)
        if df is not None and not df.empty:
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    if len(frames) == 1:
        return frames[0]
    return pd.concat(frames)


def build_premarket_baseline(
    data_client,
    symbols: list[str],
    run_date: date,
    feed: DataFeed = DataFeed.IEX,
) -> dict:
    """Filters universe on prior 14 trading days and computes trailing 14d 09:30-09:35 ET volume."""
    if not symbols:
        return {"run_date": run_date.isoformat(), "eligible": {}, "stats": {"universe": 0, "daily_eligible": 0, "with_5m_baseline": 0}}

    daily_start = datetime.combine(run_date - timedelta(days=40), time(0, 0), tzinfo=ET_TZ)
    daily_end = datetime.combine(run_date - timedelta(days=1), time(23, 59), tzinfo=ET_TZ)

    daily_df = _fetch_bars_chunked(
        data_client,
        lambda chunk: StockBarsRequest(
            symbol_or_symbols=chunk,
            timeframe=TimeFrame.Day,
            start=daily_start,
            end=daily_end,
            feed=feed,
            adjustment=Adjustment.SPLIT,
        ),
        symbols,
        DAILY_BATCH_SIZE,
    )

    daily_candidates: dict[str, dict] = {}
    for sym in symbols:
        sym_df = _slice_symbol_df(daily_df, sym)
        stats = calculate_zba_daily_stats(sym_df, run_date=run_date, period=LOOKBACK_DAYS)
        if not stats:
            continue
        if (
            stats["prev_close"] > MIN_PRICE_ZBA
            and stats["avg_daily_vol_14"] >= MIN_AVG_DAILY_VOL_ZBA
            and stats["atr_14"] > MIN_ATR_ZBA
        ):
            daily_candidates[sym] = stats

    eligible: dict[str, dict] = {}
    if daily_candidates:
        prior_dates = sorted({
            _et_date(ts)
            for sym in daily_candidates
            for ts in (
                _slice_symbol_df(daily_df, sym).index
                if _slice_symbol_df(daily_df, sym) is not None
                else []
            )
            if _et_date(ts) < run_date
        })[-LOOKBACK_DAYS:]
        tf_5m = TimeFrame(5, TimeFrameUnit.Minute)
        m5_frames: list[pd.DataFrame] = []
        candidate_syms = list(daily_candidates.keys())
        for d in prior_dates:
            m5_start = datetime.combine(d, time(9, 30), tzinfo=ET_TZ)
            m5_end = datetime.combine(d, time(9, 34), tzinfo=ET_TZ)
            day_m5 = _fetch_bars_chunked(
                data_client,
                lambda chunk, s=m5_start, e=m5_end: StockBarsRequest(
                    symbol_or_symbols=chunk,
                    timeframe=tf_5m,
                    start=s,
                    end=e,
                    feed=feed,
                    adjustment=Adjustment.SPLIT,
                ),
                candidate_syms,
                DAILY_BATCH_SIZE,
            )
            if not day_m5.empty:
                m5_frames.append(day_m5)
        m5_df = pd.concat(m5_frames) if m5_frames else pd.DataFrame()
        if not m5_df.empty:
            m5_df = m5_df[~m5_df.index.duplicated(keep="first")].sort_index()
        for sym, stats in daily_candidates.items():
            sym_5m = _slice_symbol_df(m5_df, sym)
            opening_bars = _extract_0930_bar(sym_5m, before_date=run_date)
            if opening_bars.empty:
                continue
            tail_bars = opening_bars.tail(LOOKBACK_DAYS)
            avg_5m_vol = float(tail_bars["volume"].astype(float).mean())
            if not math.isfinite(avg_5m_vol) or avg_5m_vol <= 0:
                continue
            eligible[sym] = {
                "prev_close": round(stats["prev_close"], 4),
                "avg_daily_vol_14": round(stats["avg_daily_vol_14"], 2),
                "atr_14": round(stats["atr_14"], 4),
                "avg_5m_vol_14": round(avg_5m_vol, 2),
                "sample_5m_days": int(len(tail_bars)),
            }

    return {
        "run_date": run_date.isoformat(),
        "eligible": eligible,
        "stats": {
            "universe": len(symbols),
            "daily_eligible": len(daily_candidates),
            "with_5m_baseline": len(eligible),
        },
    }


def calculate_orb_position_size(
    equity: float,
    entry_price: float,
    stop_dist: float,
    risk_pct: float = DEFAULT_RISK_PCT,
    max_leverage: float = DEFAULT_MAX_LEVERAGE,
    max_positions: int = TOP_N_IN_PLAY,
    available_cash: float | None = None,
) -> int:
    """Sizes a single ORB position with fixed % equity risk and strict no-leverage slot cap."""
    if equity <= 0 or entry_price <= 0 or stop_dist <= 0 or max_positions <= 0:
        return 0
    risk_dollars = equity * (risk_pct / 100.0)
    risk_shares = int(math.floor(risk_dollars / stop_dist))
    slot_budget = (equity * max_leverage) / float(max_positions)
    cap_shares = int(math.floor(slot_budget / entry_price))
    qty = min(risk_shares, cap_shares)
    if available_cash is not None:
        cash_shares = int(math.floor(max(0.0, available_cash) / entry_price))
        qty = min(qty, cash_shares)
    return max(0, qty)


def _check_shortable(trading_client, symbol: str) -> tuple[bool, str]:
    try:
        asset = trading_client.get_asset(symbol)
    except Exception as exc:
        return False, f"asset lookup failed ({exc})"
    if not getattr(asset, "tradable", True):
        return False, "asset not tradable"
    if not getattr(asset, "shortable", False):
        return False, "asset not shortable"
    if not getattr(asset, "easy_to_borrow", False):
        return False, "asset not easy to borrow"
    return True, ""


def scan_opening_range(
    trading_client,
    data_client,
    baseline: dict,
    run_date: date,
    feed: DataFeed = DataFeed.IEX,
    equity: float = 100_000.0,
    risk_pct: float = DEFAULT_RISK_PCT,
    max_leverage: float = DEFAULT_MAX_LEVERAGE,
    allow_short: bool = False,
) -> dict:
    """Computes RVOL >= 1.0, ranks Top 20, applies 5m ORB direction filter, and computes OTO sizing."""
    eligible = baseline.get("eligible") or {}
    if not eligible:
        return {
            "run_date": run_date.isoformat(),
            "top20_rows": [],
            "actionable_rows": [],
            "skipped_short_rows": [],
            "stats": {"eligible": 0, "rvol_ge_1": 0, "top20": 0, "actionable": 0},
        }

    tf_5m = TimeFrame(5, TimeFrameUnit.Minute)
    start_dt = datetime.combine(run_date, time(9, 30), tzinfo=ET_TZ)
    end_dt = datetime.combine(run_date, time(9, 40), tzinfo=ET_TZ)

    m5_df = _fetch_bars_chunked(
        data_client,
        lambda chunk: StockBarsRequest(
            symbol_or_symbols=chunk,
            timeframe=tf_5m,
            start=start_dt,
            end=end_dt,
            feed=feed,
            adjustment=Adjustment.SPLIT,
        ),
        list(eligible.keys()),
        INTRADAY_BATCH_SIZE,
    )

    rvol_candidates = []
    for sym, meta in eligible.items():
        sym_5m = _slice_symbol_df(m5_df, sym)
        bars = _extract_0930_bar(sym_5m, target_date=run_date)
        if bars.empty:
            continue
        bar = bars.iloc[0]
        bar_open = float(bar["open"])
        if bar_open <= MIN_PRICE_ZBA:
            continue
        bar_high = float(bar["high"])
        bar_low = float(bar["low"])
        bar_close = float(bar["close"])
        today_vol = float(bar["volume"])
        avg_5m = float(meta["avg_5m_vol_14"])
        if avg_5m <= 0:
            continue
        rvol = today_vol / avg_5m
        if rvol < MIN_RVOL:
            continue
        rvol_candidates.append(
            {
                "symbol": sym,
                "meta": meta,
                "open": bar_open,
                "high": bar_high,
                "low": bar_low,
                "close": bar_close,
                "today_vol": today_vol,
                "rvol": rvol,
            }
        )

    rvol_candidates.sort(key=lambda item: (-item["rvol"], item["symbol"]))
    top20 = rvol_candidates[:TOP_N_IN_PLAY]

    top20_rows: list[dict] = []
    actionable_rows: list[dict] = []
    skipped_short_rows: list[dict] = []
    remaining_cash = equity * max_leverage

    for rank, item in enumerate(top20, start=1):
        sym = item["symbol"]
        meta = item["meta"]
        atr_14 = float(meta["atr_14"])
        bar_open = item["open"]
        bar_high = item["high"]
        bar_low = item["low"]
        bar_close = item["close"]
        or_str = f"${bar_low:.2f}-${bar_high:.2f} (RVOL {item['rvol']:.2f}x)"

        bias = ""
        side = None
        entry_px = None
        stop_px = None
        qty = 0
        note = ""

        if bar_close > bar_open:
            side = "buy"
            entry_px = round(bar_high, 2)
            stop_px = round(max(0.01, entry_px - (ATR_STOP_MULT * atr_14)), 2)
            actual_dist = max(MIN_STOP_DISTANCE, round(entry_px - stop_px, 4))
            qty = calculate_orb_position_size(
                equity=equity,
                entry_price=entry_px,
                stop_dist=actual_dist,
                risk_pct=risk_pct,
                max_leverage=max_leverage,
                max_positions=TOP_N_IN_PLAY,
                available_cash=remaining_cash,
            )
            if qty >= 1:
                bias = "LONG"
                remaining_cash = max(0.0, remaining_cash - (qty * entry_px))
                note = f"Rank #{rank} | RVOL {item['rvol']:.2f}x | Bullish 5m ORB"
            else:
                bias = "SKIP (Size 0)"
                note = f"Rank #{rank} | RVOL {item['rvol']:.2f}x | Insufficient slot/cash budget"
        elif bar_close < bar_open:
            if not allow_short:
                bias = "SKIP (Short Disabled)"
                note = f"Rank #{rank} | RVOL {item['rvol']:.2f}x | Bearish 5m ORB skipped (--allow-short is off)"
            else:
                can_short, reason = _check_shortable(trading_client, sym)
                if not can_short:
                    bias = "SKIP (Not Shortable)"
                    note = f"Rank #{rank} | RVOL {item['rvol']:.2f}x | Bearish 5m ORB skipped ({reason})"
                else:
                    side = "sell"
                    entry_px = round(bar_low, 2)
                    stop_px = round(entry_px + (ATR_STOP_MULT * atr_14), 2)
                    actual_dist = max(MIN_STOP_DISTANCE, round(stop_px - entry_px, 4))
                    qty = calculate_orb_position_size(
                        equity=equity,
                        entry_price=entry_px,
                        stop_dist=actual_dist,
                        risk_pct=risk_pct,
                        max_leverage=max_leverage,
                        max_positions=TOP_N_IN_PLAY,
                        available_cash=remaining_cash,
                    )
                    if qty >= 1:
                        bias = "SHORT"
                        remaining_cash = max(0.0, remaining_cash - (qty * entry_px))
                        note = f"Rank #{rank} | RVOL {item['rvol']:.2f}x | Bearish 5m ORB"
                    else:
                        bias = "SKIP (Size 0)"
                        note = f"Rank #{rank} | RVOL {item['rvol']:.2f}x | Insufficient slot/cash budget"
        else:
            bias = "SKIP (Doji)"
            note = f"Rank #{rank} | RVOL {item['rvol']:.2f}x | 5m candle Doji (close == open)"

        actionable = bias in ("LONG", "SHORT")
        row = {
            "Ticker": sym,
            "Track": f"ZBA ORB #{rank}",
            "Price": round(bar_close, 2),
            "PM Vol": int(round(item["today_vol"])),
            "ATR": round(atr_14, 2),
            "5m OR": or_str,
            "Bias": bias,
            "VWAP Stop (Risk/sh)": f"${stop_px:.2f} (${abs(entry_px - stop_px):.2f})" if actionable and entry_px and stop_px else "-",
            "Size": f"{qty:,} sh" if actionable else "-",
            "2:1 / 3:1 Targets": "No TP (15:59 ET EoD)" if actionable else "-",
            "Notes": note,
            "Rank": rank,
            "Side": side,
            "Entry": entry_px,
            "Stop": stop_px,
            "StopDist": round(abs(entry_px - stop_px), 4) if actionable and entry_px and stop_px else 0.0,
            "Qty": qty,
            "RVOL": round(item["rvol"], 4),
            "Avg5mVol14": round(float(meta["avg_5m_vol_14"]), 2),
            "Today5mVol": int(round(item["today_vol"])),
            "ORHigh": round(bar_high, 4),
            "ORLow": round(bar_low, 4),
            "OROpen": round(bar_open, 4),
            "ORClose": round(bar_close, 4),
            "ATR14": round(atr_14, 4),
            "Actionable": actionable,
        }
        top20_rows.append(row)
        if actionable:
            actionable_rows.append(row)
        elif "Short" in bias:
            skipped_short_rows.append(row)

    return {
        "run_date": run_date.isoformat(),
        "top20_rows": top20_rows,
        "actionable_rows": actionable_rows,
        "skipped_short_rows": skipped_short_rows,
        "stats": {
            "eligible": len(eligible),
            "rvol_ge_1": len(rvol_candidates),
            "top20": len(top20_rows),
            "actionable": len(actionable_rows),
            "skipped_shorts": len(skipped_short_rows),
        },
    }


def _baseline_to_log_rows(baseline: dict, max_rows: int = 100) -> list[dict]:
    rows = []
    for sym, meta in sorted(baseline.get("eligible", {}).items())[:max_rows]:
        rows.append(
            {
                "Ticker": sym,
                "Track": "ZBA Baseline",
                "Price": round(float(meta["prev_close"]), 2),
                "PM Vol": int(round(meta["avg_5m_vol_14"])),
                "ATR": round(float(meta["atr_14"]), 2),
                "5m OR": f"Avg 5m {int(round(meta['avg_5m_vol_14'])):,}",
                "Bias": "WATCH / WAIT",
                "VWAP Stop (Risk/sh)": f"0.10*ATR ${round(ATR_STOP_MULT * meta['atr_14'], 2):.2f}",
                "Size": "-",
                "2:1 / 3:1 Targets": "No TP (15:59 ET EoD)",
                "Notes": f"14d AvgVol {int(round(meta['avg_daily_vol_14'])):,} | {meta['sample_5m_days']}d 5m baseline",
            }
        )
    return rows


def _write_json(path: str, payload: dict) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zarattini, Barbon, & Aziz (2024) 5m ORB Screener")
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd in ("premarket", "open"):
        p = sub.add_parser(cmd)
        p.add_argument("tickers", nargs="*", help="Optional explicit ticker list.")
        p.add_argument("--date", default=None, help="Run date YYYY-MM-DD in ET (default: today ET).")
        p.add_argument("--feed", choices=["iex", "sip"], default="iex", help="Alpaca bar feed.")
        p.add_argument("--spus", action="store_true", help="Restrict universe to SPUS ETF holdings.")
        p.add_argument("--json", action="store_true", dest="json_output", help="Print JSON payload to stdout.")
        if cmd == "premarket":
            p.add_argument("--output", default=DEFAULT_BASELINE_PATH, help="Baseline output JSON path.")
            p.add_argument("--include-etfs", action="store_true", help="Include ETFs/ETNs/ARCA listings when scanning full_us.")
        else:
            p.add_argument("--baseline", default=DEFAULT_BASELINE_PATH, help="Pre-market baseline JSON path.")
            p.add_argument("--output", default=DEFAULT_OPEN_PATH, help="Open scan output JSON path.")
            p.add_argument("--equity", type=float, default=None, help="Optional equity override.")
            p.add_argument("--risk-pct", type=float, default=DEFAULT_RISK_PCT, help="Risk pct per trade (default: 1.0).")
            p.add_argument("--max-leverage", type=float, default=DEFAULT_MAX_LEVERAGE, help="Max gross leverage cap (default: 1.0).")
            p.add_argument("--allow-short", action="store_true", help="Enable short signals on bearish 5m ORB candles.")

    args = parser.parse_args(argv)
    run_date = date.fromisoformat(args.date) if args.date else datetime.now(ET_TZ).date()
    feed = DataFeed.SIP if args.feed == "sip" else DataFeed.IEX

    trading_client, data_client, _news_client = get_clients()

    if args.command == "premarket":
        custom_symbols = [t.upper() for t in args.tickers] if args.tickers else None
        symbols = resolve_scan_symbols(
            trading_client,
            custom_symbols,
            spus_only=args.spus,
            exclude_etfs=not args.include_etfs,
        )
        baseline = build_premarket_baseline(data_client=data_client, symbols=symbols, run_date=run_date, feed=feed)
        baseline["log_rows"] = _baseline_to_log_rows(baseline)
        _write_json(args.output, baseline)
        if args.json_output:
            print(json.dumps(baseline))
        else:
            print(
                f"ZBA Pre-Market Baseline ({run_date}): {baseline['stats']['with_5m_baseline']} eligible symbols "
                f"(saved to {args.output})"
            )
        return 0

    if not os.path.exists(args.baseline):
        print(f"Error: pre-market baseline file not found at {args.baseline}. Run `premarket` first.", file=sys.stderr)
        return 1

    with open(args.baseline, "r", encoding="utf-8") as fh:
        baseline = json.load(fh)

    if baseline.get("run_date") != run_date.isoformat():
        print(
            f"Error: stale baseline run_date={baseline.get('run_date')!r}, expected {run_date.isoformat()!r}. Re-run `premarket`.",
            file=sys.stderr,
        )
        return 1

    equity, _bp = get_account_equity_and_bp(trading_client, args.equity)
    result = scan_opening_range(
        trading_client=trading_client,
        data_client=data_client,
        baseline=baseline,
        run_date=run_date,
        feed=feed,
        equity=equity,
        risk_pct=args.risk_pct,
        max_leverage=args.max_leverage,
        allow_short=args.allow_short,
    )
    _write_json(args.output, result)
    if args.json_output:
        print(json.dumps(result))
    else:
        print(
            f"ZBA 09:35 ET Scan ({run_date}): top20={result['stats']['top20']} "
            f"actionable={result['stats']['actionable']} skipped_shorts={result['stats']['skipped_shorts']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
