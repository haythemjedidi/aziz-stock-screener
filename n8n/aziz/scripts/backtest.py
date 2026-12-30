#!/usr/bin/env python3
"""
Historical Two-Pass Pipeline Backtester for the Andrew Aziz Screener.

Reconstructs 08:45 ET pre-market scans, optional DeepSeek catalyst filtering,
09:35 ET opening-range checks, and 09:36-16:00 ET bracket order simulations
point-in-time using Alpaca historical bars and bounded Alpaca news.

Example Commands (load n8n/.env first when running on host):
    set -a && source n8n/.env && set +a

    # Fast smoke test on specific tickers
    python3 scripts/backtest.py NVDA AAPL --start 2026-11-01 --end 2026-11-30

    # Fast SPUS ETF universe test (~110 Halal S&P 500 equities)
    python3 scripts/backtest.py --spus --start 2026-11-01 --end 2026-11-30

    # Full US market (defaults: --feed sip, --no-spus, --no-allow-short, --no-use-ai)
    python3 scripts/backtest.py --start 2026-11-01 --end 2026-11-30

    # Free IEX feed, shorts enabled, no $10-$100 filter, non-compounding sizing
    python3 scripts/backtest.py --spus --feed iex --allow-short --no-price-filter --no-compound --equity 50000 --risk-pct 1.0 --rr 2.0 --start 2026-11-01 --end 2026-11-30

    # With DeepSeek AI catalyst filtering (requires DEEPSEEK_API_KEY)
    DEEPSEEK_API_KEY="your_key" python3 scripts/backtest.py --spus --use-ai --deepseek-model deepseek-chat --start 2026-12-01 --end 2026-12-18

    # Export CSV, isolated SQLite DB, and custom verbose .log file
    python3 scripts/backtest.py --spus --start 2026-12-01 --end 2026-12-18 --csv n8n/logs/backtest.csv --db /tmp/backtest_logs.db --log-file n8n/logs/spus_test.log -v

    # Quiet JSON output without writing a .log file
    python3 scripts/backtest.py NVDA --start 2026-12-01 --end 2026-12-18 --json --quiet --no-log-file

    # Inside the n8n Docker container
    docker exec n8n python3 /workspace/aziz-stock-screener/scripts/backtest.py --spus --start 2026-11-01 --end 2026-11-30
"""

import argparse
from bisect import bisect_left
import csv
import json
import logging
import math
import os
import sys
import urllib.request
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.requests import NewsRequest, StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

if __package__:
    from .log_run import handle_event, parse_ai_decisions
    from .orb_screener import (
        ATR_STOP_MULT,
        DEFAULT_MAX_LEVERAGE,
        LOOKBACK_DAYS,
        MIN_ATR_ZBA,
        MIN_AVG_DAILY_VOL_ZBA,
        MIN_PRICE_ZBA,
        MIN_RVOL,
        TOP_N_IN_PLAY,
        calculate_orb_position_size,
    )
    from .place_order import MIN_STOP_DISTANCE as ORDER_MIN_STOP_DISTANCE
    from .scan_gappers import (
        DEFAULT_RISK_PCT,
        MAX_PRICE,
        MIN_3D_MOVE_PCT,
        MIN_ATR,
        MIN_AVG_DAILY_VOL,
        MIN_GAP_PCT,
        MIN_PREMARKET_VOL,
        MIN_PRICE,
        MIN_RECENT_RVOL,
        STOP_BUFFER,
        calculate_daily_metrics,
        calculate_trade_plan,
        format_dataframe_table,
        get_clients,
        resolve_scan_symbols,
    )
else:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from scripts.log_run import handle_event, parse_ai_decisions
    from scripts.orb_screener import (
        ATR_STOP_MULT,
        DEFAULT_MAX_LEVERAGE,
        LOOKBACK_DAYS,
        MIN_ATR_ZBA,
        MIN_AVG_DAILY_VOL_ZBA,
        MIN_PRICE_ZBA,
        MIN_RVOL,
        TOP_N_IN_PLAY,
        calculate_orb_position_size,
    )
    from scripts.place_order import MIN_STOP_DISTANCE as ORDER_MIN_STOP_DISTANCE
    from scripts.scan_gappers import (
        DEFAULT_RISK_PCT,
        MAX_PRICE,
        MIN_3D_MOVE_PCT,
        MIN_ATR,
        MIN_AVG_DAILY_VOL,
        MIN_GAP_PCT,
        MIN_PREMARKET_VOL,
        MIN_PRICE,
        MIN_RECENT_RVOL,
        STOP_BUFFER,
        calculate_daily_metrics,
        calculate_trade_plan,
        format_dataframe_table,
        get_clients,
        resolve_scan_symbols,
    )

ET_TZ = ZoneInfo("America/New_York")
BARS_BATCH_SIZE = 200
logger = logging.getLogger("backtest")


def default_log_path(now: datetime | None = None) -> str:
    """Returns default `.log` file path in `/workspace/logs/aziz` (Docker) or `n8n/aziz/logs`."""
    stamp = (now or datetime.now(ET_TZ)).strftime("%Y%m%d_%H%M%S")
    filename = f"backtest_{stamp}.log"
    for docker_dir in ("/workspace/logs/aziz", "/workspace/logs"):
        if os.path.isdir(docker_dir) and os.access(docker_dir, os.W_OK):
            return os.path.join(docker_dir, filename)
    pipeline_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(pipeline_dir, "logs", filename)


def configure_logging(
    log_file: str | None = None,
    verbose: bool = False,
    quiet: bool = False,
) -> tuple[logging.Logger, str | None]:
    """Configures live stderr logging and optional DEBUG-level `.log` file output."""
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    console_level = logging.WARNING if quiet else (logging.DEBUG if verbose else logging.INFO)
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(console_level)
    console_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    )
    logger.addHandler(console_handler)

    resolved_path: str | None = None
    if log_file:
        try:
            parent = os.path.dirname(os.path.abspath(log_file))
            if parent:
                os.makedirs(parent, exist_ok=True)
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(
                logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
            )
            logger.addHandler(file_handler)
            resolved_path = log_file
        except OSError as exc:
            logger.warning("Could not open log file %s (%s); logging to stderr only.", log_file, exc)

    return logger, resolved_path


def _ensure_et_index(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    idx = df.index
    if idx.tzinfo is None:
        df = df.copy()
        df.index = idx.tz_localize(ET_TZ)
    else:
        df = df.copy()
        df.index = idx.tz_convert(ET_TZ)
    return df


def fetch_bars_batched(
    data_client,
    symbols: list[str],
    timeframe: TimeFrame,
    start: datetime,
    end: datetime,
    feed,
    batch_size: int = BARS_BATCH_SIZE,
) -> pd.DataFrame:
    """Fetches historical bars in URL-safe symbol batches and returns a combined DataFrame."""
    if not symbols:
        return pd.DataFrame()
    dfs = []
    total_batches = (len(symbols) + batch_size - 1) // batch_size
    tf_label = getattr(timeframe, "value", str(timeframe))
    for i in range(0, len(symbols), batch_size):
        batch = symbols[i : i + batch_size]
        batch_num = (i // batch_size) + 1
        try:
            df_batch = data_client.get_stock_bars(
                StockBarsRequest(
                    symbol_or_symbols=batch,
                    timeframe=timeframe,
                    start=start,
                    end=end,
                    feed=feed,
                    adjustment=Adjustment.SPLIT,
                )
            ).df
            if not df_batch.empty:
                dfs.append(df_batch)
            if total_batches > 1 and (batch_num == 1 or batch_num % 5 == 0 or batch_num == total_batches):
                logger.info("Fetching %s bars: batch %d/%d (%d symbols)", tf_label, batch_num, total_batches, len(batch))
            else:
                logger.debug("Fetched %s bars: batch %d/%d (%d rows)", tf_label, batch_num, total_batches, len(df_batch))
        except Exception as exc:
            logger.warning("Backtest bars batch %d/%d failed: %s", batch_num, total_batches, exc)
    return pd.concat(dfs) if dfs else pd.DataFrame()


def get_trading_days(data_client, start_date: date, end_date: date, feed) -> list[date]:
    """Determines historical US trading dates from SPY daily bars."""
    start_dt = datetime.combine(start_date, time(0, 0), tzinfo=ET_TZ)
    end_dt = datetime.combine(end_date, time(23, 59), tzinfo=ET_TZ)
    spy_df = fetch_bars_batched(data_client, ["SPY"], TimeFrame.Day, start_dt, end_dt, feed)
    if spy_df.empty or "SPY" not in spy_df.index.get_level_values(0):
        return []
    spy_days = _ensure_et_index(spy_df.loc["SPY"].sort_index())
    return sorted({ts.date() for ts in spy_days.index if start_date <= ts.date() <= end_date})


def evaluate_candidates_at_time(
    trade_date: date,
    as_of_time: time,
    daily_metrics_map: dict[str, dict],
    prev_close_map: dict[str, float],
    minute_bars_df: pd.DataFrame,
    max_dollar_risk: float,
    buying_power: float,
    allow_short: bool = False,
    enforce_price_filter: bool = True,
) -> list[dict]:
    """Evaluates candidates strictly using 1-minute bars up to `as_of_time` on `trade_date`."""
    cutoff_et = datetime.combine(trade_date, as_of_time, tzinfo=ET_TZ)
    is_post_open = as_of_time >= time(9, 35)
    has_min_symbols = (
        not minute_bars_df.empty and isinstance(minute_bars_df.index, pd.MultiIndex)
    )
    available_min_syms = (
        set(minute_bars_df.index.get_level_values(0)) if has_min_symbols else set()
    )

    rows: list[dict] = []
    for sym, metrics in daily_metrics_map.items():
        prev_close = float(prev_close_map.get(sym, 0.0) or 0.0)
        if prev_close <= 0:
            continue

        atr_14 = float(metrics.get("atr", 0.0))
        avg_vol = float(metrics.get("avg_vol", 0.0))
        move_3d = float(metrics.get("move_3d_pct", 0.0))
        prev_rvol = float(metrics.get("prev_rvol", 0.0))

        pm_vol = 0
        or_5m_str = "Pre-Open"
        or_high = 0.0
        or_low = 0.0
        or_range = 0.0
        today_move_used = 0.0
        price = prev_close
        vwap = prev_close
        gap_ref = prev_close

        if sym in available_min_syms:
            sym_min = _ensure_et_index(minute_bars_df.loc[sym].sort_index())
            sym_min = sym_min[(sym_min.index.date == trade_date) & (sym_min.index <= cutoff_et)]
            if not sym_min.empty:
                price = round(float(sym_min["close"].iloc[-1]), 2)
                total_vol = float(sym_min["volume"].sum())
                if total_vol > 0:
                    tp = (sym_min["high"] + sym_min["low"] + sym_min["close"]) / 3.0
                    vwap = round(float((tp * sym_min["volume"]).sum() / total_vol), 2)
                else:
                    vwap = price

                pm_end = "09:29" if is_post_open else as_of_time.strftime("%H:%M")
                pm_slice = sym_min.between_time("04:00", pm_end)
                pm_vol = int(pm_slice["volume"].sum()) if not pm_slice.empty else 0

                if is_post_open:
                    reg_slice = sym_min.between_time("09:30", as_of_time.strftime("%H:%M"))
                    if not reg_slice.empty:
                        gap_ref = float(reg_slice["open"].iloc[0])
                        today_move_used = float(reg_slice["high"].max() - reg_slice["low"].min())
                    else:
                        gap_ref = price

                    or_slice = sym_min.between_time("09:30", "09:34")
                    if not or_slice.empty:
                        or_high = float(or_slice["high"].max())
                        or_low = float(or_slice["low"].min())
                        or_range = or_high - or_low
                        or_5m_str = f"{or_low:.2f}-{or_high:.2f}"
                else:
                    gap_ref = price

        gap_pct = round(((gap_ref - prev_close) / prev_close) * 100.0, 2)
        qualifies_day1 = abs(gap_pct) >= MIN_GAP_PCT and pm_vol >= MIN_PREMARKET_VOL
        qualifies_day23 = abs(move_3d) >= MIN_3D_MOVE_PCT and prev_rvol >= MIN_RECENT_RVOL

        reasons = []
        if enforce_price_filter and not (MIN_PRICE <= price <= MAX_PRICE):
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
                "Price": round(price, 2),
                "Gap %": gap_pct,
                "3D Move %": round(move_3d, 2),
                "PM Vol": pm_vol,
                "ATR": round(atr_14, 2),
                "VWAP": round(vwap, 2),
                "vs VWAP": vwap_pos,
                "5m OR": or_5m_str,
                "Bias": bias,
                "VWAP Stop (Risk/sh)": stop_str,
                "Size": size_str,
                "2:1 / 3:1 Targets": targets_str,
                "Notes": "; ".join(reasons) if reasons else "In Play",
                "_or_high": round(or_high, 2),
                "_or_low": round(or_low, 2),
                "_atr": round(atr_14, 4),
                "_directional_driver": round(directional_driver, 4),
            }
        )

    rows.sort(key=lambda r: max(abs(r["Gap %"]), abs(r["3D Move %"])), reverse=True)
    return rows


def simulate_bracket_trade(
    intraday_bars_df: pd.DataFrame,
    ticker: str,
    side: str,
    ref_entry: float,
    vwap: float,
    equity: float,
    risk_pct: float,
    rr: float,
    buying_power: float,
) -> dict:
    """Simulates a LIMIT bracket order across 09:36-16:00 ET 1-minute bars."""
    is_long = side in ("long", "buy")
    ref_entry = round(float(ref_entry), 2)
    stop_price = round(float(vwap) - STOP_BUFFER, 2) if is_long else round(float(vwap) + STOP_BUFFER, 2)

    base = {
        "ticker": ticker,
        "side": "long" if is_long else "short",
        "entry_price": ref_entry,
        "stop_price": stop_price,
        "target_price": None,
        "qty": 0,
        "exit_price": None,
        "status": "invalid",
        "pnl": 0.0,
        "r_multiple": 0.0,
        "fill_time": None,
        "exit_time": None,
    }

    if is_long and stop_price >= ref_entry:
        return base
    if not is_long and stop_price <= ref_entry:
        return base

    stop_dist = round(abs(ref_entry - stop_price), 2)
    if stop_dist < ORDER_MIN_STOP_DISTANCE:
        return base

    target_price = (
        round(ref_entry + (rr * stop_dist), 2)
        if is_long
        else round(max(0.01, ref_entry - (rr * stop_dist)), 2)
    )
    max_dollar_risk = equity * (risk_pct / 100.0)
    shares_by_risk = math.floor(max_dollar_risk / stop_dist)
    max_shares_by_bp = math.floor(buying_power / ref_entry) if ref_entry > 0 else 0
    qty = max(0, min(shares_by_risk, max_shares_by_bp))
    base["target_price"] = target_price
    base["qty"] = qty
    if qty <= 0:
        return base

    bars = _ensure_et_index(intraday_bars_df.sort_index()) if not intraday_bars_df.empty else intraday_bars_df
    if not bars.empty:
        bars = bars.between_time("09:36", "15:59")
    if bars.empty:
        base["status"] = "no_fill"
        return base

    filled = False
    fill_time = None
    exit_price = None
    exit_time = None
    status = "no_fill"

    for ts, bar in bars.iterrows():
        low = float(bar["low"])
        high = float(bar["high"])
        if not filled:
            if (is_long and low <= ref_entry) or (not is_long and high >= ref_entry):
                filled = True
                fill_time = ts.isoformat()
            else:
                continue

        hit_stop = (low <= stop_price) if is_long else (high >= stop_price)
        hit_target = (high >= target_price) if is_long else (low <= target_price)
        if hit_stop:
            exit_price = stop_price
            exit_time = ts.isoformat()
            status = "loss"
            break
        if hit_target:
            exit_price = target_price
            exit_time = ts.isoformat()
            status = "win"
            break

    if not filled:
        base["status"] = "no_fill"
        return base

    if exit_price is None:
        last_ts = bars.index[-1]
        exit_price = round(float(bars["close"].iloc[-1]), 2)
        exit_time = last_ts.isoformat()
        status = "eod_close"

    pnl = round(
        ((exit_price - ref_entry) * qty) if is_long else ((ref_entry - exit_price) * qty),
        2,
    )
    risk_dollars = qty * stop_dist
    r_mult = round(pnl / risk_dollars, 2) if risk_dollars > 0 else 0.0

    base.update(
        {
            "exit_price": exit_price,
            "status": status,
            "pnl": pnl,
            "r_multiple": r_mult,
            "fill_time": fill_time,
            "exit_time": exit_time,
        }
    )
    return base


def compute_aziz_stop(
    entry_price: float,
    vwap_at_entry: float,
    or_high: float,
    or_low: float,
    atr_14: float,
    is_long: bool,
) -> tuple[float, float] | None:
    """Computes structural stop with minimum floor and 2R <= ATR realism check."""
    entry_price = round(float(entry_price), 2)
    if is_long:
        struct_stop = round(min(float(vwap_at_entry), float(or_low)) - STOP_BUFFER, 2)
        raw_dist = entry_price - struct_stop
    else:
        struct_stop = round(max(float(vwap_at_entry), float(or_high)) + STOP_BUFFER, 2)
        raw_dist = struct_stop - entry_price

    min_stop_floor = round(max(0.20, 0.003 * entry_price, 0.15 * float(atr_14)), 2)
    if raw_dist < min_stop_floor:
        stop_price = (
            round(entry_price - min_stop_floor, 2)
            if is_long
            else round(entry_price + min_stop_floor, 2)
        )
    else:
        stop_price = struct_stop

    stop_dist = round((entry_price - stop_price) if is_long else (stop_price - entry_price), 2)
    if stop_dist <= 0:
        return None
    if atr_14 > 0 and (2.0 * stop_dist) > float(atr_14):
        return None
    return stop_price, stop_dist


def simulate_aziz_scaleout(
    post_entry_bars: pd.DataFrame,
    ticker: str,
    side: str,
    entry_price: float,
    entry_time: datetime,
    stop_price: float,
    stop_dist: float,
    qty: int,
    rr: float = 2.0,
) -> dict:
    """Simulates 50%/25%/25% scale-out exits with break-even stop protection after T1."""
    is_long = side in ("long", "buy")
    entry_price = round(float(entry_price), 2)
    stop_price = round(float(stop_price), 2)
    stop_dist = round(float(stop_dist), 2)

    if is_long:
        t1_price = round(entry_price + stop_dist, 2)
        t2_price = round(entry_price + (rr * stop_dist), 2)
        t3_price = round(entry_price + ((rr + 1.0) * stop_dist), 2)
    else:
        t1_price = round(max(0.01, entry_price - stop_dist), 2)
        t2_price = round(max(0.01, entry_price - (rr * stop_dist)), 2)
        t3_price = round(max(0.01, entry_price - ((rr + 1.0) * stop_dist)), 2)

    q1 = 1 if qty == 1 else qty // 2
    q2 = qty // 4
    q3 = qty - q1 - q2
    open_q1, open_q2, open_q3 = q1, q2, q3

    bars = _ensure_et_index(post_entry_bars.sort_index()) if not post_entry_bars.empty else post_entry_bars
    if not bars.empty:
        bars = bars[bars.index > entry_time].between_time("09:36", "15:59")

    current_stop = stop_price
    t1_filled = False
    eod_closed = False
    realized_legs: list[tuple[int, float]] = []
    exit_time = None

    for ts, bar in bars.iterrows():
        low = float(bar["low"])
        high = float(bar["high"])
        hit_stop = (low <= current_stop) if is_long else (high >= current_stop)
        if hit_stop:
            rem = open_q1 + open_q2 + open_q3
            if rem > 0:
                realized_legs.append((rem, current_stop))
                open_q1 = open_q2 = open_q3 = 0
                exit_time = ts.isoformat()
            break

        if open_q1 > 0 and ((high >= t1_price) if is_long else (low <= t1_price)):
            realized_legs.append((open_q1, t1_price))
            open_q1 = 0
            t1_filled = True
            exit_time = ts.isoformat()
        if open_q2 > 0 and ((high >= t2_price) if is_long else (low <= t2_price)):
            realized_legs.append((open_q2, t2_price))
            open_q2 = 0
            exit_time = ts.isoformat()
        if open_q3 > 0 and ((high >= t3_price) if is_long else (low <= t3_price)):
            realized_legs.append((open_q3, t3_price))
            open_q3 = 0
            exit_time = ts.isoformat()

        if open_q1 == 0 and open_q2 == 0 and open_q3 == 0:
            break
        if t1_filled:
            current_stop = entry_price

    rem = open_q1 + open_q2 + open_q3
    if rem > 0 and not bars.empty:
        eod_px = round(float(bars["close"].iloc[-1]), 2)
        realized_legs.append((rem, eod_px))
        exit_time = bars.index[-1].isoformat()
        eod_closed = True

    pnl = round(
        sum((((px - entry_price) if is_long else (entry_price - px)) * q) for q, px in realized_legs),
        2,
    )
    closed_qty = sum(q for q, _ in realized_legs)
    avg_exit = round(sum(q * px for q, px in realized_legs) / closed_qty, 2) if closed_qty > 0 else None
    risk_dollars = qty * stop_dist
    r_mult = round(pnl / risk_dollars, 2) if risk_dollars > 0 else 0.0
    status = "eod_close" if eod_closed else ("win" if pnl > 0 else "loss")

    return {
        "ticker": ticker,
        "side": "long" if is_long else "short",
        "strategy": "aziz",
        "entry_price": entry_price,
        "stop_price": stop_price,
        "target_price": t2_price,
        "t1_price": t1_price,
        "t2_price": t2_price,
        "t3_price": t3_price,
        "qty": qty,
        "exit_price": avg_exit,
        "status": status,
        "pnl": pnl,
        "r_multiple": r_mult,
        "fill_time": entry_time.isoformat(),
        "exit_time": exit_time,
    }


def find_and_simulate_aziz_trade(
    open_rows: list[dict],
    day_min_bars: pd.DataFrame,
    trade_date: date,
    equity: float,
    risk_pct: float,
    rr: float,
    buying_power: float,
    allow_short: bool = False,
) -> dict | None:
    """Finds the first 5m ORB + VWAP confirmation in 09:36-11:30 ET and simulates exits."""
    if day_min_bars.empty or not isinstance(day_min_bars.index, pd.MultiIndex):
        return None
    available_syms = set(day_min_bars.index.get_level_values(0))
    eod_cutoff = datetime.combine(trade_date, time(15, 59), tzinfo=ET_TZ)
    max_dollar_risk = equity * (risk_pct / 100.0)

    candidates: list[dict] = []
    all_window_times: set[datetime] = set()

    for row in open_rows:
        bias = row.get("Bias", "")
        if bias in ("FILTERED OUT", "SKIP (ATR Exhausted)") or row.get("Notes") != "In Play":
            continue
        or_high = float(row.get("_or_high", 0.0) or 0.0)
        or_low = float(row.get("_or_low", 0.0) or 0.0)
        if not (or_high >= or_low > 0.0):
            continue

        driver = float(row.get("_directional_driver", 0.0) or 0.0)
        if (bias == "EXTREME REVERSAL SHORT" or driver < 0) and allow_short:
            side = "short"
        elif driver > 0 and bias != "EXTREME REVERSAL SHORT":
            side = "long"
        else:
            continue

        sym = row["Ticker"]
        if sym not in available_syms:
            continue
        sym_bars = _ensure_et_index(day_min_bars.loc[sym].sort_index())
        sym_bars = sym_bars[sym_bars.index.date == trade_date].between_time("04:00", "15:59")
        if sym_bars.empty:
            continue

        tp = (sym_bars["high"] + sym_bars["low"] + sym_bars["close"]) / 3.0
        cum_vol = sym_bars["volume"].astype(float).cumsum()
        cum_pv = (tp * sym_bars["volume"].astype(float)).cumsum()
        vwap_series = cum_pv.divide(cum_vol).where(cum_vol > 0, sym_bars["close"]).round(2)

        window_bars = sym_bars.between_time("09:36", "11:30")
        if window_bars.empty:
            continue

        all_window_times.update(window_bars.index.tolist())
        candidates.append(
            {
                "row": row,
                "ticker": sym,
                "side": side,
                "is_long": side == "long",
                "or_high": or_high,
                "or_low": or_low,
                "atr_14": float(row.get("_atr", row.get("ATR", 0.0)) or 0.0),
                "sym_bars": sym_bars,
                "window_bars": window_bars,
                "vwap_series": vwap_series,
            }
        )

    for ts in sorted(all_window_times):
        for cand in candidates:
            if ts not in cand["window_bars"].index:
                continue
            bar = cand["window_bars"].loc[ts]
            if isinstance(bar, pd.DataFrame):
                bar = bar.iloc[-1]
            if float(bar["volume"]) <= 0:
                continue
            close_px = round(float(bar["close"]), 2)
            vwap_val = cand["vwap_series"].loc[ts]
            if isinstance(vwap_val, pd.Series):
                vwap_val = vwap_val.iloc[-1]
            vwap_px = round(float(vwap_val), 2)

            if cand["is_long"]:
                confirmed = close_px >= round(cand["or_high"] + 0.01, 2) and close_px > vwap_px
            else:
                confirmed = close_px <= round(cand["or_low"] - 0.01, 2) and close_px < vwap_px
            if not confirmed:
                continue

            stop_res = compute_aziz_stop(
                entry_price=close_px,
                vwap_at_entry=vwap_px,
                or_high=cand["or_high"],
                or_low=cand["or_low"],
                atr_14=cand["atr_14"],
                is_long=cand["is_long"],
            )
            if stop_res is None:
                continue
            stop_price, stop_dist = stop_res

            shares_by_risk = math.floor(max_dollar_risk / stop_dist)
            max_shares_by_bp = math.floor(buying_power / close_px) if close_px > 0 else 0
            qty = max(0, min(shares_by_risk, max_shares_by_bp))
            if qty <= 0:
                continue

            post_bars = cand["sym_bars"][
                (cand["sym_bars"].index > ts) & (cand["sym_bars"].index <= eod_cutoff)
            ]
            if post_bars.empty:
                continue

            sim = simulate_aziz_scaleout(
                post_entry_bars=post_bars,
                ticker=cand["ticker"],
                side=cand["side"],
                entry_price=close_px,
                entry_time=ts,
                stop_price=stop_price,
                stop_dist=stop_dist,
                qty=qty,
                rr=rr,
            )
            sim["date"] = trade_date.isoformat()
            sim["track"] = cand["row"]["Track"]
            sim["bias"] = cand["row"]["Bias"]
            return sim

    return None


def compute_portfolio_metrics(trades: list[dict], starting_equity: float) -> dict:
    """Computes detailed summary performance metrics over filled trades."""
    signals = len(trades)
    filled = [t for t in trades if t.get("status") in ("win", "loss", "eod_close")]
    no_fills = sum(1 for t in trades if t.get("status") == "no_fill")
    invalid_orders = sum(1 for t in trades if t.get("status") == "invalid")

    equity = float(starting_equity)
    peak = equity
    max_dd_pct = 0.0
    wins = 0
    losses = 0
    breakevens = 0
    win_pnls: list[float] = []
    loss_pnls: list[float] = []
    all_pnls: list[float] = []
    r_values: list[float] = []
    trade_ret_pcts: list[float] = []
    long_wins = 0
    long_count = 0
    short_wins = 0
    short_count = 0
    cur_win_streak = 0
    max_win_streak = 0
    cur_loss_streak = 0
    max_loss_streak = 0

    for t in filled:
        pnl = float(t.get("pnl", 0.0))
        r_values.append(float(t.get("r_multiple", 0.0)))
        all_pnls.append(pnl)
        equity += pnl
        if equity > peak:
            peak = equity
        if peak > 0:
            dd = ((peak - equity) / peak) * 100.0
            if dd > max_dd_pct:
                max_dd_pct = dd

        entry_px = float(t.get("entry_price") or 0.0)
        qty_val = float(t.get("qty") or 0.0)
        if entry_px > 0 and qty_val > 0:
            trade_ret_pcts.append((pnl / (entry_px * qty_val)) * 100.0)

        side_str = str(t.get("side") or "").lower()
        if side_str == "long":
            long_count += 1
            if pnl > 0:
                long_wins += 1
        elif side_str == "short":
            short_count += 1
            if pnl > 0:
                short_wins += 1

        if pnl > 0:
            wins += 1
            win_pnls.append(pnl)
            cur_win_streak += 1
            cur_loss_streak = 0
            max_win_streak = max(max_win_streak, cur_win_streak)
        elif pnl < 0:
            losses += 1
            loss_pnls.append(pnl)
            cur_loss_streak += 1
            cur_win_streak = 0
            max_loss_streak = max(max_loss_streak, cur_loss_streak)
        else:
            breakevens += 1
            cur_win_streak = 0
            cur_loss_streak = 0

    trade_count = len(filled)
    gross_profit = sum(win_pnls)
    gross_loss = abs(sum(loss_pnls))
    win_rate_pct = round((wins / trade_count) * 100.0, 2) if trade_count > 0 else 0.0
    avg_r = round(sum(r_values) / trade_count, 2) if trade_count > 0 else 0.0
    if gross_loss > 0:
        profit_factor = round(gross_profit / gross_loss, 2)
    elif gross_profit > 0:
        profit_factor = None
    else:
        profit_factor = 0.0

    avg_win_pnl = round(sum(win_pnls) / len(win_pnls), 2) if win_pnls else 0.0
    avg_loss_pnl = round(sum(loss_pnls) / len(loss_pnls), 2) if loss_pnls else 0.0
    payoff_ratio = round(avg_win_pnl / abs(avg_loss_pnl), 2) if avg_loss_pnl < 0 else None
    expectancy_pnl = round(sum(all_pnls) / trade_count, 2) if trade_count > 0 else 0.0
    largest_win_pnl = round(max(win_pnls), 2) if win_pnls else 0.0
    largest_loss_pnl = round(min(loss_pnls), 2) if loss_pnls else 0.0

    mean_trade_return_pct = (
        round(sum(trade_ret_pcts) / len(trade_ret_pcts), 4) if trade_ret_pcts else 0.0
    )
    trade_sharpe = 0.0
    if len(trade_ret_pcts) >= 2:
        mean_tr = sum(trade_ret_pcts) / len(trade_ret_pcts)
        var_tr = sum((x - mean_tr) ** 2 for x in trade_ret_pcts) / (len(trade_ret_pcts) - 1)
        std_tr = math.sqrt(var_tr)
        if std_tr > 0:
            trade_sharpe = round(mean_tr / std_tr, 2)

    total_return_pct = (
        round(((equity - starting_equity) / starting_equity) * 100.0, 2)
        if starting_equity > 0
        else 0.0
    )
    long_win_rate_pct = round((long_wins / long_count) * 100.0, 2) if long_count > 0 else 0.0
    short_win_rate_pct = round((short_wins / short_count) * 100.0, 2) if short_count > 0 else 0.0
    exposed_days = len({str(t["date"]) for t in filled if t.get("date")})

    return {
        "starting_equity": round(starting_equity, 2),
        "ending_equity": round(equity, 2),
        "total_return_pct": total_return_pct,
        "annualized_return_pct": 0.0,
        "signals": signals,
        "trades": trade_count,
        "wins": wins,
        "losses": losses,
        "breakevens": breakevens,
        "no_fills": no_fills,
        "invalid": invalid_orders,
        "win_rate_pct": win_rate_pct,
        "avg_r": avg_r,
        "avg_win_pnl": avg_win_pnl,
        "avg_loss_pnl": avg_loss_pnl,
        "payoff_ratio": payoff_ratio,
        "expectancy_pnl": expectancy_pnl,
        "largest_win_pnl": largest_win_pnl,
        "largest_loss_pnl": largest_loss_pnl,
        "mean_trade_return_pct": mean_trade_return_pct,
        "trade_sharpe": trade_sharpe,
        "sharpe_ratio": 0.0,
        "sortino_ratio": None,
        "calmar_ratio": None,
        "profit_factor": profit_factor,
        "max_drawdown_pct": round(max_dd_pct, 2),
        "max_drawdown_duration_days": 0,
        "exposed_days": exposed_days,
        "max_win_streak": max_win_streak,
        "max_loss_streak": max_loss_streak,
        "long_trades": long_count,
        "long_win_rate_pct": long_win_rate_pct,
        "short_trades": short_count,
        "short_win_rate_pct": short_win_rate_pct,
    }


def fetch_historical_news(
    news_client,
    symbols: list[str],
    as_of_et: datetime,
    max_per_ticker: int = 2,
) -> dict[str, str]:
    """Fetches point-in-time Alpaca news headlines bounded strictly at `as_of_et`."""
    if not symbols:
        return {}
    start_et = as_of_et - timedelta(hours=72)
    headlines_by_sym: dict[str, list[str]] = {sym: [] for sym in symbols}

    try:
        req = NewsRequest(
            symbols=",".join(symbols),
            start=start_et,
            end=as_of_et,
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
        logger.warning("Historical news fetch failed: %s", exc)

    return {
        sym: (" // ".join(items) if items else "No 72h Alpaca headline")
        for sym, items in headlines_by_sym.items()
    }


def evaluate_with_deepseek(
    candidates: list[dict],
    api_key: str,
    model: str = "deepseek-chat",
) -> tuple[dict[str, tuple[str, str]], str]:
    """Runs point-in-time DeepSeek catalyst filtering without SearXNG or look-ahead knowledge."""
    tickers = [str(c.get("Ticker") or "").upper() for c in candidates if c.get("Ticker")]
    if not tickers:
        return {}, ""
    if not api_key:
        logger.warning("DEEPSEEK_API_KEY not set; skipping AI filter.")
        return {t: ("not_run", "") for t in tickers}, ""

    system_prompt = (
        "You are an Andrew Aziz Stocks in Play analyst in a historical backtest.\n"
        "1. Judge ONLY from the provided JSON fields and '72h Catalyst Headlines' — never use outside memory of future events.\n"
        "2. If a ticker shows 'No 72h Alpaca headline', do NOT discard it for missing news alone; evaluate its technical gap/3D/RVOL setup.\n"
        "3. Only discard a ticker if its headlines clearly show slow drift or non-catalyst noise.\n"
        "4. List the top 2-3 kept tickers first, then a 'Discarded:' section listing any rejected tickers."
    )
    body = json.dumps(
        {
            "model": model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(candidates, indent=2)},
            ],
        }
    ).encode("utf-8")

    try:
        req = urllib.request.Request(
            "https://api.deepseek.com/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
        ai_text = parsed["choices"][0]["message"]["content"]
        return parse_ai_decisions(ai_text, tickers), ai_text
    except Exception as exc:
        logger.warning("DeepSeek evaluation failed (%s); keeping watchlist.", exc)
        return {t: ("not_run", "") for t in tickers}, ""


def _write_trades_csv(csv_path: str, trades: list[dict]) -> None:
    parent = os.path.dirname(os.path.abspath(csv_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fieldnames = [
        "date", "ticker", "track", "bias", "side", "strategy", "ai_decision",
        "entry_price", "stop_price", "target_price", "qty",
        "exit_price", "status", "pnl", "r_multiple", "fill_time", "exit_time",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for t in trades:
            writer.writerow({k: t.get(k, "") for k in fieldnames})


def simulate_zba_orb_trade(
    intraday_bars_df: pd.DataFrame,
    ticker: str,
    side: str,
    entry_price: float,
    stop_price: float,
    qty: int,
    rank: int,
    rvol: float,
) -> dict:
    """Simulates a single ZBA 2024 5m ORB trade from 09:35 ET to 15:59 ET with no TP."""
    stop_dist = round(abs(entry_price - stop_price), 4)
    base = {
        "ticker": ticker,
        "track": f"ZBA ORB #{rank}",
        "bias": "LONG" if side == "long" else "SHORT",
        "side": side,
        "strategy": "zba2024",
        "entry_price": round(entry_price, 2),
        "stop_price": round(stop_price, 2),
        "target_price": None,
        "qty": qty,
        "exit_price": None,
        "status": "no_fill",
        "pnl": 0.0,
        "r_multiple": 0.0,
        "fill_time": None,
        "exit_time": None,
    }
    if qty <= 0 or stop_dist <= 0 or intraday_bars_df is None or intraday_bars_df.empty:
        return base

    bars = _ensure_et_index(intraday_bars_df)
    bars = bars[(bars.index.time >= time(9, 35)) & (bars.index.time <= time(15, 59))]
    if bars.empty:
        return base

    is_long = side == "long"
    filled = False
    actual_entry = entry_price

    for idx, (ts, row) in enumerate(bars.iterrows()):
        b_open = float(row["open"])
        b_high = float(row["high"])
        b_low = float(row["low"])
        if is_long and b_high >= entry_price:
            filled = True
            actual_entry = round(max(b_open, entry_price), 4)
            base["entry_price"] = round(actual_entry, 2)
            base["fill_time"] = ts.strftime("%H:%M")
            if b_low <= stop_price:
                exit_px = round(stop_price, 4)
                pnl = round((exit_px - actual_entry) * qty, 2)
                base["exit_price"] = round(exit_px, 2)
                base["exit_time"] = ts.strftime("%H:%M")
                base["status"] = "loss" if pnl < 0 else "win"
                base["pnl"] = pnl
                base["r_multiple"] = round(pnl / (stop_dist * qty), 2)
                return base
            rest_bars = bars.iloc[idx + 1 :]
            break
        if (not is_long) and b_low <= entry_price:
            filled = True
            actual_entry = round(min(b_open, entry_price), 4)
            base["entry_price"] = round(actual_entry, 2)
            base["fill_time"] = ts.strftime("%H:%M")
            if b_high >= stop_price:
                exit_px = round(stop_price, 4)
                pnl = round((actual_entry - exit_px) * qty, 2)
                base["exit_price"] = round(exit_px, 2)
                base["exit_time"] = ts.strftime("%H:%M")
                base["status"] = "loss" if pnl < 0 else "win"
                base["pnl"] = pnl
                base["r_multiple"] = round(pnl / (stop_dist * qty), 2)
                return base
            rest_bars = bars.iloc[idx + 1 :]
            break
    else:
        return base

    for ts, row in rest_bars.iterrows():
        b_open = float(row["open"])
        b_high = float(row["high"])
        b_low = float(row["low"])
        if is_long and b_low <= stop_price:
            exit_px = round(min(b_open, stop_price) if b_open < stop_price else stop_price, 4)
            pnl = round((exit_px - actual_entry) * qty, 2)
            base["exit_price"] = round(exit_px, 2)
            base["exit_time"] = ts.strftime("%H:%M")
            base["status"] = "loss" if pnl < 0 else "win"
            base["pnl"] = pnl
            base["r_multiple"] = round(pnl / (stop_dist * qty), 2)
            return base
        if (not is_long) and b_high >= stop_price:
            exit_px = round(max(b_open, stop_price) if b_open > stop_price else stop_price, 4)
            pnl = round((actual_entry - exit_px) * qty, 2)
            base["exit_price"] = round(exit_px, 2)
            base["exit_time"] = ts.strftime("%H:%M")
            base["status"] = "loss" if pnl < 0 else "win"
            base["pnl"] = pnl
            base["r_multiple"] = round(pnl / (stop_dist * qty), 2)
            return base

    last_ts = bars.index[-1]
    last_close = round(float(bars["close"].iloc[-1]), 4)
    pnl = round(((last_close - actual_entry) if is_long else (actual_entry - last_close)) * qty, 2)
    base["exit_price"] = round(last_close, 2)
    base["exit_time"] = last_ts.strftime("%H:%M")
    base["status"] = "eod_close"
    base["pnl"] = pnl
    base["r_multiple"] = round(pnl / (stop_dist * qty), 2)
    return base


def build_daily_equity_curve(
    trades: list[dict], trading_days: list[date], starting_equity: float
) -> list[dict]:
    """Builds a daily mark-to-settlement equity curve aligned to `trading_days`."""
    daily_pnl: dict[str, float] = {}
    for t in trades:
        if t.get("status") in ("win", "loss", "eod_close") and t.get("date"):
            d_key = str(t["date"])
            daily_pnl[d_key] = daily_pnl.get(d_key, 0.0) + float(t.get("pnl", 0.0))

    eq = float(starting_equity)
    curve = []
    for td in trading_days:
        d_key = td.isoformat()
        eq += daily_pnl.get(d_key, 0.0)
        curve.append({"date": d_key, "equity": round(eq, 2)})
    return curve


def compute_curve_metrics(
    equity_curve: list[dict], starting_equity: float, periods_per_year: int = 252
) -> dict:
    """Computes annualized return, Sharpe, Sortino, Calmar, and max drawdown from a daily curve."""
    n_days = len(equity_curve)
    if n_days == 0 or starting_equity <= 0:
        return {
            "ending_equity": round(float(starting_equity), 2),
            "total_return_pct": 0.0,
            "annualized_return_pct": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": None,
            "calmar_ratio": None,
            "max_drawdown_pct": 0.0,
            "max_drawdown_duration_days": 0,
        }

    prev_eq = float(starting_equity)
    peak = float(starting_equity)
    max_dd_pct = 0.0
    cur_underwater = 0
    max_underwater = 0
    daily_rets: list[float] = []

    for row in equity_curve:
        cur_eq = float(row["equity"])
        daily_rets.append((cur_eq / prev_eq - 1.0) if prev_eq > 0 else 0.0)
        prev_eq = cur_eq
        if cur_eq >= peak:
            peak = cur_eq
            cur_underwater = 0
        else:
            dd = ((peak - cur_eq) / peak) * 100.0 if peak > 0 else 0.0
            if dd > max_dd_pct:
                max_dd_pct = dd
            cur_underwater += 1
            if cur_underwater > max_underwater:
                max_underwater = cur_underwater

    total_ret_pct = round(((prev_eq - starting_equity) / starting_equity) * 100.0, 2)
    ann_factor = float(periods_per_year)
    if n_days > 0 and prev_eq > 0:
        ann_ret_pct = round((((prev_eq / starting_equity) ** (ann_factor / n_days)) - 1.0) * 100.0, 2)
    else:
        ann_ret_pct = 0.0

    sharpe_ratio = 0.0
    sortino_ratio = None
    if len(daily_rets) >= 2:
        mean_r = sum(daily_rets) / len(daily_rets)
        var_r = sum((r - mean_r) ** 2 for r in daily_rets) / (len(daily_rets) - 1)
        std_r = math.sqrt(var_r)
        if std_r > 0:
            sharpe_ratio = round((mean_r / std_r) * math.sqrt(ann_factor), 2)
        downside_sq = [min(r, 0.0) ** 2 for r in daily_rets]
        downside_dev = math.sqrt(sum(downside_sq) / len(downside_sq))
        if downside_dev > 0:
            sortino_ratio = round((mean_r / downside_dev) * math.sqrt(ann_factor), 2)

    calmar_ratio = round(ann_ret_pct / max_dd_pct, 2) if max_dd_pct > 0 else None
    return {
        "ending_equity": round(prev_eq, 2),
        "total_return_pct": total_ret_pct,
        "annualized_return_pct": ann_ret_pct,
        "sharpe_ratio": sharpe_ratio,
        "sortino_ratio": sortino_ratio,
        "calmar_ratio": calmar_ratio,
        "max_drawdown_pct": round(max_dd_pct, 2),
        "max_drawdown_duration_days": max_underwater,
    }


def compute_spy_benchmark(
    data_client,
    trading_days: list[date],
    feed,
    starting_equity: float,
    strategy_return_pct: float,
    daily_by_sym: dict[str, pd.DataFrame] | None = None,
) -> dict | None:
    """Computes SPY Buy-and-Hold curve and return/ratio metrics over `trading_days`."""
    if not trading_days or starting_equity <= 0:
        return None

    spy_df = daily_by_sym.get("SPY") if daily_by_sym else None
    if spy_df is None or spy_df.empty:
        spy_start = datetime.combine(trading_days[0] - timedelta(days=10), time(0, 0), tzinfo=ET_TZ)
        spy_end = datetime.combine(trading_days[-1], time(23, 59), tzinfo=ET_TZ)
        raw_df = fetch_bars_batched(data_client, ["SPY"], TimeFrame.Day, spy_start, spy_end, feed)
        if raw_df is None or raw_df.empty:
            return None
        if isinstance(raw_df.index, pd.MultiIndex):
            if "SPY" not in raw_df.index.get_level_values(0):
                return None
            spy_df = _ensure_et_index(raw_df.loc["SPY"].sort_index())
        else:
            spy_df = _ensure_et_index(raw_df.sort_index())

    in_window = spy_df[(spy_df.index.date >= trading_days[0]) & (spy_df.index.date <= trading_days[-1])]
    if in_window.empty:
        return None

    prior_bars = spy_df[spy_df.index.date < trading_days[0]]
    base_price = float(prior_bars["close"].iloc[-1]) if not prior_bars.empty else float(in_window["open"].iloc[0])
    if not math.isfinite(base_price) or base_price <= 0:
        return None

    close_by_date = {ts.date(): float(row["close"]) for ts, row in in_window.iterrows()}
    last_close = base_price
    spy_curve: list[dict] = []

    for td in trading_days:
        if td in close_by_date and math.isfinite(close_by_date[td]) and close_by_date[td] > 0:
            last_close = close_by_date[td]
        cur_eq = float(starting_equity) * (last_close / base_price)
        spy_curve.append({"date": td.isoformat(), "equity": round(cur_eq, 2)})

    metrics = compute_curve_metrics(spy_curve, starting_equity)
    return {
        "spy_ending_equity": metrics["ending_equity"],
        "spy_return_pct": metrics["total_return_pct"],
        "spy_annualized_return_pct": metrics["annualized_return_pct"],
        "spy_max_drawdown_pct": metrics["max_drawdown_pct"],
        "spy_max_drawdown_duration_days": metrics["max_drawdown_duration_days"],
        "spy_sharpe": metrics["sharpe_ratio"],
        "spy_sortino": metrics["sortino_ratio"],
        "spy_calmar": metrics["calmar_ratio"],
        "excess_return_pct": round(strategy_return_pct - metrics["total_return_pct"], 2),
        "equity_curve": spy_curve,
    }


def _finalize_backtest_result(
    data_client,
    trading_days: list[date],
    feed,
    starting_equity: float,
    trades: list[dict],
    csv_path: str,
    daily_by_sym: dict[str, pd.DataFrame] | None = None,
) -> dict:
    summary = compute_portfolio_metrics(trades, starting_equity)
    if csv_path:
        _write_trades_csv(csv_path, trades)
    equity_curve = build_daily_equity_curve(trades, trading_days, starting_equity)
    curve_stats = compute_curve_metrics(equity_curve, starting_equity)
    summary["annualized_return_pct"] = curve_stats["annualized_return_pct"]
    summary["sharpe_ratio"] = curve_stats["sharpe_ratio"]
    summary["sortino_ratio"] = curve_stats["sortino_ratio"]
    summary["calmar_ratio"] = curve_stats["calmar_ratio"]
    summary["max_drawdown_duration_days"] = curve_stats["max_drawdown_duration_days"]
    summary["max_drawdown_pct"] = max(summary["max_drawdown_pct"], curve_stats["max_drawdown_pct"])

    benchmark = compute_spy_benchmark(
        data_client=data_client,
        trading_days=trading_days,
        feed=feed,
        starting_equity=starting_equity,
        strategy_return_pct=summary["total_return_pct"],
        daily_by_sym=daily_by_sym,
    )
    return {
        "summary": summary,
        "trades": trades,
        "equity_curve": equity_curve,
        "benchmark": benchmark,
    }


def precompute_zba_daily_series(
    bars_df: pd.DataFrame, period: int = LOOKBACK_DAYS
) -> tuple[list[date], object, object, object] | None:
    """Pre-computes sorted ET dates and rolling daily Close/AvgVol/ATR arrays once per symbol."""
    if bars_df is None or len(bars_df) < period:
        return None
    dt_idx = pd.DatetimeIndex(bars_df.index)
    if dt_idx.tz is None:
        dt_idx = dt_idx.tz_localize("UTC").tz_convert(ET_TZ)
    elif dt_idx.tz != ET_TZ:
        dt_idx = dt_idx.tz_convert(ET_TZ)
    df = bars_df
    if not dt_idx.is_monotonic_increasing:
        order = dt_idx.argsort()
        df = bars_df.iloc[order]
        dt_idx = dt_idx[order]
    bar_dates = dt_idx.date.tolist()
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    prev_close_series = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close_series).abs(),
            (low - prev_close_series).abs(),
        ],
        axis=1,
    ).max(axis=1)
    closes = close.to_numpy(dtype=float)
    avg_vols = df["volume"].astype(float).rolling(period, min_periods=period).mean().to_numpy(dtype=float)
    atrs = tr.rolling(period, min_periods=period).mean().to_numpy(dtype=float)
    return bar_dates, closes, avg_vols, atrs


def lookup_zba_daily_stats(
    series: tuple[list[date], object, object, object] | None,
    run_date: date,
    period: int = LOOKBACK_DAYS,
) -> dict | None:
    """Returns prior-N completed day stats strictly < `run_date` via O(log N) binary search."""
    if series is None:
        return None
    bar_dates, closes, avg_vols, atrs = series
    k = bisect_left(bar_dates, run_date)
    if k < period:
        return None
    idx = k - 1
    prev_close_val = float(closes[idx])
    avg_daily_vol = float(avg_vols[idx])
    atr_14 = float(atrs[idx])
    if not (math.isfinite(prev_close_val) and math.isfinite(avg_daily_vol) and math.isfinite(atr_14)):
        return None
    return {
        "prev_close": prev_close_val,
        "avg_daily_vol_14": avg_daily_vol,
        "atr_14": atr_14,
    }


def _run_zba2024_backtest(
    data_client,
    daily_by_sym: dict[str, pd.DataFrame],
    trading_days: list[date],
    feed,
    starting_equity: float,
    risk_pct: float,
    max_leverage: float,
    allow_short: bool,
    enforce_price_filter: bool,
    compound: bool,
    csv_path: str,
    db_path: str,
) -> dict:
    """Runs Zarattini, Barbon, & Aziz (2024) 5m ORB simulation over `trading_days`."""
    precomputed_daily: dict[str, tuple[list[date], object, object, object]] = {}
    for sym, sym_daily in daily_by_sym.items():
        series = precompute_zba_daily_series(sym_daily, period=LOOKBACK_DAYS)
        if series is not None:
            precomputed_daily[sym] = series

    all_eligible_syms: set[str] = set()
    daily_eligible_by_day: dict[date, dict[str, dict]] = {}
    for td in trading_days:
        day_map: dict[str, dict] = {}
        for sym, series in precomputed_daily.items():
            stats = lookup_zba_daily_stats(series, run_date=td, period=LOOKBACK_DAYS)
            if not stats:
                continue
            if enforce_price_filter and stats["prev_close"] <= MIN_PRICE_ZBA:
                continue
            if stats["avg_daily_vol_14"] < MIN_AVG_DAILY_VOL_ZBA or stats["atr_14"] <= MIN_ATR_ZBA:
                continue
            day_map[sym] = stats
            all_eligible_syms.add(sym)
        daily_eligible_by_day[td] = day_map

    m5_by_sym: dict[str, pd.DataFrame] = {}
    m5_0930_by_sym: dict[str, tuple[list[date], object, object, object, object, object]] = {}
    if all_eligible_syms:
        sorted_eligible = sorted(all_eligible_syms)
        prior_or_dates = sorted({
            d
            for sym in sorted_eligible
            for d in precomputed_daily[sym][0]
            if d < trading_days[0]
        })[-LOOKBACK_DAYS:]
        or_dates = prior_or_dates + list(trading_days)
        tf_5m = TimeFrame(5, TimeFrameUnit.Minute)
        logger.info(
            "Fetching 09:30-09:35 ET opening bars for %d eligible symbol(s) across %d trading day(s)...",
            len(sorted_eligible),
            len(or_dates),
        )
        m5_frames: dict[str, list[pd.DataFrame]] = {}
        for idx, d in enumerate(or_dates, start=1):
            d_start = datetime.combine(d, time(9, 30), tzinfo=ET_TZ)
            d_end = datetime.combine(d, time(9, 34), tzinfo=ET_TZ)
            m5_df = fetch_bars_batched(data_client, sorted_eligible, tf_5m, d_start, d_end, feed, batch_size=500)
            if not m5_df.empty and isinstance(m5_df.index, pd.MultiIndex):
                for sym in set(m5_df.index.get_level_values(0)):
                    m5_frames.setdefault(sym, []).append(_ensure_et_index(m5_df.loc[sym]))
            if idx % 10 == 0 or idx == len(or_dates):
                logger.info("  09:30 OR bars progress: %d/%d day(s)", idx, len(or_dates))
        for sym, frames in m5_frames.items():
            combined = pd.concat(frames).sort_index()
            clean_df = combined[~combined.index.duplicated(keep="first")]
            m5_by_sym[sym] = clean_df
            or_sub = clean_df[(clean_df.index.hour == 9) & (clean_df.index.minute == 30)]
            if not or_sub.empty:
                m5_0930_by_sym[sym] = (
                    or_sub.index.date.tolist(),
                    or_sub["open"].to_numpy(dtype=float),
                    or_sub["high"].to_numpy(dtype=float),
                    or_sub["low"].to_numpy(dtype=float),
                    or_sub["close"].to_numpy(dtype=float),
                    or_sub["volume"].to_numpy(dtype=float),
                )

    equity = float(starting_equity)
    trades: list[dict] = []

    for day_idx, td in enumerate(trading_days, start=1):
        sim_equity = equity if compound else float(starting_equity)
        day_map = daily_eligible_by_day.get(td, {})
        rvol_cands = []
        for sym, stats in day_map.items():
            or_tuple = m5_0930_by_sym.get(sym)
            if or_tuple is None:
                continue
            or_dates_sym, opens, highs, lows, closes, vols = or_tuple
            k = bisect_left(or_dates_sym, td)
            if k <= 0 or k >= len(or_dates_sym) or or_dates_sym[k] != td:
                continue
            hist_start = max(0, k - LOOKBACK_DAYS)
            avg_5m = float(vols[hist_start:k].mean())
            if not math.isfinite(avg_5m) or avg_5m <= 0:
                continue
            bar_open = float(opens[k])
            if enforce_price_filter and bar_open <= MIN_PRICE_ZBA:
                continue
            today_vol = float(vols[k])
            rvol = today_vol / avg_5m
            if rvol < MIN_RVOL:
                continue
            rvol_cands.append(
                {
                    "symbol": sym,
                    "stats": stats,
                    "rvol": rvol,
                    "open": bar_open,
                    "high": float(highs[k]),
                    "low": float(lows[k]),
                    "close": float(closes[k]),
                    "today_vol": today_vol,
                }
            )

        rvol_cands.sort(key=lambda x: (-x["rvol"], x["symbol"]))
        top20 = rvol_cands[:TOP_N_IN_PLAY]

        # Fetch 1-minute bars (09:35-15:59 ET) strictly for actionable Top-20 symbols so
        # coarse 5-minute candle highs/lows do not trigger false same-bar stopouts.
        actionable_syms = sorted(
            {
                item["symbol"]
                for item in top20
                if (item["close"] > item["open"]) or (allow_short and item["close"] < item["open"])
            }
        )
        day_1m_by_sym: dict[str, pd.DataFrame] = {}
        if actionable_syms:
            m1_start = datetime.combine(td, time(9, 35), tzinfo=ET_TZ)
            m1_end = datetime.combine(td, time(15, 59), tzinfo=ET_TZ)
            m1_df = fetch_bars_batched(data_client, actionable_syms, TimeFrame.Minute, m1_start, m1_end, feed)
            if m1_df is not None and not m1_df.empty:
                if isinstance(m1_df.index, pd.MultiIndex):
                    for s_name in set(m1_df.index.get_level_values(0)):
                        day_1m_by_sym[s_name] = _ensure_et_index(m1_df.loc[s_name].sort_index())
                elif len(actionable_syms) == 1:
                    day_1m_by_sym[actionable_syms[0]] = _ensure_et_index(m1_df.sort_index())

        remaining_cash = sim_equity * max_leverage
        day_pnl = 0.0
        open_log_rows = []
        order_log_items = []

        for rank, item in enumerate(top20, start=1):
            sym = item["symbol"]
            atr_14 = float(item["stats"]["atr_14"])
            o_px, h_px, l_px, c_px = item["open"], item["high"], item["low"], item["close"]
            if c_px > o_px:
                entry_px = round(h_px, 2)
                stop_px = round(max(0.01, entry_px - (ATR_STOP_MULT * atr_14)), 2)
                stop_dist = max(0.01, round(entry_px - stop_px, 4))
                qty = calculate_orb_position_size(
                    equity=sim_equity,
                    entry_price=entry_px,
                    stop_dist=stop_dist,
                    risk_pct=risk_pct,
                    max_leverage=max_leverage,
                    max_positions=TOP_N_IN_PLAY,
                    available_cash=remaining_cash,
                )
                if qty < 1:
                    open_log_rows.append({"Ticker": sym, "Track": f"ZBA ORB #{rank}", "Price": c_px, "ATR": atr_14, "Bias": "SKIP (Size 0)", "Notes": "Insufficient slot budget"})
                    continue
                remaining_cash = max(0.0, remaining_cash - (qty * entry_px))
                bias_label = "LONG"
                side = "long"
            elif c_px < o_px:
                if not allow_short:
                    open_log_rows.append({"Ticker": sym, "Track": f"ZBA ORB #{rank}", "Price": c_px, "ATR": atr_14, "Bias": "SKIP (Short Disabled)", "Notes": "Bearish 5m ORB skipped (--allow-short is off)"})
                    order_log_items.append({"ticker": sym, "order_action": "skipped", "order_detail": "SKIP (Short Disabled)"})
                    continue
                entry_px = round(l_px, 2)
                stop_px = round(entry_px + (ATR_STOP_MULT * atr_14), 2)
                stop_dist = max(0.01, round(stop_px - entry_px, 4))
                qty = calculate_orb_position_size(
                    equity=sim_equity,
                    entry_price=entry_px,
                    stop_dist=stop_dist,
                    risk_pct=risk_pct,
                    max_leverage=max_leverage,
                    max_positions=TOP_N_IN_PLAY,
                    available_cash=remaining_cash,
                )
                if qty < 1:
                    open_log_rows.append({"Ticker": sym, "Track": f"ZBA ORB #{rank}", "Price": c_px, "ATR": atr_14, "Bias": "SKIP (Size 0)", "Notes": "Insufficient slot budget"})
                    continue
                remaining_cash = max(0.0, remaining_cash - (qty * entry_px))
                bias_label = "SHORT"
                side = "short"
            else:
                open_log_rows.append({"Ticker": sym, "Track": f"ZBA ORB #{rank}", "Price": c_px, "ATR": atr_14, "Bias": "SKIP (Doji)", "Notes": "close == open"})
                continue

            open_log_rows.append({"Ticker": sym, "Track": f"ZBA ORB #{rank}", "Price": c_px, "ATR": atr_14, "Bias": bias_label, "Notes": f"RVOL {item['rvol']:.2f}x"})
            sym_1m = day_1m_by_sym.get(sym)
            if sym_1m is not None and not sym_1m.empty:
                sym_day_bars = sym_1m[sym_1m.index.date == td]
            else:
                sym_5m = m5_by_sym.get(sym)
                sym_day_bars = sym_5m[sym_5m.index.date == td] if sym_5m is not None else pd.DataFrame()
            sim = simulate_zba_orb_trade(
                intraday_bars_df=sym_day_bars,
                ticker=sym,
                side=side,
                entry_price=entry_px,
                stop_price=stop_px,
                qty=qty,
                rank=rank,
                rvol=item["rvol"],
            )
            sim["date"] = td.isoformat()
            sim["ai_decision"] = "not_run"
            trades.append(sim)
            if sim["status"] in ("win", "loss", "eod_close"):
                day_pnl += sim["pnl"]
                order_log_items.append({"ticker": sym, "order_action": "dry_run", "order_detail": f"{sim['status']} pnl=${sim['pnl']:+.2f}"})
            else:
                order_log_items.append({"ticker": sym, "order_action": "skipped", "order_detail": "No ORB breakout fill"})

        equity += day_pnl
        logger.info(
            "[%d/%d] %s | zba2024 | top20=%d | day_pnl=%+.2f | equity=$%s",
            day_idx,
            len(trading_days),
            td.isoformat(),
            len(top20),
            day_pnl,
            f"{equity:,.2f}",
        )
        if db_path and open_log_rows:
            handle_event(
                db_path,
                "log-open",
                {
                    "run_date": td.isoformat(),
                    "execution_id": f"bt-zba-{td.isoformat()}",
                    "rows": open_log_rows,
                    "has_actionable": any(r["Bias"] in ("LONG", "SHORT") for r in open_log_rows),
                    "top_ticker": open_log_rows[0]["Ticker"],
                    "summary": f"Backtest ZBA 09:35 ({len(top20)} top20)",
                },
            )
            if order_log_items:
                handle_event(
                    db_path,
                    "log-order",
                    {
                        "run_date": td.isoformat(),
                        "execution_id": f"bt-zba-{td.isoformat()}",
                        "orders": order_log_items,
                        "summary": f"Backtest ZBA trades={len(order_log_items)}",
                    },
                )

    return _finalize_backtest_result(
        data_client=data_client,
        trading_days=trading_days,
        feed=feed,
        starting_equity=starting_equity,
        trades=trades,
        csv_path=csv_path,
        daily_by_sym=daily_by_sym,
    )


def run_backtest(
    trading_client,
    data_client,
    news_client,
    start_date: date,
    end_date: date,
    feed,
    starting_equity: float = 100_000.0,
    risk_pct: float = DEFAULT_RISK_PCT,
    rr: float = 2.0,
    custom_symbols: list[str] | None = None,
    allow_short: bool = False,
    spus_only: bool = False,
    use_ai: bool = False,
    enforce_price_filter: bool = True,
    compound: bool = True,
    deepseek_api_key: str = "",
    deepseek_model: str = "deepseek-chat",
    csv_path: str = "",
    db_path: str = "",
    strategy: str = "aziz",
    max_leverage: float = 1.0,
    exclude_etfs: bool = True,
) -> dict:
    """Runs the historical two-pass simulation over `[start_date, end_date]`."""
    logger.info(
        "Backtest start: %s to %s | equity=$%s | risk=%.2f%% | rr=%.2f | strategy=%s | spus=%s | exclude_etfs=%s | allow_short=%s | use_ai=%s | price_filter=%s | compound=%s",
        start_date.isoformat(),
        end_date.isoformat(),
        f"{starting_equity:,.2f}",
        risk_pct,
        rr,
        strategy,
        spus_only,
        exclude_etfs,
        allow_short,
        use_ai,
        enforce_price_filter,
        compound,
    )
    symbols = resolve_scan_symbols(trading_client, custom_symbols, spus_only, exclude_etfs=exclude_etfs)
    trading_days = get_trading_days(data_client, start_date, end_date, feed)
    logger.info("Universe: %d symbol(s) | Trading days: %d", len(symbols), len(trading_days))
    if not symbols or not trading_days:
        logger.warning("Empty symbol universe or trading-day calendar; skipping simulation.")
        summary = compute_portfolio_metrics([], starting_equity)
        if csv_path:
            _write_trades_csv(csv_path, [])
        return {"summary": summary, "trades": [], "equity_curve": [], "benchmark": None}

    daily_start = datetime.combine(start_date - timedelta(days=35), time(0, 0), tzinfo=ET_TZ)
    daily_end = datetime.combine(end_date, time(23, 59), tzinfo=ET_TZ)
    daily_bars = fetch_bars_batched(data_client, symbols, TimeFrame.Day, daily_start, daily_end, feed)

    has_daily = not daily_bars.empty and isinstance(daily_bars.index, pd.MultiIndex)
    daily_by_sym: dict[str, pd.DataFrame] = {}
    if has_daily:
        for sym in set(daily_bars.index.get_level_values(0)):
            daily_by_sym[sym] = _ensure_et_index(daily_bars.loc[sym].sort_index())

    if strategy == "zba2024":
        return _run_zba2024_backtest(
            data_client=data_client,
            daily_by_sym=daily_by_sym,
            trading_days=trading_days,
            feed=feed,
            starting_equity=starting_equity,
            risk_pct=risk_pct,
            max_leverage=max_leverage,
            allow_short=allow_short,
            enforce_price_filter=enforce_price_filter,
            compound=compound,
            csv_path=csv_path,
            db_path=db_path,
        )

    equity = float(starting_equity)
    trades: list[dict] = []

    for day_idx, trade_date in enumerate(trading_days, start=1):
        sim_equity = equity if compound else float(starting_equity)
        buying_power = sim_equity * 4.0
        max_dollar_risk = sim_equity * (risk_pct / 100.0)

        daily_metrics_map: dict[str, dict] = {}
        prev_close_map: dict[str, float] = {}
        minute_fetch_syms: list[str] = []

        for sym, sym_daily in daily_by_sym.items():
            completed = sym_daily[sym_daily.index.date < trade_date]
            if completed.empty:
                continue
            prev_close = float(completed["close"].iloc[-1])
            metrics = calculate_daily_metrics(completed, 14)
            if not custom_symbols and not spus_only:
                if metrics["avg_vol"] < MIN_AVG_DAILY_VOL or metrics["atr"] < MIN_ATR:
                    continue
                if enforce_price_filter and not (5.0 <= prev_close <= 150.0):
                    continue
            daily_metrics_map[sym] = metrics
            prev_close_map[sym] = prev_close
            minute_fetch_syms.append(sym)

        if not minute_fetch_syms:
            logger.info(
                "[%d/%d] %s | 0/%d symbol(s) passed daily pre-filter (skipped)",
                day_idx,
                len(trading_days),
                trade_date.isoformat(),
                len(daily_by_sym),
            )
            continue

        logger.info(
            "[%d/%d] %s | %d/%d symbol(s) passed daily pre-filter (sim_equity=$%s)",
            day_idx,
            len(trading_days),
            trade_date.isoformat(),
            len(minute_fetch_syms),
            len(daily_by_sym),
            f"{sim_equity:,.2f}",
        )

        day_start = datetime.combine(trade_date, time(4, 0), tzinfo=ET_TZ)
        day_end = datetime.combine(trade_date, time(15, 59), tzinfo=ET_TZ)
        day_min_bars = fetch_bars_batched(
            data_client, minute_fetch_syms, TimeFrame.Minute, day_start, day_end, feed
        )

        pm_rows = evaluate_candidates_at_time(
            trade_date=trade_date,
            as_of_time=time(8, 45),
            daily_metrics_map=daily_metrics_map,
            prev_close_map=prev_close_map,
            minute_bars_df=day_min_bars,
            max_dollar_risk=max_dollar_risk,
            buying_power=buying_power,
            allow_short=allow_short,
            enforce_price_filter=enforce_price_filter,
        )
        pm_candidates = [
            r for r in pm_rows if r["Bias"] not in ("FILTERED OUT", "SKIP (ATR Exhausted)")
        ]
        watchlist_rows = pm_candidates[:5]
        watchlist_syms = [r["Ticker"] for r in watchlist_rows]
        logger.info(
            "  08:45 ET | %d candidate(s) | Watchlist: %s",
            len(pm_candidates),
            ", ".join(watchlist_syms) if watchlist_syms else "none",
        )
        for row in watchlist_rows:
            logger.debug(
                "    PM %s | %s | Gap=%.2f%% 3D=%.2f%% Vol=%s Price=$%.2f VWAP=$%.2f Bias=%s",
                row["Ticker"],
                row["Track"],
                row["Gap %"],
                row["3D Move %"],
                row["PM Vol"],
                row["Price"],
                row["VWAP"],
                row["Bias"],
            )

        if db_path:
            handle_event(
                db_path,
                "log-premarket",
                {
                    "run_date": trade_date.isoformat(),
                    "execution_id": f"bt-{trade_date.isoformat()}",
                    "rows": pm_rows,
                    "has_candidates": bool(watchlist_syms),
                    "summary": f"Backtest 08:45 ET ({len(pm_candidates)} candidates)",
                },
            )

        if not watchlist_syms:
            continue

        ai_decisions: dict[str, tuple[str, str]] = {t: ("not_run", "") for t in watchlist_syms}
        if use_ai:
            as_of_0845 = datetime.combine(trade_date, time(8, 45), tzinfo=ET_TZ)
            news_map = fetch_historical_news(news_client, watchlist_syms, as_of_0845)
            for row in watchlist_rows:
                row["72h Catalyst Headlines"] = news_map.get(row["Ticker"], "No 72h Alpaca headline")
            ai_decisions, ai_raw = evaluate_with_deepseek(
                watchlist_rows, deepseek_api_key, model=deepseek_model
            )
            kept = [t for t in watchlist_syms if ai_decisions.get(t, ("not_run", ""))[0] == "kept"]
            disc = [t for t in watchlist_syms if ai_decisions.get(t, ("not_run", ""))[0] == "discarded"]
            with_news = sum(
                1 for v in news_map.values() if v and v != "No 72h Alpaca headline"
            )
            logger.info(
                "  AI Filter | headlines=%d/%d | kept=%s | discarded=%s",
                with_news,
                len(watchlist_rows),
                ", ".join(kept) if kept else "none",
                ", ".join(disc) if disc else "none",
            )
            for t, (dec, note) in ai_decisions.items():
                logger.debug("    AI %s -> %s (%s)", t, dec, note)
            if kept:
                watchlist_syms = kept
            elif any(v[0] == "discarded" for v in ai_decisions.values()):
                watchlist_syms = []

            if db_path:
                handle_event(
                    db_path,
                    "log-ai",
                    {
                        "run_date": trade_date.isoformat(),
                        "execution_id": f"bt-{trade_date.isoformat()}",
                        "has_candidates": True,
                        "watchlist_tickers": " ".join(watchlist_syms),
                        "evaluated_tickers": [r["Ticker"] for r in watchlist_rows],
                        "ai_output": ai_raw,
                        "telegram_status": "skipped",
                        "telegram_message": "Backtest mode",
                    },
                )

            if not watchlist_syms:
                continue

        wl_metrics = {s: daily_metrics_map[s] for s in watchlist_syms if s in daily_metrics_map}
        wl_prev = {s: prev_close_map[s] for s in watchlist_syms if s in prev_close_map}
        open_rows = evaluate_candidates_at_time(
            trade_date=trade_date,
            as_of_time=time(9, 35),
            daily_metrics_map=wl_metrics,
            prev_close_map=wl_prev,
            minute_bars_df=day_min_bars,
            max_dollar_risk=max_dollar_risk,
            buying_power=buying_power,
            allow_short=allow_short,
            enforce_price_filter=enforce_price_filter,
        )
        actionable = [
            r
            for r in open_rows
            if r["Bias"] in ("LONG (Buy)", "SHORT", "EXTREME REVERSAL SHORT")
        ]
        logger.info(
            "  09:35 ET | %d actionable | Top: %s",
            len(actionable),
            actionable[0]["Ticker"] if actionable else "none",
        )
        for row in open_rows:
            logger.debug(
                "    OR %s | Price=$%.2f VWAP=$%.2f Bias=%s | %s",
                row["Ticker"],
                row["Price"],
                row["VWAP"],
                row["Bias"],
                row.get("Notes", ""),
            )

        if db_path:
            handle_event(
                db_path,
                "log-open",
                {
                    "run_date": trade_date.isoformat(),
                    "execution_id": f"bt-{trade_date.isoformat()}",
                    "rows": open_rows,
                    "has_actionable": bool(actionable),
                    "top_ticker": actionable[0]["Ticker"] if actionable else "",
                    "summary": f"Backtest 09:35 ET ({len(actionable)} actionable)",
                },
            )

        if strategy == "legacy":
            if not actionable:
                continue

            top = actionable[0]
            top_ticker = top["Ticker"]
            side = "long" if "LONG" in top["Bias"] else "short"

            if not day_min_bars.empty and top_ticker in day_min_bars.index.get_level_values(0):
                sym_day_bars = _ensure_et_index(day_min_bars.loc[top_ticker].sort_index())
                sym_day_bars = sym_day_bars[sym_day_bars.index.date == trade_date]
            else:
                sym_day_bars = pd.DataFrame()

            sim = simulate_bracket_trade(
                intraday_bars_df=sym_day_bars,
                ticker=top_ticker,
                side=side,
                ref_entry=top["Price"],
                vwap=top["VWAP"],
                equity=sim_equity,
                risk_pct=risk_pct,
                rr=rr,
                buying_power=buying_power,
            )
            sim["date"] = trade_date.isoformat()
            sim["track"] = top["Track"]
            sim["bias"] = top["Bias"]
            sim["strategy"] = "legacy"
            sim["ai_decision"] = ai_decisions.get(top_ticker, ("not_run", ""))[0]
        else:
            sim = find_and_simulate_aziz_trade(
                open_rows=open_rows,
                day_min_bars=day_min_bars,
                trade_date=trade_date,
                equity=sim_equity,
                risk_pct=risk_pct,
                rr=rr,
                buying_power=buying_power,
                allow_short=allow_short,
            )
            if sim is None:
                logger.info("  09:36-11:30 | No confirmed 5m ORB setup")
                if db_path and actionable:
                    handle_event(
                        db_path,
                        "log-order",
                        {
                            "run_date": trade_date.isoformat(),
                            "execution_id": f"bt-{trade_date.isoformat()}",
                            "has_actionable": True,
                            "ticker": actionable[0]["Ticker"],
                            "order_action": "skipped",
                            "order_detail": "No confirmed 5m ORB setup by 11:30 ET",
                            "telegram_status": "skipped",
                            "telegram_message": "Backtest mode",
                        },
                    )
                continue
            top_ticker = sim["ticker"]
            sim["ai_decision"] = ai_decisions.get(top_ticker, ("not_run", ""))[0]

        trades.append(sim)

        if sim["status"] in ("win", "loss", "eod_close"):
            equity += sim["pnl"]

        exit_str = f"${sim['exit_price']:.2f}" if sim["exit_price"] is not None else "n/a"
        pnl_str = f"{'-' if sim['pnl'] < 0 else '+'}${abs(sim['pnl']):,.2f}"
        logger.info(
            "  Trade    | %s %s qty=%d entry=$%.2f stop=$%.2f exit=%s status=%s pnl=%s (%+.2fR) | equity=$%s",
            sim["ticker"],
            sim["side"].upper(),
            sim["qty"],
            sim["entry_price"],
            sim["stop_price"],
            exit_str,
            sim["status"].upper(),
            pnl_str,
            sim["r_multiple"],
            f"{equity:,.2f}",
        )

        if db_path:
            order_action = "skipped" if sim["status"] in ("no_fill", "invalid") else "dry_run"
            handle_event(
                db_path,
                "log-order",
                {
                    "run_date": trade_date.isoformat(),
                    "execution_id": f"bt-{trade_date.isoformat()}",
                    "has_actionable": True,
                    "ticker": top_ticker,
                    "order_action": order_action,
                    "order_detail": (
                        f"{sim['status']} | qty={sim['qty']} | entry=${sim['entry_price']} | "
                        f"exit=${sim['exit_price']} | pnl=${sim['pnl']:,.2f} ({sim['r_multiple']}R)"
                    ),
                    "telegram_status": "skipped",
                    "telegram_message": "Backtest mode",
                },
            )

    return _finalize_backtest_result(
        data_client=data_client,
        trading_days=trading_days,
        feed=feed,
        starting_equity=starting_equity,
        trades=trades,
        csv_path=csv_path,
        daily_by_sym=daily_by_sym,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    default_end = datetime.now(ET_TZ).date() - timedelta(days=1)
    default_start = default_end - timedelta(days=30)
    parser = argparse.ArgumentParser(
        description="Historical backtester for the Andrew Aziz two-pass screener pipeline"
    )
    parser.add_argument("tickers", nargs="*", help="Optional specific tickers to backtest")
    parser.add_argument("--start", default=default_start.isoformat(), help="Start date YYYY-MM-DD")
    parser.add_argument("--end", default=default_end.isoformat(), help="End date YYYY-MM-DD")
    parser.add_argument(
        "--spus",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Restrict universe to SPUS ETF holdings (default: disabled).",
    )
    parser.add_argument(
        "--include-etfs",
        action="store_true",
        help="Include ETFs/ETNs/ARCA listings when scanning full US equities (excluded by default).",
    )
    parser.add_argument(
        "--allow-short",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include SHORT and EXTREME REVERSAL SHORT setups (default: disabled).",
    )
    parser.add_argument(
        "--use-ai",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable DeepSeek catalyst filtering on pre-market watchlist (default: disabled).",
    )
    parser.add_argument(
        "--no-price-filter",
        action="store_true",
        help="Disable the $10-$100 baseline price filter.",
    )
    parser.add_argument(
        "--feed",
        choices=["sip", "iex"],
        default="sip",
        help="Alpaca historical bar feed (default: sip).",
    )
    parser.add_argument("--equity", type=float, default=100_000.0, help="Starting equity in USD")
    parser.add_argument(
        "--risk-pct",
        type=float,
        default=None,
        help="Risk %% per trade (default: 1.0 for zba2024, 2.0 for aziz/legacy).",
    )
    parser.add_argument(
        "--max-leverage",
        type=float,
        default=DEFAULT_MAX_LEVERAGE,
        help="Max gross leverage cap for zba2024 (default: 1.0, no leverage).",
    )
    parser.add_argument("--rr", type=float, default=2.0, help="Reward-to-risk target multiple")
    parser.add_argument(
        "--no-compound",
        action="store_true",
        help="Size all trades off starting equity instead of compounding.",
    )
    parser.add_argument(
        "--strategy",
        choices=["zba2024", "aziz", "legacy"],
        default="aziz",
        help="Execution rule-set: 'zba2024' (SSRN 4729284 5m ORB), 'aziz' (5m ORB + 50/25/25 BE), or 'legacy' (default: aziz).",
    )
    parser.add_argument(
        "--deepseek-model",
        default="deepseek-chat",
        help="DeepSeek model used when --use-ai is enabled (default: deepseek-chat).",
    )
    parser.add_argument("--json", action="store_true", dest="json_output", help="Emit JSON report")
    parser.add_argument("--csv", default="", help="Optional path to write per-trade CSV")
    parser.add_argument("--db", default="", help="Optional SQLite DB path (separate from live logs)")
    parser.add_argument(
        "--log-file",
        default="",
        help="Optional path to write detailed run log (default: /workspace/logs/aziz or n8n/aziz/logs).",
    )
    parser.add_argument(
        "--no-log-file",
        action="store_true",
        help="Disable writing a .log file for this run.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print DEBUG-level per-ticker details to stderr.",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress INFO progress on stderr (still logs to file).",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    start_date = date.fromisoformat(args.start)
    end_date = date.fromisoformat(args.end)
    if start_date > end_date:
        print("Error: --start must be <= --end.", file=sys.stderr)
        sys.exit(1)

    deepseek_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if args.use_ai and not deepseek_key:
        print("Error: DEEPSEEK_API_KEY is required when --use-ai is enabled.", file=sys.stderr)
        sys.exit(1)

    selected_log_path = None if args.no_log_file else (args.log_file or default_log_path())
    _, active_log_path = configure_logging(
        log_file=selected_log_path,
        verbose=args.verbose,
        quiet=args.quiet,
    )
    if active_log_path:
        logger.info("Log file: %s", active_log_path)

    trading_client, data_client, news_client = get_clients()
    feed = DataFeed.SIP if args.feed == "sip" else DataFeed.IEX
    custom_syms = [t.upper() for t in args.tickers] if args.tickers else None

    effective_risk_pct = (
        args.risk_pct
        if args.risk_pct is not None
        else (1.0 if args.strategy == "zba2024" else DEFAULT_RISK_PCT)
    )

    result = run_backtest(
        trading_client=trading_client,
        data_client=data_client,
        news_client=news_client,
        start_date=start_date,
        end_date=end_date,
        feed=feed,
        starting_equity=args.equity,
        risk_pct=effective_risk_pct,
        rr=args.rr,
        custom_symbols=custom_syms,
        allow_short=args.allow_short,
        spus_only=args.spus,
        use_ai=args.use_ai,
        enforce_price_filter=not args.no_price_filter,
        compound=not args.no_compound,
        deepseek_api_key=deepseek_key,
        deepseek_model=args.deepseek_model,
        csv_path=args.csv,
        db_path=args.db,
        strategy=args.strategy,
        max_leverage=args.max_leverage,
        exclude_etfs=not args.include_etfs,
    )

    s = result["summary"]
    pf_display = "inf" if s["profit_factor"] is None else s["profit_factor"]
    sortino_display = "N/A" if s.get("sortino_ratio") is None else f"{s['sortino_ratio']:.2f}"
    calmar_display = "N/A" if s.get("calmar_ratio") is None else f"{s['calmar_ratio']:.2f}"
    payoff_display = "N/A" if s.get("payoff_ratio") is None else f"{s['payoff_ratio']:.2f}"
    summary_lines = [
        f"Range:           {start_date.isoformat()} to {end_date.isoformat()} ({args.feed.upper()})",
        f"Flags:           strategy={args.strategy} | spus={args.spus} | allow_short={args.allow_short} | use_ai={args.use_ai}",
        f"Starting Equity: ${s['starting_equity']:,.2f}",
        f"Ending Equity:   ${s['ending_equity']:,.2f} ({s['total_return_pct']:+.2f}% | Ann: {s['annualized_return_pct']:+.2f}%)",
        (
            f"Signals:         {s['signals']} | Filled: {s['trades']} (W:{s['wins']} L:{s['losses']}) | "
            f"No-Fills: {s['no_fills']} | Invalid: {s['invalid']}"
        ),
        f"Win Rate:        {s['win_rate_pct']:.2f}% | Avg R: {s['avg_r']:+.2f}R | Profit Factor: {pf_display} | Payoff: {payoff_display}",
        f"Trade Stats:     AvgWin=${s['avg_win_pnl']:,.2f} AvgLoss=${s['avg_loss_pnl']:,.2f} Expectancy=${s['expectancy_pnl']:+,.2f} TradeSharpe={s['trade_sharpe']:.2f}",
        f"Risk Ratios:     Sharpe={s['sharpe_ratio']:.2f} | Sortino={sortino_display} | Calmar={calmar_display}",
        f"Max Drawdown:    {s['max_drawdown_pct']:.2f}% (Duration: {s['max_drawdown_duration_days']}d) | Streaks W/L: {s['max_win_streak']}/{s['max_loss_streak']}",
    ]
    bm = result.get("benchmark")
    if bm:
        spy_sort = "N/A" if bm.get("spy_sortino") is None else f"{bm['spy_sortino']:.2f}"
        spy_calm = "N/A" if bm.get("spy_calmar") is None else f"{bm['spy_calmar']:.2f}"
        summary_lines.extend([
            (
                f"SPY Buy & Hold:  ${bm['spy_ending_equity']:,.2f} ({bm['spy_return_pct']:+.2f}% | "
                f"Sharpe={bm['spy_sharpe']:.2f} Sortino={spy_sort} Calmar={spy_calm} | Max DD: {bm['spy_max_drawdown_pct']:.2f}%)"
            ),
            f"Excess vs SPY:   {bm['excess_return_pct']:+.2f}%",
        ])
    for line in summary_lines:
        logger.debug("Summary | %s", line)
    if active_log_path:
        logger.debug("Saved log: %s", active_log_path)

    if args.json_output:
        logger.info(
            "Finished | signals=%d trades=%d win_rate=%.2f%% ending_equity=$%s",
            s["signals"],
            s["trades"],
            s["win_rate_pct"],
            f"{s['ending_equity']:,.2f}",
        )
        print(json.dumps(result, indent=2, allow_nan=False))
        return

    print("\n=== BACKTEST SUMMARY ===")
    for line in summary_lines:
        print(line)
    print("========================\n")
    if result["trades"]:
        print(format_dataframe_table(pd.DataFrame(result["trades"])))


if __name__ == "__main__":
    main()
