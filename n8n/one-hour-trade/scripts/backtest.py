#!/usr/bin/env python3
"""
Historical Point-in-Time Backtester for The 1-Hour Trade Pipeline.

Replays 09:45, 09:47, and 09:50 ET 15-minute Opening Range Breakout scans,
strict multi-timeframe Green/Red flag & 3:1 R:R qualification, Stop-Limit OTO
entry execution (10:15 ET stale cancellation), 09:46-10:30 ET active stop
advancement, and post-10:30 DAY stop protection through 15:59 ET.
"""

import argparse
import csv
import importlib.util
import json
import logging
import math
import os
import sys
import urllib.request
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
from alpaca.data.enums import DataFeed
from alpaca.data.historical import NewsClient
from alpaca.data.requests import NewsRequest, StockBarsRequest
from alpaca.data.timeframe import TimeFrame

ET_TZ = ZoneInfo("America/New_York")
BARS_BATCH_SIZE = 200
SCAN_CHECKPOINTS = (time(9, 45), time(9, 47), time(9, 50))
CANCEL_STALE_TIME = time(10, 15)
MANAGE_END_TIME = time(10, 30)
EOD_CLOSE_TIME = time(15, 59)

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
logger = logging.getLogger("one_hour_backtest")


def load_sibling_module(module_filename: str, alias: str):
    """Loads a sibling script module under a unique sys.modules alias."""
    if alias in sys.modules:
        return sys.modules[alias]
    path = os.path.join(_SCRIPTS_DIR, module_filename)
    spec = importlib.util.spec_from_file_location(alias, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load sibling module at {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


_scan_runners = load_sibling_module("scan_runners.py", "one_hour_bt_scan_runners")
_place_oto = load_sibling_module("place_oto_order.py", "one_hour_bt_place_oto")
_manage_pos = load_sibling_module("manage_position.py", "one_hour_bt_manage_pos")
_log_run = load_sibling_module("log_run.py", "one_hour_bt_log_run")


def default_log_path(now: datetime | None = None) -> str:
    """Returns default `.log` file path in `/workspace/logs/one-hour-trade` (Docker) or `n8n/one-hour-trade/logs`."""
    stamp = (now or datetime.now(ET_TZ)).strftime("%Y%m%d_%H%M%S")
    filename = f"backtest_{stamp}.log"
    for docker_dir in ("/workspace/logs/one-hour-trade", "/workspace/logs"):
        if os.path.isdir(docker_dir) and os.access(docker_dir, os.W_OK):
            return os.path.join(docker_dir, filename)
    base_dir = os.path.dirname(_SCRIPTS_DIR)
    return os.path.join(base_dir, "logs", filename)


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
    if df is None or df.empty:
        return pd.DataFrame()
    idx = df.index
    out = df.copy()
    if idx.tzinfo is None:
        out.index = idx.tz_localize(ET_TZ)
    else:
        out.index = idx.tz_convert(ET_TZ)
    return out.sort_index()


def _resample_5m(bars_1m: pd.DataFrame) -> pd.DataFrame:
    if bars_1m is None or bars_1m.empty:
        return pd.DataFrame()
    resampled = bars_1m.resample("5min", label="left", closed="left").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }
    )
    return resampled.dropna(subset=["open", "high", "low", "close"])


def simulate_one_hour_trade(
    symbol: str,
    plan: dict,
    day_1m_bars: pd.DataFrame,
    submit_dt: datetime,
    next_resistance: float | None,
    resistance_action: str = "tighten",
    cancel_stale_time: time = CANCEL_STALE_TIME,
) -> dict:
    """Simulates a 1-Hour Trade Stop-Limit OTO entry and active 09:46-10:30 stop trailing."""
    entry_stop = round(float(plan["entry_stop"]), 2)
    entry_limit = round(float(plan["entry_limit"]), 2)
    initial_stop = round(float(plan["stop_loss"]), 2)
    risk_per_share = round(float(plan["risk_per_share"]), 2)
    qty = int(plan["qty"])

    def _result(
        status: str,
        entry_px: float | None,
        stop_px: float,
        exit_px: float | None,
        fill_time: str,
        exit_time: str,
        stop_updates: list[dict],
    ) -> dict:
        if entry_px is not None and exit_px is not None and qty > 0 and risk_per_share > 0:
            pnl = round((exit_px - entry_px) * qty, 2)
            r_mult = round((exit_px - entry_px) / risk_per_share, 2)
        else:
            pnl = 0.0
            r_mult = 0.0
        return {
            "symbol": symbol,
            "entry_price": entry_px,
            "stop_price": round(stop_px, 2),
            "initial_stop": initial_stop,
            "exit_price": exit_px,
            "qty": qty,
            "status": status,
            "pnl": pnl,
            "r_multiple": r_mult,
            "fill_time": fill_time,
            "exit_time": exit_time,
            "stop_updates": stop_updates,
        }

    bars = _ensure_et_index(day_1m_bars)
    if bars.empty or qty <= 0 or risk_per_share <= 0:
        return _result("invalid", None, initial_stop, None, "", "", [])

    if submit_dt.tzinfo is None:
        submit_et = submit_dt.replace(tzinfo=ET_TZ)
    else:
        submit_et = submit_dt.astimezone(ET_TZ)

    post_bars = bars[bars.index >= submit_et]
    if post_bars.empty:
        return _result("no_fill", None, initial_stop, None, "", cancel_stale_time.strftime("%H:%M"), [])

    filled = False
    fill_price: float | None = None
    fill_ts: pd.Timestamp | None = None
    fill_time_str = ""
    current_stop = initial_stop
    be_moved = False
    highest_hod = entry_stop
    stop_updates: list[dict] = []

    last_close = float(post_bars["close"].iloc[-1])
    last_time_str = post_bars.index[-1].tz_convert(ET_TZ).strftime("%H:%M")

    for ts, row in post_bars.iterrows():
        bar_et = ts.tz_convert(ET_TZ)
        bar_time = bar_et.time()
        bar_hhmm = bar_et.strftime("%H:%M")
        b_open = float(row["open"])
        b_high = float(row["high"])
        b_low = float(row["low"])
        b_close = float(row["close"])

        if not filled:
            if bar_time >= cancel_stale_time:
                return _result(
                    "no_fill",
                    None,
                    current_stop,
                    None,
                    "",
                    cancel_stale_time.strftime("%H:%M"),
                    stop_updates,
                )
            if b_high >= entry_stop and b_low <= entry_limit:
                fill_price = round(min(entry_limit, max(entry_stop, b_open)), 2)
                fill_ts = ts
                fill_time_str = bar_hhmm
                filled = True
                highest_hod = round(max(fill_price, b_high), 2)

                # Conservative same-bar stop priority on the entry fill bar
                if b_low <= current_stop:
                    exit_px = round(current_stop, 2)
                    status = "win" if exit_px > fill_price else "loss"
                    return _result(
                        status,
                        fill_price,
                        current_stop,
                        exit_px,
                        fill_time_str,
                        bar_hhmm,
                        stop_updates,
                    )
            else:
                continue
        else:
            # Check stop hit on bar BEFORE advancing stops on this bar's close
            if b_low <= current_stop:
                exit_px = round(min(b_open, current_stop), 2)
                status = "win" if exit_px > fill_price else "loss"
                return _result(
                    status,
                    fill_price,
                    current_stop,
                    exit_px,
                    fill_time_str,
                    bar_hhmm,
                    stop_updates,
                )

        # Active management window (through 10:30 ET)
        if filled and fill_ts is not None and bar_time <= MANAGE_END_TIME:
            bars_since_fill = post_bars[(post_bars.index >= fill_ts) & (post_bars.index <= ts)]
            decision = _manage_pos.evaluate_stop_action(
                {
                    "entry_price": fill_price,
                    "current_stop": current_stop,
                    "be_moved": be_moved,
                    "highest_hod": highest_hod,
                },
                bars_since_fill,
                b_close,
                next_resistance,
                resistance_action=resistance_action,
            )
            highest_hod = decision["new_highest_hod"]
            be_moved = decision["be_moved"]
            action = decision["action"]
            if action == "exit_resistance":
                exit_px = round(b_close, 2)
                status = "win" if exit_px > fill_price else "loss"
                stop_updates.append({"time": bar_hhmm, "action": action, "new_stop": None})
                return _result(
                    status,
                    fill_price,
                    current_stop,
                    exit_px,
                    fill_time_str,
                    bar_hhmm,
                    stop_updates,
                )
            if action in ("move_breakeven", "trail_hod", "tighten_resistance"):
                new_stop = decision.get("new_stop")
                if new_stop is not None and float(new_stop) > current_stop:
                    current_stop = round(float(new_stop), 2)
                    stop_updates.append({"time": bar_hhmm, "action": action, "new_stop": current_stop})

    if not filled:
        return _result(
            "no_fill",
            None,
            current_stop,
            None,
            "",
            cancel_stale_time.strftime("%H:%M"),
            stop_updates,
        )

    return _result(
        "eod_close",
        fill_price,
        current_stop,
        round(last_close, 2),
        fill_time_str,
        last_time_str,
        stop_updates,
    )


def evaluate_checkpoint(
    trade_date: date,
    cp_time: time,
    day_1m_bars_by_sym: dict[str, pd.DataFrame],
    hist_1m_by_sym: dict[str, pd.DataFrame],
    weekly_by_sym: dict[str, pd.DataFrame],
    daily_by_sym: dict[str, pd.DataFrame],
    prev_close_map: dict[str, float],
    custom_symbols: list[str] | None = None,
    max_rvol_days: int = 20,
) -> list[dict]:
    """Evaluates candidates strictly on completed 1m bars `< cp_dt` for zero lookahead."""
    cp_dt = datetime.combine(trade_date, cp_time, tzinfo=ET_TZ)
    open_dt = datetime.combine(trade_date, time(9, 30), tzinfo=ET_TZ)
    rvol_ref_dt = cp_dt - timedelta(minutes=1)
    week_start = trade_date - timedelta(days=trade_date.weekday())
    custom_set = {s.upper() for s in custom_symbols} if custom_symbols else None

    rows: list[dict] = []
    for sym, raw_day_1m in day_1m_bars_by_sym.items():
        sym_u = sym.upper()
        if custom_set is not None and sym_u not in custom_set:
            continue

        prev_close = float(prev_close_map.get(sym_u, 0.0) or 0.0)
        if prev_close <= 0:
            continue

        day_1m_et = _ensure_et_index(raw_day_1m)
        if day_1m_et.empty:
            continue

        completed_1m = day_1m_et[
            (day_1m_et.index.date == trade_date)
            & (day_1m_et.index >= open_dt)
            & (day_1m_et.index < cp_dt)
        ]
        if completed_1m.empty:
            continue

        current_price = float(completed_1m["close"].iloc[-1])
        cum_vol = int(completed_1m["volume"].sum())
        if not math.isfinite(current_price) or current_price <= 0:
            continue

        pct_change = ((current_price - prev_close) / prev_close) * 100.0
        if custom_set is None:
            if not (_scan_runners.MIN_PRICE <= current_price <= _scan_runners.MAX_PRICE):
                continue
            if cum_vol < _scan_runners.MIN_TODAY_VOL:
                continue
            if pct_change < _scan_runners.PRIMARY_GAIN_PCT - 1e-9:
                continue

        hist_1m_et = _ensure_et_index(hist_1m_by_sym.get(sym_u, pd.DataFrame()))
        if not hist_1m_et.empty:
            hist_1m_et = hist_1m_et[hist_1m_et.index.date < trade_date]
        tod_rvol = _scan_runners.compute_tod_rvol(
            cum_vol, hist_1m_et, rvol_ref_dt, lookback_days=max_rvol_days
        )
        scan_match = _scan_runners.classify_scan_match(pct_change, tod_rvol)
        if custom_set is None and scan_match is None:
            continue
        if scan_match is None:
            scan_match = "MANUAL"

        sym_weekly = _ensure_et_index(weekly_by_sym.get(sym_u, pd.DataFrame()))
        if not sym_weekly.empty:
            sym_weekly = sym_weekly[sym_weekly.index.date < week_start]

        sym_daily = _ensure_et_index(daily_by_sym.get(sym_u, pd.DataFrame()))
        if not sym_daily.empty:
            sym_daily = sym_daily[sym_daily.index.date < trade_date]

        sym_5m = _resample_5m(completed_1m)
        or_levels = _scan_runners.extract_opening_range(completed_1m, cp_dt)

        day_open = float(completed_1m["open"].iloc[0])
        gap_pct = ((day_open - prev_close) / prev_close) * 100.0
        eval_res = _scan_runners.evaluate_flags_and_levels(
            sym_weekly, sym_daily, sym_5m, current_price, gap_pct, or_levels
        )

        rr_val = eval_res["rr_ratio"]
        next_res = eval_res["next_resistance"]
        tod_rvol_val = round(tod_rvol, 2) if (tod_rvol is not None and math.isfinite(tod_rvol)) else None

        rows.append(
            {
                "Ticker": sym_u,
                "Scan Match": scan_match,
                "Price": round(current_price, 2),
                "Gain %": round(pct_change, 2),
                "Gap %": round(gap_pct, 2),
                "Today Vol": cum_vol,
                "TOD RVOL": tod_rvol_val,
                "OR Ready": bool(or_levels["or_ready"]),
                "15m HOD": or_levels["hod_15m"],
                "Pullback Low": or_levels["pullback_low"],
                "Entry Stop": or_levels["entry_stop"],
                "Entry Limit": or_levels["entry_limit"],
                "Stop Loss": or_levels["stop_loss"],
                "Risk/Share": or_levels["risk_per_share"],
                "Next Resistance": next_res,
                "R:R": rr_val,
                "Green Flags": "; ".join(eval_res["green_flags"]),
                "Red Flags": "; ".join(eval_res["red_flags"]),
                "Candles": ", ".join(eval_res["candles"]),
                "Status": eval_res["status"],
                "Rejection Reasons": "; ".join(eval_res["rejection_reasons"]),
                "_green_count": len(eval_res["green_flags"]),
                "_primary_prio": 1 if "PRIMARY" in scan_match else 0,
                "_rr_sort": float(rr_val) if rr_val is not None else 0.0,
            }
        )

    rows.sort(
        key=lambda r: (
            1 if r["Status"] == "QUALIFIED" else 0,
            r["_green_count"],
            r["_primary_prio"],
            r["_rr_sort"],
            r["Gain %"],
        ),
        reverse=True,
    )
    for r in rows:
        r.pop("_green_count", None)
        r.pop("_primary_prio", None)
        r.pop("_rr_sort", None)
    return rows


def compute_portfolio_metrics(trades: list[dict], starting_equity: float) -> dict:
    """Computes summary performance metrics over filled trades while reporting no-fills separately."""
    signals = len(trades)
    filled = [t for t in trades if t.get("status") in ("win", "loss", "eod_close")]
    no_fills = sum(1 for t in trades if t.get("status") == "no_fill")
    invalid_orders = sum(1 for t in trades if t.get("status") == "invalid")

    equity = float(starting_equity)
    peak = equity
    max_dd_pct = 0.0
    wins = 0
    gross_profit = 0.0
    gross_loss = 0.0
    r_values: list[float] = []

    for t in filled:
        pnl = float(t.get("pnl", 0.0))
        r_values.append(float(t.get("r_multiple", 0.0)))
        equity += pnl
        if equity > peak:
            peak = equity
        if peak > 0:
            dd = ((peak - equity) / peak) * 100.0
            if dd > max_dd_pct:
                max_dd_pct = dd
        if pnl > 0:
            wins += 1
            gross_profit += pnl
        elif pnl < 0:
            gross_loss += abs(pnl)

    trade_count = len(filled)
    win_rate_pct = round((wins / trade_count) * 100.0, 2) if trade_count > 0 else 0.0
    avg_r = round(sum(r_values) / trade_count, 2) if trade_count > 0 else 0.0
    if gross_loss > 0:
        profit_factor: float | None = round(gross_profit / gross_loss, 2)
    elif gross_profit > 0:
        profit_factor = None
    else:
        profit_factor = 0.0

    total_return_pct = (
        round(((equity - starting_equity) / starting_equity) * 100.0, 2)
        if starting_equity > 0
        else 0.0
    )

    return {
        "starting_equity": round(starting_equity, 2),
        "ending_equity": round(equity, 2),
        "total_return_pct": total_return_pct,
        "signals": signals,
        "trades": trade_count,
        "no_fills": no_fills,
        "invalid": invalid_orders,
        "win_rate_pct": win_rate_pct,
        "avg_r": avg_r,
        "profit_factor": profit_factor,
        "max_drawdown_pct": round(max_dd_pct, 2),
    }


def daily_superset_filter(day_bar: pd.Series, prev_close: float) -> bool:
    """Zero-lookahead superset pre-filter on a completed historical day bar."""
    if prev_close <= 0 or not math.isfinite(prev_close):
        return False
    high = float(day_bar.get("high", 0.0) or 0.0)
    low = float(day_bar.get("low", 0.0) or 0.0)
    vol = float(day_bar.get("volume", 0.0) or 0.0)
    if not (math.isfinite(high) and math.isfinite(low) and math.isfinite(vol)):
        return False
    if low > _scan_runners.MAX_PRICE or high < _scan_runners.MIN_PRICE:
        return False
    if vol < _scan_runners.MIN_TODAY_VOL:
        return False
    min_high = prev_close * (1.0 + _scan_runners.PRIMARY_GAIN_PCT / 100.0) - 1e-9
    return high >= min_high


def fetch_bars_batched(
    data_client,
    symbols: list[str],
    timeframe: TimeFrame,
    start_dt: datetime,
    end_dt: datetime,
    feed: DataFeed,
    batch_size: int = BARS_BATCH_SIZE,
) -> pd.DataFrame:
    """Fetches historical bars in URL-safe symbol batches and returns a combined DataFrame."""
    if not symbols:
        return pd.DataFrame()
    dfs: list[pd.DataFrame] = []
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
                    start=start_dt,
                    end=end_dt,
                    feed=feed,
                )
            ).df
            if df_batch is not None and not df_batch.empty:
                dfs.append(df_batch)
            if total_batches > 1 and (batch_num == 1 or batch_num % 5 == 0 or batch_num == total_batches):
                logger.info("Fetching %s bars: batch %d/%d (%d symbols)", tf_label, batch_num, total_batches, len(batch))
            else:
                logger.debug("Fetched %s bars: batch %d/%d", tf_label, batch_num, total_batches)
        except Exception as exc:
            logger.warning("Backtest bars batch %d/%d failed: %s", batch_num, total_batches, exc)
    return pd.concat(dfs) if dfs else pd.DataFrame()


def get_trading_days(data_client, start_date: date, end_date: date, feed: DataFeed) -> list[date]:
    """Determines historical US trading dates from SPY daily bars."""
    start_dt = datetime.combine(start_date, time(0, 0), tzinfo=ET_TZ)
    end_dt = datetime.combine(end_date, time(23, 59), tzinfo=ET_TZ)
    spy_df = fetch_bars_batched(data_client, ["SPY"], TimeFrame.Day, start_dt, end_dt, feed)
    if spy_df.empty:
        return []
    spy_days = _scan_runners._extract_symbol_df(spy_df, "SPY")
    if spy_days.empty:
        return []
    spy_et = _ensure_et_index(spy_days)
    return sorted({ts.date() for ts in spy_et.index if start_date <= ts.date() <= end_date})


def fetch_historical_news(
    news_client,
    symbols: list[str],
    as_of_et: datetime,
    max_per_ticker: int = 2,
) -> dict[str, str]:
    """Fetches point-in-time Alpaca news headlines bounded strictly at `as_of_et`."""
    if news_client is None or not symbols:
        return {sym: "No 72h Alpaca headline" for sym in symbols}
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
            if not headline:
                continue
            for sym in art_symbols:
                if sym in headlines_by_sym and len(headlines_by_sym[sym]) < max_per_ticker:
                    if headline not in headlines_by_sym[sym]:
                        headlines_by_sym[sym].append(headline)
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
    """Runs point-in-time DeepSeek qualification sanity check without lookahead."""
    tickers = [str(c.get("Ticker") or "").upper() for c in candidates if c.get("Ticker")]
    if not tickers:
        return {}, ""
    if not api_key:
        logger.warning("DEEPSEEK_API_KEY not set; skipping AI filter.")
        return {t: ("not_run", "") for t in tickers}, ""

    system_prompt = (
        "You are a strict risk-first analyst for The 1-Hour Trade high-volume runner strategy in a historical backtest.\n"
        "1. Judge ONLY from the provided JSON fields and '72h Catalyst Headlines'; never use outside or future memory.\n"
        "2. REJECT non-common equities (warrants, rights, units such as tickers ending in W, R, U) and reject any candidate whose headlines show offerings, dilution, ATM equity sales, reverse splits, Nasdaq non-compliance, trading halts, or pump-and-dump/spam noise.\n"
        "3. REJECT low-conviction setups: e.g., SECONDARY-only movers with modest TOD RVOL and 'No 72h Alpaca headline' or weak/non-material news, wide or sloppy structural stops where Risk/Share is excessive relative to Entry Stop, or bearish reversal warnings in 'Candles'. Keep only high-conviction breakouts backed by strong RVOL, clean structure, and material catalyst or strong technical confirmation.\n"
        "4. Strict formatting: write approved tickers (uppercase, one per line) first, followed by a line containing only 'Discarded:' and each rejected ticker with its reason. If NO candidate clears this bar, write 'NONE' on the first line above 'Discarded:' and NEVER mention any rejected ticker symbol before 'Discarded:'."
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
        return _log_run.parse_ai_decisions(ai_text, tickers), ai_text
    except Exception as exc:
        logger.warning("DeepSeek evaluation failed (%s); keeping deterministic ranking.", exc)
        return {t: ("not_run", "") for t in tickers}, ""


def _write_trades_csv(csv_path: str, trades: list[dict]) -> None:
    parent = os.path.dirname(os.path.abspath(csv_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fieldnames = [
        "date", "ticker", "scan_match", "tod_rvol", "ai_decision", "checkpoint",
        "entry_stop", "entry_limit", "entry_price", "stop_price", "initial_stop",
        "next_resistance", "rr_ratio", "qty", "exit_price", "status",
        "pnl", "r_multiple", "fill_time", "exit_time",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for t in trades:
            writer.writerow({k: t.get(k, "") for k in fieldnames})


def _group_bars_by_symbol(df: pd.DataFrame, symbols: list[str]) -> dict[str, pd.DataFrame]:
    grouped: dict[str, pd.DataFrame] = {}
    if df is None or df.empty:
        return grouped
    for sym in symbols:
        sub = _scan_runners._extract_symbol_df(df, sym)
        if not sub.empty:
            grouped[sym.upper()] = _ensure_et_index(sub)
    return grouped


def run_backtest(
    trading_client,
    data_client,
    news_client,
    start_date: date,
    end_date: date,
    feed: DataFeed = DataFeed.SIP,
    starting_equity: float = 100_000.0,
    risk_pct: float = _scan_runners.DEFAULT_RISK_PCT,
    custom_symbols: list[str] | None = None,
    max_open_positions: int = 1,
    compound: bool = True,
    limit_offset: float = 0.0,
    resistance_action: str = "tighten",
    use_ai: bool = False,
    deepseek_api_key: str = "",
    deepseek_model: str = "deepseek-chat",
    csv_path: str = "",
    db_path: str = "",
    max_rvol_days: int = 20,
) -> dict:
    """Runs the point-in-time 1-Hour Trade historical simulation over `[start_date, end_date]`."""
    validated_risk_pct = _scan_runners.validate_risk_pct(risk_pct)
    if max_open_positions < 1:
        raise ValueError(f"max_open_positions must be >= 1, got {max_open_positions}")

    custom_list = [s.upper() for s in custom_symbols] if custom_symbols else None
    symbols = custom_list if custom_list else _scan_runners.get_runner_universe(trading_client)
    trading_days = get_trading_days(data_client, start_date, end_date, feed)
    logger.info(
        "Backtest start: %s to %s | feed=%s | universe=%d | days=%d | equity=$%s | risk=%.2f%% | max_trades_day=%d",
        start_date.isoformat(),
        end_date.isoformat(),
        getattr(feed, "value", str(feed)),
        len(symbols),
        len(trading_days),
        f"{starting_equity:,.2f}",
        validated_risk_pct,
        max_open_positions,
    )

    if not symbols or not trading_days:
        summary = compute_portfolio_metrics([], starting_equity)
        if csv_path:
            _write_trades_csv(csv_path, [])
        return {"summary": summary, "trades": []}

    daily_start = datetime.combine(start_date - timedelta(days=380), time(0, 0), tzinfo=ET_TZ)
    daily_end = datetime.combine(end_date, time(23, 59), tzinfo=ET_TZ)
    weekly_start = datetime.combine(start_date - timedelta(days=735), time(0, 0), tzinfo=ET_TZ)

    daily_raw = fetch_bars_batched(data_client, symbols, TimeFrame.Day, daily_start, daily_end, feed)
    daily_by_sym = _group_bars_by_symbol(daily_raw, symbols)

    day_shortlists: dict[date, list[str]] = {}
    day_prev_close_maps: dict[date, dict[str, float]] = {}
    all_shortlisted_set: set[str] = set()

    for trade_date in trading_days:
        prev_close_map: dict[str, float] = {}
        shortlist_syms: list[str] = []
        for sym in symbols:
            sym_daily = daily_by_sym.get(sym, pd.DataFrame())
            if sym_daily.empty:
                continue
            prior_daily = sym_daily[sym_daily.index.date < trade_date]
            if prior_daily.empty:
                continue
            prev_close = float(prior_daily["close"].iloc[-1])
            if prev_close <= 0:
                continue
            prev_close_map[sym] = prev_close

            if custom_list is not None:
                shortlist_syms.append(sym)
            else:
                today_daily = sym_daily[sym_daily.index.date == trade_date]
                if not today_daily.empty and daily_superset_filter(today_daily.iloc[0], prev_close):
                    shortlist_syms.append(sym)

        day_shortlists[trade_date] = shortlist_syms
        day_prev_close_maps[trade_date] = prev_close_map
        all_shortlisted_set.update(shortlist_syms)

    all_shortlisted_syms = sorted(all_shortlisted_set)
    weekly_raw = (
        fetch_bars_batched(data_client, all_shortlisted_syms, TimeFrame.Week, weekly_start, daily_end, feed)
        if all_shortlisted_syms
        else pd.DataFrame()
    )
    weekly_by_sym = _group_bars_by_symbol(weekly_raw, all_shortlisted_syms)

    # Cache fetched 1m bars per symbol to avoid redundant downloads across consecutive days
    cached_1m_by_sym: dict[str, pd.DataFrame] = {}
    cached_1m_ranges: dict[str, tuple[datetime, datetime]] = {}

    equity = float(starting_equity)
    trades: list[dict] = []

    for day_idx, trade_date in enumerate(trading_days, start=1):
        sim_equity = equity if compound else float(starting_equity)
        prev_close_map = day_prev_close_maps.get(trade_date, {})
        shortlist_syms = day_shortlists.get(trade_date, [])

        if not shortlist_syms:
            logger.info("[%d/%d] %s | 0 candidate(s) after daily filter", day_idx, len(trading_days), trade_date.isoformat())
            continue

        req_start = datetime.combine(trade_date - timedelta(days=int(max_rvol_days * 1.6) + 7), time(9, 30), tzinfo=ET_TZ)
        req_end = datetime.combine(trade_date, EOD_CLOSE_TIME, tzinfo=ET_TZ)

        fetch_groups: dict[tuple[datetime, datetime], list[str]] = {}
        new_ranges: dict[str, tuple[datetime, datetime]] = {}
        for s in shortlist_syms:
            prev_rng = cached_1m_ranges.get(s)
            if prev_rng is None:
                fetch_groups.setdefault((req_start, req_end), []).append(s)
                new_ranges[s] = (req_start, req_end)
            else:
                prev_start, prev_end = prev_rng
                if prev_start <= req_start and prev_end >= req_end:
                    continue
                if prev_start <= req_start <= prev_end < req_end:
                    delta_start = prev_end
                    fetch_groups.setdefault((delta_start, req_end), []).append(s)
                    new_ranges[s] = (prev_start, req_end)
                else:
                    fetch_groups.setdefault((req_start, req_end), []).append(s)
                    new_ranges[s] = (req_start, req_end)

        for (win_start, win_end), win_syms in fetch_groups.items():
            fetched_1m = fetch_bars_batched(data_client, win_syms, TimeFrame.Minute, win_start, win_end, feed)
            newly_grouped = _group_bars_by_symbol(fetched_1m, win_syms)
            for s in win_syms:
                if s in newly_grouped and not newly_grouped[s].empty:
                    existing = cached_1m_by_sym.get(s, pd.DataFrame())
                    combined = pd.concat([existing, newly_grouped[s]]) if not existing.empty else newly_grouped[s]
                    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
                    cached_1m_by_sym[s] = combined
                else:
                    cached_1m_by_sym.setdefault(s, pd.DataFrame())
                cached_1m_ranges[s] = new_ranges[s]

        day_1m_map = {s: cached_1m_by_sym.get(s, pd.DataFrame()) for s in shortlist_syms}
        hist_1m_map = {s: cached_1m_by_sym.get(s, pd.DataFrame()) for s in shortlist_syms}

        entered_today = 0
        attempted_syms_today: set[str] = set()
        committed_notional = 0.0
        day_pnl = 0.0

        for cp_time in SCAN_CHECKPOINTS:
            if entered_today >= max_open_positions:
                break
            remaining_day_1m = {s: df for s, df in day_1m_map.items() if s not in attempted_syms_today}
            if not remaining_day_1m:
                break

            cp_rows = evaluate_checkpoint(
                trade_date=trade_date,
                cp_time=cp_time,
                day_1m_bars_by_sym=remaining_day_1m,
                hist_1m_by_sym=hist_1m_map,
                weekly_by_sym=weekly_by_sym,
                daily_by_sym=daily_by_sym,
                prev_close_map=prev_close_map,
                custom_symbols=custom_list,
                max_rvol_days=max_rvol_days,
            )

            exec_id = f"bt_{trade_date.isoformat()}_{cp_time.strftime('%H%M')}"
            if db_path and cp_rows:
                _log_run.handle_event(
                    db_path,
                    "log-scan",
                    {
                        "run_date": trade_date.isoformat(),
                        "pass_type": "orb_entry",
                        "execution_id": exec_id,
                        "rows": cp_rows,
                        "summary": f"Backtest {cp_time.strftime('%H:%M')} ET scan ({len(cp_rows)} rows)",
                    },
                )

            qualified = [r for r in cp_rows if r.get("Status") == "QUALIFIED"]
            if not qualified:
                continue

            ai_decisions: dict[str, tuple[str, str]] = {r["Ticker"]: ("not_run", "") for r in qualified}
            ai_text = ""
            if use_ai:
                cp_dt = datetime.combine(trade_date, cp_time, tzinfo=ET_TZ)
                news_map = fetch_historical_news(news_client, [r["Ticker"] for r in qualified], cp_dt)
                for r in qualified:
                    r["72h Catalyst Headlines"] = news_map.get(r["Ticker"], "No 72h Alpaca headline")
                ai_decisions, ai_text = evaluate_with_deepseek(qualified, deepseek_api_key, model=deepseek_model)
                kept_set = {t for t, (dec, _) in ai_decisions.items() if dec == "kept"}
                if any(dec != "not_run" for dec, _ in ai_decisions.values()):
                    qualified = [r for r in qualified if r["Ticker"] in kept_set]

            if db_path:
                _log_run.handle_event(
                    db_path,
                    "log-ai",
                    {
                        "run_date": trade_date.isoformat(),
                        "pass_type": "orb_entry",
                        "execution_id": exec_id,
                        "evaluated_tickers": [r["Ticker"] for r in cp_rows if r.get("Status") == "QUALIFIED"],
                        "ai_output": ai_text,
                    },
                )

            cp_dt = datetime.combine(trade_date, cp_time, tzinfo=ET_TZ)
            for cand in qualified:
                if entered_today >= max_open_positions:
                    break
                sym = cand["Ticker"]
                if sym in attempted_syms_today:
                    continue

                remaining_bp = max(0.0, sim_equity - committed_notional)
                try:
                    plan = _place_oto.build_oto_plan(
                        symbol=sym,
                        hod_15m=float(cand["15m HOD"]),
                        pullback_low=float(cand["Pullback Low"]),
                        live_price=float(cand["Price"]),
                        equity=sim_equity,
                        buying_power=remaining_bp,
                        risk_pct=validated_risk_pct,
                        limit_offset=limit_offset,
                        next_resistance=cand.get("Next Resistance"),
                        open_1hr_symbols=attempted_syms_today,
                        active_1hr_count=entered_today,
                        max_open_positions=max_open_positions,
                    )
                except ValueError as exc:
                    logger.debug("  %s @ %s rejected by build_oto_plan: %s", sym, cp_time.strftime("%H:%M"), exc)
                    continue

                sim_res = simulate_one_hour_trade(
                    symbol=sym,
                    plan=plan,
                    day_1m_bars=day_1m_map.get(sym, pd.DataFrame()),
                    submit_dt=cp_dt,
                    next_resistance=cand.get("Next Resistance"),
                    resistance_action=resistance_action,
                )

                ai_dec = ai_decisions.get(sym, ("not_run", ""))[0]
                trade_record = {
                    "date": trade_date.isoformat(),
                    "ticker": sym,
                    "scan_match": cand.get("Scan Match", ""),
                    "tod_rvol": cand.get("TOD RVOL"),
                    "ai_decision": ai_dec,
                    "checkpoint": cp_time.strftime("%H:%M"),
                    "entry_stop": plan["entry_stop"],
                    "entry_limit": plan["entry_limit"],
                    "entry_price": sim_res["entry_price"],
                    "stop_price": sim_res["stop_price"],
                    "initial_stop": sim_res["initial_stop"],
                    "next_resistance": cand.get("Next Resistance"),
                    "rr_ratio": plan.get("rr_ratio"),
                    "qty": sim_res["qty"],
                    "exit_price": sim_res["exit_price"],
                    "status": sim_res["status"],
                    "pnl": sim_res["pnl"],
                    "r_multiple": sim_res["r_multiple"],
                    "fill_time": sim_res["fill_time"],
                    "exit_time": sim_res["exit_time"],
                }
                trades.append(trade_record)
                entered_today += 1
                attempted_syms_today.add(sym)
                committed_notional += plan["qty"] * plan["entry_limit"]
                day_pnl += sim_res["pnl"]

                logger.info(
                    "  %s %s @ %s | qty=%d stop_entry=$%.2f fill=%s exit=%s (%s) pnl=$%+.2f (%+.2fR)",
                    trade_date.isoformat(),
                    sym,
                    cp_time.strftime("%H:%M"),
                    sim_res["qty"],
                    plan["entry_stop"],
                    f"${sim_res['entry_price']:.2f}" if sim_res["entry_price"] is not None else "none",
                    f"${sim_res['exit_price']:.2f}" if sim_res["exit_price"] is not None else "none",
                    sim_res["status"],
                    sim_res["pnl"],
                    sim_res["r_multiple"],
                )

                if db_path:
                    bt_order_id = f"bt_{trade_date.strftime('%Y%m%d')}_{sym}_{cp_time.strftime('%H%M')}"
                    _log_run.handle_event(
                        db_path,
                        "log-order",
                        {
                            "run_date": trade_date.isoformat(),
                            "pass_type": "orb_entry",
                            "execution_id": exec_id,
                            "ticker": sym,
                            "executed": True,
                            "status": "filled" if sim_res["status"] != "no_fill" else "canceled",
                            "order_id": bt_order_id,
                            "order_detail": f"qty={sim_res['qty']} status={sim_res['status']} pnl={sim_res['pnl']}",
                        },
                    )
                    if sim_res["status"] != "no_fill":
                        _log_run.handle_event(
                            db_path,
                            "register-trade",
                            {
                                "run_date": trade_date.isoformat(),
                                "symbol": sym,
                                "entry_order_id": bt_order_id,
                                "client_order_id": f"1hr_{sym}_{trade_date.strftime('%Y%m%d')}",
                                "qty": sim_res["qty"],
                                "entry_price": sim_res["entry_price"],
                                "initial_stop": sim_res["initial_stop"],
                                "current_stop": sim_res["stop_price"],
                                "next_resistance": cand.get("Next Resistance"),
                                "state": "CLOSED",
                                "last_action": f"{sim_res['status']}@{sim_res['exit_time']}",
                            },
                        )

        equity += day_pnl

    summary = compute_portfolio_metrics(trades, starting_equity)
    if csv_path:
        _write_trades_csv(csv_path, trades)
    return {"summary": summary, "trades": trades}


def build_arg_parser() -> argparse.ArgumentParser:
    default_end = datetime.now(ET_TZ).date() - timedelta(days=1)
    default_start = default_end - timedelta(days=30)
    parser = argparse.ArgumentParser(
        description="Historical backtester for The 1-Hour Trade High Volume Runner pipeline"
    )
    parser.add_argument("tickers", nargs="*", help="Optional specific tickers to backtest")
    parser.add_argument(
        "--start",
        "--start-date",
        dest="start",
        default=default_start.isoformat(),
        help="Start date YYYY-MM-DD (default: 30 days before end).",
    )
    parser.add_argument(
        "--end",
        "--end-date",
        dest="end",
        default=default_end.isoformat(),
        help="End date YYYY-MM-DD (default: yesterday ET).",
    )
    parser.add_argument("--equity", type=float, default=100_000.0, help="Starting equity in USD (default: 100000).")
    parser.add_argument(
        "--risk-pct",
        type=float,
        default=_scan_runners.DEFAULT_RISK_PCT,
        help="Fixed percentage of equity risked per trade in [1.0, 3.0] (default: 2.0).",
    )
    parser.add_argument(
        "--feed",
        choices=["sip", "iex"],
        default="sip",
        help="Alpaca historical bar feed (default: sip).",
    )
    parser.add_argument(
        "--max-open-positions",
        type=int,
        default=1,
        help="Maximum trades entered per trading day (default: 1).",
    )
    parser.add_argument(
        "--no-compound",
        action="store_true",
        help="Size all trades off starting equity instead of compounding.",
    )
    parser.add_argument(
        "--limit-offset",
        type=float,
        default=0.0,
        help="Optional dollar offset above entry_stop for Stop-Limit order (default: 0.0).",
    )
    parser.add_argument(
        "--resistance-action",
        choices=["tighten", "exit"],
        default="tighten",
        help="Action when price reaches daily resistance (default: tighten).",
    )
    parser.add_argument(
        "--use-ai",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable DeepSeek catalyst check on qualified runners (default: disabled).",
    )
    parser.add_argument(
        "--deepseek-model",
        default="deepseek-chat",
        help="DeepSeek model used when --use-ai is enabled (default: deepseek-chat).",
    )
    parser.add_argument("--json", action="store_true", dest="json_output", help="Emit JSON report.")
    parser.add_argument("--csv", default="", help="Optional path to write per-trade CSV.")
    parser.add_argument("--db", default="", help="Optional SQLite DB path (separate from live logs).")
    parser.add_argument(
        "--log-file",
        default="",
        help="Optional path to write detailed run log (default: /workspace/logs/one-hour-trade or n8n/one-hour-trade/logs).",
    )
    parser.add_argument("--no-log-file", action="store_true", help="Disable writing a .log file.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print DEBUG details to stderr.")
    parser.add_argument("-q", "--quiet", action="store_true", help="Suppress INFO progress on stderr.")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    try:
        start_date = date.fromisoformat(args.start)
        end_date = date.fromisoformat(args.end)
    except ValueError as exc:
        parser.error(f"Invalid date format: {exc}")

    if start_date > end_date:
        print("Error: --start/--start-date must be <= --end.", file=sys.stderr)
        sys.exit(1)

    try:
        _scan_runners.validate_risk_pct(args.risk_pct)
    except ValueError as exc:
        parser.error(str(exc))

    if args.max_open_positions < 1:
        parser.error("--max-open-positions must be >= 1.")

    if not math.isfinite(args.equity) or args.equity <= 0:
        parser.error("--equity must be a finite positive number.")

    if not math.isfinite(args.limit_offset) or args.limit_offset < 0:
        parser.error("--limit-offset must be a finite non-negative number.")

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

    trading_client, data_client = _scan_runners.get_clients()
    news_client = None
    if args.use_ai:
        api_key = os.environ.get("ALPACA_API_KEY") or os.environ.get("APCA_API_KEY_ID")
        secret_key = os.environ.get("ALPACA_SECRET_KEY") or os.environ.get("APCA_API_SECRET_KEY")
        if api_key and secret_key:
            news_client = NewsClient(api_key, secret_key)

    feed = DataFeed.SIP if args.feed == "sip" else DataFeed.IEX
    custom_syms = [t.upper() for t in args.tickers] if args.tickers else None

    result = run_backtest(
        trading_client=trading_client,
        data_client=data_client,
        news_client=news_client,
        start_date=start_date,
        end_date=end_date,
        feed=feed,
        starting_equity=args.equity,
        risk_pct=args.risk_pct,
        custom_symbols=custom_syms,
        max_open_positions=args.max_open_positions,
        compound=not args.no_compound,
        limit_offset=args.limit_offset,
        resistance_action=args.resistance_action,
        use_ai=args.use_ai,
        deepseek_api_key=deepseek_key,
        deepseek_model=args.deepseek_model,
        csv_path=args.csv,
        db_path=args.db,
    )

    s = result["summary"]
    pf_display = "inf" if s["profit_factor"] is None else s["profit_factor"]
    summary_lines = [
        f"Range:           {start_date.isoformat()} to {end_date.isoformat()} ({args.feed.upper()})",
        f"Flags:           max_trades_day={args.max_open_positions} | resistance={args.resistance_action} | use_ai={args.use_ai}",
        f"Starting Equity: ${s['starting_equity']:,.2f}",
        f"Ending Equity:   ${s['ending_equity']:,.2f} ({s['total_return_pct']:+.2f}%)",
        (
            f"Signals:         {s['signals']} | Filled Trades: {s['trades']} | "
            f"No-Fills: {s['no_fills']} | Invalid: {s['invalid']}"
        ),
        f"Win Rate:        {s['win_rate_pct']:.2f}% | Avg R: {s['avg_r']:+.2f}R | Profit Factor: {pf_display}",
        f"Max Drawdown:    {s['max_drawdown_pct']:.2f}%",
    ]

    if args.json_output:
        print(json.dumps(result, indent=2, allow_nan=False))
        return

    print("\n=== 1-HOUR TRADE BACKTEST SUMMARY ===")
    for line in summary_lines:
        print(line)
    print("=====================================\n")
    if result["trades"]:
        print(_scan_runners.format_dataframe_table(pd.DataFrame(result["trades"])))


if __name__ == "__main__":
    main()
