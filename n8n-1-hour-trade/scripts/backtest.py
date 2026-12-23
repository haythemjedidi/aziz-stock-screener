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
    """Returns default `.log` file path in `/workspace/logs` (Docker) or `n8n-1-hour-trade/logs`."""
    stamp = (now or datetime.now(ET_TZ)).strftime("%Y%m%d_%H%M%S")
    filename = f"backtest_{stamp}.log"
    if os.path.isdir("/workspace/logs") and os.access("/workspace/logs", os.W_OK):
        return os.path.join("/workspace/logs", filename)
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
