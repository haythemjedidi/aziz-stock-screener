#!/usr/bin/env python3
"""
Historical Two-Pass Pipeline Backtester for the Andrew Aziz Screener.

Reconstructs 08:45 ET pre-market scans, optional DeepSeek catalyst filtering,
09:35 ET opening-range checks, and 09:36-16:00 ET bracket order simulations
point-in-time using Alpaca historical bars and bounded Alpaca news.
"""

import math
import os
import sys
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.place_order import MIN_STOP_DISTANCE as ORDER_MIN_STOP_DISTANCE
from scripts.scan_gappers import (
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
    resolve_scan_symbols,
)

ET_TZ = ZoneInfo("America/New_York")
BARS_BATCH_SIZE = 200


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
    for i in range(0, len(symbols), batch_size):
        batch = symbols[i : i + batch_size]
        try:
            df_batch = data_client.get_stock_bars(
                StockBarsRequest(
                    symbol_or_symbols=batch,
                    timeframe=timeframe,
                    start=start,
                    end=end,
                    feed=feed,
                )
            ).df
            if not df_batch.empty:
                dfs.append(df_batch)
        except Exception as exc:
            print(f"[Warning] Backtest bars batch {i} failed: {exc}", file=sys.stderr)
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
        bars = bars.between_time("09:36", "16:00")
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


def compute_portfolio_metrics(trades: list[dict], starting_equity: float) -> dict:
    """Computes summary performance metrics over filled trades while reporting no-fills separately."""
    signals = len(trades)
    filled = [t for t in trades if t.get("status") in ("win", "loss", "eod_close")]
    no_fills = sum(1 for t in trades if t.get("status") == "no_fill")

    equity = float(starting_equity)
    peak = equity
    max_dd_pct = 0.0
    wins = 0
    gross_profit = 0.0
    gross_loss = 0.0
    r_values = []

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
        profit_factor = round(gross_profit / gross_loss, 2)
    elif gross_profit > 0:
        profit_factor = float("inf")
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
        "win_rate_pct": win_rate_pct,
        "avg_r": avg_r,
        "profit_factor": profit_factor,
        "max_drawdown_pct": round(max_dd_pct, 2),
    }
