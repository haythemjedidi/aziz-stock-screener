import csv
import importlib.util
import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import date, datetime, time, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd
from alpaca.data.timeframe import TimeFrameUnit

ET_TZ = ZoneInfo("America/New_York")
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ONE_HOUR_SCRIPTS = os.path.join(REPO_ROOT, "n8n", "one-hour-trade", "scripts")


def _load_mod(filename: str, alias: str):
    if alias in sys.modules:
        return sys.modules[alias]
    path = os.path.join(ONE_HOUR_SCRIPTS, filename)
    spec = importlib.util.spec_from_file_location(alias, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def _bars_df(rows: list[tuple[str, float, float, float, float, int]]) -> pd.DataFrame:
    return pd.DataFrame(
        [(o, h, l, c, v) for _, o, h, l, c, v in rows],
        columns=["open", "high", "low", "close", "volume"],
        index=pd.DatetimeIndex([pd.Timestamp(ts, tz=ET_TZ) for ts, *_ in rows], name="timestamp"),
    )


def _clean_daily_and_weekly(trade_date: date, resistance_high: float = 7.00):
    weekly_dates = pd.date_range("2025-09-01", periods=68, freq="W-MON", tz=ET_TZ)
    weekly_dates = [d for d in weekly_dates if d.date() < (trade_date - timedelta(days=trade_date.weekday()))]
    w_rows = []
    for idx, dt in enumerate(weekly_dates):
        low = 4.50
        high = 4.90 if idx >= len(weekly_dates) - 25 else 5.05
        if idx == len(weekly_dates) - 45 and resistance_high is not None:
            high = resistance_high
        w_rows.append((4.70, high, low, 4.75, 100_000))
    weekly_df = pd.DataFrame(
        w_rows,
        columns=["open", "high", "low", "close", "volume"],
        index=pd.DatetimeIndex(weekly_dates, name="timestamp"),
    )

    daily_dates = pd.bdate_range(end=trade_date - timedelta(days=1), periods=260, tz=ET_TZ)
    d_rows = []
    for idx, dt in enumerate(daily_dates):
        close = 4.75 if idx >= len(daily_dates) - 60 else 4.65
        high = 4.90 if idx >= len(daily_dates) - 60 else 4.80
        low = 4.50
        vol = 50_000 if idx >= len(daily_dates) - 60 else 150_000
        if idx == len(daily_dates) - 90 and resistance_high is not None:
            high = resistance_high
        d_rows.append((4.65, high, low, close, vol))
    daily_df = pd.DataFrame(
        d_rows,
        columns=["open", "high", "low", "close", "volume"],
        index=pd.DatetimeIndex(daily_dates, name="timestamp"),
    )
    return weekly_df, daily_df


class TestBacktestCore(unittest.TestCase):
    def setUp(self):
        self.bt = _load_mod("backtest.py", "one_hour_backtest")

    def test_simulate_stop_limit_gap_skip_and_conservative_fill_and_stale_cancel(self):
        plan = {
            "entry_stop": 5.16,
            "entry_limit": 5.16,
            "stop_loss": 4.84,
            "risk_per_share": 0.32,
            "qty": 1000,
        }
        submit_dt = datetime(2026, 12, 23, 9, 45, tzinfo=ET_TZ)

        # Case 1: 09:45 gaps over entry_limit without touching <= 5.16, 09:46 touches & fills at 5.16,
        # and hits stop_loss on same bar -> immediate loss at 4.84.
        bars_gap_then_stop = _bars_df([
            ("2026-12-23 09:45:00", 5.25, 5.30, 5.20, 5.22, 10_000),
            ("2026-12-23 09:46:00", 5.10, 5.18, 4.80, 4.85, 12_000),
            ("2026-12-23 09:47:00", 4.90, 5.50, 4.88, 5.40, 15_000),
        ])
        res1 = self.bt.simulate_one_hour_trade("DGLY", plan, bars_gap_then_stop, submit_dt, next_resistance=7.00)
        self.assertEqual(res1["status"], "loss")
        self.assertEqual(res1["fill_time"], "09:46")
        self.assertEqual(res1["entry_price"], 5.16)
        self.assertEqual(res1["exit_price"], 4.84)
        self.assertEqual(res1["pnl"], -320.0)
        self.assertEqual(res1["r_multiple"], -1.0)

        # Case 2: Never fills before 10:15 ET -> canceled as no_fill at 10:15
        bars_unfilled = _bars_df([
            ("2026-12-23 09:45:00", 5.05, 5.12, 5.00, 5.08, 5_000),
            ("2026-12-23 10:14:00", 5.08, 5.14, 5.02, 5.10, 4_000),
            ("2026-12-23 10:15:00", 5.12, 5.30, 5.11, 5.28, 9_000),
        ])
        res2 = self.bt.simulate_one_hour_trade("DGLY", plan, bars_unfilled, submit_dt, next_resistance=7.00)
        self.assertEqual(res2["status"], "no_fill")
        self.assertEqual(res2["exit_time"], "10:15")
        self.assertEqual(res2["pnl"], 0.0)

    def test_simulate_advances_breakeven_trails_hod_and_holds_day_stop_past_1030(self):
        plan = {
            "entry_stop": 5.16,
            "entry_limit": 5.16,
            "stop_loss": 4.84,
            "risk_per_share": 0.32,
            "qty": 1000,
        }
        submit_dt = datetime(2026, 12, 23, 9, 45, tzinfo=ET_TZ)

        # 09:45 fills at 5.16, pushes to 5.35.
        # 09:46 pulls back red (close 5.22 < open 5.32), low 5.20 > stop 4.84.
        # 09:47 resumes above 5.35 (close 5.40) -> triggers BE move to 5.16 (active from 09:48).
        # 09:50 5m candle prints higher pullback low 5.34 (open 5.40, close 5.36).
        # 09:55 5m candle breaks to new HOD 5.70 (close 5.66) -> trails stop to 5.33 (5.34 - 0.01), active from 10:00.
        # 10:35 drops through 5.33 (after 10:30 stop trailing ended, DAY stop 5.33 still active!).
        bars_trail = _bars_df([
            ("2026-12-23 09:45:00", 5.12, 5.35, 5.10, 5.32, 20_000),
            ("2026-12-23 09:46:00", 5.32, 5.33, 5.20, 5.22, 10_000),
            ("2026-12-23 09:47:00", 5.23, 5.42, 5.22, 5.40, 15_000),
            ("2026-12-23 09:50:00", 5.40, 5.41, 5.34, 5.36, 9_000),
            ("2026-12-23 09:55:00", 5.37, 5.70, 5.36, 5.66, 25_000),
            ("2026-12-23 10:35:00", 5.60, 5.62, 5.30, 5.31, 12_000),
            ("2026-12-23 15:59:00", 5.31, 5.35, 5.25, 5.28, 8_000),
        ])
        res = self.bt.simulate_one_hour_trade(
            "DGLY", plan, bars_trail, submit_dt, next_resistance=7.00, resistance_action="tighten"
        )
        self.assertEqual(res["status"], "win")
        self.assertEqual(res["fill_time"], "09:45")
        self.assertEqual(res["exit_time"], "10:35")
        self.assertGreaterEqual(res["exit_price"], 5.16)
        self.assertEqual(res["stop_price"], 5.33)
        self.assertEqual(res["exit_price"], 5.33)
        self.assertEqual(res["pnl"], 170.0)

        # Also test non-retroactive stop advance: if 09:47 bar itself has low=5.14 < 5.16 BE stop,
        # 09:47 moved BE AFTER close/evaluation, so 09:47 must NOT stop out at 5.16!
        bars_non_retro = _bars_df([
            ("2026-12-23 09:45:00", 5.12, 5.35, 5.10, 5.32, 20_000),
            ("2026-12-23 09:46:00", 5.32, 5.33, 5.20, 5.22, 10_000),
            ("2026-12-23 09:47:00", 5.23, 5.42, 5.14, 5.40, 15_000),
            ("2026-12-23 15:59:00", 5.40, 5.50, 5.35, 5.48, 8_000),
        ])
        res_nr = self.bt.simulate_one_hour_trade(
            "DGLY", plan, bars_non_retro, submit_dt, next_resistance=7.00, resistance_action="tighten"
        )
        self.assertEqual(res_nr["status"], "eod_close")
        self.assertEqual(res_nr["exit_price"], 5.48)

        # Also test resistance_action="exit"
        bars_res_exit = _bars_df([
            ("2026-12-23 09:45:00", 5.12, 5.35, 5.10, 5.32, 20_000),
            ("2026-12-23 09:50:00", 5.32, 6.99, 5.30, 6.95, 30_000),
            ("2026-12-23 15:59:00", 6.00, 6.05, 5.90, 5.95, 5_000),
        ])
        res_ex = self.bt.simulate_one_hour_trade(
            "DGLY", plan, bars_res_exit, submit_dt, next_resistance=7.00, resistance_action="exit"
        )
        self.assertEqual(res_ex["status"], "win")
        self.assertEqual(res_ex["exit_time"], "09:50")
        self.assertEqual(res_ex["exit_price"], 6.95)

    def test_evaluate_checkpoint_excludes_cp_dt_bar_and_handles_custom_symbols(self):
        trade_date = date(2026, 12, 23)
        weekly_df, daily_df = _clean_daily_and_weekly(trade_date, resistance_high=7.00)

        # 09:30..09:44 bars form 15m HOD = 5.15, pullback_low = 4.85.
        # 09:45:00 bar has high = 9.99 -> MUST NOT leak into 09:45 checkpoint!
        min_rows = []
        for minute in range(30, 45):
            high = 5.15 if minute == 36 else 5.05
            low = 4.85 if minute == 41 else 4.92
            close = 5.08 if minute == 44 else 5.00
            min_rows.append((f"2026-12-23 09:{minute:02d}:00", 4.98, high, low, close, 3_000))
        min_rows.append(("2026-12-23 09:45:00", 5.20, 9.99, 5.18, 9.50, 50_000))
        day_1m = _bars_df(min_rows)

        # Historical 1m bars on 2 prior days: 1,000 total volume in 09:30..09:44 -> today 45,000 = 45x >= 30x!
        hist_rows = []
        for d_str in ("2026-12-21", "2026-12-22"):
            hist_rows.append((f"{d_str} 09:35:00", 4.70, 4.75, 4.65, 4.72, 1_000))
        hist_1m = _bars_df(hist_rows)

        # Full-market checkpoint at 09:45 ET
        cands = self.bt.evaluate_checkpoint(
            trade_date=trade_date,
            cp_time=time(9, 45),
            day_1m_bars_by_sym={"DGLY": day_1m},
            hist_1m_by_sym={"DGLY": hist_1m},
            weekly_by_sym={"DGLY": weekly_df},
            daily_by_sym={"DGLY": daily_df},
            prev_close_map={"DGLY": 4.75},
            custom_symbols=None,
        )
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0]["15m HOD"], 5.15)
        self.assertEqual(cands[0]["Entry Stop"], 5.16)
        self.assertEqual(cands[0]["Status"], "QUALIFIED")

        # Test custom_symbols bypasses $1-$10 / 30k / +4% bounds and gets MANUAL scan_match
        low_vol_1m = _bars_df([
            ("2026-12-23 09:30:00", 12.00, 12.20, 11.90, 12.10, 500),
            ("2026-12-23 09:44:00", 12.05, 12.15, 11.95, 12.10, 500),
        ])
        manual_cands = self.bt.evaluate_checkpoint(
            trade_date=trade_date,
            cp_time=time(9, 45),
            day_1m_bars_by_sym={"NVDA": low_vol_1m},
            hist_1m_by_sym={"NVDA": hist_1m},
            weekly_by_sym={"NVDA": weekly_df},
            daily_by_sym={"NVDA": daily_df},
            prev_close_map={"NVDA": 12.00},
            custom_symbols=["NVDA"],
        )
        self.assertEqual(len(manual_cands), 1)
        self.assertEqual(manual_cands[0]["Scan Match"], "MANUAL")

    def test_compute_portfolio_metrics_excludes_no_fills_from_win_rate(self):
        trades = [
            {"status": "win", "pnl": 600.0, "r_multiple": 3.0},
            {"status": "no_fill", "pnl": 0.0, "r_multiple": 0.0},
            {"status": "loss", "pnl": -200.0, "r_multiple": -1.0},
            {"status": "eod_close", "pnl": 100.0, "r_multiple": 0.5},
            {"status": "invalid", "pnl": 0.0, "r_multiple": 0.0},
        ]
        m = self.bt.compute_portfolio_metrics(trades, starting_equity=10_000.0)
        self.assertEqual(m["starting_equity"], 10_000.0)
        self.assertEqual(m["ending_equity"], 10_500.0)
        self.assertEqual(m["total_return_pct"], 5.0)
        self.assertEqual(m["signals"], 5)
        self.assertEqual(m["trades"], 3)
        self.assertEqual(m["no_fills"], 1)
        self.assertEqual(m["invalid"], 1)
        self.assertEqual(m["win_rate_pct"], 66.67)
        self.assertEqual(m["avg_r"], 0.83)
        self.assertEqual(m["profit_factor"], 3.5)
        self.assertEqual(m["max_drawdown_pct"], 1.89)


class TestBacktestOrchestrator(unittest.TestCase):
    def setUp(self):
        self.bt = _load_mod("backtest.py", "one_hour_backtest")

    def test_daily_superset_filter_captures_sub_dollar_gap_up_and_drops_flat_days(self):
        self.assertTrue(
            self.bt.daily_superset_filter(
                pd.Series({"open": 1.10, "high": 2.20, "low": 1.05, "close": 1.90, "volume": 50_000}),
                prev_close=0.80,
            )
        )
        self.assertFalse(
            self.bt.daily_superset_filter(
                pd.Series({"open": 5.00, "high": 5.15, "low": 4.90, "close": 5.10, "volume": 50_000}),
                prev_close=5.00,
            )
        )
        self.assertFalse(
            self.bt.daily_superset_filter(
                pd.Series({"open": 11.00, "high": 14.00, "low": 10.50, "close": 13.00, "volume": 100_000}),
                prev_close=12.00,
            )
        )
        self.assertFalse(
            self.bt.daily_superset_filter(
                pd.Series({"open": 4.00, "high": 5.00, "low": 3.90, "close": 4.80, "volume": 25_000}),
                prev_close=4.00,
            )
        )

    def test_run_backtest_single_trade_default_and_interleaved_two_slots_and_exports(self):
        day1 = date(2026, 12, 22)
        day2 = date(2026, 12, 23)
        w_aaa, d_aaa = _clean_daily_and_weekly(day1, resistance_high=7.00)
        w_bbb, d_bbb = _clean_daily_and_weekly(day1, resistance_high=7.50)

        # Day 1 and Day 2 daily bars (include day1 & day2 rows)
        day1_d_row_a = pd.DataFrame(
            [(4.95, 5.80, 4.85, 5.60, 200_000)],
            columns=["open", "high", "low", "close", "volume"],
            index=pd.DatetimeIndex([pd.Timestamp("2026-12-22 00:00:00", tz=ET_TZ)], name="timestamp"),
        )
        day2_d_row_a = pd.DataFrame(
            [(5.70, 6.20, 5.60, 6.00, 220_000)],
            columns=["open", "high", "low", "close", "volume"],
            index=pd.DatetimeIndex([pd.Timestamp("2026-12-23 00:00:00", tz=ET_TZ)], name="timestamp"),
        )
        day1_d_row_b = pd.DataFrame(
            [(4.90, 5.90, 4.85, 5.50, 180_000)],
            columns=["open", "high", "low", "close", "volume"],
            index=pd.DatetimeIndex([pd.Timestamp("2026-12-22 00:00:00", tz=ET_TZ)], name="timestamp"),
        )
        day2_d_row_b = pd.DataFrame(
            [(4.90, 5.00, 4.85, 4.92, 10_000)],
            columns=["open", "high", "low", "close", "volume"],
            index=pd.DatetimeIndex([pd.Timestamp("2026-12-23 00:00:00", tz=ET_TZ)], name="timestamp"),
        )
        full_d_aaa = pd.concat([d_aaa, day1_d_row_a, day2_d_row_a])
        full_d_bbb = pd.concat([d_bbb, day1_d_row_b, day2_d_row_b])

        # SPY calendar bars
        spy_d = pd.DataFrame(
            [(500.0, 502.0, 499.0, 501.0, 1_000_000), (501.0, 503.0, 500.0, 502.0, 1_000_000)],
            columns=["open", "high", "low", "close", "volume"],
            index=pd.DatetimeIndex(
                [pd.Timestamp("2026-12-22 00:00:00", tz=ET_TZ), pd.Timestamp("2026-12-23 00:00:00", tz=ET_TZ)],
                name="timestamp",
            ),
        )

        def _make_1m_day(
            day_str: str,
            base_prev: float,
            fill_at_0945: bool = True,
            break_at_0947: bool = False,
            vol_per_min: int = 3_000,
        ):
            rows = []
            if break_at_0947:
                # 09:30..09:44: flat (+1%, below +4% threshold), HOD=base_prev+0.12, PB low=base_prev+0.02
                for m in range(30, 45):
                    hi = base_prev + 0.12 if m == 36 else base_prev + 0.08
                    lo = base_prev + 0.02 if m == 41 else base_prev + 0.04
                    cl = base_prev + 0.05
                    rows.append((f"{day_str} 09:{m:02d}:00", base_prev + 0.05, hi, lo, cl, 2_000))
                # 09:45..09:46: surges to +6% (base_prev+0.30 at 09:46) while still < entry_stop? Wait: 15m HOD is base_prev+0.12!
                # Wait: if 09:46 closes above 15m HOD=base_prev+0.12, evaluate_checkpoint marks Already Extended!
                # To qualify at 09:47, 15m HOD must remain > 09:46 close while 09:46 gain >= +6%:
                # e.g., 09:36 spike to base_prev+0.40 (HOD), 09:41 pullback to base_prev+0.10, 09:44 close base_prev+0.12 (+2.5%),
                # then 09:46 rises to base_prev+0.35 (+7.4%, still < entry_stop base_prev+0.41)!
                rows = []
                for m in range(30, 45):
                    hi = base_prev + 0.40 if m == 36 else base_prev + 0.18
                    lo = base_prev + 0.10 if m == 41 else base_prev + 0.11
                    cl = base_prev + 0.12 if m == 44 else base_prev + 0.14
                    rows.append((f"{day_str} 09:{m:02d}:00", base_prev + 0.13, hi, lo, cl, 2_000))
                rows.append((f"{day_str} 09:45:00", base_prev + 0.12, base_prev + 0.25, base_prev + 0.11, base_prev + 0.22, 5_000))
                rows.append((f"{day_str} 09:46:00", base_prev + 0.22, base_prev + 0.36, base_prev + 0.20, base_prev + 0.35, 10_000))
                rows.append((f"{day_str} 09:47:00", base_prev + 0.35, base_prev + 0.55, base_prev + 0.33, base_prev + 0.52, 12_000))
                rows.append((f"{day_str} 15:59:00", base_prev + 0.50, base_prev + 0.60, base_prev + 0.48, base_prev + 0.55, 8_000))
                return _bars_df(rows)

            # 09:30..09:44: HOD base_prev+0.40, PB low base_prev+0.10, close >= +6% at 09:44
            for m in range(30, 45):
                hi = base_prev + 0.40 if m == 36 else base_prev + 0.38
                lo = base_prev + 0.10 if m == 41 else base_prev + 0.17
                cl = base_prev + 0.36 if m == 44 else base_prev + 0.25
                rows.append((f"{day_str} 09:{m:02d}:00", base_prev + 0.23, hi, lo, cl, vol_per_min))
            if fill_at_0945:
                rows.append((f"{day_str} 09:45:00", base_prev + 0.35, base_prev + 0.60, base_prev + 0.33, base_prev + 0.58, 15_000))
                rows.append((f"{day_str} 09:46:00", base_prev + 0.58, base_prev + 0.59, base_prev + 0.45, base_prev + 0.48, 10_000))
                rows.append((f"{day_str} 09:47:00", base_prev + 0.49, base_prev + 0.70, base_prev + 0.48, base_prev + 0.68, 15_000))
                rows.append((f"{day_str} 15:59:00", base_prev + 0.65, base_prev + 0.75, base_prev + 0.62, base_prev + 0.73, 10_000))
            return _bars_df(rows)

        # Prior 1m bars for 30x TOD RVOL
        hist_1m = _bars_df([("2026-12-21 09:35:00", 4.70, 4.75, 4.65, 4.72, 1_000)])
        min_aaa = pd.concat([
            hist_1m,
            _make_1m_day("2026-12-22", 4.75, True, vol_per_min=3_000),
            _make_1m_day("2026-12-23", 5.60, True, vol_per_min=9_000),
        ])
        min_bbb = pd.concat([hist_1m, _make_1m_day("2026-12-22", 4.75, False, break_at_0947=True)])

        def _multi(pairs):
            parts = []
            for sym, df in pairs:
                if df.empty:
                    continue
                t = df.copy()
                t.index = pd.MultiIndex.from_product([[sym], t.index], names=["symbol", "timestamp"])
                parts.append(t)
            return pd.concat(parts) if parts else pd.DataFrame()

        trading_client = MagicMock()
        trading_client.get_all_assets.return_value = [
            SimpleNamespace(symbol="AAA", exchange="NASDAQ", tradable=True, status="active", asset_class="us_equity"),
            SimpleNamespace(symbol="BBB", exchange="NYSE", tradable=True, status="active", asset_class="us_equity"),
            SimpleNamespace(symbol="FLAT", exchange="NYSE", tradable=True, status="active", asset_class="us_equity"),
        ]
        full_d_flat = pd.concat([
            d_aaa,
            pd.DataFrame(
                [(4.75, 4.80, 4.70, 4.76, 50_000), (4.76, 4.81, 4.71, 4.77, 50_000)],
                columns=["open", "high", "low", "close", "volume"],
                index=pd.DatetimeIndex(
                    [pd.Timestamp("2026-12-22 00:00:00", tz=ET_TZ), pd.Timestamp("2026-12-23 00:00:00", tz=ET_TZ)],
                    name="timestamp",
                ),
            ),
        ])

        data_client = MagicMock()
        weekly_requested_syms = []

        def _get_bars(req):
            syms = list(req.symbol_or_symbols)
            tf = req.timeframe
            if tf.unit == TimeFrameUnit.Day:
                if syms == ["SPY"]:
                    return SimpleNamespace(df=_multi([("SPY", spy_d)]))
                mapping = {"AAA": full_d_aaa, "BBB": full_d_bbb, "FLAT": full_d_flat}
                return SimpleNamespace(df=_multi([(s, mapping[s]) for s in syms if s in mapping]))
            if tf.unit == TimeFrameUnit.Week:
                weekly_requested_syms.extend(syms)
                mapping = {"AAA": w_aaa, "BBB": w_bbb}
                return SimpleNamespace(df=_multi([(s, mapping[s]) for s in syms if s in mapping]))
            if tf.unit == TimeFrameUnit.Minute:
                mapping = {"AAA": min_aaa, "BBB": min_bbb}
                selected = []
                start_ts = pd.Timestamp(req.start)
                end_ts = pd.Timestamp(req.end)
                start_ts = start_ts.tz_localize("UTC").tz_convert(ET_TZ) if start_ts.tzinfo is None else start_ts.tz_convert(ET_TZ)
                end_ts = end_ts.tz_localize("UTC").tz_convert(ET_TZ) if end_ts.tzinfo is None else end_ts.tz_convert(ET_TZ)
                for s in syms:
                    if s in mapping:
                        sub = mapping[s]
                        sub = sub[(sub.index >= start_ts) & (sub.index <= end_ts)]
                        selected.append((s, sub))
                return SimpleNamespace(df=_multi(selected))
            raise AssertionError(f"Unexpected timeframe {tf}")

        data_client.get_stock_bars.side_effect = _get_bars

        with tempfile.TemporaryDirectory() as td:
            csv_path = os.path.join(td, "bt.csv")
            db_path = os.path.join(td, "bt.db")
            log_path = os.path.join(td, "bt.log")
            self.bt.configure_logging(log_file=log_path, quiet=True)
            res = self.bt.run_backtest(
                trading_client=trading_client,
                data_client=data_client,
                news_client=None,
                start_date=day1,
                end_date=day2,
                feed=self.bt.DataFeed.SIP,
                starting_equity=10_000.0,
                risk_pct=2.0,
                max_open_positions=1,
                compound=True,
                csv_path=csv_path,
                db_path=db_path,
            )
            # Only 1 trade per day -> Day 1 (1 trade) + Day 2 (1 trade) = 2 trades
            self.assertEqual(len(res["trades"]), 2)
            self.assertGreater(res["summary"]["ending_equity"], 10_000.0)
            self.assertTrue(os.path.exists(csv_path))
            with open(csv_path, "r", encoding="utf-8") as fh:
                csv_rows = list(csv.DictReader(fh))
            self.assertEqual(len(csv_rows), 2)
            self.assertTrue(os.path.exists(log_path))
            conn = sqlite3.connect(db_path)
            run_cnt = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
            trade_cnt = conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
            conn.close()
            self.assertGreater(run_cnt, 0)
            self.assertEqual(trade_cnt, 2)
            self.assertEqual(set(weekly_requested_syms), {"AAA", "BBB"})

            # Now test max_open_positions=2 on day1:
            # Slot 1 enters AAA at 09:45 (~$5.16 -> 625 sh = $3,225 notional) and BBB is entered at 09:47
            # with remaining buying_power = 10_000 - 3_225 = $6,775, and AAA is not re-entered at 09:47.
            # Also verify consecutive-day 1m cache coalescing: Day 2 only fetches the new delta [day2_start, day2_end], not a second full 39-day fetch!
            min_reqs_day2 = []
            orig_get_bars = data_client.get_stock_bars.side_effect

            def _track_bars(req):
                if req.timeframe.unit == TimeFrameUnit.Minute:
                    min_reqs_day2.append((list(req.symbol_or_symbols), req.start, req.end))
                return orig_get_bars(req)

            data_client.get_stock_bars.side_effect = _track_bars
            min_reqs_day2.clear()
            # Re-run 2-day backtest to verify AAA on Day 2 only fetches Day 2 delta (start >= 2026-12-22 15:59)
            self.bt.run_backtest(
                trading_client=trading_client,
                data_client=data_client,
                news_client=None,
                start_date=day1,
                end_date=day2,
                feed=self.bt.DataFeed.SIP,
                starting_equity=10_000.0,
                risk_pct=2.0,
                max_open_positions=1,
            )
            aaa_reqs = [r for r in min_reqs_day2 if "AAA" in r[0]]
            self.assertEqual(len(aaa_reqs), 2)
            req2_start = pd.Timestamp(aaa_reqs[1][1])
            req2_start_et = req2_start.tz_localize("UTC").tz_convert(ET_TZ) if req2_start.tzinfo is None else req2_start.tz_convert(ET_TZ)
            self.assertGreaterEqual(req2_start_et, pd.Timestamp("2026-12-22 15:59:00", tz=ET_TZ))
            data_client.get_stock_bars.side_effect = orig_get_bars

            bp_calls = []
            orig_build = self.bt._place_oto.build_oto_plan

            def _spy_build(*args, **kwargs):
                bp_calls.append((kwargs.get("symbol"), kwargs.get("buying_power")))
                return orig_build(*args, **kwargs)

            with patch.object(self.bt._place_oto, "build_oto_plan", side_effect=_spy_build):
                res2 = self.bt.run_backtest(
                    trading_client=trading_client,
                    data_client=data_client,
                    news_client=None,
                    start_date=day1,
                    end_date=day1,
                    feed=self.bt.DataFeed.SIP,
                    starting_equity=10_000.0,
                    risk_pct=2.0,
                    max_open_positions=2,
                )
            self.assertEqual([t["ticker"] for t in res2["trades"]], ["AAA", "BBB"])
            self.assertEqual([t["checkpoint"] for t in res2["trades"]], ["09:45", "09:47"])
            self.assertEqual(bp_calls, [("AAA", 10_000.0), ("BBB", 6_775.0)])
            aaa_notional = res2["trades"][0]["qty"] * res2["trades"][0]["entry_price"]
            bbb_notional = res2["trades"][1]["qty"] * res2["trades"][1]["entry_price"]
            self.assertLessEqual(aaa_notional + bbb_notional, 10_000.0 + 1e-6)

    def test_cli_aliases_start_date_end_date_defaults_and_bounds(self):
        parser = self.bt.build_arg_parser()
        args = parser.parse_args(
            ["--start-date", "2026-12-01", "--end", "2026-12-18", "--equity", "50000", "--json", "--no-log-file"]
        )
        self.assertEqual(args.start, "2026-12-01")
        self.assertEqual(args.end, "2026-12-18")
        self.assertEqual(args.equity, 50_000.0)
        self.assertEqual(args.feed, "sip")
        self.assertEqual(args.max_open_positions, 1)
        self.assertTrue(args.json_output)
        self.assertTrue(args.no_log_file)

        # Invalid start > end exits non-zero
        with patch.object(sys, "argv", ["backtest.py", "--start", "2026-12-10", "--end", "2026-12-01"]), \
             redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm1:
                self.bt.main()
            self.assertNotEqual(cm1.exception.code, 0)

        # Invalid risk_pct > 3.0 exits non-zero
        with patch.object(
            sys, "argv", ["backtest.py", "--start-date", "2026-12-01", "--end", "2026-12-05", "--risk-pct", "4.0"]
        ), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm2:
                self.bt.main()
            self.assertNotEqual(cm2.exception.code, 0)

        # Invalid equity <= 0 or limit-offset < 0 exits with parser error (code 2) before touching clients
        for bad_flag in (["--equity", "0"], ["--equity", "nan"], ["--limit-offset", "-0.01"], ["--limit-offset", "inf"]):
            with patch.object(self.bt._scan_runners, "get_clients") as mock_clients, \
                 patch.object(
                     sys,
                     "argv",
                     ["backtest.py", "--start-date", "2026-12-01", "--end", "2026-12-05"] + bad_flag,
                 ), \
                 redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm_bad:
                    self.bt.main()
                self.assertEqual(cm_bad.exception.code, 2)
                mock_clients.assert_not_called()

        # Valid JSON CLI execution
        fake_result = {
            "summary": {
                "starting_equity": 50_000.0,
                "ending_equity": 50_000.0,
                "total_return_pct": 0.0,
                "signals": 0,
                "trades": 0,
                "no_fills": 0,
                "invalid": 0,
                "win_rate_pct": 0.0,
                "avg_r": 0.0,
                "profit_factor": 0.0,
                "max_drawdown_pct": 0.0,
            },
            "trades": [],
        }
        buf = io.StringIO()
        with patch.object(self.bt._scan_runners, "get_clients", return_value=(MagicMock(), MagicMock())), \
             patch.object(self.bt, "run_backtest", return_value=fake_result) as mock_rb, \
             patch.object(
                 sys,
                 "argv",
                 ["backtest.py", "--start-date", "2026-12-01", "--end", "2026-12-18", "--equity", "50000", "--json", "--no-log-file"],
             ), \
             redirect_stdout(buf):
            self.bt.main()
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["summary"]["starting_equity"], 50_000.0)
        self.assertEqual(mock_rb.call_args.kwargs["max_open_positions"], 1)


class TestBacktestAI(unittest.TestCase):
    def setUp(self):
        self.bt = _load_mod("backtest.py", "one_hour_backtest")

    def test_evaluate_with_deepseek_uses_strict_veto_prompt_and_supports_discard_all(self):
        captured = {}

        class _FakeResp:
            def __init__(self, payload: dict):
                self._raw = json.dumps(payload).encode("utf-8")

            def read(self):
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def _fake_urlopen(req, timeout=120):
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp(
                {
                    "choices": [
                        {
                            "message": {
                                "content": "NONE\n\nDiscarded:\n- XRPNW: warrant ticker\n- FTFT: low RVOL + excessive stop"
                            }
                        }
                    ]
                }
            )

        candidates = [
            {"Ticker": "XRPNW", "Scan Match": "SECONDARY (+6%)", "TOD RVOL": 3.78},
            {"Ticker": "FTFT", "Scan Match": "SECONDARY (+6%)", "TOD RVOL": 3.27},
        ]
        with patch.object(self.bt.urllib.request, "urlopen", side_effect=_fake_urlopen):
            decisions, ai_text = self.bt.evaluate_with_deepseek(candidates, api_key="test-key")

        sys_prompt = captured["body"]["messages"][0]["content"]
        self.assertIn("dilution", sys_prompt.lower())
        self.assertIn("warrant", sys_prompt.lower())
        self.assertIn("risk/share", sys_prompt.lower())
        self.assertIn("NONE", sys_prompt)
        self.assertIn("Discarded:", sys_prompt)
        self.assertEqual(decisions["XRPNW"][0], "discarded")
        self.assertEqual(decisions["FTFT"][0], "discarded")
        self.assertIn("Discarded:", ai_text)

    def test_run_backtest_use_ai_skips_trade_when_all_candidates_discarded(self):
        day1 = date(2026, 12, 22)
        w_aaa, d_aaa = _clean_daily_and_weekly(day1, resistance_high=7.00)
        full_d_aaa = pd.concat([
            d_aaa,
            pd.DataFrame(
                [(4.95, 5.80, 4.85, 5.60, 200_000)],
                columns=["open", "high", "low", "close", "volume"],
                index=pd.DatetimeIndex([pd.Timestamp("2026-12-22 00:00:00", tz=ET_TZ)], name="timestamp"),
            ),
        ])
        spy_d = pd.DataFrame(
            [(500.0, 502.0, 499.0, 501.0, 1_000_000)],
            columns=["open", "high", "low", "close", "volume"],
            index=pd.DatetimeIndex([pd.Timestamp("2026-12-22 00:00:00", tz=ET_TZ)], name="timestamp"),
        )
        rows = [("2026-12-21 09:35:00", 4.70, 4.75, 4.65, 4.72, 1_000)]
        for m in range(30, 45):
            hi = 5.15 if m == 36 else 5.13
            lo = 4.85 if m == 41 else 4.92
            cl = 5.11 if m == 44 else 5.00
            rows.append((f"2026-12-22 09:{m:02d}:00", 4.98, hi, lo, cl, 3_000))
        rows.append(("2026-12-22 09:45:00", 5.10, 5.35, 5.08, 5.33, 15_000))
        min_aaa = _bars_df(rows)

        def _multi(sym, df):
            t = df.copy()
            t.index = pd.MultiIndex.from_product([[sym], t.index], names=["symbol", "timestamp"])
            return t

        trading_client = MagicMock()
        trading_client.get_all_assets.return_value = [
            SimpleNamespace(symbol="AAA", exchange="NASDAQ", tradable=True, status="active", asset_class="us_equity"),
        ]
        data_client = MagicMock()

        def _get_bars(req):
            syms = list(req.symbol_or_symbols)
            if req.timeframe.unit == TimeFrameUnit.Day:
                return SimpleNamespace(df=_multi("SPY", spy_d) if syms == ["SPY"] else _multi("AAA", full_d_aaa))
            if req.timeframe.unit == TimeFrameUnit.Week:
                return SimpleNamespace(df=_multi("AAA", w_aaa))
            if req.timeframe.unit == TimeFrameUnit.Minute:
                start_ts = pd.Timestamp(req.start)
                end_ts = pd.Timestamp(req.end)
                start_ts = start_ts.tz_localize("UTC").tz_convert(ET_TZ) if start_ts.tzinfo is None else start_ts.tz_convert(ET_TZ)
                end_ts = end_ts.tz_localize("UTC").tz_convert(ET_TZ) if end_ts.tzinfo is None else end_ts.tz_convert(ET_TZ)
                sub = min_aaa[(min_aaa.index >= start_ts) & (min_aaa.index <= end_ts)]
                return SimpleNamespace(df=_multi("AAA", sub))
            raise AssertionError(f"Unexpected timeframe {req.timeframe}")

        data_client.get_stock_bars.side_effect = _get_bars

        with patch.object(
            self.bt,
            "evaluate_with_deepseek",
            return_value=({"AAA": ("discarded", "weak catalyst")}, "NONE\n\nDiscarded:\n- AAA: weak catalyst"),
        ):
            res = self.bt.run_backtest(
                trading_client=trading_client,
                data_client=data_client,
                news_client=None,
                start_date=day1,
                end_date=day1,
                feed=self.bt.DataFeed.SIP,
                starting_equity=10_000.0,
                use_ai=True,
                deepseek_api_key="test-key",
            )
        self.assertEqual(res["trades"], [])
        self.assertEqual(res["summary"]["signals"], 0)
        self.assertEqual(res["summary"]["ending_equity"], 10_000.0)


class TestBacktestDocs(unittest.TestCase):
    def test_readme_documents_backtest_cli_and_no_emojis(self):
        readme_path = os.path.join(REPO_ROOT, "n8n", "one-hour-trade", "README.md")
        with open(readme_path, "r", encoding="utf-8") as fh:
            readme_text = fh.read()

        self.assertIn("Historical Backtesting", readme_text)
        for token in ("backtest.py", "--start-date", "--end", "--equity", "--feed", "--max-open-positions", "--csv", "--db", "--json"):
            self.assertIn(token, readme_text)

        for rel in (
            os.path.join("n8n", "one-hour-trade", "scripts", "backtest.py"),
            os.path.join("n8n", "one-hour-trade", "README.md"),
            os.path.join("tests", "one_hour_trade", "test_backtest.py"),
        ):
            with open(os.path.join(REPO_ROOT, rel), "r", encoding="utf-8") as fh:
                content = fh.read()
            emojis = [
                ch
                for ch in content
                if (0x1F300 <= ord(ch) <= 0x1FAFF or 0x2600 <= ord(ch) <= 0x27BF or ord(ch) in (0xFE0F, 0x200D))
            ]
            self.assertEqual(emojis, [], f"Unexpected emoji in {rel}: {emojis[:5]}")
            if not rel.endswith("README.md"):
                non_ascii = [ch for ch in content if ord(ch) > 127]
                self.assertEqual(non_ascii, [], f"Unexpected non-ASCII in {rel}: {non_ascii[:5]}")


if __name__ == "__main__":
    unittest.main()
