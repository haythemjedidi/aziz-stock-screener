import importlib.util
import os
import sys
import unittest
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

ET_TZ = ZoneInfo("America/New_York")
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ONE_HOUR_SCRIPTS = os.path.join(REPO_ROOT, "n8n-1-hour-trade", "scripts")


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
        # 09:48 prints higher pullback low 5.34 (open 5.40, close 5.36).
        # 09:49 breaks to new HOD 5.70 (close 5.66) -> trails stop to 5.33 (5.34 - 0.01), active from 09:50.
        # 10:35 drops through 5.33 (after 10:30 stop trailing ended, DAY stop 5.33 still active!).
        bars_trail = _bars_df([
            ("2026-12-23 09:45:00", 5.12, 5.35, 5.10, 5.32, 20_000),
            ("2026-12-23 09:46:00", 5.32, 5.33, 5.20, 5.22, 10_000),
            ("2026-12-23 09:47:00", 5.23, 5.42, 5.22, 5.40, 15_000),
            ("2026-12-23 09:48:00", 5.40, 5.41, 5.34, 5.36, 9_000),
            ("2026-12-23 09:49:00", 5.37, 5.70, 5.36, 5.66, 25_000),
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


if __name__ == "__main__":
    unittest.main()
