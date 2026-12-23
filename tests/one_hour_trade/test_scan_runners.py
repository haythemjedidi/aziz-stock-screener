import importlib.util
import io
import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SCAN_RUNNERS_PATH = os.path.join(_REPO_ROOT, "n8n-1-hour-trade", "scripts", "scan_runners.py")
ET_TZ = ZoneInfo("America/New_York")


def _load_scan_runners():
    spec = importlib.util.spec_from_file_location("one_hour_scan_runners", _SCAN_RUNNERS_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec for {_SCAN_RUNNERS_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["one_hour_scan_runners"] = module
    spec.loader.exec_module(module)
    return module


scan_runners = _load_scan_runners()


class TestPhase1Scanner(unittest.TestCase):
    def test_phase1_constants(self):
        self.assertEqual(scan_runners.MIN_PRICE, 1.0)
        self.assertEqual(scan_runners.MAX_PRICE, 10.0)
        self.assertEqual(scan_runners.MIN_TODAY_VOL, 30_000)
        self.assertEqual(scan_runners.PRIMARY_GAIN_PCT, 4.0)
        self.assertEqual(scan_runners.PRIMARY_RVOL, 30.0)
        self.assertEqual(scan_runners.SECONDARY_GAIN_PCT, 6.0)
        self.assertEqual(scan_runners.ALLOWED_EXCHANGES, ("NYSE", "AMEX", "NASDAQ"))
        self.assertEqual(scan_runners.DEFAULT_RVOL_DAYS, 20)
        self.assertEqual(scan_runners.ET_TZ, ET_TZ)

    def test_get_runner_universe_filters_exchanges_and_alpha(self):
        trading_client = MagicMock()
        trading_client.get_all_assets.return_value = [
            SimpleNamespace(symbol="DGLY", exchange="NASDAQ", tradable=True, status="active", asset_class="us_equity"),
            SimpleNamespace(symbol="MULN", exchange="NYSE", tradable=True, status="active", asset_class="us_equity"),
            SimpleNamespace(symbol="SENS", exchange="AMEX", tradable=True, status="active", asset_class="us_equity"),
            SimpleNamespace(symbol="SPY", exchange="ARCA", tradable=True, status="active", asset_class="us_equity"),
            SimpleNamespace(symbol="OTCM", exchange="OTC", tradable=True, status="active", asset_class="us_equity"),
            SimpleNamespace(symbol="ABCD.WS", exchange="NASDAQ", tradable=True, status="active", asset_class="us_equity"),
            SimpleNamespace(symbol="BAC-PL", exchange="NYSE", tradable=True, status="active", asset_class="us_equity"),
            SimpleNamespace(symbol="ABCD1", exchange="NYSE", tradable=True, status="active", asset_class="us_equity"),
            SimpleNamespace(symbol="NTRD", exchange="NASDAQ", tradable=False, status="active", asset_class="us_equity"),
            SimpleNamespace(symbol="INAC", exchange="NASDAQ", tradable=True, status="inactive", asset_class="us_equity"),
        ]

        symbols = scan_runners.get_runner_universe(trading_client)

        self.assertEqual(symbols, ["DGLY", "MULN", "SENS"])
        trading_client.get_all_assets.assert_called_once()

    def test_prefilter_snapshots_price_volume_and_gain_bounds(self):
        now_et = datetime(2026, 12, 23, 9, 42, tzinfo=ET_TZ)

        def _snap(price, prev_close, vol, open_price=None, ts=None):
            return SimpleNamespace(
                latest_trade=SimpleNamespace(price=price),
                previous_daily_bar=SimpleNamespace(close=prev_close),
                daily_bar=SimpleNamespace(
                    volume=vol,
                    open=open_price if open_price is not None else price,
                    timestamp=ts if ts is not None else now_et,
                ),
                minute_bar=None,
            )

        snapshots = {
            "TOOLOW": _snap(0.99, 0.90, 50_000),
            "TOOHIGH": _snap(10.01, 9.00, 50_000),
            "LOWVOL": _snap(5.00, 4.50, 29_999),
            "LOWGAIN": _snap(5.00, 5.00 / 1.039, 30_000),
            "STALEBAR": _snap(5.00, 4.50, 60_000, ts=datetime(2026, 12, 22, 16, 0, tzinfo=ET_TZ)),
            "MINBOUND": _snap(1.00, 1.00 / 1.04, 30_000),
            "MAXBOUND": _snap(10.00, 10.00 / 1.04, 30_000),
            "NOBAR": SimpleNamespace(
                latest_trade=SimpleNamespace(price=5.00),
                previous_daily_bar=SimpleNamespace(close=4.00),
                daily_bar=None,
                minute_bar=None,
            ),
        }

        results = scan_runners.prefilter_snapshots(snapshots, now_et=now_et)
        returned_symbols = [r["symbol"] for r in results]

        self.assertEqual(returned_symbols, ["MINBOUND", "MAXBOUND"])
        self.assertAlmostEqual(results[0]["price"], 1.00)
        self.assertEqual(results[0]["today_vol"], 30_000)
        self.assertGreaterEqual(results[0]["pct_change"], 4.0)

    def test_compute_tod_rvol_time_of_day_window_and_sparse_baseline(self):
        now_et = datetime(2026, 12, 23, 9, 42, tzinfo=ET_TZ)
        rows = []
        for day in ("2026-12-18", "2026-12-21", "2026-12-22"):
            # Pre-market bar (should be excluded)
            rows.append((pd.Timestamp(f"{day} 09:29:00", tz=ET_TZ), 50_000))
            # Opening-range bars within 09:30 <= t <= 09:42 (should be included: 1,000/day)
            rows.append((pd.Timestamp(f"{day} 09:30:00", tz=ET_TZ), 400))
            rows.append((pd.Timestamp(f"{day} 09:42:00", tz=ET_TZ), 600))
            # Later bar after 09:42 (should be excluded)
            rows.append((pd.Timestamp(f"{day} 09:43:00", tz=ET_TZ), 80_000))

        hist_df = pd.DataFrame(
            {"volume": [v for _, v in rows]},
            index=pd.DatetimeIndex([ts for ts, _ in rows], name="timestamp"),
        )

        rvol = scan_runners.compute_tod_rvol(
            today_vol=30_000,
            hist_bars_df=hist_df,
            now_et=now_et,
            lookback_days=20,
        )
        # 3 prior days * 1,000 avg TOD vol -> 30,000 / 1,000 = 30.0
        self.assertIsNotNone(rvol)
        self.assertAlmostEqual(rvol, 30.0)

        # Empty baseline -> None without ZeroDivisionError
        empty_df = pd.DataFrame(columns=["volume"])
        self.assertIsNone(scan_runners.compute_tod_rvol(30_000, empty_df, now_et=now_et))

        # Zero volume baseline -> None without ZeroDivisionError
        zero_df = hist_df.copy()
        zero_df["volume"] = 0
        self.assertIsNone(scan_runners.compute_tod_rvol(30_000, zero_df, now_et=now_et))

    def test_classify_scan_match_primary_secondary_and_sparse(self):
        self.assertEqual(scan_runners.classify_scan_match(4.5, 30.0), "PRIMARY (30x RVOL)")
        self.assertEqual(scan_runners.classify_scan_match(6.5, 30.0), "PRIMARY+SECONDARY")
        self.assertEqual(scan_runners.classify_scan_match(6.0, None), "SECONDARY (+6%)")
        self.assertEqual(scan_runners.classify_scan_match(6.0, 5.0), "SECONDARY (+6%)")
        self.assertIsNone(scan_runners.classify_scan_match(4.5, 29.9))
        self.assertIsNone(scan_runners.classify_scan_match(4.5, None))


def _make_ohlc_df(rows: list[tuple[float, float, float, float, int]], freq: str = "1D", start: str = "2026-09-01") -> pd.DataFrame:
    idx = pd.date_range(start=start, periods=len(rows), freq=freq, tz=ET_TZ)
    return pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"], index=idx)


def _clean_breakout_dfs(resistance_high: float = 6.50, peak_idx: int = 15):
    daily_rows = []
    for i in range(60):
        base = 4.75 + (0.04 if i % 4 == 0 else -0.04 if i % 4 == 2 else 0.0)
        high = base + 0.12
        low = base - 0.12
        close = base
        if i == peak_idx:
            high = resistance_high
            close = base + 0.05
        elif 55 <= i <= 59:
            close = 4.75 + (i - 55) * 0.05  # 4.75, 4.80, 4.85, 4.90, 4.95
            high = close + 0.08
            low = close - 0.08
        daily_rows.append((base, high, low, close, 100_000))
    daily_df = _make_ohlc_df(daily_rows, freq="1B", start="2026-09-25")

    weekly_rows = [(4.75, 5.05, 4.55, 4.80, 500_000) for _ in range(60)]
    weekly_rows[20] = (4.80, resistance_high, 4.70, 4.90, 600_000)
    weekly_df = _make_ohlc_df(weekly_rows, freq="1W", start="2025-10-01")

    intraday_rows = [
        (4.96, 5.02, 4.94, 5.00, 10_000),
        (5.00, 5.08, 4.99, 5.07, 12_000),
        (5.07, 5.10, 5.04, 5.08, 15_000),
    ]
    intraday_5m_df = _make_ohlc_df(intraday_rows, freq="5min", start="2026-12-23 09:30")
    return weekly_df, daily_df, intraday_5m_df


class TestPhase2QualificationAndCLI(unittest.TestCase):
    def test_phase2_constants(self):
        self.assertEqual(scan_runners.MIN_RISK_PCT, 1.0)
        self.assertEqual(scan_runners.MAX_RISK_PCT, 3.0)
        self.assertEqual(scan_runners.DEFAULT_RISK_PCT, 2.0)
        self.assertEqual(scan_runners.MIN_RR, 3.0)
        self.assertEqual(scan_runners.MIN_STOP_DISTANCE, 0.05)
        self.assertEqual(scan_runners.LARGE_GAP_UP_PCT, 25.0)

    def test_detect_candlestick_signals(self):
        downtrend = [
            (6.00, 6.05, 5.75, 5.80, 10_000),
            (5.80, 5.85, 5.45, 5.50, 10_000),
            (5.50, 5.55, 5.00, 5.05, 10_000),
        ]
        uptrend = [
            (4.00, 4.30, 3.95, 4.25, 10_000),
            (4.25, 4.60, 4.20, 4.55, 10_000),
            (4.55, 5.00, 4.50, 4.95, 10_000),
        ]

        doji_df = _make_ohlc_df(downtrend + [(5.00, 5.20, 4.80, 5.01, 10_000)], freq="5min")
        self.assertEqual(scan_runners.detect_candlestick_signals(doji_df), ["Doji / Spinning Top"])

        spinning_top_df = _make_ohlc_df(downtrend + [(4.96, 5.20, 4.80, 5.04, 10_000)], freq="5min")
        self.assertEqual(scan_runners.detect_candlestick_signals(spinning_top_df), ["Doji / Spinning Top"])

        hammer_df = _make_ohlc_df(downtrend + [(4.90, 5.00, 4.50, 4.98, 10_000)], freq="5min")
        self.assertEqual(scan_runners.detect_candlestick_signals(hammer_df), ["Hammer"])

        hanging_man_df = _make_ohlc_df(uptrend + [(4.98, 5.00, 4.50, 4.90, 10_000)], freq="5min")
        self.assertEqual(scan_runners.detect_candlestick_signals(hanging_man_df), ["Hanging Man"])

        inv_hammer_df = _make_ohlc_df(downtrend + [(4.52, 5.00, 4.50, 4.60, 10_000)], freq="5min")
        self.assertEqual(scan_runners.detect_candlestick_signals(inv_hammer_df), ["Inverted Hammer"])

        shooting_star_df = _make_ohlc_df(uptrend + [(4.60, 5.00, 4.50, 4.52, 10_000)], freq="5min")
        self.assertEqual(scan_runners.detect_candlestick_signals(shooting_star_df), ["Shooting Star"])

        normal_df = _make_ohlc_df(uptrend + [(4.95, 5.30, 4.92, 5.28, 10_000)], freq="5min")
        self.assertEqual(scan_runners.detect_candlestick_signals(normal_df), [])

        empty_df = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        self.assertEqual(scan_runners.detect_candlestick_signals(empty_df), [])

    def test_extract_opening_range_before_and_after_0945(self):
        rows = []
        for minute in range(30, 46):
            ts = pd.Timestamp(f"2026-12-23 09:{minute:02d}:00", tz=ET_TZ)
            high = 5.05
            low = 4.92
            if minute == 36:
                high = 5.15
            elif minute == 41:
                low = 4.85
            elif minute == 45:
                # Post-09:45 bar must NOT affect 15m OR levels.
                high = 5.60
                low = 4.50
            rows.append((ts, 4.98, high, low, 5.00, 5_000))

        bars_df = pd.DataFrame(
            [(o, h, l, c, v) for _, o, h, l, c, v in rows],
            columns=["open", "high", "low", "close", "volume"],
            index=pd.DatetimeIndex([ts for ts, *_ in rows], name="timestamp"),
        )

        before = scan_runners.extract_opening_range(
            bars_df.loc[bars_df.index <= pd.Timestamp("2026-12-23 09:40:00", tz=ET_TZ)],
            datetime(2026, 12, 23, 9, 40, tzinfo=ET_TZ),
        )
        self.assertFalse(before["or_ready"])
        self.assertEqual(before["hod_15m"], 5.15)
        self.assertEqual(before["pullback_low"], 4.92)

        after = scan_runners.extract_opening_range(
            bars_df,
            datetime(2026, 12, 23, 9, 46, tzinfo=ET_TZ),
        )
        self.assertTrue(after["or_ready"])
        self.assertEqual(after["hod_15m"], 5.15)
        self.assertEqual(after["pullback_low"], 4.85)
        self.assertEqual(after["entry_stop"], 5.16)
        self.assertEqual(after["entry_limit"], 5.16)
        self.assertEqual(after["stop_loss"], 4.84)
        self.assertEqual(after["risk_per_share"], 0.32)

    def test_evaluate_flags_hard_disqualifies_red_flags_and_already_extended(self):
        or_levels = {
            "or_ready": True,
            "hod_15m": 5.15,
            "pullback_low": 4.85,
            "entry_stop": 5.16,
            "entry_limit": 5.16,
            "stop_loss": 4.84,
            "risk_per_share": 0.32,
        }

        # 1. Clean breakout above 50-SMA with tight consolidation and >= 3:1 R:R
        weekly_df, daily_df, intraday_5m_df = _clean_breakout_dfs(resistance_high=6.50)
        res = scan_runners.evaluate_flags_and_levels(
            weekly_df, daily_df, intraday_5m_df, current_price=5.08, gap_pct=5.0, or_levels=or_levels
        )
        self.assertEqual(res["status"], "QUALIFIED")
        self.assertGreaterEqual(len(res["green_flags"]), 1)
        self.assertEqual(res["red_flags"], [])
        self.assertAlmostEqual(res["next_resistance"], 6.50, places=2)
        self.assertGreaterEqual(res["rr_ratio"], 3.0)
        self.assertEqual(res["rejection_reasons"], [])

        # 2. Open-sky breakout (no overhead swing resistance above entry_stop)
        open_weekly, open_daily, open_5m = _clean_breakout_dfs(resistance_high=5.00)
        res_open = scan_runners.evaluate_flags_and_levels(
            open_weekly, open_daily, open_5m, current_price=5.08, gap_pct=5.0, or_levels=or_levels
        )
        self.assertEqual(res_open["status"], "QUALIFIED")
        self.assertIsNone(res_open["next_resistance"])
        self.assertEqual(res_open["rr_ratio"], 99.0)

        # 3. Overhead 200-SMA within 1R
        sma200_rows = [(5.40, 5.45, 5.35, 5.40, 100_000) for _ in range(180)]
        sma200_rows += [(4.95, 5.05, 4.88, 4.95, 100_000) for _ in range(20)]
        sma200_daily = _make_ohlc_df(sma200_rows, freq="1B", start="2026-03-01")
        res_sma200 = scan_runners.evaluate_flags_and_levels(
            open_weekly, sma200_daily, intraday_5m_df, current_price=5.08, gap_pct=5.0, or_levels=or_levels
        )
        self.assertEqual(res_sma200["status"], "FILTERED OUT")
        self.assertTrue(any("200-SMA" in rf for rf in res_sma200["red_flags"]))

        # 4. Recent abrupt selloff (>25% drop over recent days)
        selloff_daily = daily_df.copy()
        selloff_daily.iloc[50, selloff_daily.columns.get_loc("high")] = 7.50
        selloff_daily.iloc[55, selloff_daily.columns.get_loc("low")] = 4.80
        res_selloff = scan_runners.evaluate_flags_and_levels(
            weekly_df, selloff_daily, intraday_5m_df, current_price=5.08, gap_pct=5.0, or_levels=or_levels
        )
        self.assertEqual(res_selloff["status"], "FILTERED OUT")
        self.assertTrue(any("selloff" in rf.lower() for rf in res_selloff["red_flags"]))

        # 5. Large gap up (>= 25%)
        res_gap = scan_runners.evaluate_flags_and_levels(
            weekly_df, daily_df, intraday_5m_df, current_price=5.08, gap_pct=25.0, or_levels=or_levels
        )
        self.assertEqual(res_gap["status"], "FILTERED OUT")
        self.assertTrue(any("gap" in rf.lower() for rf in res_gap["red_flags"]))

        # 6. Overhead resistance closer than 3 * risk_per_share
        tight_weekly, tight_daily, tight_5m = _clean_breakout_dfs(resistance_high=5.80)
        res_rr = scan_runners.evaluate_flags_and_levels(
            tight_weekly, tight_daily, tight_5m, current_price=5.08, gap_pct=5.0, or_levels=or_levels
        )
        self.assertEqual(res_rr["status"], "FILTERED OUT")
        self.assertAlmostEqual(res_rr["next_resistance"], 5.80, places=2)
        self.assertLess(res_rr["rr_ratio"], 3.0)
        self.assertTrue(len(res_rr["red_flags"]) > 0)

        # 7. Already extended (current_price >= entry_stop)
        res_ext = scan_runners.evaluate_flags_and_levels(
            weekly_df, daily_df, intraday_5m_df, current_price=5.16, gap_pct=5.0, or_levels=or_levels
        )
        self.assertEqual(res_ext["status"], "FILTERED OUT")
        self.assertTrue(any("Already Extended" in r for r in res_ext["rejection_reasons"]))

        # 8. Risk per share below $0.05 minimum
        tight_or = dict(or_levels, pullback_low=5.13, stop_loss=5.12, risk_per_share=0.04)
        res_tight_stop = scan_runners.evaluate_flags_and_levels(
            weekly_df, daily_df, intraday_5m_df, current_price=5.08, gap_pct=5.0, or_levels=tight_or
        )
        self.assertEqual(res_tight_stop["status"], "FILTERED OUT")
        self.assertTrue(any("0.05" in r for r in res_tight_stop["rejection_reasons"]))

        # 9. Zero Green Flags (short history, no SMA breakout, no support below, no open sky)
        no_gf_rows = []
        for i in range(40):
            close = 6.20 - i * 0.025  # 6.20 down to 5.225 (<25% drop from 6.40 peak)
            high = 6.40 if i == 5 else close + 0.08
            low = close - 0.05
            no_gf_rows.append((close + 0.02, high, low, close, 100_000))
        no_gf_daily = _make_ohlc_df(no_gf_rows, freq="1B", start="2026-10-20")
        empty_weekly = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        res_no_gf = scan_runners.evaluate_flags_and_levels(
            empty_weekly, no_gf_daily, intraday_5m_df, current_price=5.08, gap_pct=5.0, or_levels=or_levels
        )
        self.assertEqual(res_no_gf["green_flags"], [])
        self.assertEqual(res_no_gf["red_flags"], [])
        self.assertEqual(res_no_gf["status"], "FILTERED OUT")

    def test_cli_json_validates_risk_pct_bounds(self):
        for bad_risk in ("0.5", "3.5"):
            stderr_buf = io.StringIO()
            with patch.object(sys, "argv", ["scan_runners.py", "--risk-pct", bad_risk, "--json"]):
                with redirect_stderr(stderr_buf):
                    with self.assertRaises(SystemExit) as ctx:
                        scan_runners.main()
            self.assertNotEqual(ctx.exception.code, 0)

        mock_df = pd.DataFrame(
            [
                {
                    "Ticker": "DGLY",
                    "Scan Match": "PRIMARY+SECONDARY",
                    "TOD RVOL": 42.5,
                    "OR Ready": True,
                    "15m HOD": 5.15,
                    "Pullback Low": 4.85,
                    "Entry Stop": 5.16,
                    "Stop Loss": 4.84,
                    "Next Resistance": 6.50,
                    "R:R": 4.19,
                    "Green Flags": "Break above 50-SMA; Tight low-volume consolidation",
                    "Red Flags": "",
                    "Candles": "5m: Hammer",
                    "Size": "1,562 sh",
                    "Status": "QUALIFIED",
                    "Rejection Reasons": "",
                }
            ]
        )
        required_keys = {
            "Ticker",
            "Scan Match",
            "TOD RVOL",
            "OR Ready",
            "15m HOD",
            "Pullback Low",
            "Entry Stop",
            "Stop Loss",
            "Next Resistance",
            "R:R",
            "Green Flags",
            "Red Flags",
            "Candles",
            "Size",
            "Status",
            "Rejection Reasons",
        }
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with (
            patch.object(scan_runners, "get_clients", return_value=(MagicMock(), MagicMock())),
            patch.object(scan_runners, "get_account_equity_and_bp", return_value=(25_000.0, 25_000.0)),
            patch.object(scan_runners, "scan_market", return_value=mock_df),
            patch.object(sys, "argv", ["scan_runners.py", "--risk-pct", "2.0", "--json"]),
            redirect_stdout(stdout_buf),
            redirect_stderr(stderr_buf),
        ):
            scan_runners.main()

        parsed = json.loads(stdout_buf.getvalue())
        self.assertIsInstance(parsed, list)
        self.assertEqual(len(parsed), 1)
        self.assertTrue(required_keys.issubset(parsed[0].keys()))
        self.assertEqual(parsed[0]["Ticker"], "DGLY")
        self.assertEqual(parsed[0]["Status"], "QUALIFIED")


if __name__ == "__main__":
    unittest.main()
