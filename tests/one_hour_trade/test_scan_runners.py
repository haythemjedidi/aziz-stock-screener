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
_SCAN_RUNNERS_PATH = os.path.join(_REPO_ROOT, "n8n", "one-hour-trade", "scripts", "scan_runners.py")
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
        self.assertEqual(scan_runners.classify_scan_match(6.0, 3.0), "SECONDARY (+6%)")
        self.assertIsNone(scan_runners.classify_scan_match(6.0, 2.9))
        self.assertIsNone(scan_runners.classify_scan_match(6.0, 1.5))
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

    def test_extract_opening_range_uses_structural_lod_when_post_peak_too_tight(self):
        rows = []
        for minute in range(30, 45):
            ts = pd.Timestamp(f"2026-12-23 09:{minute:02d}:00", tz=ET_TZ)
            # 09:30 dips to $6.70 (15m LOD), 09:43 peaks at $7.20, 09:44 holds $7.15 ($0.07 risk < 2%)
            if minute == 30:
                high, low = 6.90, 6.70
            elif minute == 43:
                high, low = 7.20, 7.12
            elif minute == 44:
                high, low = 7.18, 7.15
            else:
                high, low = 7.05, 6.85
            rows.append((ts, 6.95, high, low, 7.05, 5_000))

        bars_df = pd.DataFrame(
            [(o, h, l, c, v) for _, o, h, l, c, v in rows],
            columns=["open", "high", "low", "close", "volume"],
            index=pd.DatetimeIndex([ts for ts, *_ in rows], name="timestamp"),
        )
        res = scan_runners.extract_opening_range(bars_df, datetime(2026, 12, 23, 9, 45, tzinfo=ET_TZ))
        self.assertTrue(res["or_ready"])
        self.assertEqual(res["hod_15m"], 7.20)
        self.assertEqual(res["pullback_low"], 6.70)
        self.assertEqual(res["stop_loss"], 6.69)
        self.assertEqual(res["risk_per_share"], 0.52)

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

        # 8. Risk per share below $0.05 minimum or below 2% structural stop floor
        tight_or = dict(or_levels, pullback_low=5.13, stop_loss=5.12, risk_per_share=0.04)
        res_tight_stop = scan_runners.evaluate_flags_and_levels(
            weekly_df, daily_df, intraday_5m_df, current_price=5.08, gap_pct=5.0, or_levels=tight_or
        )
        self.assertEqual(res_tight_stop["status"], "FILTERED OUT")
        self.assertTrue(any("0.05" in r for r in res_tight_stop["rejection_reasons"]))

        micro_or = dict(
            or_levels, hod_15m=7.20, pullback_low=7.15, entry_stop=7.21, entry_limit=7.21, stop_loss=7.14, risk_per_share=0.07
        )
        res_micro_stop = scan_runners.evaluate_flags_and_levels(
            weekly_df, daily_df, intraday_5m_df, current_price=7.18, gap_pct=5.0, or_levels=micro_or
        )
        self.assertEqual(res_micro_stop["status"], "FILTERED OUT")
        self.assertTrue(any("stop distance" in r.lower() for r in res_micro_stop["rejection_reasons"]))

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

    def test_open_sky_requires_long_term_history_not_short_or_failed_fetch(self):
        or_levels = {
            "or_ready": True,
            "hod_15m": 5.15,
            "pullback_low": 4.85,
            "entry_stop": 5.16,
            "entry_limit": 5.16,
            "stop_loss": 4.84,
            "risk_per_share": 0.32,
        }
        empty_weekly = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        _, full_daily, intraday_5m_df = _clean_breakout_dfs(resistance_high=5.00)
        short_daily = full_daily.iloc[-20:].copy()

        # Failed weekly fetch + short 20-day daily history -> must NOT grant 99.0 open-sky R:R
        res_short = scan_runners.evaluate_flags_and_levels(
            empty_weekly, short_daily, intraday_5m_df, current_price=5.08, gap_pct=5.0, or_levels=or_levels
        )
        self.assertIsNone(res_short["rr_ratio"])
        self.assertEqual(res_short["status"], "FILTERED OUT")
        self.assertTrue(any("Insufficient history" in r for r in res_short["rejection_reasons"]))

        # Failed weekly fetch + 60-day daily history only (no 2y/1y span) -> must NOT grant 99.0 open-sky R:R
        res_no_weekly = scan_runners.evaluate_flags_and_levels(
            empty_weekly, full_daily, intraday_5m_df, current_price=5.08, gap_pct=5.0, or_levels=or_levels
        )
        self.assertIsNone(res_no_weekly["rr_ratio"])
        self.assertEqual(res_no_weekly["status"], "FILTERED OUT")
        self.assertTrue(any("Insufficient history" in r for r in res_no_weekly["rejection_reasons"]))

        # Recent IPO with only 20 weekly bars -> must NOT grant 99.0 open-sky R:R
        short_weekly = _make_ohlc_df(
            [(4.75, 5.05, 4.55, 4.80, 500_000) for _ in range(20)], freq="1W", start="2026-08-01"
        )
        res_ipo = scan_runners.evaluate_flags_and_levels(
            short_weekly, full_daily, intraday_5m_df, current_price=5.08, gap_pct=5.0, or_levels=or_levels
        )
        self.assertIsNone(res_ipo["rr_ratio"])
        self.assertEqual(res_ipo["status"], "FILTERED OUT")

    def test_resistance_clustering_preserves_immediate_overhead_swing_high(self):
        or_levels = {
            "or_ready": True,
            "hod_15m": 5.15,
            "pullback_low": 4.85,
            "entry_stop": 5.16,
            "entry_limit": 5.16,
            "stop_loss": 4.84,
            "risk_per_share": 0.32,
        }
        weekly_df, daily_df, intraday_5m_df = _clean_breakout_dfs(resistance_high=7.00, peak_idx=15)
        # Add swing high just below entry_stop ($5.09) and one just above ($5.24, 0.25R away).
        # If clustered before filtering > entry_ref, average is $5.165 or $5.16 and $5.24 could be dropped.
        daily_df.iloc[30, daily_df.columns.get_loc("high")] = 5.09
        daily_df.iloc[42, daily_df.columns.get_loc("high")] = 5.24

        res = scan_runners.evaluate_flags_and_levels(
            weekly_df, daily_df, intraday_5m_df, current_price=5.08, gap_pct=5.0, or_levels=or_levels
        )
        self.assertAlmostEqual(res["next_resistance"], 5.24, places=2)
        self.assertAlmostEqual(res["rr_ratio"], 0.25, places=2)
        self.assertEqual(res["status"], "FILTERED OUT")
        self.assertTrue(any("5.24" in rf for rf in res["red_flags"]))

    def test_scan_market_sizing_ranking_and_today_filter(self):
        now_et = datetime(2026, 12, 23, 9, 46, tzinfo=ET_TZ)

        def _asset(sym):
            return SimpleNamespace(symbol=sym, exchange="NASDAQ", tradable=True, status="active", asset_class="us_equity")

        def _snap(price, prev_close, vol, open_price):
            return SimpleNamespace(
                latest_trade=SimpleNamespace(price=price),
                previous_daily_bar=SimpleNamespace(close=prev_close),
                daily_bar=SimpleNamespace(volume=vol, open=open_price, timestamp=now_et),
                minute_bar=None,
            )

        trading_client = MagicMock()
        trading_client.get_all_assets.return_value = [_asset("AAA"), _asset("BBB"), _asset("CCC"), _asset("DROPME")]
        trading_client.get_account.return_value = SimpleNamespace(
            equity="50000", non_marginable_buying_power="10000", buying_power="50000"
        )
        eq, bp = scan_runners.get_account_equity_and_bp(trading_client, override_equity=None)
        self.assertEqual(eq, 50_000.0)
        self.assertEqual(bp, 10_000.0)

        snapshots = {
            # PRIMARY+SECONDARY (+7%, 35x RVOL), open-sky
            "AAA": _snap(5.08, 4.75, 35_000, 4.99),
            # SECONDARY (+6%) (+7%, 10x RVOL), resistance $6.50
            "BBB": _snap(5.08, 4.75, 40_000, 4.99),
            # PRIMARY (30x RVOL) (+4.5%, 35x RVOL), large gap up >= 25% -> FILTERED OUT
            "CCC": _snap(5.08, 4.86, 35_000, 6.20),
            # +4.5%, 5x RVOL -> dropped before Phase 2
            "DROPME": _snap(5.08, 4.86, 30_000, 4.95),
        }

        def _multi_df(per_sym: dict[str, pd.DataFrame]) -> pd.DataFrame:
            parts = []
            for sym, sdf in per_sym.items():
                tmp = sdf.copy()
                tmp.index = pd.MultiIndex.from_product([[sym], tmp.index], names=["symbol", "timestamp"])
                parts.append(tmp)
            return pd.concat(parts)

        # Build 1m bars: 3 prior days + today's 09:30..09:45 OR
        min_by_sym = {}
        prior_vol_map = {"AAA": 1_000, "BBB": 4_000, "CCC": 1_000, "DROPME": 6_000}
        for sym, prior_day_vol in prior_vol_map.items():
            rows = []
            for day in ("2026-12-18", "2026-12-21", "2026-12-22"):
                rows.append((pd.Timestamp(f"{day} 09:35:00", tz=ET_TZ), 4.80, 4.85, 4.75, 4.80, prior_day_vol))
            for minute in range(30, 46):
                ts = pd.Timestamp(f"2026-12-23 09:{minute:02d}:00", tz=ET_TZ)
                high = 5.15 if minute == 36 else 5.05
                low = 4.85 if minute == 41 else 4.92
                rows.append((ts, 4.98, high, low, 5.00, 2_000))
            min_by_sym[sym] = pd.DataFrame(
                [(o, h, l, c, v) for _, o, h, l, c, v in rows],
                columns=["open", "high", "low", "close", "volume"],
                index=pd.DatetimeIndex([ts for ts, *_ in rows], name="timestamp"),
            )

        aaa_w, aaa_d, aaa_5m = _clean_breakout_dfs(resistance_high=5.00)
        bbb_w, bbb_d, bbb_5m = _clean_breakout_dfs(resistance_high=6.50)
        ccc_w, ccc_d, ccc_5m = _clean_breakout_dfs(resistance_high=6.50)

        # Append a fake TODAY (2026-12-23) bar with high=99.0 to daily and weekly frames.
        # scan_market must filter to < today_date so these bars do not affect resistance/R:R.
        today_bar = pd.DataFrame(
            [(5.00, 99.00, 4.90, 5.08, 1_000_000)],
            columns=["open", "high", "low", "close", "volume"],
            index=pd.DatetimeIndex([pd.Timestamp("2026-12-23 09:30:00", tz=ET_TZ)], name="timestamp"),
        )
        weekly_multi = _multi_df(
            {
                "AAA": pd.concat([aaa_w, today_bar]),
                "BBB": pd.concat([bbb_w, today_bar]),
                "CCC": pd.concat([ccc_w, today_bar]),
            }
        )
        daily_multi = _multi_df(
            {
                "AAA": pd.concat([aaa_d, today_bar]),
                "BBB": pd.concat([bbb_d, today_bar]),
                "CCC": pd.concat([ccc_d, today_bar]),
            }
        )
        intraday_5m_multi = _multi_df({"AAA": aaa_5m, "BBB": bbb_5m, "CCC": ccc_5m})
        minute_multi = _multi_df(min_by_sym)

        data_client = MagicMock()
        data_client.get_stock_snapshot.return_value = snapshots

        def _get_bars(req):
            tf = req.timeframe
            if tf.amount == 1 and tf.unit == scan_runners.TimeFrameUnit.Minute:
                return SimpleNamespace(df=minute_multi)
            if tf.amount == 5 and tf.unit == scan_runners.TimeFrameUnit.Minute:
                return SimpleNamespace(df=intraday_5m_multi)
            if tf.unit == scan_runners.TimeFrameUnit.Week:
                return SimpleNamespace(df=weekly_multi)
            if tf.unit == scan_runners.TimeFrameUnit.Day:
                return SimpleNamespace(df=daily_multi)
            raise AssertionError(f"Unexpected timeframe: {tf}")

        data_client.get_stock_bars.side_effect = _get_bars

        # Risk-capped: equity=50k, risk=2% ($1,000), risk/sh=0.32 -> 3,125 sh (< 50k/5.16 = 9,689)
        df_risk_cap = scan_runners.scan_market(
            trading_client, data_client, equity=50_000.0, buying_power=50_000.0, risk_pct=2.0, now_et=now_et
        )
        self.assertEqual(df_risk_cap["Ticker"].tolist(), ["AAA", "BBB", "CCC"])
        self.assertEqual(df_risk_cap["Status"].tolist(), ["QUALIFIED", "QUALIFIED", "FILTERED OUT"])
        self.assertEqual(df_risk_cap.loc[0, "Size"], "3,125 sh")
        self.assertTrue(pd.isna(df_risk_cap.loc[0, "Next Resistance"]))
        self.assertEqual(df_risk_cap.loc[0, "R:R"], 99.0)
        self.assertEqual(df_risk_cap.loc[1, "Next Resistance"], 6.50)
        self.assertEqual(df_risk_cap.loc[1, "Scan Match"], "SECONDARY (+6%)")
        self.assertEqual(df_risk_cap.loc[2, "Scan Match"], "PRIMARY (30x RVOL)")

        # Buying-power-capped: non_marginable_buying_power=10k -> floor(10,000 / 5.16) = 1,937 sh
        df_bp_cap = scan_runners.scan_market(
            trading_client, data_client, equity=50_000.0, buying_power=10_000.0, risk_pct=2.0, now_et=now_et
        )
        self.assertEqual(df_bp_cap.loc[0, "Size"], "1,937 sh")

    def test_scan_market_custom_symbols_manual_fallback(self):
        now_et = datetime(2026, 12, 23, 9, 46, tzinfo=ET_TZ)
        trading_client = MagicMock()
        data_client = MagicMock()
        # +1.0% gain and low volume -> would be dropped by full-market prefilter
        data_client.get_stock_snapshot.return_value = {
            "ZZZ": SimpleNamespace(
                latest_trade=SimpleNamespace(price=5.05),
                previous_daily_bar=SimpleNamespace(close=5.00),
                daily_bar=SimpleNamespace(volume=10_000, open=5.02, timestamp=now_et),
                minute_bar=None,
            )
        }
        empty_df = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        data_client.get_stock_bars.return_value = SimpleNamespace(df=empty_df)

        df = scan_runners.scan_market(
            trading_client, data_client, equity=25_000.0, custom_symbols=["zzz"], now_et=now_et
        )
        trading_client.get_all_assets.assert_not_called()
        self.assertEqual(df["Ticker"].tolist(), ["ZZZ"])
        self.assertEqual(df.loc[0, "Scan Match"], "MANUAL")
        self.assertEqual(df.loc[0, "Status"], "FILTERED OUT")

    def test_scan_market_excludes_in_progress_weekly_bar_midweek(self):
        # Wednesday 2026-12-23: Monday 2026-12-21 weekly bar is still in progress
        now_et = datetime(2026, 12, 23, 9, 46, tzinfo=ET_TZ)
        trading_client = MagicMock()
        trading_client.get_all_assets.return_value = [
            SimpleNamespace(symbol="AAA", exchange="NASDAQ", tradable=True, status="active", asset_class="us_equity")
        ]
        snapshots = {
            "AAA": SimpleNamespace(
                latest_trade=SimpleNamespace(price=5.08),
                previous_daily_bar=SimpleNamespace(close=4.75),
                daily_bar=SimpleNamespace(volume=35_000, open=4.99, timestamp=now_et),
                minute_bar=None,
            )
        }

        def _multi_df(sym: str, sdf: pd.DataFrame) -> pd.DataFrame:
            tmp = sdf.copy()
            tmp.index = pd.MultiIndex.from_product([[sym], tmp.index], names=["symbol", "timestamp"])
            return tmp

        min_rows = []
        for day in ("2026-12-18", "2026-12-21", "2026-12-22"):
            min_rows.append((pd.Timestamp(f"{day} 09:35:00", tz=ET_TZ), 4.80, 4.85, 4.75, 4.80, 1_000))
        for minute in range(30, 46):
            ts = pd.Timestamp(f"2026-12-23 09:{minute:02d}:00", tz=ET_TZ)
            high = 5.15 if minute == 36 else 5.05
            low = 4.85 if minute == 41 else 4.92
            min_rows.append((ts, 4.98, high, low, 5.00, 2_000))
        minute_multi = _multi_df(
            "AAA",
            pd.DataFrame(
                [(o, h, l, c, v) for _, o, h, l, c, v in min_rows],
                columns=["open", "high", "low", "close", "volume"],
                index=pd.DatetimeIndex([ts for ts, *_ in min_rows], name="timestamp"),
            ),
        )

        # Prior completed weekly/daily highs are all <= 5.05 (open sky above entry_stop=5.16).
        aaa_w, aaa_d, aaa_5m = _clean_breakout_dfs(resistance_high=5.00)
        # In-progress weekly bar timestamped Monday 2026-12-21 carries today's live spike high=99.00.
        in_progress_week_bar = pd.DataFrame(
            [(5.00, 99.00, 4.90, 5.08, 1_000_000)],
            columns=["open", "high", "low", "close", "volume"],
            index=pd.DatetimeIndex([pd.Timestamp("2026-12-21 00:00:00", tz=ET_TZ)], name="timestamp"),
        )
        weekly_multi = _multi_df("AAA", pd.concat([aaa_w, in_progress_week_bar]))
        daily_multi = _multi_df("AAA", aaa_d)
        intraday_5m_multi = _multi_df("AAA", aaa_5m)

        data_client = MagicMock()
        data_client.get_stock_snapshot.return_value = snapshots

        def _get_bars(req):
            tf = req.timeframe
            if tf.amount == 1 and tf.unit == scan_runners.TimeFrameUnit.Minute:
                return SimpleNamespace(df=minute_multi)
            if tf.amount == 5 and tf.unit == scan_runners.TimeFrameUnit.Minute:
                return SimpleNamespace(df=intraday_5m_multi)
            if tf.unit == scan_runners.TimeFrameUnit.Week:
                return SimpleNamespace(df=weekly_multi)
            if tf.unit == scan_runners.TimeFrameUnit.Day:
                return SimpleNamespace(df=daily_multi)
            raise AssertionError(f"Unexpected timeframe: {tf}")

        data_client.get_stock_bars.side_effect = _get_bars

        df = scan_runners.scan_market(
            trading_client, data_client, equity=50_000.0, buying_power=50_000.0, risk_pct=2.0, now_et=now_et
        )
        self.assertEqual(df["Ticker"].tolist(), ["AAA"])
        self.assertTrue(pd.isna(df.loc[0, "Next Resistance"]))
        self.assertEqual(df.loc[0, "R:R"], 99.0)
        self.assertIn("New long-term high", df.loc[0, "Green Flags"])

    def test_abrupt_selloff_detects_drop_after_leading_nan_high(self):
        or_levels = {
            "or_ready": True,
            "hod_15m": 5.15,
            "pullback_low": 4.85,
            "entry_stop": 5.16,
            "entry_limit": 5.16,
            "stop_loss": 4.84,
            "risk_per_share": 0.32,
        }
        weekly_df, daily_df, intraday_5m_df = _clean_breakout_dfs(resistance_high=6.50)
        daily_df = daily_df.copy()
        daily_df.iloc[-scan_runners.ABRUPT_SELLOFF_LOOKBACK, daily_df.columns.get_loc("high")] = float("nan")
        daily_df.iloc[50, daily_df.columns.get_loc("high")] = 7.50
        daily_df.iloc[55, daily_df.columns.get_loc("low")] = 4.80

        res = scan_runners.evaluate_flags_and_levels(
            weekly_df, daily_df, intraday_5m_df, current_price=5.08, gap_pct=5.0, or_levels=or_levels
        )
        self.assertEqual(res["status"], "FILTERED OUT")
        self.assertTrue(any("selloff" in rf.lower() for rf in res["red_flags"]))

    def test_scan_market_skips_5m_intraday_fetch_before_0930(self):
        now_et = datetime(2026, 12, 23, 9, 0, 0, tzinfo=ET_TZ)
        trading_client = MagicMock()
        snapshots = {
            "DGLY": SimpleNamespace(
                latest_trade=SimpleNamespace(price=5.00),
                previous_daily_bar=SimpleNamespace(close=4.50),
                daily_bar=SimpleNamespace(volume=40_000, open=4.95, timestamp=now_et),
                minute_bar=None,
            )
        }
        aaa_w, aaa_d, _ = _clean_breakout_dfs(resistance_high=7.00)
        weekly_multi = aaa_w.copy()
        weekly_multi.index = pd.MultiIndex.from_product([["DGLY"], weekly_multi.index], names=["symbol", "timestamp"])
        daily_multi = aaa_d.copy()
        daily_multi.index = pd.MultiIndex.from_product([["DGLY"], daily_multi.index], names=["symbol", "timestamp"])

        data_client = MagicMock()
        data_client.get_stock_snapshot.return_value = snapshots
        requested_timeframes = []

        def _get_bars(req):
            requested_timeframes.append(req.timeframe)
            tf = req.timeframe
            if tf.amount == 1 and tf.unit == scan_runners.TimeFrameUnit.Minute:
                return SimpleNamespace(df=pd.DataFrame())
            if tf.unit == scan_runners.TimeFrameUnit.Week:
                return SimpleNamespace(df=weekly_multi)
            if tf.unit == scan_runners.TimeFrameUnit.Day:
                return SimpleNamespace(df=daily_multi)
            raise AssertionError(f"Unexpected 5m request before 09:30 ET: {tf}")

        data_client.get_stock_bars.side_effect = _get_bars

        df = scan_runners.scan_market(
            trading_client,
            data_client,
            equity=50_000.0,
            buying_power=50_000.0,
            custom_symbols=["DGLY"],
            now_et=now_et,
        )
        self.assertEqual(df["Ticker"].tolist(), ["DGLY"])
        self.assertFalse(any(tf.amount == 5 and tf.unit == scan_runners.TimeFrameUnit.Minute for tf in requested_timeframes))


if __name__ == "__main__":
    unittest.main()
