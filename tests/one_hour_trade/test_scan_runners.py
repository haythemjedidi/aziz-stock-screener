import importlib.util
import os
import sys
import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock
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


if __name__ == "__main__":
    unittest.main()
