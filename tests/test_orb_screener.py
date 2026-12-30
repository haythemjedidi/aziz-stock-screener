import json
import os
import tempfile
import unittest
from datetime import date, datetime, time, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import pandas as pd

from alpaca.data.enums import DataFeed

from n8n.aziz.scripts.orb_screener import (
    DEFAULT_MAX_LEVERAGE,
    DEFAULT_RISK_PCT,
    TOP_N_IN_PLAY,
    build_premarket_baseline,
    calculate_orb_position_size,
    calculate_zba_daily_stats,
    main as orb_main,
    scan_opening_range,
)

ET_TZ = ZoneInfo("America/New_York")


def _make_daily_df(symbol_rows: dict[str, list[tuple[date, float, float, float, float, int]]]) -> pd.DataFrame:
    rows, idx = [], []
    for sym, items in symbol_rows.items():
        for d, o, h, l, c, v in items:
            idx.append((sym, datetime.combine(d, time(0, 0), tzinfo=ET_TZ)))
            rows.append({"open": o, "high": h, "low": l, "close": c, "volume": v})
    return pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(idx, names=["symbol", "timestamp"]))


def _make_5m_df(symbol_rows: dict[str, list[tuple[datetime, float, float, float, float, int]]]) -> pd.DataFrame:
    rows, idx = [], []
    for sym, items in symbol_rows.items():
        for ts, o, h, l, c, v in items:
            idx.append((sym, ts))
            rows.append({"open": o, "high": h, "low": l, "close": c, "volume": v})
    return pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(idx, names=["symbol", "timestamp"]))


class TestOrbScreener(unittest.TestCase):
    def test_calculate_zba_daily_stats_excludes_run_date_and_computes_atr14(self):
        # Build 15 prior completed days + today's bar (which must be ignored: zero lookahead)
        start = date(2026, 10, 19)
        dates = []
        cur = start
        while len(dates) < 15:
            if cur.weekday() < 5:
                dates.append(cur)
            cur += timedelta(days=1)
        run_day = cur
        while run_day.weekday() >= 5:
            run_day += timedelta(days=1)

        # Constant daily bar: prev close 20.0, high 21.0, low 19.0 -> TR = 2.0 -> ATR(14) = 2.0
        rows = [(d, 19.5, 21.0, 19.0, 20.0, 1_500_000) for d in dates]
        # Inject wild lookahead bar on run_day that would skew ATR/close/vol if leaked
        rows.append((run_day, 100.0, 200.0, 50.0, 2.0, 100))

        df = _make_daily_df({"TEST": rows}).loc["TEST"]
        stats = calculate_zba_daily_stats(df, run_date=run_day)
        self.assertIsNotNone(stats)
        self.assertAlmostEqual(stats["prev_close"], 20.0, places=4)
        self.assertAlmostEqual(stats["avg_daily_vol_14"], 1_500_000.0, places=2)
        self.assertAlmostEqual(stats["atr_14"], 2.0, places=4)

    def test_build_premarket_baseline_filters_universe_and_handles_dst_5m_baseline(self):
        # Dates spanning before and after US DST fallback (Nov 1, 2026): Oct 22 .. Nov 10
        trading_days = []
        cur = date(2026, 10, 20)
        while len(trading_days) < 15:
            if cur.weekday() < 5:
                trading_days.append(cur)
            cur += timedelta(days=1)
        run_day = date(2026, 11, 10)

        daily_spec = {}
        # PASS: close=25, vol=2M, ATR=1.5
        daily_spec["PASS"] = [(d, 24.5, 25.5, 24.0, 25.0, 2_000_000) for d in trading_days]
        # LOWPX: close=5.00 (strictly must be > 5.00)
        daily_spec["LOWPX"] = [(d, 4.5, 5.5, 4.5, 5.0, 2_000_000) for d in trading_days]
        # LOWVOL: vol=999_999 (< 1_000_000)
        daily_spec["LOWVOL"] = [(d, 24.5, 25.5, 24.0, 25.0, 999_999) for d in trading_days]
        # LOWATR: high-low=0.50 -> ATR=0.50 (strictly must be > 0.50)
        daily_spec["LOWATR"] = [(d, 24.8, 25.25, 24.75, 25.0, 2_000_000) for d in trading_days]

        daily_df = _make_daily_df(daily_spec)

        bars_5m = []
        for idx, d in enumerate(trading_days[-14:]):
            ts_0930 = datetime.combine(d, time(9, 30), tzinfo=ET_TZ)
            ts_0935 = datetime.combine(d, time(9, 35), tzinfo=ET_TZ)
            bars_5m.append((ts_0930, 25.0, 25.4, 24.9, 25.3, 100_000 + (idx * 0)))
            bars_5m.append((ts_0935, 25.3, 25.5, 25.1, 25.4, 999_999))  # Must ignore 09:35 bar!
        # Lookahead bar on run_day itself must be ignored in pre-market baseline
        bars_5m.append((datetime.combine(run_day, time(9, 30), tzinfo=ET_TZ), 25.0, 26.0, 24.5, 25.8, 9_999_999))

        m5_df = _make_5m_df({"PASS": bars_5m})

        data_client = MagicMock()
        m5_reqs = []

        def fake_bars(req):
            resp = MagicMock()
            if str(req.timeframe) == "1Day":
                syms = list(req.symbol_or_symbols)
                resp.df = daily_df[daily_df.index.get_level_values(0).isin(syms)]
            else:
                m5_reqs.append(req)
                resp.df = m5_df
            return resp

        data_client.get_stock_bars.side_effect = fake_bars

        baseline = build_premarket_baseline(
            data_client=data_client,
            symbols=["PASS", "LOWPX", "LOWVOL", "LOWATR"],
            run_date=run_day,
            feed=DataFeed.SIP,
        )

        self.assertIn("PASS", baseline["eligible"])
        self.assertNotIn("LOWPX", baseline["eligible"])
        self.assertNotIn("LOWVOL", baseline["eligible"])
        self.assertNotIn("LOWATR", baseline["eligible"])
        self.assertAlmostEqual(baseline["eligible"]["PASS"]["avg_5m_vol_14"], 100_000.0, places=2)
        self.assertEqual(baseline["eligible"]["PASS"]["sample_5m_days"], 14)
        self.assertTrue(m5_reqs)
        for r in m5_reqs:
            self.assertEqual(r.start.astimezone(ET_TZ).date(), r.end.astimezone(ET_TZ).date())
            self.assertLessEqual(r.end.astimezone(ET_TZ).time(), time(9, 34))

    def test_scan_opening_range_ranks_top20_filters_candles_and_logs_skipped_shorts(self):
        run_day = date(2026, 11, 10)
        # 22 eligible symbols + DOJI + LOW_RVOL + BEAR
        eligible = {}
        bars_5m = {}
        # S01..S21 bullish with RVOL = 1.1..3.1 (so S01 RVOL=1.1 drops outside top 20!)
        for i in range(1, 22):
            sym = f"S{i:02d}"
            eligible[sym] = {
                "prev_close": 50.0,
                "avg_daily_vol_14": 2_000_000.0,
                "atr_14": 2.0,
                "avg_5m_vol_14": 100_000.0,
                "sample_5m_days": 14,
            }
            rvol_mult = 1.0 + (i * 0.1)  # S01=1.1 .. S21=3.1
            bars_5m[sym] = [
                (datetime.combine(run_day, time(9, 30), tzinfo=ET_TZ), 50.0, 51.0, 49.5, 50.5, int(100_000 * rvol_mult))
            ]

        # Add Bearish high-RVOL ticker (RVOL=4.0), Doji high-RVOL (RVOL=3.5), Below-1.0 RVOL ticker (0.9)
        eligible["BEAR"] = {
            "prev_close": 50.0,
            "avg_daily_vol_14": 2_000_000.0,
            "atr_14": 3.0,
            "avg_5m_vol_14": 100_000.0,
            "sample_5m_days": 14,
        }
        bars_5m["BEAR"] = [(datetime.combine(run_day, time(9, 30), tzinfo=ET_TZ), 50.5, 51.0, 49.0, 49.2, 400_000)]

        eligible["DOJI"] = {
            "prev_close": 50.0,
            "avg_daily_vol_14": 2_000_000.0,
            "atr_14": 2.0,
            "avg_5m_vol_14": 100_000.0,
            "sample_5m_days": 14,
        }
        bars_5m["DOJI"] = [(datetime.combine(run_day, time(9, 30), tzinfo=ET_TZ), 50.0, 50.8, 49.5, 50.0, 350_000)]

        eligible["QUIET"] = {
            "prev_close": 50.0,
            "avg_daily_vol_14": 2_000_000.0,
            "atr_14": 2.0,
            "avg_5m_vol_14": 100_000.0,
            "sample_5m_days": 14,
        }
        bars_5m["QUIET"] = [(datetime.combine(run_day, time(9, 30), tzinfo=ET_TZ), 50.0, 51.0, 49.5, 50.5, 90_000)]

        m5_df = _make_5m_df(bars_5m)
        data_client = MagicMock()
        resp = MagicMock()
        resp.df = m5_df
        data_client.get_stock_bars.return_value = resp

        trading_client = MagicMock()
        trading_client.get_asset.side_effect = lambda s: SimpleNamespace(
            symbol=s, tradable=True, shortable=False, easy_to_borrow=False
        )

        # Default: allow_short=False
        res = scan_opening_range(
            trading_client=trading_client,
            data_client=data_client,
            baseline={"run_date": run_day.isoformat(), "eligible": eligible},
            run_date=run_day,
            feed=DataFeed.SIP,
            equity=100_000.0,
            risk_pct=DEFAULT_RISK_PCT,
            max_leverage=DEFAULT_MAX_LEVERAGE,
            allow_short=False,
        )

        top20 = res["top20_rows"]
        self.assertEqual(len(top20), TOP_N_IN_PLAY)
        self.assertEqual(top20[0]["Ticker"], "BEAR")
        self.assertEqual(top20[1]["Ticker"], "DOJI")
        top20_syms = {r["Ticker"] for r in top20}
        self.assertNotIn("QUIET", top20_syms)
        # Rank order pushed S01, S02, S03 out (since BEAR=4.0, DOJI=3.5, S21..S04 are 18 symbols = 20 total)
        self.assertNotIn("S01", top20_syms)
        self.assertNotIn("S03", top20_syms)
        self.assertIn("S04", top20_syms)

        by_sym = {r["Ticker"]: r for r in top20}
        self.assertEqual(by_sym["BEAR"]["Bias"], "SKIP (Short Disabled)")
        self.assertEqual(by_sym["DOJI"]["Bias"], "SKIP (Doji)")

        # Check LONG entry/stop/sizing on S21 (ATR=2.0 -> 0.10*ATR=0.20, entry=51.0, stop=50.80)
        s21 = by_sym["S21"]
        self.assertEqual(s21["Bias"], "LONG")
        self.assertAlmostEqual(s21["Entry"], 51.0, places=2)
        self.assertAlmostEqual(s21["Stop"], 50.80, places=2)
        # 1% of 100k = $1,000 -> risk qty = 5000, BUT 1.0x leverage across 20 slots = $5,000/slot -> max 98 sh!
        self.assertEqual(s21["Qty"], 98)

        # Now allow_short=True with asset shortable=False -> logs SKIP (Not Shortable)
        res_short_disabled_asset = scan_opening_range(
            trading_client=trading_client,
            data_client=data_client,
            baseline={"run_date": run_day.isoformat(), "eligible": eligible},
            run_date=run_day,
            feed=DataFeed.SIP,
            equity=100_000.0,
            allow_short=True,
        )
        by_sym2 = {r["Ticker"]: r for r in res_short_disabled_asset["top20_rows"]}
        self.assertEqual(by_sym2["BEAR"]["Bias"], "SKIP (Not Shortable)")

        # Asset shortable & easy_to_borrow -> SHORT actionable: entry=49.0, stop=49.0 + 0.10*3.0 = 49.30
        trading_client.get_asset.side_effect = lambda s: SimpleNamespace(
            symbol=s, tradable=True, shortable=True, easy_to_borrow=True
        )
        res_short_ok = scan_opening_range(
            trading_client=trading_client,
            data_client=data_client,
            baseline={"run_date": run_day.isoformat(), "eligible": eligible},
            run_date=run_day,
            feed=DataFeed.SIP,
            equity=100_000.0,
            allow_short=True,
        )
        bear_ok = {r["Ticker"]: r for r in res_short_ok["top20_rows"]}["BEAR"]
        self.assertEqual(bear_ok["Bias"], "SHORT")
        self.assertAlmostEqual(bear_ok["Entry"], 49.0, places=2)
        self.assertAlmostEqual(bear_ok["Stop"], 49.30, places=2)

    def test_calculate_orb_position_size_respects_risk_and_no_leverage(self):
        # Wide stop -> risk cap binds
        qty_risk = calculate_orb_position_size(
            equity=100_000.0,
            entry_price=50.0,
            stop_dist=5.0,
            risk_pct=1.0,
            max_leverage=1.0,
            max_positions=20,
        )
        # $1000 / $5.0 = 200 vs slot cap ($5000 / $50 = 100) -> 100
        self.assertEqual(qty_risk, 100)

        # Single slot cap with large max_positions=2 and tight stop -> risk binds
        qty_tight = calculate_orb_position_size(
            equity=100_000.0,
            entry_price=50.0,
            stop_dist=2.0,
            risk_pct=1.0,
            max_leverage=1.0,
            max_positions=2,
        )
        # Risk = $1000 / $2 = 500; Slot cap = $50000 / $50 = 1000 -> 500
        self.assertEqual(qty_tight, 500)

    def test_cli_premarket_and_open_json_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            baseline_file = os.path.join(tmpdir, "baseline.json")
            out_file = os.path.join(tmpdir, "open.json")
            run_day = date(2026, 11, 10)
            trading_days = []
            cur = date(2026, 10, 20)
            while len(trading_days) < 15:
                if cur.weekday() < 5:
                    trading_days.append(cur)
                cur += timedelta(days=1)

            daily_df = _make_daily_df(
                {"AAPL": [(d, 99.0, 101.0, 99.0, 100.0, 2_000_000) for d in trading_days]}
            )
            m5_rows = [
                (datetime.combine(d, time(9, 30), tzinfo=ET_TZ), 100.0, 100.5, 99.5, 100.2, 100_000)
                for d in trading_days[-14:]
            ]
            m5_rows.append(
                (datetime.combine(run_day, time(9, 30), tzinfo=ET_TZ), 100.0, 101.2, 99.8, 101.0, 250_000)
            )
            m5_df = _make_5m_df({"AAPL": m5_rows})

            fake_trading = MagicMock()
            fake_trading.get_account.return_value = SimpleNamespace(
                equity="100000.0", buying_power="100000.0"
            )
            fake_data = MagicMock()

            def fake_bars(req):
                resp = MagicMock()
                resp.df = daily_df if str(req.timeframe) == "1Day" else m5_df
                return resp

            fake_data.get_stock_bars.side_effect = fake_bars

            with unittest.mock.patch(
                "n8n.aziz.scripts.orb_screener.get_clients",
                return_value=(fake_trading, fake_data, MagicMock()),
            ), unittest.mock.patch(
                "n8n.aziz.scripts.orb_screener.resolve_scan_symbols",
                return_value=["AAPL"],
            ):
                orb_main(
                    [
                        "premarket",
                        "--date",
                        run_day.isoformat(),
                        "--output",
                        baseline_file,
                        "--json",
                    ]
                )
                self.assertTrue(os.path.exists(baseline_file))

                orb_main(
                    [
                        "open",
                        "--date",
                        run_day.isoformat(),
                        "--baseline",
                        baseline_file,
                        "--output",
                        out_file,
                        "--json",
                    ]
                )
                with open(out_file, "r", encoding="utf-8") as fh:
                    open_payload = json.load(fh)
                self.assertEqual(len(open_payload["actionable_rows"]), 1)
                self.assertEqual(open_payload["actionable_rows"][0]["Ticker"], "AAPL")
                self.assertEqual(open_payload["actionable_rows"][0]["Bias"], "LONG")

                # Stale baseline date mismatch must fail non-zero instead of silently trading old candidates
                rc_stale = orb_main(
                    [
                        "open",
                        "--date",
                        (run_day + timedelta(days=1)).isoformat(),
                        "--baseline",
                        baseline_file,
                        "--output",
                        out_file,
                    ]
                )
                self.assertEqual(rc_stale, 1)

    def test_scan_opening_range_filters_intraday_open_price_gt_5(self):
        run_day = date(2026, 11, 10)
        eligible = {
            "GAPDN": {
                "prev_close": 5.50,
                "avg_daily_vol_14": 2_000_000.0,
                "atr_14": 0.60,
                "avg_5m_vol_14": 100_000.0,
                "sample_5m_days": 14,
            },
            "AT5": {
                "prev_close": 5.20,
                "avg_daily_vol_14": 2_000_000.0,
                "atr_14": 0.60,
                "avg_5m_vol_14": 100_000.0,
                "sample_5m_days": 14,
            },
            "VALID5": {
                "prev_close": 5.10,
                "avg_daily_vol_14": 2_000_000.0,
                "atr_14": 0.60,
                "avg_5m_vol_14": 100_000.0,
                "sample_5m_days": 14,
            },
        }
        m5_df = _make_5m_df(
            {
                "GAPDN": [(datetime.combine(run_day, time(9, 30), tzinfo=ET_TZ), 4.50, 4.70, 4.40, 4.65, 500_000)],
                "AT5": [(datetime.combine(run_day, time(9, 30), tzinfo=ET_TZ), 5.00, 5.20, 4.95, 5.15, 400_000)],
                "VALID5": [(datetime.combine(run_day, time(9, 30), tzinfo=ET_TZ), 5.01, 5.25, 5.00, 5.20, 200_000)],
            }
        )
        data_client = MagicMock()
        resp = MagicMock()
        resp.df = m5_df
        data_client.get_stock_bars.return_value = resp

        res = scan_opening_range(
            trading_client=MagicMock(),
            data_client=data_client,
            baseline={"run_date": run_day.isoformat(), "eligible": eligible},
            run_date=run_day,
            feed=DataFeed.SIP,
            equity=100_000.0,
        )
        top20_syms = [r["Ticker"] for r in res["top20_rows"]]
        self.assertEqual(top20_syms, ["VALID5"])
        self.assertEqual(res["stats"]["rvol_ge_1"], 1)


if __name__ == "__main__":
    unittest.main()
