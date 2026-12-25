# tests/fbpa_swing/test_backtest.py
import json
import math
import os
import sys
import unittest
from datetime import date, datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "n8n-fbpa-swing"))

from alpaca.data.enums import DataFeed

from scripts.backtest import (
    fetch_bounded_news,
    fetch_daily_bars_batched,
    get_trading_days,
    rank_daily_candidates,
    simulate_spy_benchmarks,
)

ET_TZ = ZoneInfo("America/New_York")


def _make_daily_df(days: list[date], closes: list[float], vols: list[float] | None = None) -> pd.DataFrame:
    vols = vols or [1_000_000.0] * len(days)
    return pd.DataFrame({
        "date": days,
        "open": [c * 0.99 for c in closes],
        "high": [c * 1.01 for c in closes],
        "low": [c * 0.98 for c in closes],
        "close": closes,
        "volume": vols,
    })


def _make_bar(ts: datetime, o: float, h: float, low: float, c: float, v: float) -> SimpleNamespace:
    return SimpleNamespace(timestamp=ts, open=o, high=h, low=low, close=c, volume=v)


class TestDataLoader(unittest.TestCase):
    def test_get_trading_days_converts_utc_timestamps_to_et_and_bounds_range(self):
        mock_dc = MagicMock()
        mock_dc.get_stock_bars.return_value = SimpleNamespace(
            data={
                "SPY": [
                    _make_bar(datetime(2026, 6, 9, 4, 0, tzinfo=timezone.utc), 100, 101, 99, 100, 1e6),
                    _make_bar(datetime(2026, 6, 10, 4, 0, tzinfo=timezone.utc), 100, 101, 99, 100, 1e6),
                    _make_bar(datetime(2026, 6, 11, 4, 0, tzinfo=timezone.utc), 100, 101, 99, 100, 1e6),
                    # 03:30 UTC on June 12 is 23:30 EDT on June 11 -> deduped to 2026-06-11
                    _make_bar(datetime(2026, 6, 12, 3, 30, tzinfo=timezone.utc), 101, 102, 100, 101, 2e6),
                    _make_bar(datetime(2026, 6, 12, 4, 0, tzinfo=timezone.utc), 102, 103, 101, 102, 1e6),
                ]
            }
        )
        days = get_trading_days(mock_dc, date(2026, 6, 10), date(2026, 6, 11), DataFeed.SIP)
        self.assertEqual(days, [date(2026, 6, 10), date(2026, 6, 11)])
        req = mock_dc.get_stock_bars.call_args.args[0]
        self.assertEqual(req.symbol_or_symbols, ["SPY"])
        self.assertEqual(req.feed, DataFeed.SIP)

    def test_fetch_daily_bars_batched_chunks_200_symbols_and_normalizes_columns(self):
        symbols = [f"SYM{i}" for i in range(205)]
        mock_dc = MagicMock()

        def fake_get_bars(req):
            payload = {}
            for sym in req.symbol_or_symbols:
                if sym in ("SYM0", "SYM204"):
                    payload[sym] = [
                        _make_bar(datetime(2026, 6, 11, 4, 0, tzinfo=timezone.utc), 10.0, 12.0, 9.5, 11.0, 500_000.0),
                        _make_bar(datetime(2026, 6, 10, 4, 0, tzinfo=timezone.utc), 9.0, 10.5, 8.5, 10.0, 400_000.0),
                        # Out of range -> excluded
                        _make_bar(datetime(2026, 6, 12, 4, 0, tzinfo=timezone.utc), 11.0, 13.0, 10.5, 12.0, 600_000.0),
                        # Duplicate date on 2026-06-11 -> keep last after sorting
                        _make_bar(datetime(2026, 6, 11, 16, 0, tzinfo=timezone.utc), 10.0, 12.5, 9.5, 11.5, 550_000.0),
                    ]
            return SimpleNamespace(data=payload)

        mock_dc.get_stock_bars.side_effect = fake_get_bars
        bars = fetch_daily_bars_batched(mock_dc, symbols, date(2026, 6, 10), date(2026, 6, 11), DataFeed.IEX)

        self.assertEqual(mock_dc.get_stock_bars.call_count, 2)
        self.assertEqual(len(mock_dc.get_stock_bars.call_args_list[0].args[0].symbol_or_symbols), 200)
        self.assertEqual(len(mock_dc.get_stock_bars.call_args_list[1].args[0].symbol_or_symbols), 5)
        self.assertEqual(set(bars.keys()), {"SYM0", "SYM204"})
        df = bars["SYM0"]
        self.assertEqual(list(df.columns), ["date", "open", "high", "low", "close", "volume"])
        self.assertEqual(df["date"].tolist(), [date(2026, 6, 10), date(2026, 6, 11)])
        self.assertEqual(float(df.iloc[-1]["close"]), 11.5)


class TestScreenerAndBenchmarks(unittest.TestCase):
    def test_fetch_bounded_news_excludes_broad_roundups_and_future_timestamps(self):
        start_dt = datetime(2026, 6, 9, 16, 0, tzinfo=ET_TZ)
        end_dt = datetime(2026, 6, 10, 16, 0, tzinfo=ET_TZ)
        mock_nc = MagicMock()
        mock_nc.get_news.return_value = SimpleNamespace(
            data={
                "news": [
                    SimpleNamespace(
                        symbols=["AAPL"],
                        headline="Apple beats estimates",
                        summary="Strong quarter.",
                        created_at=datetime(2026, 6, 10, 12, 0, tzinfo=ET_TZ),
                        source="benzinga",
                    ),
                    SimpleNamespace(
                        symbols=["AAPL", "MSFT", "NVDA", "META"],
                        headline="Big Tech Roundup",
                        summary="Broad move.",
                        created_at=datetime(2026, 6, 10, 13, 0, tzinfo=ET_TZ),
                        source="benzinga",
                    ),
                    SimpleNamespace(
                        symbols=["MSFT"],
                        headline="After close leak",
                        summary="Too late.",
                        created_at=datetime(2026, 6, 10, 16, 5, tzinfo=ET_TZ),
                        source="benzinga",
                    ),
                ]
            }
        )
        res = fetch_bounded_news(mock_nc, ["AAPL", "MSFT"], start_dt, end_dt, max_news_symbols=3)
        self.assertEqual(len(res["AAPL"]), 1)
        self.assertEqual(res["AAPL"][0]["headline"], "Apple beats estimates")
        self.assertEqual(res["MSFT"], [])

    def test_fetch_bounded_news_batches_50_symbols_paginates_and_deduplicates(self):
        symbols = [f"T{i}" for i in range(55)]
        start_dt = datetime(2026, 6, 9, 16, 0, tzinfo=ET_TZ)
        end_dt = datetime(2026, 6, 10, 16, 0, tzinfo=ET_TZ)
        dup_article = SimpleNamespace(
            symbols=["T0"],
            headline="T0 contract win",
            summary="Signed agreement.",
            created_at=datetime(2026, 6, 10, 11, 0, tzinfo=ET_TZ),
            source="reuters",
        )
        mock_nc = MagicMock()
        mock_nc.get_news.side_effect = [
            SimpleNamespace(
                data={
                    "news": [
                        dup_article,
                        SimpleNamespace(
                            symbols=[],
                            headline="Macro note with no ticker",
                            summary="Skipped.",
                            created_at=datetime(2026, 6, 10, 12, 0, tzinfo=ET_TZ),
                            source="benzinga",
                        ),
                        SimpleNamespace(
                            symbols=["T1"],
                            headline="Before window",
                            summary="Too early.",
                            created_at=datetime(2026, 6, 9, 15, 59, tzinfo=ET_TZ),
                            source="benzinga",
                        ),
                    ]
                },
                next_page_token="page2",
            ),
            SimpleNamespace(
                data={
                    "news": [
                        dup_article,
                        SimpleNamespace(
                            symbols=["T2", "T3", "T4"],
                            headline="Sector peers partner",
                            summary="Joint venture.",
                            created_at=datetime(2026, 6, 10, 14, 0, tzinfo=ET_TZ),
                            source="ap",
                        ),
                    ]
                },
                # Repeating token must terminate without infinite loop
                next_page_token="page2",
            ),
            SimpleNamespace(
                data={
                    "news": [
                        SimpleNamespace(
                            symbols=["T54"],
                            headline="T54 raises guidance",
                            summary="Raised FY outlook.",
                            created_at=datetime(2026, 6, 10, 16, 0, tzinfo=ET_TZ),
                            source="prnewswire",
                        ),
                    ]
                },
                next_page_token=None,
            ),
        ]

        res = fetch_bounded_news(mock_nc, symbols, start_dt, end_dt, max_news_symbols=3)
        self.assertEqual(mock_nc.get_news.call_count, 3)
        for call in mock_nc.get_news.call_args_list:
            self.assertIsNone(call.args[0].limit)
        self.assertEqual(len(mock_nc.get_news.call_args_list[0].args[0].symbols.split(",")), 50)
        self.assertEqual(mock_nc.get_news.call_args_list[1].args[0].page_token, "page2")
        self.assertEqual(len(mock_nc.get_news.call_args_list[2].args[0].symbols.split(",")), 5)
        self.assertEqual(len(res["T0"]), 1)
        self.assertEqual(res["T1"], [])
        self.assertEqual(len(res["T2"]), 1)
        self.assertEqual(len(res["T3"]), 1)
        self.assertEqual(len(res["T4"]), 1)
        self.assertEqual(len(res["T54"]), 1)

    def test_fetch_bounded_news_rejects_invalid_bounds(self):
        start_dt = datetime(2026, 6, 10, 16, 0, tzinfo=ET_TZ)
        end_dt = datetime(2026, 6, 9, 16, 0, tzinfo=ET_TZ)
        mock_nc = MagicMock()
        with self.assertRaises(ValueError):
            fetch_bounded_news(mock_nc, ["AAPL"], start_dt, end_dt, max_news_symbols=3)
        with self.assertRaises(ValueError):
            fetch_bounded_news(mock_nc, ["AAPL"], end_dt, start_dt, max_news_symbols=0)

    def test_rank_daily_candidates_orders_by_abn_return_times_rvol_and_excludes_held(self):
        days = [d.date() for d in pd.bdate_range("2026-05-01", periods=22)]
        day_d = days[-1]
        spy_df = _make_daily_df(days, [100.0] * 22)
        # AAA: +5% on day_d, 2x vol -> score 0.05 * 2 = 0.10
        aaa_closes = [100.0] * 21 + [105.0]
        aaa_vols = [1_000_000.0] * 21 + [2_000_000.0]
        # BBB: +2% on day_d, 1x vol -> score 0.02 * 1 = 0.02
        bbb_closes = [100.0] * 21 + [102.0]
        bbb_vols = [1_000_000.0] * 22
        # CCC: +10% on day_d, 3x vol -> excluded because already held
        ccc_closes = [100.0] * 21 + [110.0]
        ccc_vols = [1_000_000.0] * 21 + [3_000_000.0]

        bars = {
            "AAA": _make_daily_df(days, aaa_closes, aaa_vols),
            "BBB": _make_daily_df(days, bbb_closes, bbb_vols),
            "CCC": _make_daily_df(days, ccc_closes, ccc_vols),
        }
        news = {"AAA": [{"headline": "h1"}], "BBB": [{"headline": "h2"}], "CCC": [{"headline": "h3"}]}
        ranked = rank_daily_candidates(day_d, bars, spy_df, news, held_symbols={"CCC"}, max_candidates_per_day=1)
        self.assertEqual(ranked, ["AAA"])

    def test_rank_daily_candidates_tie_breaks_clamps_rvol_and_ignores_future_bars(self):
        days = [d.date() for d in pd.bdate_range("2026-05-01", periods=23)]
        day_d = days[21]
        # SPY moves +1% on day_d, huge move on future day days[22] must be ignored
        spy_df = _make_daily_df(days, [100.0] * 21 + [101.0, 200.0])
        # ZZZ and AAA tie identically: +2% vs +1% SPY -> 0.01 abn return, 100x vol clamped to 20x -> 0.20
        # AAA must win tie alphabetically
        tie_closes = [100.0] * 21 + [102.0, 50.0]
        tie_vols = [1_000_000.0] * 21 + [100_000_000.0, 1_000_000.0]
        # LOW: +10% vs +1% SPY -> 0.09 abn return, 0.01x vol clamped to 0.1x -> 0.009
        low_closes = [100.0] * 21 + [110.0, 110.0]
        low_vols = [1_000_000.0] * 21 + [10_000.0, 1_000_000.0]
        # NONEWS: huge move but empty news -> excluded
        nonews_closes = [100.0] * 21 + [150.0, 150.0]
        nonews_vols = [1_000_000.0] * 21 + [5_000_000.0, 1_000_000.0]
        # STALE: missing bar on day_d -> excluded
        stale_df = _make_daily_df(days[:21], [100.0] * 21)

        bars = {
            "ZZZ": _make_daily_df(days, tie_closes, tie_vols),
            "AAA": _make_daily_df(days, tie_closes, tie_vols),
            "LOW": _make_daily_df(days, low_closes, low_vols),
            "NONEWS": _make_daily_df(days, nonews_closes, nonews_vols),
            "STALE": stale_df,
        }
        news = {
            "ZZZ": [{"headline": "h1"}],
            "AAA": [{"headline": "h2"}],
            "LOW": [{"headline": "h3"}],
            "NONEWS": [],
            "STALE": [{"headline": "h4"}],
        }
        ranked = rank_daily_candidates(day_d, bars, spy_df, news, held_symbols=set(), max_candidates_per_day=10)
        self.assertEqual(ranked, ["AAA", "ZZZ", "LOW"])

    def test_simulate_spy_benchmarks_computes_buy_hold_and_ma20_with_fees(self):
        days = [d.date() for d in pd.bdate_range("2026-05-01", periods=25)]
        closes = [100.0] * 21 + [105.0, 110.0, 108.0, 112.0]
        spy_df = _make_daily_df(days, closes)
        # Ensure clean open prices = previous close for deterministic check
        spy_df["open"] = [100.0] * 22 + [105.0, 110.0, 108.0]
        eval_days = days[20:]  # 5 days: D0..D4
        res = simulate_spy_benchmarks(spy_df, eval_days, starting_equity=100_000.0, fee_bps=10.0)
        self.assertIn("buy_and_hold", res)
        self.assertIn("ma20", res)
        self.assertGreater(res["buy_and_hold"]["total_return_pct"], 0.0)
        self.assertGreater(res["buy_and_hold"]["total_fees"], 0.0)
        self.assertGreaterEqual(res["ma20"]["total_trades"], 1)

    def test_simulate_spy_benchmarks_exact_math_ma20_exit_and_edge_cases(self):
        days = [d.date() for d in pd.bdate_range("2026-05-01", periods=25)]
        closes = [100.0] * 21 + [105.0, 95.0, 94.0, 96.0]
        spy_df = _make_daily_df(days, closes)
        spy_df["open"] = [100.0] * 22 + [105.0, 95.0, 94.0]
        eval_days = days[20:]
        res = simulate_spy_benchmarks(spy_df, eval_days, starting_equity=100_000.0, fee_bps=10.0)

        # Buy-and-Hold: buy at day 21 open (100.0), settle at day 24 close (96.0)
        # shares = floor(100000 / (100 * 1.001)) = 999
        # cash after buy = 100000 - 99900 - 99.90 = 0.10
        # settle at 96.0: proceeds = 95904, fee = 95.904, end = 95808.196
        bh = res["buy_and_hold"]
        expected_bh_fees = 99.90 + 95.904
        expected_bh_end = 0.10 + 95_904.0 - 95.904
        self.assertEqual(bh["total_trades"], 1)
        self.assertEqual(bh["exposed_days"], 4)
        expected_bh_avg_exposure = (
            (
                0.0
                + 104_895.0 / 104_895.10
                + 94_905.0 / 94_905.10
                + 93_906.0 / 93_906.10
                + 95_904.0 / 95_904.10
            )
            / 5.0
        ) * 100.0
        self.assertTrue(math.isclose(bh["avg_capital_exposure_pct"], expected_bh_avg_exposure, abs_tol=1e-6))
        self.assertEqual(bh["equity_curve"][-1]["invested"], 0.0)
        self.assertEqual(bh["equity_curve"][-1]["positions"], 0)
        self.assertTrue(math.isclose(bh["total_fees"], expected_bh_fees, abs_tol=1e-6))
        self.assertTrue(math.isclose(bh["ending_equity"], expected_bh_end, abs_tol=1e-6))
        self.assertTrue(math.isclose(bh["total_return_pct"], bh["total_net_return_pct"], abs_tol=1e-9))

        for name in ("buy_and_hold", "ma20"):
            for row in res[name]["equity_curve"]:
                self.assertTrue(
                    math.isclose(row["cash"] + row["invested"], row["equity"], abs_tol=1e-6),
                    msg=f"{name} {row['date']}: cash + invested != equity",
                )
                self.assertGreaterEqual(row["invested"], 0.0)
                self.assertLessEqual(row["invested"], row["equity"] + 1e-6)

        # MA20:
        # day 20 close 100 <= sma 100 -> cash
        # day 21 close 105 > sma 100.25 -> queue buy for day 22 open (105.0)
        # day 22 open buy at 105.0; close 95 <= sma 100.0 -> queue sell for day 23 open (95.0)
        # day 23 open sell at 95.0; close 94 <= sma 99.7 -> stay cash
        # day 24 close 96 -> stay cash
        ma = res["ma20"]
        self.assertEqual(ma["total_trades"], 1)
        self.assertEqual(ma["exposed_days"], 1)
        self.assertLess(ma["ending_equity"], 100_000.0)

        # JSON strictness check (no NaN / Inf)
        json.dumps(res, allow_nan=False)

        # Fewer than 2 eval days stays in cash
        short_res = simulate_spy_benchmarks(spy_df, eval_days[:1], starting_equity=100_000.0, fee_bps=10.0)
        self.assertEqual(short_res["buy_and_hold"]["total_trades"], 0)
        self.assertEqual(short_res["ma20"]["total_trades"], 0)
        self.assertEqual(short_res["buy_and_hold"]["total_return_pct"], 0.0)

        # Extra date with no SPY bar at end still settles on the last available bar
        missing_end_res = simulate_spy_benchmarks(
            spy_df, eval_days + [date(2026, 12, 25)], starting_equity=100_000.0, fee_bps=10.0
        )
        self.assertEqual(missing_end_res["buy_and_hold"]["total_trades"], 1)
        self.assertTrue(math.isclose(missing_end_res["buy_and_hold"]["ending_equity"], expected_bh_end, abs_tol=1e-6))

        with self.assertRaises(ValueError):
            simulate_spy_benchmarks(spy_df, eval_days, starting_equity=0.0, fee_bps=10.0)
        with self.assertRaises(ValueError):
            simulate_spy_benchmarks(spy_df, eval_days, starting_equity=100_000.0, fee_bps=-1.0)
