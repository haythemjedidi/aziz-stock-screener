# tests/fbpa_swing/test_backtest.py
import json
import math
import os
import sys
import tempfile
import unittest
from datetime import date, datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "n8n", "fbpa-swing"))

from alpaca.data.enums import DataFeed

from scripts.backtest import (
    build_arg_parser,
    fetch_bounded_news,
    fetch_daily_bars_batched,
    format_summary,
    get_trading_days,
    main,
    rank_daily_candidates,
    run_backtest,
    simulate_spy_benchmarks,
    validate_args,
)
from scripts.fbpa_engine import PolicyConfig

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

    def test_fetch_daily_bars_splits_crypto_to_utc_bars_and_extends_trading_days(self):
        mock_stock_dc = MagicMock()
        mock_crypto_dc = MagicMock()

        mock_stock_dc.get_stock_bars.return_value = SimpleNamespace(
            data={
                "SPY": [
                    _make_bar(datetime(2026, 6, 5, 4, 0, tzinfo=timezone.utc), 500, 501, 499, 500, 1e6),
                ],
                "AAPL": [
                    _make_bar(datetime(2026, 6, 5, 4, 0, tzinfo=timezone.utc), 200, 202, 199, 201, 1e6),
                ],
            }
        )
        # Crypto daily bars arrive at 00:00:00Z for Sat 2026-06-06 and Sun 2026-06-07.
        # Must remain 2026-06-06 and 2026-06-07 (NOT shifted back by ET conversion).
        mock_crypto_dc.get_crypto_bars.return_value = SimpleNamespace(
            data={
                "BTC/USD": [
                    _make_bar(datetime(2026, 6, 6, 0, 0, tzinfo=timezone.utc), 90000, 91000, 89500, 90500, 12.5),
                    _make_bar(datetime(2026, 6, 7, 0, 0, tzinfo=timezone.utc), 90500, 92000, 90000, 91500, 14.0),
                ]
            }
        )

        bars = fetch_daily_bars_batched(
            mock_stock_dc,
            ["AAPL", "BTC/USD", "SPY"],
            date(2026, 6, 5),
            date(2026, 6, 7),
            DataFeed.SIP,
            crypto_data_client=mock_crypto_dc,
        )
        self.assertEqual(set(bars.keys()), {"AAPL", "BTC/USD", "SPY"})
        self.assertEqual(bars["BTC/USD"]["date"].tolist(), [date(2026, 6, 6), date(2026, 6, 7)])
        stock_req = mock_stock_dc.get_stock_bars.call_args.args[0]
        crypto_req = mock_crypto_dc.get_crypto_bars.call_args.args[0]
        self.assertEqual(stock_req.symbol_or_symbols, ["AAPL", "SPY"])
        self.assertEqual(crypto_req.symbol_or_symbols, ["BTC/USD"])

        days = get_trading_days(
            mock_stock_dc,
            date(2026, 6, 5),
            date(2026, 6, 7),
            DataFeed.SIP,
            symbols=["AAPL", "BTC/USD"],
            crypto_data_client=mock_crypto_dc,
        )
        self.assertEqual(days, [date(2026, 6, 5), date(2026, 6, 6), date(2026, 6, 7)])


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

    def test_rank_daily_candidates_excludes_selloffs_and_negative_excess(self):
        days = [d.date() for d in pd.bdate_range("2026-05-01", periods=22)]
        day_d = days[-1]
        # SPY up +1% on day_d
        spy_df = _make_daily_df(days, [100.0] * 21 + [101.0])
        # CRASH: -15% on 5x vol -> negative excess return, must be excluded
        crash_closes = [100.0] * 21 + [85.0]
        crash_vols = [1_000_000.0] * 21 + [5_000_000.0]
        # FLAT_EXC: +1% matching SPY (r_exc == 0) -> score 0.0, behind GAIN
        flat_closes = [100.0] * 21 + [101.0]
        flat_vols = [1_000_000.0] * 21 + [3_000_000.0]
        # GAIN: +3% vs +1% SPY -> +2% excess * 1x = 0.02
        gain_closes = [100.0] * 21 + [103.0]
        gain_vols = [1_000_000.0] * 22

        bars = {
            "CRASH": _make_daily_df(days, crash_closes, crash_vols),
            "FLAT_EXC": _make_daily_df(days, flat_closes, flat_vols),
            "GAIN": _make_daily_df(days, gain_closes, gain_vols),
        }
        news = {
            "CRASH": [{"headline": "crash news"}],
            "FLAT_EXC": [{"headline": "flat news"}],
            "GAIN": [{"headline": "gain news"}],
        }
        self.assertEqual(
            rank_daily_candidates(day_d, bars, spy_df, news, set(), max_candidates_per_day=10),
            ["GAIN", "FLAT_EXC"],
        )
        # All strictly negative excess returns -> empty list
        del bars["GAIN"], bars["FLAT_EXC"]
        del news["GAIN"], news["FLAT_EXC"]
        self.assertEqual(rank_daily_candidates(day_d, bars, spy_df, news, set(), max_candidates_per_day=10), [])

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

    def test_fetch_bounded_news_maps_crypto_pair_symbology_to_compact_and_back(self):
        start_dt = datetime(2026, 6, 6, 0, 0, tzinfo=timezone.utc)
        end_dt = datetime(2026, 6, 7, 23, 59, 59, tzinfo=timezone.utc)
        mock_nc = MagicMock()
        mock_nc.get_news.return_value = SimpleNamespace(
            data={
                "news": [
                    SimpleNamespace(
                        symbols=["BTCUSD"],
                        headline="Bitcoin ETF inflows accelerate",
                        summary="Spot flows rise over weekend.",
                        created_at=datetime(2026, 6, 7, 18, 0, tzinfo=timezone.utc),
                        source="coindesk",
                    ),
                ]
            },
            next_page_token=None,
        )
        res = fetch_bounded_news(mock_nc, ["AAPL", "BTC/USD"], start_dt, end_dt)
        sent_syms = mock_nc.get_news.call_args.args[0].symbols.split(",")
        self.assertEqual(sent_syms, ["AAPL", "BTCUSD"])
        self.assertEqual(len(res["BTC/USD"]), 1)
        self.assertEqual(res["BTC/USD"][0]["headline"], "Bitcoin ETF inflows accelerate")
        self.assertEqual(res["AAPL"], [])

    def test_rank_daily_candidates_and_spy_benchmark_handle_weekend_crypto_and_365_scale(self):
        # Mon..Sun week (06-01..06-07): SPY only Mon..Fri; BTC/USD trades all 7 days.
        week_all = [date(2026, 6, d) for d in range(1, 8)]
        week_mf = week_all[:5]
        spy_df = _make_daily_df(week_mf, [500.0] * 5)
        aapl_df = _make_daily_df(week_mf, [200.0, 202.0, 204.0, 206.0, 208.0])
        btc_df = _make_daily_df(
            week_all,
            [90000.0, 90000.0, 90000.0, 90000.0, 90000.0, 91000.0, 93730.0],
            [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 25.0],
        )
        sunday = date(2026, 6, 7)
        news = {"AAPL": [{"headline": "AAPL news"}], "BTC/USD": [{"headline": "BTC breakout"}]}
        ranked = rank_daily_candidates(sunday, {"AAPL": aapl_df, "BTC/USD": btc_df}, spy_df, news, set(), 10)
        self.assertEqual(ranked, ["BTC/USD"])

        # Benchmark over 7-day eval_days (including Sat/Sun) preserves full 7-point curve & 365 scaling.
        days_long = [d.date() for d in pd.bdate_range("2026-05-01", periods=21)] + week_mf
        spy_long = _make_daily_df(days_long, [100.0] * 21 + [101.0, 102.0, 103.0, 104.0, 105.0])
        spy_long["open"] = spy_long["close"]
        res_365 = simulate_spy_benchmarks(
            spy_long, week_all, starting_equity=100_000.0, fee_bps=10.0, periods_per_year=365.0
        )
        res_252 = simulate_spy_benchmarks(
            spy_long, week_all, starting_equity=100_000.0, fee_bps=10.0, periods_per_year=252.0
        )
        self.assertEqual(len(res_365["buy_and_hold"]["equity_curve"]), 7)
        self.assertGreater(res_365["buy_and_hold"]["sharpe_ratio"], res_252["buy_and_hold"]["sharpe_ratio"])


def _make_news_client(articles_by_day: dict[date, list[SimpleNamespace]]) -> MagicMock:
    mock_nc = MagicMock()

    def fake_get_news(req):
        start_d = req.start.astimezone(ET_TZ).date()
        end_d = req.end.astimezone(ET_TZ).date()
        matched: list[SimpleNamespace] = []
        for day_key, arts in sorted(articles_by_day.items()):
            if start_d <= day_key <= end_d:
                matched.extend(arts)
        return SimpleNamespace(data={"news": matched}, next_page_token=None)

    mock_nc.get_news.side_effect = fake_get_news
    return mock_nc


class TestPortfolioAndCli(unittest.TestCase):
    def test_validate_args_rejects_invalid_bounds_and_missing_deepseek_key(self):
        parser = build_arg_parser()

        base = ["--check", "spus", "--start", "2026-06-01", "--end", "2026-06-10"]
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "sk-test"}, clear=False):
            # Valid baseline passes
            validate_args(parser.parse_args(base))

            # start > end
            with self.assertRaises(ValueError):
                validate_args(parser.parse_args(["--check", "spus", "--start", "2026-06-10", "--end", "2026-06-01"]))
            # horizon < 1
            with self.assertRaises(ValueError):
                validate_args(parser.parse_args(base + ["--horizon", "0"]))
            # max_positions < 1
            with self.assertRaises(ValueError):
                validate_args(parser.parse_args(base + ["--max-positions", "0"]))
            # fee_bps < 0
            with self.assertRaises(ValueError):
                validate_args(parser.parse_args(base + ["--fee-bps", "-0.5"]))
            # --check + positional TICKERS conflict
            with self.assertRaises(ValueError):
                validate_args(parser.parse_args(base + ["AAPL"]))
            # neither --check nor TICKERS nor --universe-file
            with self.assertRaises(ValueError):
                validate_args(parser.parse_args(["--start", "2026-06-01", "--end", "2026-06-10"]))

        env_no_key = dict(os.environ)
        env_no_key.pop("DEEPSEEK_API_KEY", None)
        with patch.dict(os.environ, env_no_key, clear=True):
            with self.assertRaises(ValueError):
                validate_args(parser.parse_args(base + ["--mode", "fbpa"]))
            with self.assertRaises(ValueError):
                validate_args(parser.parse_args(base + ["--mode", "no-news"]))
            # rules-only does not require DEEPSEEK_API_KEY
            validate_args(parser.parse_args(base + ["--mode", "rules-only"]))

    def test_run_backtest_sells_execute_before_buys_and_anchor_days_held_on_topup(self):
        hist_days = [d.date() for d in pd.bdate_range("2026-05-01", periods=22)]
        eval_days = [d.date() for d in pd.bdate_range("2026-06-01", periods=7)]
        all_days = hist_days + eval_days

        spy_df = _make_daily_df(all_days, [100.0] * len(all_days))
        spy_df["open"] = 100.0

        aaa_closes = [100.0] * len(hist_days) + [105.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
        aaa_opens = [100.0] * len(hist_days) + [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
        aaa_df = _make_daily_df(all_days, aaa_closes)
        aaa_df["open"] = aaa_opens

        bbb_closes = [100.0] * len(hist_days) + [100.0, 100.0, 100.0, 100.0, 106.0, 108.0, 110.0]
        bbb_opens = [100.0] * len(hist_days) + [100.0, 100.0, 100.0, 100.0, 100.0, 106.0, 108.0]
        bbb_df = _make_daily_df(all_days, bbb_closes)
        bbb_df["open"] = bbb_opens

        # AAA gets fresh news on D0; BBB gets fresh news on D4 (same day AAA hits horizon=3)
        mock_nc = _make_news_client(
            {
                eval_days[0]: [
                    SimpleNamespace(
                        symbols=["AAA"],
                        headline="AAA launches major product line",
                        summary="Official release.",
                        created_at=datetime(eval_days[0].year, eval_days[0].month, eval_days[0].day, 12, 0, tzinfo=ET_TZ),
                        source="prnewswire",
                    )
                ],
                eval_days[4]: [
                    SimpleNamespace(
                        symbols=["BBB"],
                        headline="BBB beats annual revenue target",
                        summary="Official filing.",
                        created_at=datetime(eval_days[4].year, eval_days[4].month, eval_days[4].day, 13, 0, tzinfo=ET_TZ),
                        source="reuters",
                    )
                ],
            }
        )

        observed_days_held: list[tuple[date, int]] = []

        def fake_llm(system_prompt, user_payload, model, temperature, api_key):
            payload = json.loads(user_payload)
            as_of = date.fromisoformat(payload["as_of_date"])
            if "News Analyst" in system_prompt:
                return json.dumps({
                    "q_t": 0.70,
                    "source_role": "official_release",
                    "specificity": "hard_numbers_or_filing",
                    "claims": ["Strong catalyst"],
                    "rationale": "Verified",
                })
            if "Market Strategist" in system_prompt:
                return json.dumps({"p_mkt": 0.55, "rationale": "Modest pricing"})
            if "Portfolio Manager" in system_prompt:
                cur_w = float(payload.get("current_weight", 0.0))
                dh = int(payload.get("days_held", 0))
                if cur_w > 0.0:
                    observed_days_held.append((as_of, dh))
                    # On D1 (days_held==0), return high tier to trigger TopUp from 0.8 to 1.0
                    u_val = 0.65 if dh == 0 else 0.62
                else:
                    # Fresh entry: base tier on D0 (0.8), high tier on D4 (1.0)
                    u_val = 0.545 if as_of == eval_days[0] else 0.65
                return json.dumps({"u": u_val, "e_pct": 0.60, "needs_audit": False, "rationale": "Conviction"})
            return json.dumps({"audit_note": "Consistent"})

        cfg = PolicyConfig(horizon=3, max_positions=1, fee_bps=10.0, k_samples=1, lambda_mom=0.0, delta_0=0.0)
        report = run_backtest(
            symbols=["AAA", "BBB"],
            trading_days=eval_days,
            bars_by_symbol={"AAA": aaa_df, "BBB": bbb_df},
            spy_bars=spy_df,
            config=cfg,
            mode="fbpa",
            starting_equity=100_000.0,
            compound=True,
            max_candidates_per_day=5,
            max_news_symbols=3,
            deepseek_api_key="sk-test",
            news_client=mock_nc,
            llm_caller=fake_llm,
        )

        # AAA entered D1 open, TopUp on D2 open kept entry_date=D1 so days_held climbed 0, 1, 2, 3;
        # BBB entered D5 open so its holding clock started cleanly at 0 on D5 close.
        self.assertEqual(
            observed_days_held,
            [(eval_days[1], 0), (eval_days[2], 1), (eval_days[3], 2), (eval_days[4], 3), (eval_days[5], 0)],
        )
        self.assertEqual(report["episodes"]["top_ups_count"], 1)
        self.assertEqual(len(report["trades"]), 2)

        aaa_trade, bbb_trade = report["trades"]
        self.assertEqual(aaa_trade["symbol"], "AAA")
        self.assertEqual(aaa_trade["entry_date"], eval_days[1].isoformat())
        self.assertEqual(aaa_trade["exit_date"], eval_days[5].isoformat())
        self.assertEqual(aaa_trade["exit_reason"], "horizon_limit")
        # D0 close 105 -> planned floor(80000/105)=761, D1 open 100 -> fee 76.10, eq=99923.90
        # D1 TopUp target floor(99923.90/100)=999 -> +238 shares = 999 total
        self.assertEqual(aaa_trade["shares"], 999)

        # BBB entered on D5 open using slot & cash freed by AAA Sell on D5 open, settled at D6 close
        self.assertEqual(bbb_trade["symbol"], "BBB")
        self.assertEqual(bbb_trade["entry_date"], eval_days[5].isoformat())
        self.assertEqual(bbb_trade["exit_date"], eval_days[6].isoformat())
        self.assertEqual(bbb_trade["exit_reason"], "window_end")
        self.assertGreater(bbb_trade["shares"], 0)

        # Final settlement matches _simulate_single_spy_rule
        self.assertEqual(report["equity_curve"][-1]["invested"], 0.0)
        self.assertEqual(report["equity_curve"][-1]["positions"], 0)
        for row in report["equity_curve"]:
            self.assertGreaterEqual(row["cash"], 0.0)
            self.assertTrue(math.isclose(row["cash"] + row["invested"], row["equity"], abs_tol=1e-6))

        total_pnl = sum(t["net_pnl"] for t in report["trades"])
        self.assertTrue(
            math.isclose(
                report["portfolio"]["ending_equity"] - report["portfolio"]["starting_equity"],
                total_pnl,
                abs_tol=1e-6,
            )
        )
        self.assertEqual(report["episodes"]["exit_reasons"]["horizon_limit"], 1)
        self.assertEqual(report["episodes"]["exit_reasons"]["window_end"], 1)
        json.dumps(report, allow_nan=False)

    def test_run_backtest_blocks_topup_when_position_is_underwater(self):
        hist_days = [d.date() for d in pd.bdate_range("2026-05-01", periods=22)]
        eval_days = [d.date() for d in pd.bdate_range("2026-06-01", periods=4)]
        all_days = hist_days + eval_days

        spy_df = _make_daily_df(all_days, [100.0] * len(all_days))
        spy_df["open"] = 100.0
        # Enters D1 open at 110.0, drops to 105.0 on D1 close (still >= 100 hist so r_exc_5d > 0, but underwater vs 110!)
        aaa_closes = [100.0] * len(hist_days) + [105.0, 105.0, 105.0, 105.0]
        aaa_opens = [100.0] * len(hist_days) + [100.0, 110.0, 105.0, 105.0]
        aaa_df = _make_daily_df(all_days, aaa_closes)
        aaa_df["open"] = aaa_opens

        mock_nc = _make_news_client(
            {
                eval_days[0]: [
                    SimpleNamespace(
                        symbols=["AAA"],
                        headline="AAA launches new line",
                        summary="Official release.",
                        created_at=datetime(eval_days[0].year, eval_days[0].month, eval_days[0].day, 12, 0, tzinfo=ET_TZ),
                        source="prnewswire",
                    )
                ],
            }
        )

        def fake_llm(system_prompt, user_payload, model, temperature, api_key):
            payload = json.loads(user_payload)
            if "News Analyst" in system_prompt:
                return json.dumps({
                    "q_t": 0.70,
                    "source_role": "official_release",
                    "specificity": "hard_numbers_or_filing",
                    "claims": ["Strong catalyst"],
                    "rationale": "Verified",
                })
            if "Market Strategist" in system_prompt:
                return json.dumps({"p_mkt": 0.50, "rationale": "Neutral"})
            if "Portfolio Manager" in system_prompt:
                cur_w = float(payload.get("current_weight", 0.0))
                u_val = 0.65 if cur_w > 0.0 else 0.545
                return json.dumps({"u": u_val, "e_pct": 0.60, "needs_audit": False, "rationale": "Conviction"})
            return json.dumps({"audit_note": "Consistent"})

        cfg = PolicyConfig(horizon=5, max_positions=1, fee_bps=10.0, k_samples=1, lambda_mom=0.0, delta_0=0.0)
        report = run_backtest(
            symbols=["AAA"],
            trading_days=eval_days,
            bars_by_symbol={"AAA": aaa_df},
            spy_bars=spy_df,
            config=cfg,
            mode="fbpa",
            starting_equity=100_000.0,
            compound=True,
            deepseek_api_key="sk-test",
            news_client=mock_nc,
            llm_caller=fake_llm,
        )
        self.assertEqual(report["episodes"]["top_ups_count"], 0)
        self.assertEqual(len(report["trades"]), 1)
        self.assertEqual(report["trades"][0]["shares"], 761)

    def test_run_backtest_gap_up_clamps_shares_without_negative_cash(self):
        hist_days = [d.date() for d in pd.bdate_range("2026-05-01", periods=22)]
        eval_days = [d.date() for d in pd.bdate_range("2026-06-01", periods=3)]
        all_days = hist_days + eval_days

        spy_df = _make_daily_df(all_days, [100.0] * len(all_days))
        spy_df["open"] = 100.0

        # Both close at 100.0 on D0, then gap up +30% to 130.0 on D1 open
        # AAA moves +5% on D0 (ranked 0), BBB moves +2% on D0 (ranked 1)
        # Keep D0 close = 100.0 by setting prior close slightly lower
        aaa_closes = [95.0] * len(hist_days) + [100.0, 130.0, 130.0]
        aaa_opens = [95.0] * len(hist_days) + [95.0, 130.0, 130.0]
        aaa_df = _make_daily_df(all_days, aaa_closes)
        aaa_df["open"] = aaa_opens

        bbb_closes = [98.0] * len(hist_days) + [100.0, 130.0, 130.0]
        bbb_opens = [98.0] * len(hist_days) + [98.0, 130.0, 130.0]
        bbb_df = _make_daily_df(all_days, bbb_closes)
        bbb_df["open"] = bbb_opens

        mock_nc = _make_news_client(
            {
                eval_days[0]: [
                    SimpleNamespace(
                        symbols=["AAA"],
                        headline="AAA announces blowout guidance",
                        summary="Raised outlook.",
                        created_at=datetime(eval_days[0].year, eval_days[0].month, eval_days[0].day, 12, 0, tzinfo=ET_TZ),
                        source="prnewswire",
                    ),
                    SimpleNamespace(
                        symbols=["BBB"],
                        headline="BBB signs multiyear enterprise deal",
                        summary="New revenue.",
                        created_at=datetime(eval_days[0].year, eval_days[0].month, eval_days[0].day, 12, 30, tzinfo=ET_TZ),
                        source="reuters",
                    ),
                ]
            }
        )

        def always_buy_llm(system_prompt, user_payload, model, temperature, api_key):
            if "News Analyst" in system_prompt:
                return json.dumps({
                    "q_t": 0.70,
                    "source_role": "official_release",
                    "specificity": "hard_numbers_or_filing",
                    "claims": ["Strong"],
                    "rationale": "Solid",
                })
            if "Market Strategist" in system_prompt:
                return json.dumps({"p_mkt": 0.50, "rationale": "Not priced in"})
            if "Portfolio Manager" in system_prompt:
                return json.dumps({"u": 0.65, "e_pct": 0.80, "needs_audit": False, "rationale": "Buy"})
            return json.dumps({"audit_note": "ok"})

        cfg = PolicyConfig(horizon=5, max_positions=2, fee_bps=10.0, k_samples=1, lambda_mom=0.0, delta_0=0.0)
        report = run_backtest(
            symbols=["AAA", "BBB"],
            trading_days=eval_days,
            bars_by_symbol={"AAA": aaa_df, "BBB": bbb_df},
            spy_bars=spy_df,
            config=cfg,
            mode="fbpa",
            starting_equity=100_000.0,
            deepseek_api_key="sk-test",
            news_client=mock_nc,
            llm_caller=always_buy_llm,
        )

        trades_by_sym = {t["symbol"]: t for t in report["trades"]}
        # Planned: 500 shares each at D0 close 100.0
        # D1 open 130.0: AAA takes 500 * 130 * 1.001 = 65_065.0; remaining cash = 34_935.0
        # BBB clamps to floor(34_935.0 / (130 * 1.001)) = 268 shares
        self.assertEqual(trades_by_sym["AAA"]["shares"], 500)
        self.assertEqual(trades_by_sym["BBB"]["shares"], 268)
        for row in report["equity_curve"]:
            self.assertGreaterEqual(row["cash"], 0.0)
            self.assertTrue(math.isclose(row["cash"] + row["invested"], row["equity"], abs_tol=1e-6))

    def test_run_backtest_zero_trades_produces_valid_json_and_csv(self):
        hist_days = [d.date() for d in pd.bdate_range("2026-05-01", periods=22)]
        eval_days = [d.date() for d in pd.bdate_range("2026-06-01", periods=3)]
        all_days = hist_days + eval_days

        spy_df = _make_daily_df(all_days, [100.0] * len(all_days))
        spy_df["open"] = 100.0
        aaa_df = _make_daily_df(all_days, [50.0] * len(all_days))
        aaa_df["open"] = 50.0

        empty_nc = _make_news_client({})
        report = run_backtest(
            symbols=["AAA"],
            trading_days=eval_days,
            bars_by_symbol={"AAA": aaa_df},
            spy_bars=spy_df,
            config=PolicyConfig(),
            mode="fbpa",
            starting_equity=100_000.0,
            deepseek_api_key="sk-test",
            news_client=empty_nc,
        )

        self.assertEqual(report["portfolio"]["total_return_pct"], 0.0)
        self.assertEqual(report["portfolio"]["total_trades"], 0)
        self.assertEqual(report["episodes"]["coverage_pct"], 0.0)
        self.assertEqual(report["trades"], [])
        self.assertEqual(report["equity_curve"][-1]["equity"], 100_000.0)
        strict_json = json.dumps(report, allow_nan=False)
        self.assertIn('"total_trades": 0', strict_json)

        # Summary formatting must succeed without tabulate installed
        with patch.dict(sys.modules, {"tabulate": None}):
            summary = format_summary(report)
        self.assertIn("SPY Buy-and-Hold", summary)
        self.assertIn("SPY 1/20-Day MA", summary)
        self.assertIn("0.00%", summary)

        # End-to-end CLI smoke check in rules-only mode with --csv and --json (mocked Alpaca clients)
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "out.csv")
            fake_spy_bars = {
                "SPY": [
                    _make_bar(datetime(d.year, d.month, d.day, 16, 0, tzinfo=ET_TZ), 100.0, 101.0, 99.0, 100.0, 1e6)
                    for d in all_days
                ]
            }
            fake_dc = MagicMock()
            fake_dc.get_stock_bars.return_value = SimpleNamespace(data=fake_spy_bars)
            fake_tc = MagicMock()
            fake_tc.get_all_assets.return_value = [
                SimpleNamespace(symbol="AAA", tradable=True, status="active", asset_class="us_equity", exchange="NASDAQ")
            ]
            with (
                patch.dict(os.environ, {"ALPACA_API_KEY": "k", "ALPACA_SECRET_KEY": "s"}, clear=False),
                patch("scripts.backtest.TradingClient", return_value=fake_tc),
                patch("scripts.backtest.StockHistoricalDataClient", return_value=fake_dc),
                patch("scripts.backtest.NewsClient", return_value=empty_nc),
                patch("builtins.print") as mock_print,
            ):
                rc = main(
                    [
                        "AAA",
                        "--start",
                        eval_days[0].isoformat(),
                        "--end",
                        eval_days[-1].isoformat(),
                        "--mode",
                        "rules-only",
                        "--csv",
                        csv_path,
                        "--json",
                        "--no-log-file",
                    ]
                )
            self.assertEqual(rc, 0)
            printed = mock_print.call_args.args[0]
            parsed = json.loads(printed)
            json.dumps(parsed, allow_nan=False)
            self.assertEqual(parsed["portfolio"]["total_trades"], 0)
            self.assertTrue(os.path.isfile(csv_path))
            with open(csv_path, encoding="utf-8") as fh:
                lines = [ln.strip() for ln in fh if ln.strip()]
            self.assertEqual(len(lines), 1)
            self.assertIn("entry_date,exit_date,symbol", lines[0])

    def test_main_preserves_spy_bars_when_spy_is_in_universe(self):
        hist_days = [d.date() for d in pd.bdate_range("2026-05-01", periods=22)]
        eval_days = [d.date() for d in pd.bdate_range("2026-06-01", periods=3)]
        all_days = hist_days + eval_days
        fake_bars = {
            "SPY": [
                _make_bar(datetime(d.year, d.month, d.day, 16, 0, tzinfo=ET_TZ), 100.0, 101.0, 99.0, 100.0, 1e6)
                for d in all_days
            ],
            "AAA": [
                _make_bar(datetime(d.year, d.month, d.day, 16, 0, tzinfo=ET_TZ), 50.0, 51.0, 49.0, 50.0, 1e6)
                for d in all_days
            ],
        }
        fake_dc = MagicMock()
        fake_dc.get_stock_bars.return_value = SimpleNamespace(data=fake_bars)
        fake_tc = MagicMock()
        fake_tc.get_all_assets.return_value = [
            SimpleNamespace(symbol="SPY", tradable=True, status="active", asset_class="us_equity", exchange="ARCA"),
            SimpleNamespace(symbol="AAA", tradable=True, status="active", asset_class="us_equity", exchange="NASDAQ"),
        ]
        empty_report = {
            "portfolio": {"total_trades": 0},
            "episodes": {},
            "benchmarks": {},
            "trades": [],
            "equity_curve": [],
        }
        with (
            patch.dict(os.environ, {"ALPACA_API_KEY": "k", "ALPACA_SECRET_KEY": "s"}, clear=False),
            patch("scripts.backtest.TradingClient", return_value=fake_tc),
            patch("scripts.backtest.StockHistoricalDataClient", return_value=fake_dc),
            patch("scripts.backtest.NewsClient", return_value=_make_news_client({})),
            patch("scripts.backtest.run_backtest", return_value=empty_report) as mock_run,
            patch("builtins.print"),
        ):
            rc_with_spy = main(
                ["SPY", "--start", eval_days[0].isoformat(), "--end", eval_days[-1].isoformat(), "--mode", "rules-only", "--json", "--no-log-file"]
            )
            with_spy_kwargs = mock_run.call_args.kwargs
            rc_without_spy = main(
                ["AAA", "--start", eval_days[0].isoformat(), "--end", eval_days[-1].isoformat(), "--mode", "rules-only", "--json", "--no-log-file"]
            )
            without_spy_kwargs = mock_run.call_args.kwargs

        self.assertEqual(rc_with_spy, 0)
        self.assertIn("SPY", with_spy_kwargs["bars_by_symbol"])
        self.assertFalse(with_spy_kwargs["bars_by_symbol"]["SPY"].empty)
        self.assertFalse(with_spy_kwargs["spy_bars"].empty)

        self.assertEqual(rc_without_spy, 0)
        self.assertNotIn("SPY", without_spy_kwargs["bars_by_symbol"])
        self.assertFalse(without_spy_kwargs["spy_bars"].empty)

    def test_validate_args_allows_finbert_without_deepseek_key_and_rejects_empty_model(self):
        parser = build_arg_parser()
        base = ["--check", "spus", "--start", "2026-06-01", "--end", "2026-06-10", "--mode", "finbert"]

        env_no_key = dict(os.environ)
        env_no_key.pop("DEEPSEEK_API_KEY", None)
        with patch.dict(os.environ, env_no_key, clear=True):
            args = parser.parse_args(base)
            validate_args(args)
            self.assertEqual(args.finbert_model, "ProsusAI/finbert")
            self.assertEqual(args.finbert_device, "auto")

            args_custom = parser.parse_args(base + ["--finbert-model", "yiyanghkust/finbert-tone", "--finbert-device", "cpu"])
            validate_args(args_custom)
            self.assertEqual(args_custom.finbert_model, "yiyanghkust/finbert-tone")
            self.assertEqual(args_custom.finbert_device, "cpu")

            with self.assertRaises(ValueError):
                validate_args(parser.parse_args(base + ["--finbert-model", ""]))
            with self.assertRaises(ValueError):
                validate_args(parser.parse_args(base + ["--finbert-model", "   "]))

    def test_run_backtest_finbert_end_to_end_and_fail_fast_scorer_init(self):
        hist_days = [d.date() for d in pd.bdate_range("2026-05-01", periods=22)]
        eval_days = [d.date() for d in pd.bdate_range("2026-06-01", periods=6)]
        all_days = hist_days + eval_days

        spy_df = _make_daily_df(all_days, [100.0] * len(all_days))
        spy_df["open"] = 100.0

        aaa_closes = [100.0] * len(hist_days) + [101.0, 101.0, 101.0, 101.0, 101.0, 101.0]
        aaa_opens = [100.0] * len(hist_days) + [100.0, 101.0, 101.0, 101.0, 101.0, 101.0]
        aaa_vols = [1_000_000.0] * len(hist_days) + [1_500_000.0] + [1_000_000.0] * 5
        aaa_df = _make_daily_df(all_days, aaa_closes, aaa_vols)
        aaa_df["open"] = aaa_opens

        # Positive news strictly on D0; falls outside 72h lookback by D4/D5.
        d0 = eval_days[0]
        mock_nc = _make_news_client(
            {
                d0: [
                    SimpleNamespace(
                        symbols=["AAA"],
                        headline="AAA raises FY2026 revenue guidance by 15%",
                        summary="Official release.",
                        created_at=datetime(d0.year, d0.month, d0.day, 12, 0, tzinfo=ET_TZ),
                        source="prnewswire",
                    )
                ]
            }
        )

        scored_batches: list[list[str]] = []

        def fake_scorer(texts: list[str]) -> list[dict[str, float]]:
            scored_batches.append(list(texts))
            return [{"positive": 0.96, "negative": 0.01, "neutral": 0.03} for _ in texts]

        def fail_llm(*args, **kwargs):
            raise AssertionError("LLM caller must not be invoked in finbert mode.")

        def fail_network(*args, **kwargs):
            raise AssertionError("Network call must not happen in finbert mode.")

        cfg = PolicyConfig(horizon=5, max_positions=2, fee_bps=10.0)
        with (
            patch("scripts.fbpa_engine.urllib.request.urlopen", side_effect=fail_network),
            patch("scripts.backtest.load_finbert_scorer", side_effect=AssertionError("Should not load scorer when injected.")),
        ):
            report = run_backtest(
                symbols=["AAA"],
                trading_days=eval_days,
                bars_by_symbol={"AAA": aaa_df},
                spy_bars=spy_df,
                config=cfg,
                mode="finbert",
                starting_equity=100_000.0,
                deepseek_api_key="",
                news_client=mock_nc,
                llm_caller=fail_llm,
                finbert_scorer=fake_scorer,
            )

        self.assertEqual(report["portfolio"]["mode"], "finbert")
        self.assertEqual(report["portfolio"]["fallback_count"], 0)
        self.assertGreaterEqual(len(scored_batches), 1)
        self.assertEqual(len(report["trades"]), 1)
        trade = report["trades"][0]
        self.assertEqual(trade["symbol"], "AAA")
        self.assertEqual(trade["entry_date"], eval_days[1].isoformat())
        self.assertEqual(trade["exit_date"], eval_days[5].isoformat())
        self.assertEqual(trade["exit_reason"], "window_end")
        self.assertGreater(trade["shares"], 0)
        for row in report["equity_curve"]:
            self.assertGreaterEqual(row["cash"], 0.0)
            self.assertTrue(math.isclose(row["cash"] + row["invested"], row["equity"], abs_tol=1e-6))
        json.dumps(report, allow_nan=False)

        # Fail-fast: when finbert_scorer=None, loader RuntimeError propagates before iterating trading days.
        failing_nc = MagicMock()
        with patch(
            "scripts.backtest.load_finbert_scorer",
            side_effect=RuntimeError("transformers missing"),
        ) as mock_loader:
            with self.assertRaisesRegex(RuntimeError, "transformers missing"):
                run_backtest(
                    symbols=["AAA"],
                    trading_days=eval_days,
                    bars_by_symbol={"AAA": aaa_df},
                    spy_bars=spy_df,
                    config=cfg,
                    mode="finbert",
                    deepseek_api_key="",
                    news_client=failing_nc,
                    finbert_model="custom/finbert",
                    finbert_device="cpu",
                    finbert_scorer=None,
                )
        mock_loader.assert_called_once_with("custom/finbert", "cpu")
        failing_nc.get_news.assert_not_called()

    def test_main_forwards_finbert_flags_to_run_backtest(self):
        hist_days = [d.date() for d in pd.bdate_range("2026-05-01", periods=22)]
        eval_days = [d.date() for d in pd.bdate_range("2026-06-01", periods=3)]
        all_days = hist_days + eval_days
        fake_bars = {
            "SPY": [
                _make_bar(datetime(d.year, d.month, d.day, 16, 0, tzinfo=ET_TZ), 100.0, 101.0, 99.0, 100.0, 1e6)
                for d in all_days
            ],
            "AAA": [
                _make_bar(datetime(d.year, d.month, d.day, 16, 0, tzinfo=ET_TZ), 50.0, 51.0, 49.0, 50.0, 1e6)
                for d in all_days
            ],
        }
        fake_dc = MagicMock()
        fake_dc.get_stock_bars.return_value = SimpleNamespace(data=fake_bars)
        fake_tc = MagicMock()
        fake_tc.get_all_assets.return_value = [
            SimpleNamespace(symbol="AAA", tradable=True, status="active", asset_class="us_equity", exchange="NASDAQ"),
        ]
        empty_report = {
            "portfolio": {"total_trades": 0, "mode": "finbert"},
            "episodes": {},
            "benchmarks": {},
            "trades": [],
            "equity_curve": [],
        }
        env_no_deepseek = dict(os.environ)
        env_no_deepseek.pop("DEEPSEEK_API_KEY", None)
        env_no_deepseek.update({"ALPACA_API_KEY": "k", "ALPACA_SECRET_KEY": "s"})
        with (
            patch.dict(os.environ, env_no_deepseek, clear=True),
            patch("scripts.backtest.TradingClient", return_value=fake_tc),
            patch("scripts.backtest.StockHistoricalDataClient", return_value=fake_dc),
            patch("scripts.backtest.NewsClient", return_value=_make_news_client({})),
            patch("scripts.backtest.run_backtest", return_value=empty_report) as mock_run,
            patch("builtins.print"),
        ):
            rc = main(
                [
                    "AAA",
                    "--start",
                    eval_days[0].isoformat(),
                    "--end",
                    eval_days[-1].isoformat(),
                    "--mode",
                    "finbert",
                    "--finbert-model",
                    "ProsusAI/finbert",
                    "--finbert-device",
                    "cpu",
                    "--json",
                    "--no-log-file",
                ]
            )
        self.assertEqual(rc, 0)
        kwargs = mock_run.call_args.kwargs
        self.assertEqual(kwargs["mode"], "finbert")
        self.assertEqual(kwargs["finbert_model"], "ProsusAI/finbert")
        self.assertEqual(kwargs["finbert_device"], "cpu")

    def test_fetch_bounded_news_retries_transient_429_errors(self):
        start_dt = datetime(2026, 6, 9, 16, 0, tzinfo=ET_TZ)
        end_dt = datetime(2026, 6, 10, 16, 0, tzinfo=ET_TZ)
        ok_resp = SimpleNamespace(
            data={
                "news": [
                    SimpleNamespace(
                        symbols=["AAPL"],
                        headline="Apple beats estimates",
                        summary="Quarterly results exceeded consensus.",
                        created_at=datetime(2026, 6, 10, 10, 0, tzinfo=ET_TZ),
                        source="reuters",
                    )
                ]
            },
            next_page_token=None,
        )
        transient_nc = MagicMock()
        transient_nc.get_news.side_effect = [
            RuntimeError("HTTP 429 Too Many Requests"),
            TimeoutError("read timed out"),
            ok_resp,
        ]
        with patch("scripts.backtest.time_mod.sleep") as mock_sleep:
            res = fetch_bounded_news(transient_nc, ["AAPL"], start_dt, end_dt, max_news_symbols=3)
        self.assertEqual(transient_nc.get_news.call_count, 3)
        self.assertEqual(mock_sleep.call_count, 2)
        self.assertEqual(len(res["AAPL"]), 1)

        bad_nc = MagicMock()
        bad_nc.get_news.side_effect = ValueError("invalid symbol")
        with patch("scripts.backtest.time_mod.sleep") as mock_sleep:
            with self.assertRaises(ValueError):
                fetch_bounded_news(bad_nc, ["AAPL"], start_dt, end_dt, max_news_symbols=3)
        mock_sleep.assert_not_called()

    def test_run_backtest_prefetches_news_once_caches_headlines_and_emits_info_logs(self):
        import io
        import logging

        hist_days = [d.date() for d in pd.bdate_range("2026-05-01", periods=22)]
        eval_days = [d.date() for d in pd.bdate_range("2026-06-01", periods=5)]
        all_days = hist_days + eval_days

        spy_df = _make_daily_df(all_days, [100.0] * len(all_days))
        spy_df["open"] = 100.0

        aaa_closes = [100.0] * len(hist_days) + [105.0, 105.0, 105.0, 105.0, 105.0]
        aaa_df = _make_daily_df(all_days, aaa_closes)
        aaa_df["open"] = [100.0] * len(all_days)

        bbb_closes = [100.0] * len(hist_days) + [100.0, 100.0, 100.0, 106.0, 106.0]
        bbb_df = _make_daily_df(all_days, bbb_closes)
        bbb_df["open"] = [100.0] * len(all_days)

        d0 = eval_days[0]
        d3 = eval_days[3]
        mock_nc = _make_news_client(
            {
                d0: [
                    SimpleNamespace(
                        symbols=["AAA"],
                        headline="AAA wins multi-year federal cloud contract",
                        summary="Official award.",
                        created_at=datetime(d0.year, d0.month, d0.day, 12, 0, tzinfo=ET_TZ),
                        source="prnewswire",
                    )
                ],
                d3: [
                    SimpleNamespace(
                        symbols=["BBB"],
                        headline="BBB announces future D3 catalyst",
                        summary="Released on D3.",
                        created_at=datetime(d3.year, d3.month, d3.day, 12, 0, tzinfo=ET_TZ),
                        source="reuters",
                    )
                ],
            }
        )

        fact_calls: list[tuple[date, str]] = []
        price_calls: list[tuple[date, str]] = []

        def fake_llm(system_prompt, user_payload, model, temperature, api_key):
            payload = json.loads(user_payload)
            as_of = date.fromisoformat(payload["as_of_date"])
            if "News Analyst" in system_prompt:
                headlines = [item["headline"] for item in payload.get("news_items", [])]
                fact_calls.append((as_of, "|".join(headlines)))
                return json.dumps({
                    "q_t": 0.78,
                    "source_role": "official_release",
                    "specificity": "hard_numbers_or_filing",
                    "claims": ["Contract"],
                    "rationale": "Confirmed",
                })
            if "Market Strategist" in system_prompt:
                price_calls.append((as_of, f"{len(payload.get('price_rows', []))}"))
                return json.dumps({"p_mkt": 0.50, "rationale": "Moderate"})
            return json.dumps({"u": 0.65, "e_pct": 0.80, "needs_audit": False, "rationale": "Buy"})

        stream = io.StringIO()
        test_logger = logging.getLogger("test_fbpa_progress_logs")
        test_logger.handlers.clear()
        test_logger.setLevel(logging.INFO)
        test_logger.propagate = False
        handler = logging.StreamHandler(stream)
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        test_logger.addHandler(handler)

        cfg = PolicyConfig(horizon=5, max_positions=2, fee_bps=10.0, k_samples=1, lambda_mom=0.0, delta_0=0.0)
        run_backtest(
            symbols=["AAA", "BBB"],
            trading_days=eval_days,
            bars_by_symbol={"AAA": aaa_df, "BBB": bbb_df},
            spy_bars=spy_df,
            config=cfg,
            mode="fbpa",
            starting_equity=100_000.0,
            deepseek_api_key="sk-test",
            news_client=mock_nc,
            llm_caller=fake_llm,
            log=test_logger,
        )

        # Single pre-fetch call across entire window (1 batch for 2 symbols), not 4 daily calls
        self.assertEqual(mock_nc.get_news.call_count, 1)
        # AAA D0 news is re-evaluated as held on D1, D2, D3, yet News Analyst only ran once for AAA's headline
        aaa_fact_calls = [c for c in fact_calls if "AAA wins" in c[1]]
        bbb_fact_calls = [c for c in fact_calls if "BBB announces" in c[1]]
        self.assertEqual(len(aaa_fact_calls), 1)
        self.assertEqual(len(bbb_fact_calls), 1)
        # Strictly causal: BBB D3 news was NOT seen before D3
        self.assertEqual(bbb_fact_calls[0][0], d3)
        # Market Strategist still runs each day (D0 + D1 held + D2 held + D3 held + D3 BBB = 5)
        self.assertEqual(len(price_calls), 5)

        log_text = stream.getvalue()
        self.assertIn("[INFO] Pre-fetching Alpaca news", log_text)
        self.assertIn(f"[1/5] {eval_days[0].isoformat()}", log_text)
        self.assertIn(f"[5/5] {eval_days[-1].isoformat()}", log_text)

    def test_validate_args_and_run_backtest_reject_invalid_stop_loss(self):
        parser = build_arg_parser()
        base = ["--check", "spus", "--start", "2026-06-01", "--end", "2026-06-10", "--mode", "rules-only"]
        with self.assertRaises(ValueError):
            validate_args(parser.parse_args(base + ["--stop-loss-pct", "-1.0"]))
        with self.assertRaises(ValueError):
            validate_args(parser.parse_args(base + ["--stop-loss-pct", "100.0"]))
        with self.assertRaises(ValueError):
            validate_args(parser.parse_args(base + ["--stop-loss-pct", "nan"]))
        with self.assertRaises(ValueError):
            validate_args(parser.parse_args(base + ["--trailing-stop"]))
        with self.assertRaises(ValueError):
            validate_args(parser.parse_args(base + ["--stop-atr-mult", "-0.5"]))
        with self.assertRaises(ValueError):
            validate_args(parser.parse_args(base + ["--stop-atr-mult", "nan"]))
        with self.assertRaises(ValueError):
            validate_args(parser.parse_args(base + ["--stop-loss-pct", "5.0", "--stop-atr-mult", "1.5"]))
        validate_args(parser.parse_args(base + ["--stop-atr-mult", "1.5", "--trailing-stop"]))

        hist_days = [d.date() for d in pd.bdate_range("2026-05-01", periods=22)]
        eval_days = [d.date() for d in pd.bdate_range("2026-06-01", periods=3)]
        all_days = hist_days + eval_days
        spy_df = _make_daily_df(all_days, [100.0] * len(all_days))
        with self.assertRaises(ValueError):
            run_backtest(
                symbols=["AAA"],
                trading_days=eval_days,
                bars_by_symbol={"AAA": spy_df},
                spy_bars=spy_df,
                mode="rules-only",
                stop_loss_pct=100.0,
            )
        with self.assertRaises(ValueError):
            run_backtest(
                symbols=["AAA"],
                trading_days=eval_days,
                bars_by_symbol={"AAA": spy_df},
                spy_bars=spy_df,
                mode="rules-only",
                stop_loss_pct=0.0,
                trailing_stop=True,
            )
        with self.assertRaises(ValueError):
            run_backtest(
                symbols=["AAA"],
                trading_days=eval_days,
                bars_by_symbol={"AAA": spy_df},
                spy_bars=spy_df,
                mode="rules-only",
                stop_loss_pct=5.0,
                stop_atr_mult=1.5,
            )

    def test_run_backtest_fixed_stop_loss_intraday_and_open_gap_fill(self):
        hist_days = [d.date() for d in pd.bdate_range("2026-05-01", periods=22)]
        eval_days = [d.date() for d in pd.bdate_range("2026-06-01", periods=5)]
        all_days = hist_days + eval_days

        spy_df = _make_daily_df(all_days, [100.0] * len(all_days))
        spy_df["open"] = 100.0

        # AAA buys at D1 open=100, survives D1 (low=99, close=101), hits intraday low=94 (<95) on D2 while open=99, close=98
        aaa_closes = [100.0] * len(hist_days) + [105.0, 101.0, 98.0, 98.0, 98.0]
        aaa_df = _make_daily_df(all_days, aaa_closes)
        aaa_df["open"] = [100.0] * len(hist_days) + [100.0, 100.0, 99.0, 98.0, 98.0]
        aaa_df["low"] = [99.0] * len(hist_days) + [99.0, 99.0, 94.0, 97.0, 97.0]

        # BBB buys at D1 open=100, gaps down D2 open=90 (<95) -> fills at 90.0 (not 95.0)
        bbb_closes = [100.0] * len(hist_days) + [104.0, 100.0, 92.0, 92.0, 92.0]
        bbb_df = _make_daily_df(all_days, bbb_closes)
        bbb_df["open"] = [100.0] * len(hist_days) + [100.0, 100.0, 90.0, 92.0, 92.0]
        bbb_df["low"] = [99.0] * len(hist_days) + [99.0, 99.0, 89.0, 91.0, 91.0]

        d0 = eval_days[0]
        mock_nc = _make_news_client(
            {
                d0: [
                    SimpleNamespace(
                        symbols=["AAA"],
                        headline="AAA launches enterprise suite",
                        summary="Official release.",
                        created_at=datetime(d0.year, d0.month, d0.day, 12, 0, tzinfo=ET_TZ),
                        source="prnewswire",
                    ),
                    SimpleNamespace(
                        symbols=["BBB"],
                        headline="BBB announces earnings growth",
                        summary="Official release.",
                        created_at=datetime(d0.year, d0.month, d0.day, 12, 30, tzinfo=ET_TZ),
                        source="reuters",
                    ),
                ]
            }
        )

        def buy_llm(system_prompt, user_payload, model, temperature, api_key):
            if "News Analyst" in system_prompt:
                return json.dumps({
                    "q_t": 0.78,
                    "source_role": "official_release",
                    "specificity": "hard_numbers_or_filing",
                    "claims": ["Launch"],
                    "rationale": "Strong",
                })
            if "Market Strategist" in system_prompt:
                return json.dumps({"p_mkt": 0.50, "rationale": "Fresh"})
            payload = json.loads(user_payload)
            if float(payload.get("current_weight", 0.0)) > 0.0:
                return json.dumps({"u": 0.50, "e_pct": 0.10, "needs_audit": False, "rationale": "Hold"})
            return json.dumps({"u": 0.65, "e_pct": 0.80, "needs_audit": False, "rationale": "Buy"})

        cfg = PolicyConfig(horizon=5, max_positions=2, fee_bps=10.0, k_samples=1, lambda_mom=0.0, delta_0=0.0)
        report = run_backtest(
            symbols=["AAA", "BBB"],
            trading_days=eval_days,
            bars_by_symbol={"AAA": aaa_df, "BBB": bbb_df},
            spy_bars=spy_df,
            config=cfg,
            mode="fbpa",
            starting_equity=100_000.0,
            deepseek_api_key="sk-test",
            news_client=mock_nc,
            llm_caller=buy_llm,
            stop_loss_pct=5.0,
            trailing_stop=False,
        )

        by_sym = {t["symbol"]: t for t in report["trades"]}
        self.assertEqual(by_sym["AAA"]["exit_reason"], "stop_loss")
        self.assertEqual(by_sym["AAA"]["exit_date"], eval_days[2].isoformat())
        self.assertAlmostEqual(by_sym["AAA"]["exit_price"], 95.0, places=6)

        self.assertEqual(by_sym["BBB"]["exit_reason"], "stop_loss")
        self.assertEqual(by_sym["BBB"]["exit_date"], eval_days[2].isoformat())
        self.assertAlmostEqual(by_sym["BBB"]["exit_price"], 90.0, places=6)
        self.assertEqual(report["episodes"]["exit_reasons"]["stop_loss"], 2)

        total_pnl = sum(t["net_pnl"] for t in report["trades"])
        self.assertTrue(
            math.isclose(
                report["portfolio"]["ending_equity"] - report["portfolio"]["starting_equity"],
                total_pnl,
                abs_tol=1e-6,
            )
        )

    def test_run_backtest_trailing_stop_moves_up_with_peak_close(self):
        hist_days = [d.date() for d in pd.bdate_range("2026-05-01", periods=22)]
        eval_days = [d.date() for d in pd.bdate_range("2026-06-01", periods=4)]
        all_days = hist_days + eval_days

        spy_df = _make_daily_df(all_days, [100.0] * len(all_days))
        spy_df["open"] = 100.0

        # AAA buys D1 open=100, rallies to D1 close=120 -> 5% trailing stop becomes 114.0
        # On D2 open=119, low=113 (hits 114 trailing stop, NOT 95 fixed stop), close=116
        aaa_closes = [100.0] * len(hist_days) + [105.0, 120.0, 116.0, 118.0]
        aaa_df = _make_daily_df(all_days, aaa_closes)
        aaa_df["open"] = [100.0] * len(hist_days) + [100.0, 100.0, 119.0, 116.0]
        aaa_df["high"] = [101.0] * len(hist_days) + [105.0, 120.0, 120.0, 118.0]
        aaa_df["low"] = [99.0] * len(hist_days) + [99.0, 100.0, 113.0, 115.0]

        d0 = eval_days[0]
        mock_nc = _make_news_client(
            {
                d0: [
                    SimpleNamespace(
                        symbols=["AAA"],
                        headline="AAA launches flagship product",
                        summary="Official release.",
                        created_at=datetime(d0.year, d0.month, d0.day, 12, 0, tzinfo=ET_TZ),
                        source="prnewswire",
                    )
                ]
            }
        )

        def hold_llm(system_prompt, user_payload, model, temperature, api_key):
            if "News Analyst" in system_prompt:
                return json.dumps({
                    "q_t": 0.78,
                    "source_role": "official_release",
                    "specificity": "hard_numbers_or_filing",
                    "claims": ["Launch"],
                    "rationale": "Strong",
                })
            if "Market Strategist" in system_prompt:
                return json.dumps({"p_mkt": 0.50, "rationale": "Fresh"})
            return json.dumps({"u": 0.65, "e_pct": 0.80, "needs_audit": False, "rationale": "Hold"})

        cfg = PolicyConfig(horizon=5, max_positions=1, fee_bps=10.0, k_samples=1, lambda_mom=0.0, delta_0=0.0)
        trailing_report = run_backtest(
            symbols=["AAA"],
            trading_days=eval_days,
            bars_by_symbol={"AAA": aaa_df},
            spy_bars=spy_df,
            config=cfg,
            mode="fbpa",
            starting_equity=100_000.0,
            deepseek_api_key="sk-test",
            news_client=mock_nc,
            llm_caller=hold_llm,
            stop_loss_pct=5.0,
            trailing_stop=True,
        )
        self.assertEqual(len(trailing_report["trades"]), 1)
        tr = trailing_report["trades"][0]
        self.assertEqual(tr["exit_reason"], "stop_loss")
        self.assertEqual(tr["exit_date"], eval_days[2].isoformat())
        self.assertAlmostEqual(tr["exit_price"], 114.0, places=6)
        self.assertGreater(tr["net_pnl"], 0.0)

        # Control: fixed stop=5% stays open past D2 and exits at window_end on D3 close=118
        fixed_report = run_backtest(
            symbols=["AAA"],
            trading_days=eval_days,
            bars_by_symbol={"AAA": aaa_df},
            spy_bars=spy_df,
            config=cfg,
            mode="fbpa",
            starting_equity=100_000.0,
            deepseek_api_key="sk-test",
            news_client=mock_nc,
            llm_caller=hold_llm,
            stop_loss_pct=5.0,
            trailing_stop=False,
        )
        self.assertEqual(fixed_report["trades"][0]["exit_reason"], "window_end")
        self.assertAlmostEqual(fixed_report["trades"][0]["exit_price"], 118.0, places=6)

    def test_main_forwards_stop_loss_flags_to_run_backtest(self):
        hist_days = [d.date() for d in pd.bdate_range("2026-05-01", periods=22)]
        eval_days = [d.date() for d in pd.bdate_range("2026-06-01", periods=3)]
        all_days = hist_days + eval_days
        fake_bars = {
            "SPY": [
                _make_bar(datetime(d.year, d.month, d.day, 16, 0, tzinfo=ET_TZ), 100.0, 101.0, 99.0, 100.0, 1e6)
                for d in all_days
            ],
            "AAA": [
                _make_bar(datetime(d.year, d.month, d.day, 16, 0, tzinfo=ET_TZ), 50.0, 51.0, 49.0, 50.0, 1e6)
                for d in all_days
            ],
        }
        fake_dc = MagicMock()
        fake_dc.get_stock_bars.return_value = SimpleNamespace(data=fake_bars)
        fake_tc = MagicMock()
        fake_tc.get_all_assets.return_value = [
            SimpleNamespace(symbol="AAA", tradable=True, status="active", asset_class="us_equity", exchange="NASDAQ"),
        ]
        empty_report = {
            "portfolio": {"total_trades": 0, "mode": "rules-only"},
            "episodes": {},
            "benchmarks": {},
            "trades": [],
            "equity_curve": [],
        }
        with (
            patch.dict(os.environ, {"ALPACA_API_KEY": "k", "ALPACA_SECRET_KEY": "s"}, clear=False),
            patch("scripts.backtest.TradingClient", return_value=fake_tc),
            patch("scripts.backtest.StockHistoricalDataClient", return_value=fake_dc),
            patch("scripts.backtest.NewsClient", return_value=_make_news_client({})),
            patch("scripts.backtest.run_backtest", return_value=empty_report) as mock_run,
            patch("builtins.print"),
        ):
            rc = main(
                [
                    "AAA",
                    "--start",
                    eval_days[0].isoformat(),
                    "--end",
                    eval_days[-1].isoformat(),
                    "--mode",
                    "rules-only",
                    "--stop-loss-pct",
                    "5.0",
                    "--trailing-stop",
                    "--json",
                    "--no-log-file",
                ]
            )
        self.assertEqual(rc, 0)
        kwargs = mock_run.call_args.kwargs
        self.assertEqual(kwargs["stop_loss_pct"], 5.0)
        self.assertEqual(kwargs["stop_atr_mult"], 0.0)
        self.assertTrue(kwargs["trailing_stop"])

        with (
            patch.dict(os.environ, {"ALPACA_API_KEY": "k", "ALPACA_SECRET_KEY": "s"}, clear=False),
            patch("scripts.backtest.TradingClient", return_value=fake_tc),
            patch("scripts.backtest.StockHistoricalDataClient", return_value=fake_dc),
            patch("scripts.backtest.NewsClient", return_value=_make_news_client({})),
            patch("scripts.backtest.run_backtest", return_value=empty_report) as mock_run2,
            patch("builtins.print"),
        ):
            rc2 = main(
                [
                    "AAA",
                    "--start",
                    eval_days[0].isoformat(),
                    "--end",
                    eval_days[-1].isoformat(),
                    "--mode",
                    "rules-only",
                    "--stop-atr-mult",
                    "1.5",
                    "--trailing-stop",
                    "--json",
                    "--no-log-file",
                ]
            )
        self.assertEqual(rc2, 0)
        kwargs2 = mock_run2.call_args.kwargs
        self.assertEqual(kwargs2["stop_loss_pct"], 0.0)
        self.assertEqual(kwargs2["stop_atr_mult"], 1.5)
        self.assertTrue(kwargs2["trailing_stop"])

    def test_run_backtest_atr_stop_loss_fixed_at_entry_and_trailing(self):
        hist_days = [d.date() for d in pd.bdate_range("2026-05-01", periods=22)]
        eval_days = [d.date() for d in pd.bdate_range("2026-06-01", periods=4)]
        all_days = hist_days + eval_days

        spy_df = _make_daily_df(all_days, [100.0] * len(all_days))
        spy_df["open"] = 100.0

        # Build exact prior ATR14 = 2.0 before D1 opens (every prior bar has close=100, high=101, low=99 -> TR=2.0).
        # On D0: close=100 -> prior TR=2.0 remains exact; on D1 (entry day): open=100, high=110, low=100, close=110 (big spike, TR=10).
        # Entry-locked ATR14 (1.5x * 2.0 = 3.0) stops fixed at 97.0, NOT recalibrated to D1's spike.
        # On D2: open=109, low=106, close=108. With trailing_stop=True: ref=110 -> stop=107 -> exits at 107.0!
        aaa_df = _make_daily_df(all_days, [100.0] * len(hist_days) + [100.0, 110.0, 108.0, 108.0])
        aaa_df["open"] = [100.0] * len(hist_days) + [100.0, 100.0, 109.0, 108.0]
        aaa_df["high"] = [101.0] * len(hist_days) + [101.0, 110.0, 110.0, 109.0]
        aaa_df["low"] = [99.0] * len(hist_days) + [99.0, 100.0, 106.0, 96.0]
        # Make AAA move vs SPY on D0 via 1-day return? Use 102.0 on D0 close (high=102, low=100 -> TR=2.0 exact!)
        aaa_df.loc[len(hist_days), "close"] = 102.0
        aaa_df.loc[len(hist_days), "high"] = 102.0
        aaa_df.loc[len(hist_days), "low"] = 100.0

        d0 = eval_days[0]
        mock_nc = _make_news_client(
            {
                d0: [
                    SimpleNamespace(
                        symbols=["AAA"],
                        headline="AAA wins multiyear contract",
                        summary="Official release.",
                        created_at=datetime(d0.year, d0.month, d0.day, 12, 0, tzinfo=ET_TZ),
                        source="prnewswire",
                    )
                ]
            }
        )

        def hold_llm(system_prompt, user_payload, model, temperature, api_key):
            if "News Analyst" in system_prompt:
                return json.dumps({
                    "q_t": 0.78,
                    "source_role": "official_release",
                    "specificity": "hard_numbers_or_filing",
                    "claims": ["Contract"],
                    "rationale": "Strong",
                })
            if "Market Strategist" in system_prompt:
                return json.dumps({"p_mkt": 0.50, "rationale": "Fresh"})
            payload = json.loads(user_payload)
            if float(payload.get("current_weight", 0.0)) > 0.0:
                return json.dumps({"u": 0.50, "e_pct": 0.10, "needs_audit": False, "rationale": "Hold"})
            return json.dumps({"u": 0.65, "e_pct": 0.80, "needs_audit": False, "rationale": "Buy"})

        cfg = PolicyConfig(horizon=5, max_positions=1, fee_bps=10.0, k_samples=1, lambda_mom=0.0, delta_0=0.0)
        fixed_atr_report = run_backtest(
            symbols=["AAA"],
            trading_days=eval_days,
            bars_by_symbol={"AAA": aaa_df},
            spy_bars=spy_df,
            config=cfg,
            mode="fbpa",
            starting_equity=100_000.0,
            deepseek_api_key="sk-test",
            news_client=mock_nc,
            llm_caller=hold_llm,
            stop_atr_mult=1.5,
            trailing_stop=False,
        )
        # Fixed entry ATR14=2.0 -> stop_px = 100 - 1.5*2.0 = 97.0; survives D2 (low=106), hits D3 low=96 -> exits at 97.0!
        tr_fixed = fixed_atr_report["trades"][0]
        self.assertEqual(tr_fixed["exit_reason"], "stop_loss")
        self.assertEqual(tr_fixed["exit_date"], eval_days[3].isoformat())
        self.assertAlmostEqual(tr_fixed["exit_price"], 97.0, places=6)

        trailing_atr_report = run_backtest(
            symbols=["AAA"],
            trading_days=eval_days,
            bars_by_symbol={"AAA": aaa_df},
            spy_bars=spy_df,
            config=cfg,
            mode="fbpa",
            starting_equity=100_000.0,
            deepseek_api_key="sk-test",
            news_client=mock_nc,
            llm_caller=hold_llm,
            stop_atr_mult=1.5,
            trailing_stop=True,
        )
        # Trailing entry ATR14=2.0 with D1 peak_close=110 -> stop_px = 110 - 3.0 = 107.0; hits D2 low=106 -> exits at 107.0!
        tr_trail = trailing_atr_report["trades"][0]
        self.assertEqual(tr_trail["exit_reason"], "stop_loss")
        self.assertEqual(tr_trail["exit_date"], eval_days[2].isoformat())
        self.assertAlmostEqual(tr_trail["exit_price"], 107.0, places=6)
        self.assertGreater(tr_trail["net_pnl"], 0.0)

    def test_run_backtest_and_cli_hybrid_mode_without_deepseek_key(self):
        hist_days = list(pd.bdate_range("2026-05-01", periods=21).date)
        eval_days = list(pd.bdate_range("2026-06-01", periods=4).date)
        all_days = hist_days + eval_days
        spy_df = _make_daily_df(all_days, [100.0] * len(all_days))
        aaa_df = _make_daily_df(all_days, [100.0] * len(hist_days) + [104.0, 106.0, 108.0, 109.0])
        d0 = eval_days[0]
        mock_nc = _make_news_client(
            {
                d0: [
                    SimpleNamespace(
                        symbols=["AAA"],
                        headline="AAA raises guidance by $100M",
                        summary="Official release.",
                        created_at=datetime(d0.year, d0.month, d0.day, 12, 0, tzinfo=ET_TZ),
                        source="prnewswire",
                    )
                ]
            }
        )

        # Fail-fast validation: rejects empty --hf-llm-model and empty finbert segment without DEEPSEEK_API_KEY
        args_bad_hf = build_arg_parser().parse_args(
            ["AAA", "--start", "2026-06-01", "--end", "2026-06-04", "--mode", "hybrid", "--hf-llm-model", "   "]
        )
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                validate_args(args_bad_hf)

        args_bad_fb = build_arg_parser().parse_args(
            ["AAA", "--start", "2026-06-01", "--end", "2026-06-04", "--mode", "hybrid", "--finbert-model", "ProsusAI/finbert,"]
        )
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                validate_args(args_bad_fb)

        args_ok = build_arg_parser().parse_args(
            [
                "AAA",
                "--start",
                "2026-06-01",
                "--end",
                "2026-06-04",
                "--mode",
                "hybrid",
                "--hf-llm-model",
                "Qwen/Qwen2.5-3B-Instruct",
                "--hf-llm-device",
                "cpu",
            ]
        )
        with patch.dict(os.environ, {}, clear=True):
            validate_args(args_ok)

        seen_hf_calls: list[tuple[str, str]] = []

        def fake_hf_caller(system_prompt, user_payload, model, temperature, api_key):
            seen_hf_calls.append((system_prompt, model))
            if "Market Strategist" in system_prompt:
                self.assertNotIn("raises guidance", user_payload)
                return json.dumps({"p_mkt": 0.40, "rationale": "Unpriced"})
            return json.dumps({"u": 0.65, "e_pct": 0.75, "needs_audit": False, "rationale": "Buy edge"})

        with patch("scripts.fbpa_engine.call_deepseek_json", side_effect=AssertionError("DeepSeek must not be called")):
            report = run_backtest(
                symbols=["AAA"],
                trading_days=eval_days,
                bars_by_symbol={"AAA": aaa_df},
                spy_bars=spy_df,
                config=PolicyConfig(horizon=5, max_positions=1, fee_bps=10.0, k_samples=1),
                mode="hybrid",
                starting_equity=100_000.0,
                news_client=mock_nc,
                finbert_scorer=lambda texts: [{"positive": 0.90, "negative": 0.05, "neutral": 0.05} for _ in texts],
                hf_llm_caller=fake_hf_caller,
                hf_llm_model="Qwen/Qwen2.5-3B-Instruct",
            )

        self.assertEqual(report["portfolio"]["mode"], "hybrid")
        self.assertGreaterEqual(report["portfolio"]["total_trades"], 1)
        self.assertTrue(seen_hf_calls)
        self.assertTrue(all(model == "Qwen/Qwen2.5-3B-Instruct" for _, model in seen_hf_calls))

        # CLI main() forwards --hf-llm-model and --hf-llm-device without DEEPSEEK_API_KEY
        mock_tc = MagicMock()
        mock_dc = MagicMock()
        mock_nc_cli = MagicMock()
        with (
            patch.dict(os.environ, {"ALPACA_API_KEY": "k", "ALPACA_SECRET_KEY": "s"}, clear=True),
            patch("scripts.backtest.TradingClient", return_value=mock_tc),
            patch("scripts.backtest.StockHistoricalDataClient", return_value=mock_dc),
            patch("scripts.backtest.NewsClient", return_value=mock_nc_cli),
            patch("scripts.backtest.resolve_universe", return_value=["AAA"]),
            patch("scripts.backtest.get_trading_days", return_value=eval_days[:3]),
            patch("scripts.backtest.fetch_daily_bars_batched", return_value={"AAA": aaa_df, "SPY": spy_df}),
            patch("scripts.backtest.run_backtest", return_value=report) as mock_run,
        ):
            rc = main(
                [
                    "AAA",
                    "--start",
                    "2026-06-01",
                    "--end",
                    "2026-06-03",
                    "--mode",
                    "hybrid",
                    "--hf-llm-model",
                    "Qwen/Qwen2.5-3B-Instruct",
                    "--hf-llm-device",
                    "cpu",
                    "--no-log-file",
                    "--quiet",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertEqual(mock_run.call_args.kwargs["mode"], "hybrid")
        self.assertEqual(mock_run.call_args.kwargs["hf_llm_model"], "Qwen/Qwen2.5-3B-Instruct")
        self.assertEqual(mock_run.call_args.kwargs["hf_llm_device"], "cpu")

    def test_run_backtest_mixed_equity_crypto_fractional_weekend_deferral_and_active_bars(self):
        hist_mf = [d.date() for d in pd.bdate_range("2026-05-01", periods=24)]
        eval_all = [date(2026, 6, 4), date(2026, 6, 5), date(2026, 6, 6), date(2026, 6, 7), date(2026, 6, 8)]
        eval_mf = [date(2026, 6, 4), date(2026, 6, 5), date(2026, 6, 8)]
        all_mf = hist_mf + eval_mf
        hist_all = [d.date() for d in pd.date_range("2026-05-01", "2026-06-03")] + eval_all

        spy_df = _make_daily_df(all_mf, [500.0] * len(all_mf))
        spy_df["open"] = 500.0

        aapl_closes = [100.0] * len(hist_mf) + [102.0, 102.0, 105.0]
        aapl_df = _make_daily_df(all_mf, aapl_closes)
        aapl_df["open"] = [100.0] * len(hist_mf) + [100.0, 102.0, 103.0]

        msft_closes = [100.0] * len(hist_mf) + [100.0, 104.0, 106.0]
        msft_df = _make_daily_df(all_mf, msft_closes)
        msft_df["open"] = [100.0] * len(hist_mf) + [100.0, 100.0, 104.0]

        # BTC/USD trades at $90,000 -> requires fractional shares (~0.555 BTC)
        btc_df = _make_daily_df(hist_all, [90_000.0] * (len(hist_all) - 2) + [91_000.0, 92_000.0])
        btc_df["open"] = 90_000.0

        mock_nc = _make_news_client(
            {
                date(2026, 6, 4): [
                    SimpleNamespace(
                        symbols=["AAPL"],
                        headline="AAPL launches product",
                        summary="Official release.",
                        created_at=datetime(2026, 6, 4, 12, 0, tzinfo=ET_TZ),
                        source="reuters",
                    )
                ],
                date(2026, 6, 5): [
                    SimpleNamespace(
                        symbols=["MSFT"],
                        headline="MSFT signs enterprise deal",
                        summary="Official release.",
                        created_at=datetime(2026, 6, 5, 12, 0, tzinfo=ET_TZ),
                        source="reuters",
                    )
                ],
                date(2026, 6, 6): [
                    SimpleNamespace(
                        symbols=["BTCUSD"],
                        headline="Bitcoin ETF inflows surge",
                        summary="Saturday UTC rally.",
                        created_at=datetime(2026, 6, 6, 18, 0, tzinfo=timezone.utc),
                        source="coindesk",
                    )
                ],
            }
        )

        btc_seen_open_pos: list[int] = []

        def fake_llm(system_prompt, user_payload, model, temperature, api_key):
            payload = json.loads(user_payload)
            if "News Analyst" in system_prompt:
                return json.dumps({
                    "q_t": 0.78,
                    "source_role": "official_release",
                    "specificity": "hard_numbers_or_filing",
                    "claims": ["Strong catalyst"],
                    "rationale": "Verified",
                })
            if "Market Strategist" in system_prompt:
                return json.dumps({"p_mkt": 0.45, "rationale": "Underpriced"})
            if "Portfolio Manager" in system_prompt:
                cur_w = float(payload.get("current_weight", 0.0))
                if payload.get("as_of_date") == "2026-06-06" and cur_w == 0.0:
                    btc_seen_open_pos.append(1)
                if cur_w > 0.0:
                    return json.dumps({"u": 0.50, "e_pct": 0.20, "needs_audit": False, "rationale": "Hold"})
                return json.dumps({"u": 0.65, "e_pct": 0.80, "needs_audit": False, "rationale": "Buy"})
            return json.dumps({"audit_note": "ok"})

        # Run 1: Thu..Mon (max_positions=2):
        # Thu queues AAPL Buy -> Fri fills AAPL.
        # Fri queues MSFT Buy (deferred Sat/Sun -> fills Mon).
        # Sat BTC/USD qualifies, but deferred MSFT Buy reserves slot 2 so BTC/USD is gated to Wait!
        cfg = PolicyConfig(horizon=5, max_positions=2, fee_bps=10.0, k_samples=1, lambda_mom=0.0, delta_0=0.0)
        report = run_backtest(
            symbols=["AAPL", "MSFT", "BTC/USD"],
            trading_days=eval_all,
            bars_by_symbol={"AAPL": aapl_df, "MSFT": msft_df, "BTC/USD": btc_df},
            spy_bars=spy_df,
            config=cfg,
            mode="fbpa",
            starting_equity=100_000.0,
            deepseek_api_key="sk-test",
            news_client=mock_nc,
            llm_caller=fake_llm,
        )
        by_sym = {t["symbol"]: t for t in report["trades"]}
        self.assertEqual(set(by_sym.keys()), {"AAPL", "MSFT"})
        self.assertEqual(btc_seen_open_pos, [1])
        # AAPL held Fri & Mon = 2 active trading bars (Sat/Sun ignored!); MSFT filled Mon close settle = 1 bar.
        self.assertEqual(by_sym["AAPL"]["holding_days"], 2)
        self.assertEqual(by_sym["MSFT"]["holding_days"], 1)
        self.assertEqual(report["episodes"]["skipped_slot_or_cash_cap"], 0)
        self.assertEqual(len(report["equity_curve"]), 5)

        # Run 2: Fri..Sun standalone BTC/USD buy at $90,000 produces fractional shares and 365d annualization.
        btc_only_days = [date(2026, 6, 5), date(2026, 6, 6), date(2026, 6, 7)]
        btc_report = run_backtest(
            symbols=["BTC/USD"],
            trading_days=btc_only_days,
            bars_by_symbol={"BTC/USD": btc_df},
            spy_bars=spy_df,
            config=PolicyConfig(horizon=5, max_positions=2, fee_bps=10.0, k_samples=1, lambda_mom=0.0, delta_0=0.0),
            mode="fbpa",
            starting_equity=100_000.0,
            deepseek_api_key="sk-test",
            news_client=_make_news_client(
                {
                    date(2026, 6, 5): [
                        SimpleNamespace(
                            symbols=["BTCUSD"],
                            headline="BTC Friday breakout",
                            summary="Strong catalyst.",
                            created_at=datetime(2026, 6, 5, 22, 0, tzinfo=timezone.utc),
                            source="coindesk",
                        )
                    ]
                }
            ),
            llm_caller=fake_llm,
        )
        self.assertEqual(len(btc_report["trades"]), 1)
        btc_trade = btc_report["trades"][0]
        self.assertEqual(btc_trade["symbol"], "BTC/USD")
        self.assertGreater(btc_trade["shares"], 0.0)
        self.assertLess(btc_trade["shares"], 1.0)
        self.assertEqual(btc_trade["holding_days"], 2)

        # Run 3: Friday equity Sell deferred until Monday must NOT free slot on Saturday (max_positions=1).
        def sell_fri_llm(system_prompt, user_payload, model, temperature, api_key):
            payload = json.loads(user_payload)
            if "News Analyst" in system_prompt:
                return json.dumps({
                    "q_t": 0.78,
                    "source_role": "official_release",
                    "specificity": "hard_numbers_or_filing",
                    "claims": ["Catalyst"],
                    "rationale": "Verified",
                })
            if "Market Strategist" in system_prompt:
                return json.dumps({"p_mkt": 0.45, "rationale": "Underpriced"})
            if "Portfolio Manager" in system_prompt:
                if float(payload.get("current_weight", 0.0)) > 0.0:
                    return json.dumps({"u": 0.30, "e_pct": -0.50, "needs_audit": False, "rationale": "Sell"})
                return json.dumps({"u": 0.65, "e_pct": 0.80, "needs_audit": False, "rationale": "Buy"})
            return json.dumps({"audit_note": "ok"})

        defer_sell_report = run_backtest(
            symbols=["AAPL", "BTC/USD"],
            trading_days=eval_all,
            bars_by_symbol={"AAPL": aapl_df, "BTC/USD": btc_df},
            spy_bars=spy_df,
            config=PolicyConfig(horizon=5, max_positions=1, fee_bps=10.0, k_samples=1, lambda_mom=0.0, delta_0=0.0),
            mode="fbpa",
            starting_equity=100_000.0,
            deepseek_api_key="sk-test",
            news_client=mock_nc,
            llm_caller=sell_fri_llm,
        )
        # AAPL entered Fri, triggered Sell Fri -> deferred until Mon open; Sat BTC/USD blocked because slot still open!
        self.assertEqual([t["symbol"] for t in defer_sell_report["trades"]], ["AAPL"])
        self.assertEqual(defer_sell_report["trades"][0]["exit_date"], date(2026, 6, 8).isoformat())
        self.assertEqual(defer_sell_report["trades"][0]["holding_days"], 1)

    def test_cli_accepts_crypto_and_spus_and_crypto_presets(self):
        parser = build_arg_parser()
        args_cr = parser.parse_args(["--check", "crypto", "--start", "2026-06-01", "--end", "2026-06-05", "--mode", "finbert"])
        validate_args(args_cr)
        args_mix = parser.parse_args(["--check", "spus_and_crypto", "--start", "2026-06-01", "--end", "2026-06-05", "--mode", "finbert"])
        validate_args(args_mix)
