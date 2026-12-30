import csv
import json
import os
import sqlite3
import tempfile
import unittest
from datetime import date, datetime, time, timedelta
from unittest.mock import MagicMock, patch
from urllib.error import URLError
from zoneinfo import ZoneInfo

import pandas as pd
from alpaca.data.enums import DataFeed

from n8n.aziz.scripts.backtest import (
    build_arg_parser,
    compute_aziz_stop,
    compute_portfolio_metrics,
    configure_logging,
    default_log_path,
    evaluate_candidates_at_time,
    evaluate_with_deepseek,
    fetch_bars_batched,
    fetch_historical_news,
    find_and_simulate_aziz_trade,
    get_trading_days,
    lookup_zba_daily_stats,
    main,
    precompute_zba_daily_series,
    run_backtest,
    simulate_aziz_scaleout,
    simulate_bracket_trade,
)

ET_TZ = ZoneInfo("America/New_York")


def _make_minute_df(bars_by_sym: dict[str, list[tuple[datetime, float, float, float, float, int]]]) -> pd.DataFrame:
    rows = []
    idx = []
    for sym, entries in bars_by_sym.items():
        for ts, o, h, l, c, v in entries:
            idx.append((sym, ts))
            rows.append({"open": o, "high": h, "low": l, "close": c, "volume": v})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(idx, names=["symbol", "timestamp"]))
    return df


class TestBacktestCore(unittest.TestCase):
    def test_evaluate_0845_ignores_post_0845_bars_and_enforces_price_filter(self):
        d = date(2026, 12, 18)
        bars = _make_minute_df(
            {
                "MCHP": [
                    (datetime(2026, 12, 18, 8, 30, tzinfo=ET_TZ), 64.0, 64.5, 63.8, 64.2, 60000),
                    # Post-08:45 bar must be ignored by 08:45 evaluation
                    (datetime(2026, 12, 18, 9, 31, tzinfo=ET_TZ), 99.0, 99.5, 98.5, 99.0, 500000),
                ],
                "AAPL": [
                    (datetime(2026, 12, 18, 8, 30, tzinfo=ET_TZ), 150.0, 151.0, 149.5, 150.8, 80000),
                ],
            }
        )
        metrics = {
            "MCHP": {"atr": 2.0, "avg_vol": 1_000_000, "move_3d_pct": 1.0, "prev_rvol": 1.0},
            "AAPL": {"atr": 3.0, "avg_vol": 2_000_000, "move_3d_pct": 1.0, "prev_rvol": 1.0},
        }
        prev_closes = {"MCHP": 60.0, "AAPL": 140.0}

        rows_strict = evaluate_candidates_at_time(
            d,
            time(8, 45),
            metrics,
            prev_closes,
            bars,
            max_dollar_risk=2000.0,
            buying_power=400000.0,
            allow_short=False,
            enforce_price_filter=True,
        )
        by_sym = {r["Ticker"]: r for r in rows_strict}
        self.assertEqual(by_sym["MCHP"]["Price"], 64.2)
        self.assertEqual(by_sym["MCHP"]["Bias"], "LONG (Buy)")
        self.assertEqual(by_sym["AAPL"]["Bias"], "FILTERED OUT")

        rows_unfiltered = evaluate_candidates_at_time(
            d,
            time(8, 45),
            metrics,
            prev_closes,
            bars,
            max_dollar_risk=2000.0,
            buying_power=400000.0,
            allow_short=False,
            enforce_price_filter=False,
        )
        by_sym_unf = {r["Ticker"]: r for r in rows_unfiltered}
        self.assertEqual(by_sym_unf["AAPL"]["Bias"], "LONG (Buy)")

    def test_evaluate_0935_requalifies_faded_gap_and_resorts(self):
        d = date(2026, 12, 18)
        bars = _make_minute_df(
            {
                # FADE gapped pre-market, then opened flat (+0.5% < 2%) at 09:30 -> FILTERED OUT
                "FADE": [
                    (datetime(2026, 12, 18, 8, 30, tzinfo=ET_TZ), 21.0, 21.2, 20.9, 21.0, 60000),
                    (datetime(2026, 12, 18, 9, 30, tzinfo=ET_TZ), 20.1, 20.2, 20.0, 20.15, 30000),
                    (datetime(2026, 12, 18, 9, 35, tzinfo=ET_TZ), 20.15, 20.25, 20.1, 20.2, 10000),
                ],
                # RUNN opened +5%
                "RUNN": [
                    (datetime(2026, 12, 18, 8, 30, tzinfo=ET_TZ), 51.5, 52.0, 51.0, 51.5, 60000),
                    (datetime(2026, 12, 18, 9, 30, tzinfo=ET_TZ), 52.5, 53.0, 52.4, 52.9, 40000),
                    (datetime(2026, 12, 18, 9, 35, tzinfo=ET_TZ), 52.9, 53.1, 52.8, 53.0, 20000),
                ],
                # BIGG opened +12% -> should sort first ahead of RUNN
                "BIGG": [
                    (datetime(2026, 12, 18, 8, 30, tzinfo=ET_TZ), 31.0, 31.2, 30.8, 31.0, 60000),
                    (datetime(2026, 12, 18, 9, 30, tzinfo=ET_TZ), 33.6, 34.0, 33.5, 33.9, 50000),
                    (datetime(2026, 12, 18, 9, 35, tzinfo=ET_TZ), 33.9, 34.2, 33.8, 34.1, 25000),
                ],
            }
        )
        metrics = {
            s: {"atr": 3.0, "avg_vol": 1_000_000, "move_3d_pct": 1.0, "prev_rvol": 1.0}
            for s in ("FADE", "RUNN", "BIGG")
        }
        prev_closes = {"FADE": 20.0, "RUNN": 50.0, "BIGG": 30.0}

        rows = evaluate_candidates_at_time(
            d,
            time(9, 35),
            metrics,
            prev_closes,
            bars,
            max_dollar_risk=2000.0,
            buying_power=400000.0,
            allow_short=False,
            enforce_price_filter=True,
        )
        self.assertEqual([r["Ticker"] for r in rows], ["BIGG", "RUNN", "FADE"])
        self.assertEqual(rows[2]["Bias"], "FILTERED OUT")
        self.assertEqual(rows[0]["Bias"], "LONG (Buy)")

    def test_simulate_bracket_trade_same_bar_stop_priority_no_fill_eod_and_short(self):
        # 1. Same bar touches both stop and target -> stop wins conservatively (loss)
        # vwap = 50.00 -> stop = 49.95, entry = 50.25, stop_dist = 0.30, target = 50.85
        bars_same = pd.DataFrame(
            [
                {"open": 50.30, "high": 51.00, "low": 49.90, "close": 50.50, "volume": 10000},
            ],
            index=[datetime(2026, 12, 18, 9, 36, tzinfo=ET_TZ)],
        )
        res_same = simulate_bracket_trade(
            bars_same, "TEST", "long", ref_entry=50.25, vwap=50.00,
            equity=100000.0, risk_pct=2.0, rr=2.0, buying_power=400000.0,
        )
        self.assertEqual(res_same["status"], "loss")
        self.assertEqual(res_same["exit_price"], 49.95)
        self.assertLess(res_same["pnl"], 0)

        # 2. Limit entry never touched -> no_fill ($0 PnL)
        bars_nofill = pd.DataFrame(
            [
                {"open": 50.50, "high": 51.00, "low": 50.40, "close": 50.80, "volume": 10000},
            ],
            index=[datetime(2026, 12, 18, 9, 36, tzinfo=ET_TZ)],
        )
        res_nofill = simulate_bracket_trade(
            bars_nofill, "TEST", "long", ref_entry=50.25, vwap=50.00,
            equity=100000.0, risk_pct=2.0, rr=2.0, buying_power=400000.0,
        )
        self.assertEqual(res_nofill["status"], "no_fill")
        self.assertEqual(res_nofill["pnl"], 0.0)

        # 3. EOD exit when neither stop nor target hit
        bars_eod = pd.DataFrame(
            [
                {"open": 50.30, "high": 50.40, "low": 50.20, "close": 50.35, "volume": 10000},
                {"open": 50.35, "high": 50.60, "low": 50.30, "close": 50.55, "volume": 10000},
            ],
            index=[
                datetime(2026, 12, 18, 9, 36, tzinfo=ET_TZ),
                datetime(2026, 12, 18, 15, 59, tzinfo=ET_TZ),
            ],
        )
        res_eod = simulate_bracket_trade(
            bars_eod, "TEST", "long", ref_entry=50.25, vwap=50.00,
            equity=100000.0, risk_pct=2.0, rr=2.0, buying_power=400000.0,
        )
        self.assertEqual(res_eod["status"], "eod_close")
        self.assertEqual(res_eod["exit_price"], 50.55)
        self.assertAlmostEqual(res_eod["r_multiple"], 1.0, places=2)

        # 4. Short win: vwap = 50.00 -> stop = 50.05, entry = 49.75, stop_dist = 0.30, target = 49.15
        bars_short = pd.DataFrame(
            [
                {"open": 49.70, "high": 49.80, "low": 49.60, "close": 49.65, "volume": 10000},
                {"open": 49.65, "high": 49.70, "low": 49.10, "close": 49.15, "volume": 10000},
            ],
            index=[
                datetime(2026, 12, 18, 9, 36, tzinfo=ET_TZ),
                datetime(2026, 12, 18, 10, 5, tzinfo=ET_TZ),
            ],
        )
        res_short = simulate_bracket_trade(
            bars_short, "TEST", "short", ref_entry=49.75, vwap=50.00,
            equity=100000.0, risk_pct=2.0, rr=2.0, buying_power=400000.0,
        )
        self.assertEqual(res_short["status"], "win")
        self.assertEqual(res_short["exit_price"], 49.15)
        self.assertAlmostEqual(res_short["r_multiple"], 2.0, places=2)

    def test_compute_portfolio_metrics_excludes_no_fills_from_win_rate(self):
        trades = [
            {"status": "win", "pnl": 4000.0, "r_multiple": 2.0},
            {"status": "no_fill", "pnl": 0.0, "r_multiple": 0.0},
            {"status": "loss", "pnl": -2000.0, "r_multiple": -1.0},
            {"status": "no_fill", "pnl": 0.0, "r_multiple": 0.0},
            {"status": "win", "pnl": 4000.0, "r_multiple": 2.0},
        ]
        m = compute_portfolio_metrics(trades, starting_equity=100000.0)
        self.assertEqual(m["signals"], 5)
        self.assertEqual(m["trades"], 3)
        self.assertEqual(m["no_fills"], 2)
        self.assertEqual(m["win_rate_pct"], 66.67)
        self.assertEqual(m["avg_r"], 1.0)
        self.assertEqual(m["profit_factor"], 4.0)
        self.assertEqual(m["ending_equity"], 106000.0)
        self.assertEqual(m["total_return_pct"], 6.0)
        self.assertAlmostEqual(m["max_drawdown_pct"], round((2000.0 / 104000.0) * 100.0, 2), places=2)


class TestBacktestOrchestrator(unittest.TestCase):
    def test_fetch_historical_news_sets_explicit_end_timestamp(self):
        news_client = MagicMock()
        art = MagicMock()
        art.symbols = ["MCHP"]
        art.headline = "MCHP contract win"
        art.created_at = datetime(2026, 12, 18, 12, 0, tzinfo=ZoneInfo("UTC"))
        news_resp = MagicMock()
        news_resp.data = {"news": [art]}
        news_client.get_news.return_value = news_resp

        as_of = datetime(2026, 12, 18, 8, 45, tzinfo=ET_TZ)
        out = fetch_historical_news(news_client, ["MCHP"], as_of_et=as_of)
        req = news_client.get_news.call_args[0][0]
        self.assertEqual(req.end, as_of)
        self.assertEqual(req.start, as_of - timedelta(hours=72))
        self.assertIn("MCHP contract win", out["MCHP"])

    def test_evaluate_with_deepseek_keeps_no_headline_and_falls_back_on_error(self):
        candidates = [
            {"Ticker": "MCHP", "Bias": "LONG (Buy)", "72h Catalyst Headlines": "No 72h Alpaca headline"}
        ]
        fake_resp = MagicMock()
        fake_resp.read.return_value = json.dumps(
            {
                "choices": [
                    {"message": {"content": "1) MCHP - strong pre-market gap\nDiscarded:\nNone"}}
                ]
            }
        ).encode("utf-8")
        fake_resp.__enter__.return_value = fake_resp

        with patch("n8n.aziz.scripts.backtest.urllib.request.urlopen", return_value=fake_resp) as mock_open:
            decisions, raw_text = evaluate_with_deepseek(candidates, api_key="k", model="deepseek-chat")
            sent_req = mock_open.call_args[0][0]
            self.assertEqual(mock_open.call_args.kwargs.get("timeout"), 120)
            body = json.loads(sent_req.data.decode("utf-8"))
            sys_prompt = body["messages"][0]["content"]

        self.assertIn("No 72h Alpaca headline", sys_prompt)
        self.assertIn("MCHP", decisions)
        self.assertEqual(decisions["MCHP"][0], "kept")
        self.assertIn("MCHP", raw_text)

        with patch("n8n.aziz.scripts.backtest.urllib.request.urlopen", side_effect=URLError("down")):
            fb_decisions, fb_raw = evaluate_with_deepseek(candidates, api_key="k", model="deepseek-chat")
        self.assertEqual(fb_decisions["MCHP"][0], "not_run")
        self.assertEqual(fb_raw, "")

    def test_cli_toggles_and_run_backtest_exports(self):
        parser = build_arg_parser()
        args_default = parser.parse_args(["--start", "2026-12-17", "--end", "2026-12-18"])
        self.assertFalse(args_default.spus)
        self.assertFalse(args_default.allow_short)
        self.assertFalse(args_default.use_ai)

        args_on = parser.parse_args(
            ["--start", "2026-12-17", "--end", "2026-12-18", "--spus", "--allow-short", "--use-ai"]
        )
        self.assertTrue(args_on.spus)
        self.assertTrue(args_on.allow_short)
        self.assertTrue(args_on.use_ai)

        args_off = parser.parse_args(
            ["--start", "2026-12-17", "--end", "2026-12-18", "--no-spus", "--no-allow-short", "--no-use-ai"]
        )
        self.assertFalse(args_off.spus)
        self.assertFalse(args_off.allow_short)
        self.assertFalse(args_off.use_ai)

        # Build 16 prior daily bars + 2 trading days for MCHP and SPY
        prior_dates = [date(2026, 11, 20) + timedelta(days=i) for i in range(25)]
        daily_rows = []
        daily_idx = []
        for d_i in prior_dates + [date(2026, 12, 17), date(2026, 12, 18)]:
            ts = datetime.combine(d_i, time(0, 0), tzinfo=ET_TZ)
            daily_idx.append(("SPY", ts))
            daily_rows.append({"open": 500.0, "high": 502.0, "low": 499.0, "close": 501.0, "volume": 50_000_000})
            daily_idx.append(("MCHP", ts))
            daily_rows.append({"open": 59.0, "high": 61.0, "low": 58.5, "close": 60.0, "volume": 2_000_000})
        daily_df = pd.DataFrame(
            daily_rows, index=pd.MultiIndex.from_tuples(daily_idx, names=["symbol", "timestamp"])
        )

        # Minute bars on 2026-12-17 (short setup) and 2026-12-18 (long setup)
        min_df = _make_minute_df(
            {
                "MCHP": [
                    # 2026-12-17: gap down -5% (57.0 vs 60.0), below VWAP -> SHORT (requires allow_short)
                    (datetime(2026, 12, 17, 8, 30, tzinfo=ET_TZ), 57.5, 57.8, 56.9, 57.0, 80000),
                    (datetime(2026, 12, 17, 9, 30, tzinfo=ET_TZ), 57.0, 57.2, 56.8, 56.9, 40000),
                    (datetime(2026, 12, 17, 9, 35, tzinfo=ET_TZ), 56.9, 57.0, 56.8, 56.85, 20000),
                    (datetime(2026, 12, 17, 9, 36, tzinfo=ET_TZ), 56.85, 56.90, 56.00, 56.10, 20000),
                    # 2026-12-18: gap up +5% (63.0 vs 60.0), above VWAP -> LONG
                    (datetime(2026, 12, 18, 8, 30, tzinfo=ET_TZ), 62.5, 63.2, 62.4, 63.0, 80000),
                    (datetime(2026, 12, 18, 9, 30, tzinfo=ET_TZ), 63.0, 63.3, 62.9, 63.2, 40000),
                    (datetime(2026, 12, 18, 9, 35, tzinfo=ET_TZ), 63.2, 63.4, 63.1, 63.35, 20000),
                    (datetime(2026, 12, 18, 9, 36, tzinfo=ET_TZ), 63.35, 64.50, 63.30, 64.40, 20000),
                ]
            }
        )

        trading_client = MagicMock()
        data_client = MagicMock()
        news_client = MagicMock()
        news_resp = MagicMock()
        news_resp.data = {"news": []}
        news_client.get_news.return_value = news_resp

        def fake_bars(req):
            resp = MagicMock()
            syms = list(req.symbol_or_symbols)
            if req.timeframe.value == "1Day" or str(req.timeframe).endswith("Day"):
                resp.df = daily_df[daily_df.index.get_level_values(0).isin(syms)]
            else:
                # Filter minute bars to requested [start, end]
                sub = min_df[min_df.index.get_level_values(0).isin(syms)]
                ts_idx = sub.index.get_level_values(1).tz_convert("UTC")
                s_ts = pd.Timestamp(req.start)
                e_ts = pd.Timestamp(req.end)
                start_utc = s_ts.tz_localize("UTC") if s_ts.tzinfo is None else s_ts.tz_convert("UTC")
                end_utc = e_ts.tz_localize("UTC") if e_ts.tzinfo is None else e_ts.tz_convert("UTC")
                resp.df = sub[(ts_idx >= start_utc) & (ts_idx <= end_utc)]
            return resp

        data_client.get_stock_bars.side_effect = fake_bars

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "bt.csv")
            db_path = os.path.join(tmpdir, "bt.db")
            with patch("n8n.aziz.scripts.backtest.resolve_scan_symbols", return_value=["MCHP"]), patch(
                "n8n.aziz.scripts.backtest.evaluate_with_deepseek",
                return_value=({"MCHP": ("kept", "Strong gap")}, "1) MCHP kept"),
            ):
                result = run_backtest(
                    trading_client=trading_client,
                    data_client=data_client,
                    news_client=news_client,
                    start_date=date(2026, 12, 17),
                    end_date=date(2026, 12, 18),
                    feed=DataFeed.SIP,
                    starting_equity=100000.0,
                    risk_pct=2.0,
                    rr=2.0,
                    allow_short=True,
                    spus_only=True,
                    use_ai=True,
                    enforce_price_filter=True,
                    compound=True,
                    deepseek_api_key="test-key",
                    deepseek_model="deepseek-chat",
                    csv_path=csv_path,
                    db_path=db_path,
                    strategy="legacy",
                )

            self.assertEqual(result["summary"]["trades"], 2)
            self.assertEqual(result["summary"]["win_rate_pct"], 100.0)
            self.assertTrue(os.path.exists(csv_path))
            with open(csv_path, "r", encoding="utf-8") as fh:
                csv_rows = list(csv.DictReader(fh))
            self.assertEqual(len(csv_rows), 2)
            conn = sqlite3.connect(db_path)
            pick_count = conn.execute("SELECT COUNT(*) FROM stock_picks").fetchone()[0]
            conn.close()
            self.assertGreaterEqual(pick_count, 2)


class TestBacktestReviewFixes(unittest.TestCase):
    def test_1600_bar_excluded_for_day_bracket_realism(self):
        bars = pd.DataFrame(
            [
                {"open": 50.30, "high": 50.40, "low": 50.20, "close": 50.35, "volume": 10000},
                {"open": 50.35, "high": 50.60, "low": 50.30, "close": 50.55, "volume": 10000},
                # 16:00 bar is [16:00, 16:01) post-close; DAY bracket order cannot trigger on it
                {"open": 50.55, "high": 52.00, "low": 49.00, "close": 49.50, "volume": 50000},
            ],
            index=[
                datetime(2026, 12, 18, 9, 36, tzinfo=ET_TZ),
                datetime(2026, 12, 18, 15, 59, tzinfo=ET_TZ),
                datetime(2026, 12, 18, 16, 0, tzinfo=ET_TZ),
            ],
        )
        res = simulate_bracket_trade(
            bars, "TEST", "long", ref_entry=50.25, vwap=50.00,
            equity=100000.0, risk_pct=2.0, rr=2.0, buying_power=400000.0,
        )
        self.assertEqual(res["status"], "eod_close")
        self.assertEqual(res["exit_price"], 50.55)
        self.assertIn("15:59:00", res["exit_time"])

    def test_short_and_post_fill_same_bar_stop_invalid_and_bp_cap(self):
        # Short same-bar stop+target -> conservative stop wins
        bars_short_same = pd.DataFrame(
            [{"open": 49.70, "high": 50.20, "low": 49.00, "close": 49.50, "volume": 10000}],
            index=[datetime(2026, 12, 18, 9, 36, tzinfo=ET_TZ)],
        )
        res_short_same = simulate_bracket_trade(
            bars_short_same, "TEST", "short", ref_entry=49.75, vwap=50.00,
            equity=100000.0, risk_pct=2.0, rr=2.0, buying_power=400000.0,
        )
        self.assertEqual(res_short_same["status"], "loss")
        self.assertEqual(res_short_same["exit_price"], 50.05)

        # Post-fill same-bar stop+target: bar 1 fills, bar 2 hits both SL and TP -> loss
        bars_post = pd.DataFrame(
            [
                {"open": 50.30, "high": 50.40, "low": 50.20, "close": 50.35, "volume": 10000},
                {"open": 50.35, "high": 51.00, "low": 49.90, "close": 50.80, "volume": 10000},
            ],
            index=[
                datetime(2026, 12, 18, 9, 36, tzinfo=ET_TZ),
                datetime(2026, 12, 18, 9, 37, tzinfo=ET_TZ),
            ],
        )
        res_post = simulate_bracket_trade(
            bars_post, "TEST", "long", ref_entry=50.25, vwap=50.00,
            equity=100000.0, risk_pct=2.0, rr=2.0, buying_power=400000.0,
        )
        self.assertEqual(res_post["status"], "loss")
        self.assertEqual(res_post["exit_price"], 49.95)

        # Invalid due to stop distance < 0.05 (entry=50.02, vwap=50.00 -> stop=49.95? Wait: 50.02-49.99)
        res_min_stop = simulate_bracket_trade(
            bars_post, "TEST", "long", ref_entry=50.02, vwap=50.04,
            equity=100000.0, risk_pct=2.0, rr=2.0, buying_power=400000.0,
        )
        self.assertEqual(res_min_stop["status"], "invalid")

        # Invalid due to qty <= 0 on tiny equity
        res_zero_qty = simulate_bracket_trade(
            bars_post, "TEST", "long", ref_entry=50.25, vwap=50.00,
            equity=10.0, risk_pct=2.0, rr=2.0, buying_power=40.0,
        )
        self.assertEqual(res_zero_qty["status"], "invalid")
        self.assertEqual(res_zero_qty["qty"], 0)

        # Buying power cap limits qty below risk-based share count
        res_bp = simulate_bracket_trade(
            bars_post, "TEST", "long", ref_entry=50.25, vwap=50.00,
            equity=100000.0, risk_pct=2.0, rr=2.0, buying_power=1005.0,
        )
        self.assertEqual(res_bp["qty"], 20)

    def test_compute_portfolio_metrics_zero_loss_json_valid_and_invalid_count(self):
        trades = [
            {"status": "win", "pnl": 4000.0, "r_multiple": 2.0},
            {"status": "no_fill", "pnl": 0.0, "r_multiple": 0.0},
            {"status": "invalid", "pnl": 0.0, "r_multiple": 0.0},
        ]
        m = compute_portfolio_metrics(trades, starting_equity=100000.0)
        self.assertEqual(m["signals"], 3)
        self.assertEqual(m["trades"], 1)
        self.assertEqual(m["no_fills"], 1)
        self.assertEqual(m["invalid"], 1)
        self.assertIsNone(m["profit_factor"])
        serialized = json.dumps(m, allow_nan=False)
        self.assertEqual(json.loads(serialized)["profit_factor"], None)

    def test_main_requires_deepseek_key_validates_dates_and_emits_strict_json(self):
        from io import StringIO
        err_buf = StringIO()
        with patch.object(
            os, "environ", {k: v for k, v in os.environ.items() if k != "DEEPSEEK_API_KEY"}
        ), patch("sys.argv", ["backtest.py", "--start", "2026-12-17", "--end", "2026-12-18", "--use-ai"]), patch(
            "sys.stderr", err_buf
        ):
            with self.assertRaises(SystemExit) as cm:
                main()
            self.assertNotEqual(cm.exception.code, 0)
        self.assertIn("DEEPSEEK_API_KEY", err_buf.getvalue())

        with patch("sys.argv", ["backtest.py", "--start", "2026-12-19", "--end", "2026-12-18"]):
            with self.assertRaises(SystemExit) as cm:
                main()
            self.assertNotEqual(cm.exception.code, 0)

        fake_result = {
            "summary": compute_portfolio_metrics(
                [{"status": "win", "pnl": 1000.0, "r_multiple": 1.0}], 100000.0
            ),
            "trades": [],
        }
        with patch("n8n.aziz.scripts.backtest.get_clients", return_value=(MagicMock(), MagicMock(), MagicMock())), patch(
            "n8n.aziz.scripts.backtest.run_backtest", return_value=fake_result
        ), patch("sys.argv", ["backtest.py", "--start", "2026-12-17", "--end", "2026-12-18", "--json", "--no-log-file"]):
            from io import StringIO
            buf = StringIO()
            with patch("sys.stdout", buf):
                main()
            parsed = json.loads(buf.getvalue())
            self.assertIsNone(parsed["summary"]["profit_factor"])

    def test_use_ai_unformatted_prose_all_discarded_and_rank6_not_run_in_db(self):
        candidates = [{"Ticker": "MCHP", "Bias": "LONG (Buy)", "72h Catalyst Headlines": "No 72h Alpaca headline"}]
        fake_resp = MagicMock()
        fake_resp.read.return_value = json.dumps(
            {"choices": [{"message": {"content": "Unable to decide right now."}}]}
        ).encode("utf-8")
        fake_resp.__enter__.return_value = fake_resp
        with patch("n8n.aziz.scripts.backtest.urllib.request.urlopen", return_value=fake_resp):
            dec, _ = evaluate_with_deepseek(candidates, api_key="k", model="deepseek-chat")
        self.assertEqual(dec["MCHP"][0], "not_run")

        # 6 candidates: rank #6 ("SYMF") is outside watchlist[:5] -> must stay 'not_run' in SQLite
        syms = ["SYMA", "SYMB", "SYMC", "SYMD", "SYME", "SYMF"]
        prior_dates = [date(2026, 11, 20) + timedelta(days=i) for i in range(25)]
        daily_rows, daily_idx = [], []
        for d_i in prior_dates + [date(2026, 12, 18)]:
            ts = datetime.combine(d_i, time(0, 0), tzinfo=ET_TZ)
            daily_idx.append(("SPY", ts))
            daily_rows.append({"open": 500.0, "high": 502.0, "low": 499.0, "close": 501.0, "volume": 50_000_000})
            for sym in syms:
                daily_idx.append((sym, ts))
                daily_rows.append({"open": 59.0, "high": 61.0, "low": 58.5, "close": 60.0, "volume": 2_000_000})
        daily_df = pd.DataFrame(daily_rows, index=pd.MultiIndex.from_tuples(daily_idx, names=["symbol", "timestamp"]))

        min_entries = {}
        for i, sym in enumerate(syms):
            px = 63.6 - i * 0.2  # Gaps: +6.0% down to +4.3% (< 1.5 * ATR=3.75) -> SYMF is #6
            min_entries[sym] = [
                (datetime(2026, 12, 18, 8, 30, tzinfo=ET_TZ), px - 0.5, px + 0.2, px - 0.6, px, 80000),
                (datetime(2026, 12, 18, 9, 30, tzinfo=ET_TZ), px, px + 0.2, px - 0.1, px + 0.1, 40000),
                (datetime(2026, 12, 18, 9, 35, tzinfo=ET_TZ), px + 0.1, px + 0.2, px, px + 0.15, 20000),
                (datetime(2026, 12, 18, 9, 36, tzinfo=ET_TZ), px + 0.15, px + 3.0, px + 0.10, px + 2.9, 20000),
            ]
        min_df = _make_minute_df(min_entries)

        data_client = MagicMock()
        news_client = MagicMock()
        news_resp = MagicMock()
        news_resp.data = {"news": []}
        news_client.get_news.return_value = news_resp

        def fake_bars(req):
            resp = MagicMock()
            req_syms = list(req.symbol_or_symbols)
            if str(req.timeframe).endswith("Day"):
                resp.df = daily_df[daily_df.index.get_level_values(0).isin(req_syms)]
            else:
                sub = min_df[min_df.index.get_level_values(0).isin(req_syms)]
                ts_idx = sub.index.get_level_values(1).tz_convert("UTC")
                s_ts = pd.Timestamp(req.start)
                e_ts = pd.Timestamp(req.end)
                start_utc = s_ts.tz_localize("UTC") if s_ts.tzinfo is None else s_ts.tz_convert("UTC")
                end_utc = e_ts.tz_localize("UTC") if e_ts.tzinfo is None else e_ts.tz_convert("UTC")
                resp.df = sub[(ts_idx >= start_utc) & (ts_idx <= end_utc)]
            return resp

        data_client.get_stock_bars.side_effect = fake_bars

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "bt_ai.db")
            ai_summary = "1) SYMA kept\nDiscarded:\nSYMB, SYMC, SYMD, SYME"
            with patch("n8n.aziz.scripts.backtest.resolve_scan_symbols", return_value=syms), patch(
                "n8n.aziz.scripts.backtest.evaluate_with_deepseek",
                return_value=(
                    {
                        "SYMA": ("kept", "SYMA kept"),
                        "SYMB": ("discarded", "No"),
                        "SYMC": ("discarded", "No"),
                        "SYMD": ("discarded", "No"),
                        "SYME": ("discarded", "No"),
                    },
                    ai_summary,
                ),
            ):
                res = run_backtest(
                    MagicMock(), data_client, news_client,
                    date(2026, 12, 18), date(2026, 12, 18), DataFeed.SIP,
                    use_ai=True, deepseek_api_key="k", db_path=db_path, strategy="legacy",
                )
            self.assertEqual(res["summary"]["trades"], 1)
            conn = sqlite3.connect(db_path)
            symf_row = conn.execute(
                "SELECT ai_decision FROM stock_picks WHERE ticker = 'SYMF' AND pass_type = '08:45 ET'"
            ).fetchone()
            conn.close()
            self.assertIsNotNone(symf_row)
            self.assertEqual(symf_row[0], "not_run")

            # All-discarded AI response skips 09:35 execution -> 0 signals
            with patch("n8n.aziz.scripts.backtest.resolve_scan_symbols", return_value=syms), patch(
                "n8n.aziz.scripts.backtest.evaluate_with_deepseek",
                return_value=({s: ("discarded", "No") for s in syms[:5]}, "Discarded:\nALL"),
            ):
                res_disc = run_backtest(
                    MagicMock(), data_client, news_client,
                    date(2026, 12, 18), date(2026, 12, 18), DataFeed.SIP,
                    use_ai=True, deepseek_api_key="k", strategy="legacy",
                )
            self.assertEqual(res_disc["summary"]["signals"], 0)

    def test_daily_lookahead_allow_short_false_no_price_filter_and_no_compound(self):
        # Prior bars ~60, but on 2026-12-17 (trade_date) daily bar drops to 5.0 (leaks only if < fails).
        # HIGH ($155) only passes when enforce_price_filter=False on full-market scan.
        prior_dates = [date(2026, 11, 20) + timedelta(days=i) for i in range(25)]
        daily_rows, daily_idx = [], []
        for d_i in prior_dates + [date(2026, 12, 17), date(2026, 12, 18)]:
            ts = datetime.combine(d_i, time(0, 0), tzinfo=ET_TZ)
            daily_idx.append(("SPY", ts))
            daily_rows.append({"open": 500.0, "high": 502.0, "low": 499.0, "close": 501.0, "volume": 50_000_000})
            if d_i >= date(2026, 12, 17):
                # Corrupt close=2.0 on trade_date so leaked daily bar fails price & gap checks
                daily_idx.append(("SHRT", ts))
                daily_rows.append({"open": 2.0, "high": 2.1, "low": 1.9, "close": 2.0, "volume": 100})
                daily_idx.append(("HIGH", ts))
                daily_rows.append({"open": 154.0, "high": 157.0, "low": 153.0, "close": 155.0, "volume": 2_000_000})
            else:
                daily_idx.append(("SHRT", ts))
                daily_rows.append({"open": 59.0, "high": 61.0, "low": 58.5, "close": 60.0, "volume": 2_000_000})
                daily_idx.append(("HIGH", ts))
                daily_rows.append({"open": 154.0, "high": 157.0, "low": 153.0, "close": 155.0, "volume": 2_000_000})

        daily_df = pd.DataFrame(daily_rows, index=pd.MultiIndex.from_tuples(daily_idx, names=["symbol", "timestamp"]))
        min_df = _make_minute_df(
            {
                "SHRT": [
                    (datetime(2026, 12, 17, 8, 30, tzinfo=ET_TZ), 57.5, 57.8, 56.9, 57.0, 80000),
                    (datetime(2026, 12, 17, 9, 30, tzinfo=ET_TZ), 57.0, 57.2, 56.8, 56.9, 40000),
                    (datetime(2026, 12, 17, 9, 35, tzinfo=ET_TZ), 56.9, 57.0, 56.8, 56.85, 20000),
                    (datetime(2026, 12, 17, 9, 36, tzinfo=ET_TZ), 56.85, 56.90, 56.00, 56.10, 20000),
                ],
                "HIGH": [
                    (datetime(2026, 12, 18, 8, 30, tzinfo=ET_TZ), 162.5, 163.2, 162.4, 163.0, 80000),
                    (datetime(2026, 12, 18, 9, 30, tzinfo=ET_TZ), 163.0, 163.3, 162.9, 163.2, 40000),
                    (datetime(2026, 12, 18, 9, 35, tzinfo=ET_TZ), 163.2, 163.4, 163.1, 163.35, 20000),
                    (datetime(2026, 12, 18, 9, 36, tzinfo=ET_TZ), 163.35, 165.00, 163.30, 164.80, 20000),
                ],
            }
        )

        data_client = MagicMock()

        def fake_bars(req):
            resp = MagicMock()
            req_syms = list(req.symbol_or_symbols)
            if str(req.timeframe).endswith("Day"):
                resp.df = daily_df[daily_df.index.get_level_values(0).isin(req_syms)]
            else:
                sub = min_df[min_df.index.get_level_values(0).isin(req_syms)]
                ts_idx = sub.index.get_level_values(1).tz_convert("UTC")
                s_ts = pd.Timestamp(req.start)
                e_ts = pd.Timestamp(req.end)
                start_utc = s_ts.tz_localize("UTC") if s_ts.tzinfo is None else s_ts.tz_convert("UTC")
                end_utc = e_ts.tz_localize("UTC") if e_ts.tzinfo is None else e_ts.tz_convert("UTC")
                resp.df = sub[(ts_idx >= start_utc) & (ts_idx <= end_utc)]
            return resp

        data_client.get_stock_bars.side_effect = fake_bars

        with patch("n8n.aziz.scripts.backtest.resolve_scan_symbols", return_value=["SHRT", "HIGH"]):
            # allow_short=False, enforce_price_filter=True -> SHRT skipped, HIGH filtered out -> 0 trades
            res_strict = run_backtest(
                MagicMock(), data_client, MagicMock(),
                date(2026, 12, 17), date(2026, 12, 18), DataFeed.SIP,
                allow_short=False, enforce_price_filter=True, strategy="legacy",
            )
            self.assertEqual(res_strict["summary"]["signals"], 0)

            # allow_short=True, enforce_price_filter=False, compound=False -> both trade, Day 2 sized off 100k
            res_open = run_backtest(
                MagicMock(), data_client, MagicMock(),
                date(2026, 12, 17), date(2026, 12, 18), DataFeed.SIP,
                allow_short=True, enforce_price_filter=False, compound=False, strategy="legacy",
            )
            self.assertEqual(res_open["summary"]["trades"], 2)
            # With compound=False, 2 wins at rr=2.0 risk ~2000 -> pnl ~4000 each -> total <= 8000 (not compounded > 8150)
            self.assertLessEqual(res_open["trades"][1]["pnl"], 4000.0)

    def test_fetch_bars_batched_and_get_trading_days(self):
        client = MagicMock()
        df1 = _make_minute_df({"AAA": [(datetime(2026, 12, 18, 9, 30, tzinfo=ET_TZ), 10, 11, 9, 10.5, 100)]})
        df2 = _make_minute_df({"BBB": [(datetime(2026, 12, 18, 9, 30, tzinfo=ET_TZ), 20, 21, 19, 20.5, 100)]})
        r1, r2 = MagicMock(), MagicMock()
        r1.df, r2.df = df1, df2
        client.get_stock_bars.side_effect = [r1, r2]
        from alpaca.data.timeframe import TimeFrame
        out = fetch_bars_batched(
            client, ["AAA", "BBB"], TimeFrame.Minute,
            datetime(2026, 12, 18, 9, 0, tzinfo=ET_TZ),
            datetime(2026, 12, 18, 10, 0, tzinfo=ET_TZ),
            DataFeed.SIP,
            batch_size=1,
        )
        self.assertEqual(sorted(set(out.index.get_level_values(0))), ["AAA", "BBB"])

        spy_df = pd.DataFrame(
            [{"open": 500, "high": 501, "low": 499, "close": 500, "volume": 1000}],
            index=pd.MultiIndex.from_tuples(
                [("SPY", datetime(2026, 12, 17, 0, 0, tzinfo=ET_TZ))], names=["symbol", "timestamp"]
            ),
        )
        spy_resp = MagicMock()
        spy_resp.df = spy_df
        client.get_stock_bars.side_effect = [spy_resp]
        days = get_trading_days(client, date(2026, 12, 17), date(2026, 12, 18), DataFeed.SIP)
        self.assertEqual(days, [date(2026, 12, 17)])


class TestBacktestLogging(unittest.TestCase):
    def test_logging_cli_flags_and_default_log_path(self):
        parser = build_arg_parser()
        args_default = parser.parse_args(["--start", "2026-12-17", "--end", "2026-12-18"])
        self.assertEqual(args_default.log_file, "")
        self.assertFalse(args_default.no_log_file)
        self.assertFalse(args_default.verbose)
        self.assertFalse(args_default.quiet)

        args_custom = parser.parse_args(
            ["--log-file", "/tmp/bt.log", "--verbose", "--quiet", "--no-log-file"]
        )
        self.assertEqual(args_custom.log_file, "/tmp/bt.log")
        self.assertTrue(args_custom.no_log_file)
        self.assertTrue(args_custom.verbose)
        self.assertTrue(args_custom.quiet)

        p = default_log_path(datetime(2026, 12, 21, 16, 30, 5, tzinfo=ET_TZ))
        self.assertTrue(p.endswith("backtest_20261221_163005.log"))

    def test_live_stderr_and_file_log_capture_progression_and_summary(self):
        from io import StringIO

        prior_dates = [date(2026, 11, 20) + timedelta(days=i) for i in range(25)]
        daily_rows, daily_idx = [], []
        for d_i in prior_dates + [date(2026, 12, 18)]:
            ts = datetime.combine(d_i, time(0, 0), tzinfo=ET_TZ)
            daily_idx.append(("SPY", ts))
            daily_rows.append({"open": 500.0, "high": 502.0, "low": 499.0, "close": 501.0, "volume": 50_000_000})
            daily_idx.append(("MCHP", ts))
            daily_rows.append({"open": 59.0, "high": 61.0, "low": 58.5, "close": 60.0, "volume": 2_000_000})
        daily_df = pd.DataFrame(
            daily_rows, index=pd.MultiIndex.from_tuples(daily_idx, names=["symbol", "timestamp"])
        )
        min_df = _make_minute_df(
            {
                "MCHP": [
                    (datetime(2026, 12, 18, 8, 30, tzinfo=ET_TZ), 62.5, 63.2, 62.4, 63.0, 80000),
                    (datetime(2026, 12, 18, 9, 30, tzinfo=ET_TZ), 63.0, 63.3, 62.9, 63.2, 40000),
                    (datetime(2026, 12, 18, 9, 35, tzinfo=ET_TZ), 63.2, 63.4, 63.1, 63.35, 20000),
                    (datetime(2026, 12, 18, 9, 36, tzinfo=ET_TZ), 63.35, 65.50, 63.30, 65.00, 20000),
                ]
            }
        )

        data_client = MagicMock()

        def fake_bars(req):
            resp = MagicMock()
            req_syms = list(req.symbol_or_symbols)
            if str(req.timeframe).endswith("Day"):
                resp.df = daily_df[daily_df.index.get_level_values(0).isin(req_syms)]
            else:
                sub = min_df[min_df.index.get_level_values(0).isin(req_syms)]
                ts_idx = sub.index.get_level_values(1).tz_convert("UTC")
                s_ts = pd.Timestamp(req.start)
                e_ts = pd.Timestamp(req.end)
                start_utc = s_ts.tz_localize("UTC") if s_ts.tzinfo is None else s_ts.tz_convert("UTC")
                end_utc = e_ts.tz_localize("UTC") if e_ts.tzinfo is None else e_ts.tz_convert("UTC")
                resp.df = sub[(ts_idx >= start_utc) & (ts_idx <= end_utc)]
            return resp

        data_client.get_stock_bars.side_effect = fake_bars

        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = os.path.join(tmpdir, "nested", "run.log")
            err_buf = StringIO()
            out_buf = StringIO()
            try:
                with patch("n8n.aziz.scripts.backtest.get_clients", return_value=(MagicMock(), data_client, MagicMock())), patch(
                    "n8n.aziz.scripts.backtest.resolve_scan_symbols", return_value=["MCHP"]
                ), patch(
                    "sys.argv",
                    [
                        "backtest.py",
                        "--start",
                        "2026-12-18",
                        "--end",
                        "2026-12-18",
                        "--log-file",
                        log_path,
                        "--strategy",
                        "legacy",
                        "--json",
                    ],
                ), patch("sys.stderr", err_buf), patch("sys.stdout", out_buf):
                    main()

                # stdout stays strictly valid JSON while stderr received live INFO progress
                parsed = json.loads(out_buf.getvalue())
                self.assertEqual(parsed["summary"]["trades"], 1)
                stderr_text = err_buf.getvalue()
                self.assertIn("[1/1] 2026-12-18", stderr_text)
                self.assertIn("08:45 ET", stderr_text)
                self.assertIn("09:35 ET", stderr_text)
                self.assertIn("MCHP", stderr_text)

                self.assertTrue(os.path.exists(log_path))
                with open(log_path, "r", encoding="utf-8") as fh:
                    file_text = fh.read()
                self.assertIn("[1/1] 2026-12-18", file_text)
                self.assertIn("[DEBUG]", file_text)
                self.assertIn("Win Rate", file_text)
            finally:
                configure_logging(log_file=None, verbose=False, quiet=False)

    def test_main_falls_back_to_plain_table_when_tabulate_missing(self):
        from io import StringIO

        fake_result = {
            "summary": compute_portfolio_metrics(
                [{"status": "win", "pnl": 4000.0, "r_multiple": 2.0}], 100000.0
            ),
            "trades": [
                {
                    "date": "2026-12-18",
                    "ticker": "MCHP",
                    "side": "long",
                    "entry_price": 63.35,
                    "stop_price": 62.95,
                    "target_price": 64.15,
                    "qty": 5000,
                    "exit_price": 64.15,
                    "status": "win",
                    "pnl": 4000.0,
                    "r_multiple": 2.0,
                }
            ],
        }
        out_buf = StringIO()
        err_buf = StringIO()
        try:
            with patch("n8n.aziz.scripts.backtest.get_clients", return_value=(MagicMock(), MagicMock(), MagicMock())), patch(
                "n8n.aziz.scripts.backtest.run_backtest", return_value=fake_result
            ), patch(
                "pandas.DataFrame.to_markdown", side_effect=ImportError("Missing optional dependency 'tabulate'")
            ), patch(
                "sys.argv",
                ["backtest.py", "--start", "2026-12-18", "--end", "2026-12-18", "--no-log-file"],
            ), patch("sys.stdout", out_buf), patch("sys.stderr", err_buf):
                main()
            stdout_text = out_buf.getvalue()
            self.assertIn("=== BACKTEST SUMMARY ===", stdout_text)
            self.assertIn("MCHP", stdout_text)
            self.assertIn("64.15", stdout_text)
        finally:
            configure_logging(log_file=None, verbose=False, quiet=False)


class TestAzizExecutionCore(unittest.TestCase):
    def test_compute_aziz_stop_floor_widening_and_atr_rejection(self):
        # Long: struct_stop = 108.20 - 0.05 = 108.15 (dist=0.23) < min_floor=max(0.20, 0.325, 0.45)=0.45
        stop_long = compute_aziz_stop(
            entry_price=108.38, vwap_at_entry=108.27, or_high=108.35, or_low=108.20, atr_14=3.0, is_long=True
        )
        self.assertEqual(stop_long, (107.93, 0.45))

        # Short: struct_stop = 50.15 + 0.05 = 50.20 (dist=0.20) < min_floor=max(0.20, 0.15, 0.30)=0.30
        stop_short = compute_aziz_stop(
            entry_price=50.00, vwap_at_entry=50.10, or_high=50.15, or_low=49.80, atr_14=2.0, is_long=False
        )
        self.assertEqual(stop_short, (50.30, 0.30))

        # Extended: 2R > atr_14 -> rejected (None)
        rejected = compute_aziz_stop(
            entry_price=110.00, vwap_at_entry=107.00, or_high=109.50, or_low=106.00, atr_14=4.0, is_long=True
        )
        self.assertIsNone(rejected)

    def test_simulate_aziz_scaleout_50_25_25_and_breakeven_ordering(self):
        entry_ts = datetime(2026, 12, 18, 9, 39, tzinfo=ET_TZ)

        # 1. T1 fills on bar 1 (low 99.80 stays above initial stop 99.00), then BE stop triggers first on bar 2
        bars_be = pd.DataFrame(
            [
                {"open": 100.10, "high": 101.20, "low": 99.80, "close": 100.80, "volume": 10000},
                {"open": 100.80, "high": 102.50, "low": 99.90, "close": 102.20, "volume": 10000},
            ],
            index=[
                datetime(2026, 12, 18, 9, 40, tzinfo=ET_TZ),
                datetime(2026, 12, 18, 9, 41, tzinfo=ET_TZ),
            ],
        )
        res_be = simulate_aziz_scaleout(
            bars_be, "TEST", "long", entry_price=100.00, entry_time=entry_ts,
            stop_price=99.00, stop_dist=1.00, qty=100, rr=2.0,
        )
        self.assertEqual(res_be["status"], "win")
        self.assertAlmostEqual(res_be["pnl"], 50.00, places=2)
        self.assertAlmostEqual(res_be["r_multiple"], 0.50, places=2)
        self.assertEqual(res_be["strategy"], "aziz")

        # 2. Full 3-leg win (50% @ +1R, 25% @ +2R, 25% @ +3R)
        bars_3leg = pd.DataFrame(
            [
                {"open": 100.20, "high": 101.10, "low": 100.10, "close": 101.05, "volume": 10000},
                {"open": 101.05, "high": 102.10, "low": 100.90, "close": 102.05, "volume": 10000},
                {"open": 102.05, "high": 103.20, "low": 101.90, "close": 103.00, "volume": 10000},
            ],
            index=[
                datetime(2026, 12, 18, 9, 40, tzinfo=ET_TZ),
                datetime(2026, 12, 18, 9, 41, tzinfo=ET_TZ),
                datetime(2026, 12, 18, 9, 42, tzinfo=ET_TZ),
            ],
        )
        res_3leg = simulate_aziz_scaleout(
            bars_3leg, "TEST", "long", entry_price=100.00, entry_time=entry_ts,
            stop_price=99.00, stop_dist=1.00, qty=100, rr=2.0,
        )
        self.assertEqual(res_3leg["status"], "win")
        self.assertAlmostEqual(res_3leg["pnl"], 175.00, places=2)
        self.assertAlmostEqual(res_3leg["r_multiple"], 1.75, places=2)

        # 3. Runner closes at 15:59 EOD close after T1 & T2
        bars_eod = pd.DataFrame(
            [
                {"open": 100.20, "high": 102.20, "low": 100.10, "close": 102.00, "volume": 10000},
                {"open": 102.00, "high": 102.60, "low": 101.80, "close": 102.40, "volume": 10000},
            ],
            index=[
                datetime(2026, 12, 18, 9, 40, tzinfo=ET_TZ),
                datetime(2026, 12, 18, 15, 59, tzinfo=ET_TZ),
            ],
        )
        res_eod = simulate_aziz_scaleout(
            bars_eod, "TEST", "long", entry_price=100.00, entry_time=entry_ts,
            stop_price=99.00, stop_dist=1.00, qty=100, rr=2.0,
        )
        self.assertEqual(res_eod["status"], "eod_close")
        self.assertAlmostEqual(res_eod["pnl"], 160.00, places=2)

        # 4. Tiny share counts (qty=1 and qty=3)
        res_q1 = simulate_aziz_scaleout(
            bars_3leg, "TEST", "long", entry_price=100.00, entry_time=entry_ts,
            stop_price=99.00, stop_dist=1.00, qty=1, rr=2.0,
        )
        self.assertEqual(res_q1["status"], "win")
        self.assertAlmostEqual(res_q1["pnl"], 1.00, places=2)

        res_q3 = simulate_aziz_scaleout(
            bars_3leg, "TEST", "long", entry_price=100.00, entry_time=entry_ts,
            stop_price=99.00, stop_dist=1.00, qty=3, rr=2.0,
        )
        self.assertEqual(res_q3["status"], "win")
        self.assertAlmostEqual(res_q3["pnl"], 7.00, places=2)

    def test_find_and_simulate_aziz_trade_orb_vwap_cutoff_and_filters(self):
        d = date(2026, 12, 18)
        metrics = {
            "EXHA": {"atr": 1.0, "avg_vol": 1_000_000, "move_3d_pct": 1.0, "prev_rvol": 1.0},
            "RECL": {"atr": 3.0, "avg_vol": 1_000_000, "move_3d_pct": 1.0, "prev_rvol": 1.0},
        }
        prev_closes = {"EXHA": 40.0, "RECL": 50.0}

        # EXHA has 5m OR 2.0 > ATR 1.0 -> SKIP (ATR Exhausted) even though Notes == In Play
        # RECL is WATCH / WAIT at 09:35 (52.50 < VWAP 52.80), wicks at 09:38 (close < or_high),
        # spikes extended at 09:40 (2R > ATR 3.0), then pulls back and confirms cleanly at 09:42!
        bars = _make_minute_df(
            {
                "EXHA": [
                    (datetime(2026, 12, 18, 8, 30, tzinfo=ET_TZ), 43.0, 43.2, 42.8, 43.0, 80000),
                    (datetime(2026, 12, 18, 9, 30, tzinfo=ET_TZ), 42.0, 44.0, 42.0, 43.5, 50000),
                    (datetime(2026, 12, 18, 9, 35, tzinfo=ET_TZ), 43.5, 43.6, 43.4, 43.5, 20000),
                    (datetime(2026, 12, 18, 9, 36, tzinfo=ET_TZ), 43.6, 45.0, 43.5, 44.9, 30000),
                ],
                "RECL": [
                    (datetime(2026, 12, 18, 8, 30, tzinfo=ET_TZ), 53.0, 53.2, 52.8, 53.0, 80000),
                    (datetime(2026, 12, 18, 9, 30, tzinfo=ET_TZ), 53.0, 53.2, 52.2, 52.4, 40000),
                    (datetime(2026, 12, 18, 9, 35, tzinfo=ET_TZ), 52.4, 52.6, 52.3, 52.5, 10000),
                    # Zero-volume bar must not divide by zero or confirm
                    (datetime(2026, 12, 18, 9, 37, tzinfo=ET_TZ), 53.3, 53.5, 53.2, 53.4, 0),
                    # Wick-only breakout (close 53.15 < 53.21) -> ignore
                    (datetime(2026, 12, 18, 9, 38, tzinfo=ET_TZ), 53.0, 53.35, 52.9, 53.15, 15000),
                    # Over-extended close (54.50 vs stop 52.15 => dist=2.35, 2R=4.70 > ATR 3.0) -> skip bar
                    (datetime(2026, 12, 18, 9, 40, tzinfo=ET_TZ), 53.2, 54.60, 53.1, 54.50, 15000),
                    # Clean ORB + VWAP confirmation (close 53.30 >= 53.21, above VWAP, 2R <= 3.0)
                    (datetime(2026, 12, 18, 9, 42, tzinfo=ET_TZ), 53.1, 53.40, 53.05, 53.30, 50000),
                    # Post-entry bar hits T1, T2, T3
                    (datetime(2026, 12, 18, 9, 45, tzinfo=ET_TZ), 53.35, 57.50, 53.20, 57.00, 50000),
                ],
            }
        )
        open_rows = evaluate_candidates_at_time(
            d, time(9, 35), metrics, prev_closes, bars,
            max_dollar_risk=2000.0, buying_power=400000.0, allow_short=False, enforce_price_filter=True,
        )
        trade = find_and_simulate_aziz_trade(
            open_rows, bars, d, equity=100000.0, risk_pct=2.0, rr=2.0, buying_power=400000.0, allow_short=False
        )
        self.assertIsNotNone(trade)
        self.assertEqual(trade["ticker"], "RECL")
        self.assertEqual(trade["entry_price"], 53.30)
        self.assertEqual(trade["status"], "win")
        self.assertGreater(trade["pnl"], 0)

        # Breakout after 11:30 cutoff returns None; confirmation with no subsequent bar returns None
        late_bars = _make_minute_df(
            {
                "RECL": [
                    (datetime(2026, 12, 18, 8, 30, tzinfo=ET_TZ), 53.0, 53.2, 52.8, 53.0, 80000),
                    (datetime(2026, 12, 18, 9, 30, tzinfo=ET_TZ), 53.0, 53.2, 52.2, 52.8, 40000),
                    (datetime(2026, 12, 18, 9, 35, tzinfo=ET_TZ), 52.8, 53.0, 52.7, 52.9, 10000),
                    (datetime(2026, 12, 18, 11, 31, tzinfo=ET_TZ), 53.1, 53.5, 53.0, 53.4, 50000),
                    (datetime(2026, 12, 18, 11, 35, tzinfo=ET_TZ), 53.4, 55.0, 53.3, 54.8, 50000),
                ]
            }
        )
        late_rows = evaluate_candidates_at_time(
            d, time(9, 35), {"RECL": metrics["RECL"]}, {"RECL": 50.0}, late_bars,
            max_dollar_risk=2000.0, buying_power=400000.0, allow_short=False, enforce_price_filter=True,
        )
        self.assertIsNone(
            find_and_simulate_aziz_trade(
                late_rows, late_bars, d, equity=100000.0, risk_pct=2.0, rr=2.0, buying_power=400000.0, allow_short=False
            )
        )

        # Confirmation on the last bar (no post-entry bars) returns None
        no_post_bars = _make_minute_df(
            {
                "RECL": [
                    (datetime(2026, 12, 18, 8, 30, tzinfo=ET_TZ), 53.0, 53.2, 52.8, 53.0, 80000),
                    (datetime(2026, 12, 18, 9, 30, tzinfo=ET_TZ), 53.0, 53.2, 52.2, 52.8, 40000),
                    (datetime(2026, 12, 18, 9, 35, tzinfo=ET_TZ), 52.8, 53.0, 52.7, 52.9, 10000),
                    (datetime(2026, 12, 18, 9, 40, tzinfo=ET_TZ), 53.1, 53.5, 53.0, 53.4, 50000),
                ]
            }
        )
        self.assertIsNone(
            find_and_simulate_aziz_trade(
                late_rows, no_post_bars, d, equity=100000.0, risk_pct=2.0, rr=2.0, buying_power=400000.0, allow_short=False
            )
        )

        # Cumulative zero-volume bars fall back running_vwap to close without ZeroDivisionError
        zero_vol_bars = _make_minute_df(
            {
                "ZVOL": [
                    (datetime(2026, 12, 18, 9, 30, tzinfo=ET_TZ), 53.0, 53.2, 52.2, 52.8, 0),
                    (datetime(2026, 12, 18, 9, 37, tzinfo=ET_TZ), 53.1, 53.5, 53.0, 53.4, 0),
                    (datetime(2026, 12, 18, 9, 40, tzinfo=ET_TZ), 53.4, 55.0, 53.3, 54.8, 10000),
                ]
            }
        )
        zvol_rows = [
            {
                "Ticker": "ZVOL",
                "Track": "Day 2-3 Cont.",
                "Price": 52.8,
                "Gap %": 0.0,
                "3D Move %": 12.0,
                "Bias": "WATCH / WAIT",
                "Notes": "In Play",
                "_or_high": 53.2,
                "_or_low": 52.2,
                "_atr": 5.0,
                "_directional_driver": 12.0,
            }
        ]
        # 09:37 has vol=0 -> running_vwap=53.4 (close > close is False), so only 09:40 confirms!
        zvol_trade = find_and_simulate_aziz_trade(
            zvol_rows, zero_vol_bars, d, equity=100000.0, risk_pct=2.0, rr=2.0, buying_power=400000.0, allow_short=False
        )
        self.assertIsNone(zvol_trade)

    def test_cli_strategy_default_and_run_backtest_aziz_end_to_end(self):
        parser = build_arg_parser()
        args_def = parser.parse_args(["--start", "2026-12-17", "--end", "2026-12-18"])
        self.assertEqual(args_def.strategy, "aziz")
        args_leg = parser.parse_args(["--start", "2026-12-17", "--end", "2026-12-18", "--strategy", "legacy"])
        self.assertEqual(args_leg.strategy, "legacy")

        prior_dates = [date(2026, 11, 20) + timedelta(days=i) for i in range(25)]
        daily_rows, daily_idx = [], []
        for d_i in prior_dates + [date(2026, 12, 17), date(2026, 12, 18)]:
            ts = datetime.combine(d_i, time(0, 0), tzinfo=ET_TZ)
            daily_idx.append(("SPY", ts))
            daily_rows.append({"open": 500.0, "high": 502.0, "low": 499.0, "close": 501.0, "volume": 50_000_000})
            for sym in ("STAL", "RUNN"):
                daily_idx.append((sym, ts))
                daily_rows.append({"open": 49.0, "high": 51.5, "low": 48.5, "close": 50.0, "volume": 2_000_000})
        daily_df = pd.DataFrame(
            daily_rows, index=pd.MultiIndex.from_tuples(daily_idx, names=["symbol", "timestamp"])
        )

        # Day 1 (2026-12-17): STAL (+10% gap) never breaks 5m OR high (56.0);
        # RUNN (+5% gap, WATCH / WAIT below VWAP at 09:35) reclaims & breaks 5m OR high (52.60) at 09:40 -> scales 50/25/25!
        # Day 2 (2026-12-18): RUNN (+4% gap) never confirms by 11:30 -> skipped in DB log-order, trades=1 total.
        min_df = _make_minute_df(
            {
                "STAL": [
                    (datetime(2026, 12, 17, 8, 30, tzinfo=ET_TZ), 54.5, 55.2, 54.4, 55.0, 80000),
                    (datetime(2026, 12, 17, 9, 30, tzinfo=ET_TZ), 55.0, 56.0, 54.8, 55.8, 40000),
                    (datetime(2026, 12, 17, 9, 35, tzinfo=ET_TZ), 55.8, 55.9, 55.5, 55.7, 20000),
                    (datetime(2026, 12, 17, 9, 40, tzinfo=ET_TZ), 55.7, 55.8, 55.2, 55.4, 20000),
                ],
                "RUNN": [
                    (datetime(2026, 12, 17, 8, 30, tzinfo=ET_TZ), 52.8, 53.0, 52.7, 52.9, 80000),
                    (datetime(2026, 12, 17, 9, 30, tzinfo=ET_TZ), 52.5, 52.6, 51.8, 52.0, 40000),
                    (datetime(2026, 12, 17, 9, 35, tzinfo=ET_TZ), 52.0, 52.3, 51.9, 52.1, 10000),
                    # Breaks 5m OR high (52.60) and closes > running VWAP (~52.58) at 09:40 -> stop = 51.75 (dist 1.00)
                    (datetime(2026, 12, 17, 9, 40, tzinfo=ET_TZ), 52.2, 52.80, 52.15, 52.75, 50000),
                    # T1=53.75, T2=54.75, T3=55.75
                    (datetime(2026, 12, 17, 9, 45, tzinfo=ET_TZ), 52.8, 56.00, 52.70, 55.90, 50000),
                    # Day 2: qualifies at 09:35 (actionable), never confirms by 11:30
                    (datetime(2026, 12, 18, 8, 30, tzinfo=ET_TZ), 51.8, 52.2, 51.7, 52.0, 80000),
                    (datetime(2026, 12, 18, 9, 30, tzinfo=ET_TZ), 52.0, 53.0, 51.8, 52.8, 40000),
                    (datetime(2026, 12, 18, 9, 35, tzinfo=ET_TZ), 52.8, 52.9, 52.6, 52.85, 10000),
                    (datetime(2026, 12, 18, 9, 45, tzinfo=ET_TZ), 52.8, 52.9, 52.5, 52.7, 10000),
                ],
            }
        )

        data_client = MagicMock()

        def fake_bars(req):
            resp = MagicMock()
            req_syms = list(req.symbol_or_symbols)
            if str(req.timeframe).endswith("Day"):
                resp.df = daily_df[daily_df.index.get_level_values(0).isin(req_syms)]
            else:
                sub = min_df[min_df.index.get_level_values(0).isin(req_syms)]
                ts_idx = sub.index.get_level_values(1).tz_convert("UTC")
                s_ts = pd.Timestamp(req.start)
                e_ts = pd.Timestamp(req.end)
                start_utc = s_ts.tz_localize("UTC") if s_ts.tzinfo is None else s_ts.tz_convert("UTC")
                end_utc = e_ts.tz_localize("UTC") if e_ts.tzinfo is None else e_ts.tz_convert("UTC")
                resp.df = sub[(ts_idx >= start_utc) & (ts_idx <= end_utc)]
            return resp

        data_client.get_stock_bars.side_effect = fake_bars

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "aziz.csv")
            db_path = os.path.join(tmpdir, "aziz.db")
            with patch("n8n.aziz.scripts.backtest.resolve_scan_symbols", return_value=["STAL", "RUNN"]):
                res = run_backtest(
                    MagicMock(), data_client, MagicMock(),
                    date(2026, 12, 17), date(2026, 12, 18), DataFeed.SIP,
                    csv_path=csv_path, db_path=db_path, strategy="aziz",
                )

            self.assertEqual(res["summary"]["trades"], 1)
            self.assertEqual(res["trades"][0]["ticker"], "RUNN")
            self.assertEqual(res["trades"][0]["strategy"], "aziz")
            self.assertGreater(res["summary"]["ending_equity"], 100000.0)

            with open(csv_path, "r", encoding="utf-8") as fh:
                csv_rows = list(csv.DictReader(fh))
            self.assertEqual(len(csv_rows), 1)
            self.assertEqual(csv_rows[0]["strategy"], "aziz")

            conn = sqlite3.connect(db_path)
            day2_order = conn.execute(
                "SELECT order_action FROM stock_picks WHERE run_date='2026-12-18' AND pass_type='09:35 ET' AND ticker='RUNN'"
            ).fetchone()
            conn.close()
            self.assertIsNotNone(day2_order)
            self.assertEqual(day2_order[0], "skipped")

    def test_review_fixes_extreme_reversal_short_skip_atr_unmasked_and_zero_qty(self):
        d = date(2026, 12, 18)
        # 1. EXTREME REVERSAL SHORT must be blocked when allow_short=False
        ers_bars = _make_minute_df(
            {
                "ERS": [
                    (datetime(2026, 12, 18, 9, 30, tzinfo=ET_TZ), 50.0, 50.5, 50.0, 50.2, 40000),
                    (datetime(2026, 12, 18, 9, 36, tzinfo=ET_TZ), 50.0, 50.1, 49.6, 49.7, 50000),
                    (datetime(2026, 12, 18, 9, 40, tzinfo=ET_TZ), 49.7, 49.8, 48.0, 48.2, 50000),
                ]
            }
        )
        ers_rows = [
            {
                "Ticker": "ERS",
                "Track": "Day 1 Gapper",
                "Price": 50.1,
                "Gap %": 18.0,
                "3D Move %": 18.0,
                "Bias": "EXTREME REVERSAL SHORT",
                "Notes": "In Play",
                "_or_high": 50.5,
                "_or_low": 50.0,
                "_atr": 5.0,
                "_directional_driver": 18.0,
            }
        ]
        self.assertIsNone(
            find_and_simulate_aziz_trade(
                ers_rows, ers_bars, d, equity=100000.0, risk_pct=2.0, rr=2.0, buying_power=400000.0, allow_short=False
            )
        )

        # 2. Unmasked SKIP (ATR Exhausted) check: Notes == "In Play", 2R <= ATR, and post-entry bars exist
        skip_bars = _make_minute_df(
            {
                "SKIP": [
                    (datetime(2026, 12, 18, 9, 30, tzinfo=ET_TZ), 50.1, 50.5, 50.0, 50.3, 40000),
                    (datetime(2026, 12, 18, 9, 36, tzinfo=ET_TZ), 50.4, 50.9, 50.3, 50.8, 50000),
                    (datetime(2026, 12, 18, 9, 40, tzinfo=ET_TZ), 50.8, 53.0, 50.7, 52.8, 50000),
                ]
            }
        )
        skip_rows = [
            {
                "Ticker": "SKIP",
                "Track": "Day 1 Gapper",
                "Price": 50.3,
                "Gap %": 5.0,
                "3D Move %": 5.0,
                "Bias": "SKIP (ATR Exhausted)",
                "Notes": "In Play",
                "_or_high": 50.5,
                "_or_low": 50.0,
                "_atr": 5.0,
                "_directional_driver": 5.0,
            }
        ]
        self.assertIsNone(
            find_and_simulate_aziz_trade(
                skip_rows, skip_bars, d, equity=100000.0, risk_pct=2.0, rr=2.0, buying_power=400000.0, allow_short=False
            )
        )

        # 3. Buying power < entry_price yields qty == 0 -> skips costly ticker cleanly and trades cheaper one
        bp_bars = _make_minute_df(
            {
                "EXP": [
                    (datetime(2026, 12, 18, 9, 30, tzinfo=ET_TZ), 99.0, 100.0, 98.5, 99.5, 40000),
                    (datetime(2026, 12, 18, 9, 36, tzinfo=ET_TZ), 100.0, 101.2, 99.9, 101.0, 50000),
                    (datetime(2026, 12, 18, 9, 40, tzinfo=ET_TZ), 101.0, 106.0, 100.8, 105.5, 50000),
                ],
                "CHEP": [
                    (datetime(2026, 12, 18, 9, 30, tzinfo=ET_TZ), 19.5, 20.0, 19.0, 19.6, 40000),
                    (datetime(2026, 12, 18, 9, 36, tzinfo=ET_TZ), 19.8, 20.5, 19.7, 20.4, 50000),
                    (datetime(2026, 12, 18, 9, 40, tzinfo=ET_TZ), 20.4, 25.0, 20.3, 24.8, 50000),
                ],
            }
        )
        bp_rows = [
            {
                "Ticker": "EXP",
                "Track": "Day 1 Gapper",
                "Price": 99.5,
                "Gap %": 8.0,
                "3D Move %": 8.0,
                "Bias": "LONG (Buy)",
                "Notes": "In Play",
                "_or_high": 100.0,
                "_or_low": 98.5,
                "_atr": 8.0,
                "_directional_driver": 8.0,
            },
            {
                "Ticker": "CHEP",
                "Track": "Day 1 Gapper",
                "Price": 19.6,
                "Gap %": 4.0,
                "3D Move %": 4.0,
                "Bias": "LONG (Buy)",
                "Notes": "In Play",
                "_or_high": 20.0,
                "_or_low": 19.0,
                "_atr": 5.0,
                "_directional_driver": 4.0,
            },
        ]
        # With buying_power=10.0, both yield qty == 0 -> returns None cleanly
        self.assertIsNone(
            find_and_simulate_aziz_trade(
                bp_rows, bp_bars, d, equity=100000.0, risk_pct=2.0, rr=2.0, buying_power=10.0, allow_short=False
            )
        )
        # With buying_power=45.0, EXP yields qty == 0 (skipped) and CHEP trades qty=2
        bp_trade = find_and_simulate_aziz_trade(
            bp_rows, bp_bars, d, equity=100000.0, risk_pct=2.0, rr=2.0, buying_power=45.0, allow_short=False
        )
        self.assertIsNotNone(bp_trade)
        self.assertEqual(bp_trade["ticker"], "CHEP")
        self.assertEqual(bp_trade["qty"], 2)


class TestZba2024Strategy(unittest.TestCase):
    def test_zba2024_cli_flags_and_end_to_end_rules(self):
        parser = build_arg_parser()
        args_zba = parser.parse_args(["--strategy", "zba2024", "--start", "2026-11-09", "--end", "2026-11-10"])
        self.assertEqual(args_zba.strategy, "zba2024")
        self.assertAlmostEqual(args_zba.max_leverage, 1.0, places=4)
        self.assertIsNone(args_zba.risk_pct)

        # Build 15 prior completed trading days + 2026-11-10 simulation day
        prior_days = []
        cur = date(2026, 10, 19)
        while len(prior_days) < 15:
            if cur.weekday() < 5:
                prior_days.append(cur)
            cur += timedelta(days=1)
        sim_day = date(2026, 11, 10)

        daily_rows, daily_idx = [], []
        for d_i in prior_days + [sim_day]:
            ts = datetime.combine(d_i, time(0, 0), tzinfo=ET_TZ)
            for sym in ("LONG", "STOP", "BEAR", "DOJI"):
                daily_idx.append((sym, ts))
                daily_rows.append(
                    {"open": 49.0, "high": 51.0, "low": 49.0, "close": 50.0, "volume": 2_000_000}
                )
        daily_df = pd.DataFrame(
            daily_rows, index=pd.MultiIndex.from_tuples(daily_idx, names=["symbol", "timestamp"])
        )

        # ATR(14) = 2.0 -> 0.10 * ATR = 0.20
        m5_spec = {}
        for sym in ("LONG", "STOP", "BEAR", "DOJI"):
            bars = [
                (datetime.combine(d_i, time(9, 30), tzinfo=ET_TZ), 50.0, 50.5, 49.5, 50.2, 100_000)
                for d_i in prior_days[-14:]
            ]
            m5_spec[sym] = bars

        # LONG: bullish 5m OR (50.0 -> 50.5, high 51.0, low 49.8), breaks 51.0 at 09:40, runs to 53.0 EoD
        m5_spec["LONG"].extend([
            (datetime.combine(sim_day, time(9, 30), tzinfo=ET_TZ), 50.0, 51.0, 49.8, 50.6, 200_000),
            (datetime.combine(sim_day, time(9, 35), tzinfo=ET_TZ), 50.6, 51.2, 50.9, 51.1, 80_000),
            (datetime.combine(sim_day, time(15, 55), tzinfo=ET_TZ), 52.5, 53.1, 52.4, 53.0, 90_000),
        ])
        # STOP: bullish 5m OR (50 -> 50.8, high 51.0), breaks 51.0 at 09:35, stopped at 51.0 - 0.20 = 50.80 at 09:40
        m5_spec["STOP"].extend([
            (datetime.combine(sim_day, time(9, 30), tzinfo=ET_TZ), 50.0, 51.0, 49.9, 50.8, 250_000),
            (datetime.combine(sim_day, time(9, 35), tzinfo=ET_TZ), 50.85, 51.2, 50.85, 51.1, 60_000),
            (datetime.combine(sim_day, time(9, 40), tzinfo=ET_TZ), 51.1, 51.1, 50.70, 50.75, 60_000),
        ])
        # BEAR: bearish 5m OR (50.5 -> 49.5, low 49.0), breaks 49.0 at 09:35 without hitting 49.20 stop, closes 47.0 EoD
        m5_spec["BEAR"].extend([
            (datetime.combine(sim_day, time(9, 30), tzinfo=ET_TZ), 50.5, 50.6, 49.0, 49.5, 300_000),
            (datetime.combine(sim_day, time(9, 35), tzinfo=ET_TZ), 49.1, 49.15, 48.8, 48.9, 70_000),
            (datetime.combine(sim_day, time(15, 55), tzinfo=ET_TZ), 47.2, 47.3, 46.9, 47.0, 80_000),
        ])
        # DOJI: close == open -> skipped cleanly
        m5_spec["DOJI"].extend([
            (datetime.combine(sim_day, time(9, 30), tzinfo=ET_TZ), 50.0, 51.0, 49.0, 50.0, 400_000),
            (datetime.combine(sim_day, time(9, 35), tzinfo=ET_TZ), 50.2, 52.0, 50.1, 51.9, 70_000),
        ])

        m5_df = _make_minute_df(m5_spec)
        data_client = MagicMock()

        def fake_bars(req):
            resp = MagicMock()
            if str(req.timeframe) == "1Day":
                resp.df = daily_df
            else:
                resp.df = m5_df
            return resp

        data_client.get_stock_bars.side_effect = fake_bars

        with patch("n8n.aziz.scripts.backtest.resolve_scan_symbols", return_value=["LONG", "STOP", "BEAR", "DOJI"]), \
             patch("n8n.aziz.scripts.backtest.get_trading_days", return_value=[sim_day]):
            res_long_only = run_backtest(
                MagicMock(), data_client, MagicMock(),
                sim_day, sim_day, DataFeed.SIP,
                starting_equity=100_000.0,
                risk_pct=1.0,
                allow_short=False,
                strategy="zba2024",
            )

        trades_by_sym = {t["ticker"]: t for t in res_long_only["trades"]}
        self.assertEqual(set(trades_by_sym.keys()), {"LONG", "STOP"})
        self.assertEqual(trades_by_sym["LONG"]["status"], "eod_close")
        self.assertAlmostEqual(trades_by_sym["LONG"]["entry_price"], 51.0, places=2)
        self.assertAlmostEqual(trades_by_sym["LONG"]["stop_price"], 50.80, places=2)
        self.assertAlmostEqual(trades_by_sym["LONG"]["exit_price"], 53.0, places=2)
        self.assertEqual(trades_by_sym["LONG"]["qty"], 98)  # 1.0x / 20 slots = $5,000 -> 98 sh @ $51
        self.assertEqual(trades_by_sym["STOP"]["status"], "loss")
        self.assertAlmostEqual(trades_by_sym["STOP"]["exit_price"], 50.80, places=2)

        # Verify --allow-short enables BEAR short ORB below 49.0 -> stop 49.20 -> EoD 47.0
        with patch("n8n.aziz.scripts.backtest.resolve_scan_symbols", return_value=["LONG", "STOP", "BEAR", "DOJI"]), \
             patch("n8n.aziz.scripts.backtest.get_trading_days", return_value=[sim_day]):
            res_with_short = run_backtest(
                MagicMock(), data_client, MagicMock(),
                sim_day, sim_day, DataFeed.SIP,
                starting_equity=100_000.0,
                risk_pct=1.0,
                allow_short=True,
                strategy="zba2024",
            )
        trades_short_by_sym = {t["ticker"]: t for t in res_with_short["trades"]}
        self.assertIn("BEAR", trades_short_by_sym)
        self.assertEqual(trades_short_by_sym["BEAR"]["side"], "short")
        self.assertEqual(trades_short_by_sym["BEAR"]["status"], "eod_close")
        self.assertAlmostEqual(trades_short_by_sym["BEAR"]["entry_price"], 49.0, places=2)
        self.assertAlmostEqual(trades_short_by_sym["BEAR"]["stop_price"], 49.20, places=2)
        self.assertAlmostEqual(trades_short_by_sym["BEAR"]["exit_price"], 47.0, places=2)

        # Same-bar entry+stop must exit at stop_price (not prior bar open below stop_price)
        from n8n.aziz.scripts.backtest import simulate_zba_orb_trade

        same_bar_df = _make_minute_df(
            {
                "GAP": [
                    (datetime(2026, 11, 10, 9, 35, tzinfo=ET_TZ), 49.50, 51.20, 49.40, 50.20, 100_000),
                ]
            }
        ).loc["GAP"]
        same_res = simulate_zba_orb_trade(
            intraday_bars_df=same_bar_df,
            ticker="GAP",
            side="long",
            entry_price=51.00,
            stop_price=50.80,
            qty=100,
            rank=1,
            rvol=2.0,
        )
        self.assertEqual(same_res["status"], "loss")
        self.assertAlmostEqual(same_res["exit_price"], 50.80, places=2)
        self.assertAlmostEqual(same_res["r_multiple"], -1.0, places=2)

    def test_zba2024_returns_daily_equity_curve_and_spy_benchmark(self):
        prior_days = []
        cur = date(2026, 10, 19)
        while len(prior_days) < 15:
            if cur.weekday() < 5:
                prior_days.append(cur)
            cur += timedelta(days=1)
        day1 = date(2026, 11, 10)
        day2 = date(2026, 11, 11)

        daily_rows, daily_idx = [], []
        for d_i in prior_days:
            ts = datetime.combine(d_i, time(0, 0), tzinfo=ET_TZ)
            daily_idx.append(("SPY", ts))
            daily_rows.append({"open": 500.0, "high": 501.0, "low": 499.0, "close": 500.0, "volume": 50_000_000})
            daily_idx.append(("AAPL", ts))
            daily_rows.append({"open": 99.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 2_000_000})
        for d_i, spy_c in ((day1, 505.0), (day2, 510.0)):
            ts = datetime.combine(d_i, time(0, 0), tzinfo=ET_TZ)
            daily_idx.append(("SPY", ts))
            daily_rows.append({"open": 500.0, "high": spy_c, "low": 499.0, "close": spy_c, "volume": 50_000_000})
            daily_idx.append(("AAPL", ts))
            daily_rows.append({"open": 99.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 2_000_000})
        daily_df = pd.DataFrame(
            daily_rows, index=pd.MultiIndex.from_tuples(daily_idx, names=["symbol", "timestamp"])
        )

        m5_bars = [
            (datetime.combine(d_i, time(9, 30), tzinfo=ET_TZ), 100.0, 100.5, 99.5, 100.2, 100_000)
            for d_i in prior_days[-14:]
        ] + [
            (datetime.combine(day1, time(9, 30), tzinfo=ET_TZ), 100.0, 101.0, 99.8, 100.8, 250_000),
            (datetime.combine(day1, time(9, 35), tzinfo=ET_TZ), 100.9, 102.5, 100.85, 102.0, 90_000),
            (datetime.combine(day1, time(15, 55), tzinfo=ET_TZ), 102.5, 103.0, 102.4, 103.0, 90_000),
            (datetime.combine(day2, time(9, 30), tzinfo=ET_TZ), 100.0, 101.0, 99.8, 100.8, 250_000),
            (datetime.combine(day2, time(9, 35), tzinfo=ET_TZ), 100.9, 101.5, 100.9, 101.4, 80_000),
            (datetime.combine(day2, time(15, 55), tzinfo=ET_TZ), 101.5, 102.0, 101.4, 102.0, 80_000),
        ]
        m5_df = _make_minute_df({"AAPL": m5_bars})
        data_client = MagicMock()

        def fake_bars(req):
            resp = MagicMock()
            syms = list(req.symbol_or_symbols)
            if str(req.timeframe) == "1Day":
                resp.df = daily_df[daily_df.index.get_level_values(0).isin(syms)]
            else:
                resp.df = m5_df
            return resp

        data_client.get_stock_bars.side_effect = fake_bars

        with patch("n8n.aziz.scripts.backtest.resolve_scan_symbols", return_value=["AAPL"]), \
             patch("n8n.aziz.scripts.backtest.get_trading_days", return_value=[day1, day2]):
            res = run_backtest(
                MagicMock(), data_client, MagicMock(),
                day1, day2, DataFeed.SIP,
                starting_equity=100_000.0,
                risk_pct=1.0,
                strategy="zba2024",
            )

        self.assertIn("equity_curve", res)
        self.assertEqual([p["date"] for p in res["equity_curve"]], ["2026-11-10", "2026-11-11"])
        self.assertIn("benchmark", res)
        bm = res["benchmark"]
        self.assertIsNotNone(bm)
        # SPY moved 500 -> 510 (+2.00% over day1+day2)
        self.assertAlmostEqual(bm["spy_return_pct"], 2.0, places=2)
        self.assertAlmostEqual(bm["spy_ending_equity"], 102_000.0, places=2)
        self.assertEqual(len(bm["equity_curve"]), 2)
        self.assertAlmostEqual(
            bm["excess_return_pct"],
            round(res["summary"]["total_return_pct"] - bm["spy_return_pct"], 2),
            places=2,
        )
        # Detailed portfolio & SPY ratios present and finite
        s = res["summary"]
        for key in (
            "wins",
            "losses",
            "win_rate_pct",
            "avg_win_pnl",
            "avg_loss_pnl",
            "expectancy_pnl",
            "trade_sharpe",
            "sharpe_ratio",
            "annualized_return_pct",
            "max_drawdown_pct",
            "max_drawdown_duration_days",
            "exposed_days",
            "max_win_streak",
            "max_loss_streak",
        ):
            self.assertIn(key, s)
        self.assertEqual(s["wins"], 2)
        self.assertEqual(s["losses"], 0)
        self.assertEqual(s["win_rate_pct"], 100.0)
        self.assertEqual(s["max_win_streak"], 2)
        self.assertEqual(s["exposed_days"], 2)
        for key in ("spy_sharpe", "spy_sortino", "spy_calmar", "spy_annualized_return_pct", "spy_max_drawdown_duration_days"):
            self.assertIn(key, bm)

    def test_compute_portfolio_metrics_detailed_ratios_and_streaks(self):
        sample_trades = [
            {"status": "win", "side": "long", "entry_price": 100.0, "qty": 10, "pnl": 200.0, "r_multiple": 2.0},
            {"status": "loss", "side": "long", "entry_price": 100.0, "qty": 10, "pnl": -100.0, "r_multiple": -1.0},
            {"status": "loss", "side": "short", "entry_price": 50.0, "qty": 20, "pnl": -100.0, "r_multiple": -1.0},
            {"status": "eod_close", "side": "short", "entry_price": 50.0, "qty": 20, "pnl": 400.0, "r_multiple": 4.0},
        ]
        m = compute_portfolio_metrics(sample_trades, 100_000.0)
        self.assertEqual(m["wins"], 2)
        self.assertEqual(m["losses"], 2)
        self.assertEqual(m["win_rate_pct"], 50.0)
        self.assertAlmostEqual(m["avg_win_pnl"], 300.0, places=2)
        self.assertAlmostEqual(m["avg_loss_pnl"], -100.0, places=2)
        self.assertAlmostEqual(m["payoff_ratio"], 3.0, places=2)
        self.assertAlmostEqual(m["expectancy_pnl"], 100.0, places=2)
        self.assertAlmostEqual(m["profit_factor"], 3.0, places=2)
        self.assertEqual(m["max_win_streak"], 1)
        self.assertEqual(m["max_loss_streak"], 2)
        self.assertEqual(m["long_trades"], 2)
        self.assertAlmostEqual(m["long_win_rate_pct"], 50.0, places=2)
        self.assertEqual(m["short_trades"], 2)
        self.assertAlmostEqual(m["short_win_rate_pct"], 50.0, places=2)
        self.assertGreater(m["trade_sharpe"], 0.0)

    def test_zba2024_uses_1min_bars_for_execution_to_avoid_5m_same_bar_false_stop(self):
        prior_days = []
        cur = date(2026, 10, 19)
        while len(prior_days) < 15:
            if cur.weekday() < 5:
                prior_days.append(cur)
            cur += timedelta(days=1)
        sim_day = date(2026, 11, 10)

        daily_rows, daily_idx = [], []
        for d_i in prior_days + [sim_day]:
            ts = datetime.combine(d_i, time(0, 0), tzinfo=ET_TZ)
            daily_idx.append(("ORB1M", ts))
            daily_rows.append({"open": 99.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 2_000_000})
        daily_df = pd.DataFrame(
            daily_rows, index=pd.MultiIndex.from_tuples(daily_idx, names=["symbol", "timestamp"])
        )

        # 5Min bars: 09:35 bar spans [100.50 .. 102.00], which falsely looks like entry+stop collision on 5m
        m5_bars = [
            (datetime.combine(d_i, time(9, 30), tzinfo=ET_TZ), 100.0, 100.5, 99.5, 100.2, 100_000)
            for d_i in prior_days[-14:]
        ] + [
            (datetime.combine(sim_day, time(9, 30), tzinfo=ET_TZ), 100.0, 101.0, 99.8, 100.8, 250_000),
            (datetime.combine(sim_day, time(9, 35), tzinfo=ET_TZ), 100.6, 102.0, 100.5, 101.9, 100_000),
            (datetime.combine(sim_day, time(15, 55), tzinfo=ET_TZ), 103.5, 104.1, 103.4, 104.0, 100_000),
        ]
        m5_df = _make_minute_df({"ORB1M": m5_bars})

        # 1Min bars: 09:35 dips below stop BEFORE 09:36 breakout -> real winner!
        m1_df = _make_minute_df(
            {
                "ORB1M": [
                    (datetime(2026, 11, 10, 9, 35, tzinfo=ET_TZ), 100.6, 100.9, 100.5, 100.85, 30_000),
                    (datetime(2026, 11, 10, 9, 36, tzinfo=ET_TZ), 100.9, 102.0, 100.9, 101.9, 40_000),
                    (datetime(2026, 11, 10, 15, 59, tzinfo=ET_TZ), 103.8, 104.1, 103.7, 104.0, 50_000),
                ]
            }
        )

        requested_tfs = []
        m5_requests = []
        data_client = MagicMock()

        def fake_bars(req):
            requested_tfs.append(str(req.timeframe))
            if str(req.timeframe) == "5Min":
                m5_requests.append(req)
            resp = MagicMock()
            tf_str = str(req.timeframe)
            if tf_str == "1Day":
                resp.df = daily_df if "ORB1M" in list(req.symbol_or_symbols) else pd.DataFrame()
            elif tf_str == "5Min":
                resp.df = m5_df
            else:
                resp.df = m1_df
            return resp

        data_client.get_stock_bars.side_effect = fake_bars

        with patch("n8n.aziz.scripts.backtest.resolve_scan_symbols", return_value=["ORB1M"]), \
             patch("n8n.aziz.scripts.backtest.get_trading_days", return_value=[sim_day]):
            res = run_backtest(
                MagicMock(), data_client, MagicMock(),
                sim_day, sim_day, DataFeed.SIP,
                starting_equity=100_000.0,
                risk_pct=1.0,
                strategy="zba2024",
            )

        self.assertIn("1Min", requested_tfs)
        self.assertTrue(m5_requests)
        # 5Min requests must be bounded to narrow [09:30, 09:34] OR windows (never multi-week 16:00 full sessions)
        for req in m5_requests:
            s_et = req.start.astimezone(ET_TZ)
            e_et = req.end.astimezone(ET_TZ)
            self.assertEqual(s_et.date(), e_et.date())
            self.assertLessEqual(e_et.time(), time(9, 34))
        self.assertEqual(len(res["trades"]), 1)
        t = res["trades"][0]
        self.assertEqual(t["status"], "eod_close")
        self.assertEqual(t["fill_time"], "09:36")
        self.assertAlmostEqual(t["exit_price"], 104.0, places=2)
        self.assertGreater(t["pnl"], 0.0)

    def test_zba2024_cli_and_run_backtest_forward_exclude_etfs_default(self):
        parser = build_arg_parser()
        args_default = parser.parse_args(["--strategy", "zba2024"])
        self.assertFalse(args_default.include_etfs)
        args_inc = parser.parse_args(["--strategy", "zba2024", "--include-etfs"])
        self.assertTrue(args_inc.include_etfs)

        with patch("n8n.aziz.scripts.backtest.resolve_scan_symbols", return_value=[]) as mock_res:
            run_backtest(
                MagicMock(), MagicMock(), MagicMock(),
                date(2026, 11, 10), date(2026, 11, 10), DataFeed.SIP,
                strategy="zba2024",
            )
            mock_res.assert_called_once()
            self.assertTrue(mock_res.call_args.kwargs.get("exclude_etfs"))

    def test_zba2024_filters_gap_down_open_price_at_or_below_5(self):
        prior_days = []
        cur = date(2026, 10, 19)
        while len(prior_days) < 15:
            if cur.weekday() < 5:
                prior_days.append(cur)
            cur += timedelta(days=1)
        sim_day = date(2026, 11, 10)

        daily_rows, daily_idx = [], []
        for d_i in prior_days + [sim_day]:
            ts = datetime.combine(d_i, time(0, 0), tzinfo=ET_TZ)
            for sym, c_px in (("GAPDN", 6.0), ("VALID", 12.0)):
                daily_idx.append((sym, ts))
                daily_rows.append({"open": c_px - 0.5, "high": c_px + 0.5, "low": c_px - 0.5, "close": c_px, "volume": 2_000_000})
        daily_df = pd.DataFrame(
            daily_rows, index=pd.MultiIndex.from_tuples(daily_idx, names=["symbol", "timestamp"])
        )

        m5_bars = {"GAPDN": [], "VALID": []}
        for d_i in prior_days[-14:]:
            ts = datetime.combine(d_i, time(9, 30), tzinfo=ET_TZ)
            m5_bars["GAPDN"].append((ts, 6.0, 6.1, 5.9, 6.05, 100_000))
            m5_bars["VALID"].append((ts, 12.0, 12.2, 11.8, 12.1, 100_000))
        # GAPDN gaps down to open at $4.50 (<= $5) with 5x RVOL; VALID opens at $12.00 with 2x RVOL
        sim_0930 = datetime.combine(sim_day, time(9, 30), tzinfo=ET_TZ)
        m5_bars["GAPDN"].append((sim_0930, 4.50, 4.70, 4.40, 4.65, 500_000))
        m5_bars["VALID"].append((sim_0930, 12.00, 12.20, 11.90, 12.15, 200_000))
        m5_df = _make_minute_df(m5_bars)

        m1_df = _make_minute_df(
            {
                "GAPDN": [
                    (datetime(2026, 11, 10, 9, 35, tzinfo=ET_TZ), 4.68, 4.80, 4.65, 4.75, 50_000),
                    (datetime(2026, 11, 10, 15, 59, tzinfo=ET_TZ), 4.80, 4.90, 4.75, 4.85, 50_000),
                ],
                "VALID": [
                    (datetime(2026, 11, 10, 9, 35, tzinfo=ET_TZ), 12.18, 12.40, 12.15, 12.35, 50_000),
                    (datetime(2026, 11, 10, 15, 59, tzinfo=ET_TZ), 12.50, 12.60, 12.45, 12.55, 50_000),
                ],
            }
        )

        data_client = MagicMock()

        def fake_bars(req):
            resp = MagicMock()
            tf_str = str(req.timeframe)
            if tf_str == "1Day":
                resp.df = daily_df if "VALID" in list(req.symbol_or_symbols) else pd.DataFrame()
            elif tf_str == "5Min":
                resp.df = m5_df
            else:
                resp.df = m1_df
            return resp

        data_client.get_stock_bars.side_effect = fake_bars

        with patch("n8n.aziz.scripts.backtest.resolve_scan_symbols", return_value=["GAPDN", "VALID"]), \
             patch("n8n.aziz.scripts.backtest.get_trading_days", return_value=[sim_day]):
            res_filtered = run_backtest(
                MagicMock(), data_client, MagicMock(),
                sim_day, sim_day, DataFeed.SIP,
                strategy="zba2024",
                enforce_price_filter=True,
            )
            res_unfiltered = run_backtest(
                MagicMock(), data_client, MagicMock(),
                sim_day, sim_day, DataFeed.SIP,
                strategy="zba2024",
                enforce_price_filter=False,
            )

        self.assertEqual([t["ticker"] for t in res_filtered["trades"]], ["VALID"])
        self.assertEqual({t["ticker"] for t in res_unfiltered["trades"]}, {"GAPDN", "VALID"})

    def test_precompute_zba_daily_series_matches_calculate_zba_daily_stats(self):
        from n8n.aziz.scripts.orb_screener import LOOKBACK_DAYS, calculate_zba_daily_stats

        # Generate 25 trading days with varying ranges & volumes, stored in UTC out-of-order
        utc = ZoneInfo("UTC")
        days = []
        cur = date(2026, 10, 1)
        while len(days) < 25:
            if cur.weekday() < 5:
                days.append(cur)
            cur += timedelta(days=1)

        rows, idx = [], []
        for i, d in enumerate(reversed(days)):
            ts = datetime.combine(d, time(4, 0), tzinfo=utc)  # 00:00 ET / 23:00 prev day edge checked below
            idx.append(ts)
            rows.append({
                "open": 50.0 + i * 0.4,
                "high": 52.0 + i * 0.6,
                "low": 49.0 + i * 0.3,
                "close": 51.0 + i * 0.5,
                "volume": 1_000_000 + i * 75_000,
            })
        sym_df = pd.DataFrame(rows, index=pd.DatetimeIndex(idx))
        series = precompute_zba_daily_series(sym_df, period=LOOKBACK_DAYS)
        self.assertIsNotNone(series)

        for d in days:
            expected = calculate_zba_daily_stats(sym_df, run_date=d, period=LOOKBACK_DAYS)
            actual = lookup_zba_daily_stats(series, run_date=d, period=LOOKBACK_DAYS)
            if expected is None:
                self.assertIsNone(actual, f"Mismatch at {d}")
            else:
                self.assertIsNotNone(actual, f"Expected stats at {d}")
                self.assertAlmostEqual(actual["prev_close"], expected["prev_close"], places=9)
                self.assertAlmostEqual(actual["avg_daily_vol_14"], expected["avg_daily_vol_14"], places=6)
                self.assertAlmostEqual(actual["atr_14"], expected["atr_14"], places=9)
