import json
import os
import sqlite3
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd

_WORKTREE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_FBPA_SWING_DIR = os.path.join(_WORKTREE_ROOT, "n8n", "fbpa-swing")
if _FBPA_SWING_DIR not in sys.path:
    sys.path.insert(0, _FBPA_SWING_DIR)

from alpaca.data.enums import DataFeed
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import StopOrderRequest

from scripts.evaluate_daily import (
    DEFAULT_STOP_LOSS_PCT,
    build_arg_parser,
    main,
    run_daily_evaluation,
    validate_args,
)
from scripts.fbpa_engine import DecisionCard, PolicyConfig
from scripts.log_run import init_db, insert_pending_order, upsert_position_open

ET_TZ = ZoneInfo("America/New_York")


def _make_bar(day_d: date, o: float, h: float, low: float, c: float, v: float) -> SimpleNamespace:
    ts = datetime(day_d.year, day_d.month, day_d.day, 5, 0, tzinfo=timezone.utc)
    return SimpleNamespace(timestamp=ts, open=o, high=h, low=low, close=c, volume=v)


def _make_bars_response(symbol_series: dict[str, list[SimpleNamespace]]) -> SimpleNamespace:
    return SimpleNamespace(data=symbol_series)


def _make_series_bars(
    days: list[date],
    closes: list[float],
    volumes: list[float] | None = None,
) -> list[SimpleNamespace]:
    vols = volumes or [1_000_000.0] * len(days)
    return [
        _make_bar(d, c * 0.99, c * 1.01, c * 0.98, c, v)
        for d, c, v in zip(days, closes, vols)
    ]


def _make_article(symbol: str, created_et: datetime, headline: str, summary: str = "Filing details") -> SimpleNamespace:
    return SimpleNamespace(
        symbols=[symbol],
        created_at=created_et.astimezone(timezone.utc),
        headline=headline,
        summary=summary,
        source="benzinga",
    )


def _build_fake_llm(responses_by_entity_or_role):
    """Build a deterministic LLM caller dispatching on system prompt and call order."""
    calls: list[dict[str, object]] = []

    def _caller(system_prompt: str, user_payload: str, model: str, temperature: float, api_key: str) -> str:
        payload = json.loads(user_payload)
        if "News Analyst" in system_prompt:
            role = "fact"
        elif "Market Strategist" in system_prompt:
            role = "price"
        elif "Targeted Audit" in system_prompt:
            role = "audit"
        else:
            role = "manager"
        calls.append({"role": role, "payload": payload, "model": model, "temperature": temperature})
        return responses_by_entity_or_role(role, payload, calls)

    _caller.calls = calls  # type: ignore[attr-defined]
    return _caller


def _make_asset(symbol: str) -> SimpleNamespace:
    return SimpleNamespace(
        symbol=symbol,
        tradable=True,
        status=SimpleNamespace(value="active"),
        asset_class=SimpleNamespace(value="us_equity"),
        exchange=SimpleNamespace(value="NASDAQ"),
    )


def _mock_trading_client(
    calendar_dates: list[date],
    equity: float = 50_000.0,
    positions: list | None = None,
    orders: list | None = None,
    tradable_symbols: list[str] | None = None,
) -> MagicMock:
    tc = MagicMock()
    tc.get_calendar.return_value = [SimpleNamespace(date=d) for d in calendar_dates]
    tc.get_account.return_value = SimpleNamespace(equity=str(equity))
    tc.get_all_positions.return_value = list(positions or [])
    tc.get_orders.return_value = list(orders or [])
    default_syms = tradable_symbols if tradable_symbols is not None else ["AAPL", "NVDA", "MSFT", "AAA", "BBB", "CCC", "DDD"]
    tc.get_all_assets.return_value = [_make_asset(s) for s in default_syms]
    return tc


def _mock_data_client(bars_by_symbol: dict[str, list[SimpleNamespace]]) -> MagicMock:
    dc = MagicMock()

    def _get_stock_bars(req):
        data = {
            sym: bars_by_symbol[sym]
            for sym in req.symbol_or_symbols
            if sym in bars_by_symbol
        }
        return _make_bars_response(data)

    dc.get_stock_bars.side_effect = _get_stock_bars
    return dc


def _mock_news_client(articles: list[SimpleNamespace]) -> MagicMock:
    nc = MagicMock()
    nc.get_news.return_value = SimpleNamespace(data={"news": articles}, next_page_token=None)
    return nc


class TestEvaluateDaily(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "fbpa_logs.db")
        self.eval_date = date(2026, 6, 10)
        self.next_trade_date = date(2026, 6, 11)
        self.hist_days = [
            date(2026, 5, 13) + timedelta(days=i)
            for i in range(29)
            if (date(2026, 5, 13) + timedelta(days=i)).weekday() < 5
        ]
        # Ensure eval_date is the last historical day.
        self.hist_days = [d for d in self.hist_days if d <= self.eval_date]
        if self.hist_days[-1] != self.eval_date:
            self.hist_days.append(self.eval_date)

    def tearDown(self):
        self.tmp.cleanup()

    def test_rejects_rules_only_and_no_compound_without_equity(self):
        parser = build_arg_parser()
        defaults = parser.parse_args([])
        self.assertEqual(defaults.mode, "fbpa")
        self.assertEqual(defaults.feed, "iex")
        self.assertEqual(defaults.stop_loss_pct, DEFAULT_STOP_LOSS_PCT)
        self.assertEqual(defaults.stop_loss_pct, 15.0)
        self.assertIsNone(defaults.equity)
        validate_args(defaults)

        bad_mode = parser.parse_args([])
        bad_mode.mode = "rules-only"
        with self.assertRaises(ValueError):
            validate_args(bad_mode)

        with self.assertRaises(SystemExit):
            parser.parse_args(["--mode", "rules-only"])

        bad_no_compound = parser.parse_args(["--no-compound"])
        with self.assertRaises(ValueError):
            validate_args(bad_no_compound)

        valid_no_compound = parser.parse_args(["--no-compound", "--equity", "25000"])
        validate_args(valid_no_compound)

        mut_excl = parser.parse_args(["--stop-loss-pct", "10", "--stop-atr-mult", "2"])
        with self.assertRaises(ValueError):
            validate_args(mut_excl)

        bad_trail = parser.parse_args(["--stop-loss-pct", "0", "--trailing-stop"])
        with self.assertRaises(ValueError):
            validate_args(bad_trail)

        bad_conflict = parser.parse_args(["--check", "spus", "AAPL"])
        with self.assertRaises(ValueError):
            validate_args(bad_conflict)

    def test_market_closed_skips_cleanly_without_llm_calls(self):
        holiday = date(2026, 6, 19)
        tc = _mock_trading_client(calendar_dates=[date(2026, 6, 22)])
        dc = _mock_data_client({})
        nc = _mock_news_client([])
        llm = _build_fake_llm(lambda role, payload, calls: "{}")

        result = run_daily_evaluation(
            db_path=self.db_path,
            trading_client=tc,
            data_client=dc,
            news_client=nc,
            eval_date=holiday,
            tickers=["AAPL"],
            mode="fbpa",
            feed=DataFeed.IEX,
            llm_caller=llm,
        )

        self.assertTrue(result["skipped"])
        self.assertEqual(result["reason"], "market_closed")
        self.assertEqual(result["run_date"], "2026-06-19")
        self.assertIsNone(result["target_exec_date"])
        self.assertEqual(result["rows"], [])
        self.assertEqual(result["pending_orders"], [])
        self.assertFalse(result["has_pending_orders"])
        self.assertEqual(llm.calls, [])
        dc.get_stock_bars.assert_not_called()

    def test_no_spy_bar_skips_cleanly_without_mutating_db(self):
        conn = init_db(self.db_path)
        upsert_position_open(
            conn,
            symbol="AAPL",
            entry_date=self.hist_days[-3].isoformat(),
            shares=10,
            entry_avg_price=100.0,
            entry_cost_total=1001.0,
            stop_order_id="stop-1",
            current_stop=95.0,
            stop_loss_pct=15.0,
        )
        conn.commit()
        conn.close()

        tc = _mock_trading_client(calendar_dates=[self.eval_date, self.next_trade_date])
        # Only bars strictly before eval_date.
        dc = _mock_data_client({"SPY": _make_series_bars(self.hist_days[:-1], [500.0] * (len(self.hist_days) - 1))})
        llm = _build_fake_llm(lambda role, payload, calls: "{}")

        result = run_daily_evaluation(
            db_path=self.db_path,
            trading_client=tc,
            data_client=dc,
            news_client=_mock_news_client([]),
            eval_date=self.eval_date,
            tickers=["AAPL"],
            mode="fbpa",
            feed=DataFeed.IEX,
            llm_caller=llm,
        )

        self.assertTrue(result["skipped"])
        self.assertEqual(result["reason"], "market_closed")
        self.assertEqual(llm.calls, [])
        conn = init_db(self.db_path)
        try:
            row = conn.execute("SELECT state FROM positions WHERE symbol = 'AAPL'").fetchone()
            self.assertEqual(row["state"], "OPEN")
        finally:
            conn.close()

    def test_reconciles_intraday_gtc_stop_fill_and_isolates_external_positions(self):
        conn = init_db(self.db_path)
        entry_d = self.hist_days[-3]
        upsert_position_open(
            conn,
            symbol="AAPL",
            entry_date=entry_d.isoformat(),
            shares=10,
            entry_avg_price=100.0,
            entry_cost_total=1001.0,
            stop_order_id="stop-1",
            current_stop=95.0,
            stop_loss_pct=5.0,
            days_held=1,
        )
        conn.commit()
        conn.close()

        nvda_pos = SimpleNamespace(symbol="NVDA", qty="25")
        filled_stop = SimpleNamespace(
            id="stop-1",
            client_order_id="fbpa_2026-06-08_AAPL_stop_1",
            symbol="AAPL",
            side="sell",
            type="stop",
            status="filled",
            filled_avg_price="95.0",
            filled_qty="10",
            filled_at=datetime(2026, 6, 10, 14, 30, tzinfo=timezone.utc),
        )
        tc = _mock_trading_client(
            calendar_dates=[self.eval_date, self.next_trade_date],
            equity=50_000.0,
            positions=[nvda_pos],
            orders=[filled_stop],
        )

        n = len(self.hist_days)
        bars = {
            "SPY": _make_series_bars(self.hist_days, [500.0] * n),
            "AAPL": _make_series_bars(self.hist_days, [100.0] * n),
            "NVDA": _make_series_bars(self.hist_days, [120.0] * (n - 1) + [150.0], [1_000_000.0] * (n - 1) + [5_000_000.0]),
            "MSFT": _make_series_bars(self.hist_days, [200.0] * (n - 1) + [210.0], [1_000_000.0] * (n - 1) + [2_000_000.0]),
        }
        dc = _mock_data_client(bars)

        news_time = datetime(2026, 6, 10, 13, 0, tzinfo=ET_TZ)
        nc = _mock_news_client(
            [
                _make_article("NVDA", news_time, "NVDA announces major chip launch"),
                _make_article("MSFT", news_time, "MSFT raises FY guidance by 12%"),
            ]
        )

        open_positions_seen: list[int] = []

        def _respond(role, payload, calls):
            if role == "fact":
                return json.dumps({
                    "q_t": 0.85,
                    "source_role": "official_release",
                    "specificity": "hard_numbers_or_filing",
                    "claims": ["Guidance raised 12%"],
                    "rationale": "Strong release",
                })
            if role == "price":
                return json.dumps({"p_mkt": 0.45, "rationale": "Moderate move"})
            if role == "audit":
                return json.dumps({"audit_note": "Consistent"})
            return json.dumps({"u": 0.72, "e_pct": 0.85, "needs_audit": False, "rationale": "Strong edge"})

        llm = _build_fake_llm(_respond)
        orig_eval_snapshot = __import__("scripts.evaluate_daily", fromlist=["evaluate_snapshot"]).evaluate_snapshot

        def _spy_eval_snapshot(*args, **kwargs):
            open_positions_seen.append(kwargs["open_positions"])
            return orig_eval_snapshot(*args, **kwargs)

        with patch("scripts.evaluate_daily.evaluate_snapshot", side_effect=_spy_eval_snapshot):
            result = run_daily_evaluation(
                db_path=self.db_path,
                trading_client=tc,
                data_client=dc,
                news_client=nc,
                eval_date=self.eval_date,
                tickers=["AAPL", "NVDA", "MSFT"],
                mode="fbpa",
                feed=DataFeed.IEX,
                config=PolicyConfig(max_positions=1, fee_bps=10.0),
                llm_caller=llm,
            )

        self.assertFalse(result["skipped"])
        # External NVDA must never be evaluated or counted toward FBPA max_positions.
        evaluated_symbols = [r["symbol"] for r in result["rows"]]
        self.assertNotIn("NVDA", evaluated_symbols)
        self.assertEqual(evaluated_symbols, ["MSFT"])
        self.assertEqual(open_positions_seen, [0])

        # MSFT gets Buy because AAPL stop filled and NVDA is isolated.
        self.assertEqual(len(result["pending_orders"]), 1)
        self.assertEqual(result["pending_orders"][0]["symbol"], "MSFT")
        self.assertEqual(result["pending_orders"][0]["action"], "Buy")

        # SQLite shows AAPL closed as stop_loss at 95.0 with fee-adjusted net P&L.
        conn = init_db(self.db_path)
        try:
            aapl = conn.execute("SELECT * FROM positions WHERE symbol = 'AAPL'").fetchone()
            self.assertEqual(aapl["state"], "CLOSED")
            self.assertEqual(aapl["exit_reason"], "stop_loss")
            self.assertAlmostEqual(aapl["exit_price"], 95.0, places=4)
            self.assertEqual(aapl["exit_date"], "2026-06-10")
            # proceeds = 10 * 95.0 * (1 - 0.001) = 949.05; entry_cost = 1001.0 -> -51.95
            self.assertAlmostEqual(aapl["net_pnl"], 949.05 - 1001.0, places=4)
            nvda = conn.execute("SELECT * FROM positions WHERE symbol = 'NVDA'").fetchone()
            self.assertIsNone(nvda)
        finally:
            conn.close()

        self.assertEqual(len(result["reconciled_closures"]), 1)
        self.assertEqual(result["reconciled_closures"][0]["symbol"], "AAPL")
        self.assertEqual(result["reconciled_closures"][0]["exit_reason"], "stop_loss")

    def test_evaluates_held_first_then_ranked_candidates_and_queues_pending_orders(self):
        conn = init_db(self.db_path)
        entry_sell = self.hist_days[-4]
        entry_topup = self.hist_days[-2]

        prior_sell_card = {
            "symbol": "AAA",
            "as_of_date": self.hist_days[-2].isoformat(),
            "entry_date": entry_sell.isoformat(),
            "days_held": 2,
            "q_t": 0.50,
            "p_mkt_t": 0.55,
            "delta_misprice": -0.05,
            "u_tilde": 0.48,
            "e_hat": 0.05,
            "target_weight": 0.4,
            "action": "Hold",
            "rationale": "Prior hold",
        }
        prior_topup_card = {
            "symbol": "BBB",
            "as_of_date": self.hist_days[-2].isoformat(),
            "entry_date": entry_topup.isoformat(),
            "days_held": 0,
            "q_t": 0.70,
            "p_mkt_t": 0.50,
            "delta_misprice": 0.20,
            "u_tilde": 0.54,
            "e_hat": 0.40,
            "target_weight": 0.4,
            "action": "Hold",
            "rationale": "Prior entry",
        }

        upsert_position_open(
            conn,
            symbol="AAA",
            entry_date=entry_sell.isoformat(),
            shares=50,
            entry_avg_price=100.0,
            entry_cost_total=5005.0,
            peak_close=102.0,
            stop_loss_pct=15.0,
            days_held=2,
            last_card_json=prior_sell_card,
        )
        upsert_position_open(
            conn,
            symbol="BBB",
            entry_date=entry_topup.isoformat(),
            shares=20,
            entry_avg_price=100.0,
            entry_cost_total=2002.0,
            peak_close=101.0,
            stop_loss_pct=10.0,
            trailing_stop=True,
            days_held=0,
            last_card_json=prior_topup_card,
        )
        # Seed a stale PENDING order from a prior run date that must be expired.
        stale_id = insert_pending_order(
            conn,
            run_date=self.hist_days[-3].isoformat(),
            target_exec_date=self.hist_days[-2].isoformat(),
            symbol="OLD",
            action="Buy",
            side="buy",
            planned_shares=5,
            rank=100,
        )
        conn.commit()
        conn.close()

        # Holiday-aware next trading day (skips 2026-06-11 if not in calendar).
        target_d = date(2026, 6, 12)
        tc = _mock_trading_client(
            calendar_dates=[self.eval_date, target_d],
            equity=40_000.0,
            positions=[
                SimpleNamespace(symbol="AAA", qty="50"),
                SimpleNamespace(symbol="BBB", qty="20"),
            ],
            orders=[],
        )

        n = len(self.hist_days)
        bars = {
            "SPY": _make_series_bars(self.hist_days, [500.0] * n),
            "AAA": _make_series_bars(self.hist_days, [100.0] * (n - 1) + [98.0]),
            "BBB": _make_series_bars(self.hist_days, [100.0] * (n - 1) + [105.0]),
            "CCC": _make_series_bars(self.hist_days, [100.0] * (n - 1) + [110.0], [1_000_000.0] * (n - 1) + [3_000_000.0]),
            "DDD": _make_series_bars(self.hist_days, [100.0] * (n - 1) + [101.0], [1_000_000.0] * (n - 1) + [1_000_000.0]),
        }
        dc = _mock_data_client(bars)

        old_news_time = datetime(2026, 6, 8, 12, 0, tzinfo=ET_TZ)
        news_time = datetime(2026, 6, 10, 12, 0, tzinfo=ET_TZ)
        nc = _mock_news_client(
            [
                _make_article("AAA", old_news_time, "AAA prior earnings update"),
                _make_article("BBB", old_news_time, "BBB prior product launch"),
                _make_article("CCC", news_time, "CCC beats quarterly revenue by 15%"),
                _make_article("DDD", news_time, "DDD announces routine conference appearance"),
            ]
        )

        # Call sequence tracks which symbol is being evaluated because news/price payloads are deidentified.
        # Held sorted: AAA (Sell), BBB (TopUp). Candidates ranked: CCC (Buy), DDD (Wait).
        symbol_outcomes = [
            {"u": 0.30, "e_pct": -0.40, "q_t": 0.25, "p_mkt": 0.70},  # AAA -> Sell
            {"u": 0.75, "e_pct": 0.90, "q_t": 0.85, "p_mkt": 0.45},   # BBB -> TopUp
            {"u": 0.78, "e_pct": 0.95, "q_t": 0.88, "p_mkt": 0.42},   # CCC -> Buy
            {"u": 0.40, "e_pct": 0.05, "q_t": 0.45, "p_mkt": 0.50},   # DDD -> Wait
        ]
        eval_idx = {"i": -1}
        saw_date_entry_dates: list[object] = []

        def _respond(role, payload, calls):
            if role == "fact":
                eval_idx["i"] += 1
                cfg = symbol_outcomes[eval_idx["i"]]
                return json.dumps({
                    "q_t": cfg["q_t"],
                    "source_role": "official_release",
                    "specificity": "hard_numbers_or_filing",
                    "claims": ["claim"],
                    "rationale": "fact",
                })
            cfg = symbol_outcomes[eval_idx["i"]]
            if role == "price":
                return json.dumps({"p_mkt": cfg["p_mkt"], "rationale": "price"})
            if role == "audit":
                return json.dumps({"audit_note": "checked"})
            if payload.get("prior_card") is not None:
                saw_date_entry_dates.append(payload["prior_card"]["entry_date"])
            return json.dumps({
                "u": cfg["u"],
                "e_pct": cfg["e_pct"],
                "needs_audit": False,
                "rationale": f"mgr-{eval_idx['i']}",
            })

        llm = _build_fake_llm(_respond)
        result = run_daily_evaluation(
            db_path=self.db_path,
            trading_client=tc,
            data_client=dc,
            news_client=nc,
            eval_date=self.eval_date,
            tickers=["AAA", "BBB", "CCC", "DDD"],
            mode="fbpa",
            feed=DataFeed.IEX,
            config=PolicyConfig(max_positions=2, fee_bps=10.0),
            equity=None,  # 100% live Alpaca equity ($40,000)
            stop_loss_pct=15.0,
            llm_caller=llm,
        )

        self.assertFalse(result["skipped"])
        self.assertEqual(result["target_exec_date"], "2026-06-12")
        self.assertEqual(result["universe_count"], 4)
        self.assertEqual(result["held_count"], 2)
        self.assertEqual(result["candidates_evaluated"], 2)
        self.assertTrue(result["has_pending_orders"])
        self.assertEqual(result["expired_stale_orders"], 1)
        self.assertEqual(result["sizing_equity"], 40_000.0)

        # Held positions evaluated before ranked candidates.
        self.assertEqual([r["symbol"] for r in result["rows"]], ["AAA", "BBB", "CCC", "DDD"])
        self.assertEqual([r["role"] for r in result["rows"]], ["held", "held", "candidate", "candidate"])
        self.assertEqual([r["action"] for r in result["rows"]], ["Sell", "TopUp", "Buy", "Wait"])

        # Prior card entry dates were deserialized cleanly (not raw dicts/errors).
        self.assertEqual(saw_date_entry_dates[0], entry_sell.isoformat())
        self.assertEqual(saw_date_entry_dates[3], entry_topup.isoformat())

        # Pending orders: AAA Sell (rank 0), BBB TopUp (anchored stop 10% trailing), CCC Buy (15% stop).
        orders = result["pending_orders"]
        self.assertEqual(len(orders), 3)
        by_sym = {o["symbol"]: o for o in orders}

        self.assertEqual(by_sym["AAA"]["action"], "Sell")
        self.assertEqual(by_sym["AAA"]["side"], "sell")
        self.assertEqual(by_sym["AAA"]["planned_shares"], 50)
        self.assertEqual(by_sym["AAA"]["rank"], 0)
        self.assertEqual(by_sym["AAA"]["target_exec_date"], "2026-06-12")

        # BBB target_weight = 0.5 (1 / 2 * 1.0), sizing_equity = 40000 -> 20000 / 105 = 190 -> shortfall = 170
        self.assertEqual(by_sym["BBB"]["action"], "TopUp")
        self.assertEqual(by_sym["BBB"]["side"], "buy")
        self.assertEqual(by_sym["BBB"]["planned_shares"], 170)
        self.assertAlmostEqual(by_sym["BBB"]["stop_loss_pct"], 10.0)
        self.assertTrue(by_sym["BBB"]["trailing_stop"])
        self.assertAlmostEqual(by_sym["BBB"]["stop_price"], 105.0 * 0.90, places=2)

        # CCC target_weight = 0.5, 40000 * 0.5 / 110 = 181 shares; AAA Sell freed 1 slot out of max_positions=2.
        self.assertEqual(by_sym["CCC"]["action"], "Buy")
        self.assertEqual(by_sym["CCC"]["side"], "buy")
        self.assertEqual(by_sym["CCC"]["planned_shares"], 181)
        self.assertAlmostEqual(by_sym["CCC"]["stop_loss_pct"], 15.0)
        self.assertFalse(by_sym["CCC"]["trailing_stop"])
        self.assertAlmostEqual(by_sym["CCC"]["stop_price"], 110.0 * 0.85, places=2)

        # Verify SQLite state: stale order expired, BBB entry_date & days_held anchored, peak_close updated.
        conn = init_db(self.db_path)
        try:
            stale = conn.execute("SELECT status FROM orders WHERE id = ?", (stale_id,)).fetchone()
            self.assertEqual(stale["status"], "EXPIRED")

            bbb = conn.execute("SELECT * FROM positions WHERE symbol = 'BBB'").fetchone()
            self.assertEqual(bbb["entry_date"], entry_topup.isoformat())
            self.assertEqual(bbb["days_held"], 1)
            self.assertAlmostEqual(bbb["peak_close"], 105.0, places=4)
            saved_card = json.loads(bbb["last_card_json"])
            self.assertEqual(saved_card["entry_date"], entry_topup.isoformat())
            self.assertEqual(saved_card["days_held"], 1)

            aaa = conn.execute("SELECT * FROM positions WHERE symbol = 'AAA'").fetchone()
            self.assertEqual(aaa["days_held"], 3)
            self.assertAlmostEqual(aaa["peak_close"], 102.0, places=4)
        finally:
            conn.close()

        # Verify telegram_text and summary are non-empty ASCII (no emojis).
        self.assertTrue(result["telegram_text"].isascii())
        self.assertTrue(result["summary"].isascii())

    def test_underwater_held_position_blocks_topup_to_hold(self):
        conn = init_db(self.db_path)
        entry_d = self.hist_days[-1]
        prior_card = json.dumps(
            {
                "symbol": "BBB",
                "as_of_date": entry_d.isoformat(),
                "entry_date": entry_d.isoformat(),
                "days_held": 0,
                "q_t": 0.75,
                "p_mkt_t": 0.50,
                "delta_misprice": 0.25,
                "u_tilde": 0.54,
                "e_hat": 0.45,
                "target_weight": 0.40,
                "action": "Buy",
                "rationale": "Initial entry",
            }
        )
        upsert_position_open(
            conn,
            symbol="BBB",
            entry_date=entry_d.isoformat(),
            shares=20,
            entry_avg_price=110.0,
            entry_cost_total=2202.0,
            peak_close=110.0,
            stop_loss_pct=15.0,
            trailing_stop=False,
            days_held=0,
            last_card_json=prior_card,
        )
        conn.commit()
        conn.close()

        target_d = date(2026, 6, 12)
        tc = _mock_trading_client(
            calendar_dates=[self.eval_date, target_d],
            equity=40_000.0,
            positions=[SimpleNamespace(symbol="BBB", qty="20")],
            orders=[],
        )
        n = len(self.hist_days)
        # Close 105.0 is above 5d-ago 100.0 (r_exc_5d > 0) but below entry_avg_price=110.0 (underwater).
        bars = {
            "SPY": _make_series_bars(self.hist_days, [500.0] * n),
            "BBB": _make_series_bars(self.hist_days, [100.0] * (n - 1) + [105.0]),
        }
        dc = _mock_data_client(bars)
        nc = _mock_news_client([])

        def _respond(role, payload, calls):
            if role == "fact":
                return json.dumps({"q_t": 0.85, "source_role": "official_release", "specificity": "hard_numbers_or_filing", "claims": [], "rationale": "ok"})
            if role == "price":
                return json.dumps({"p_mkt": 0.45, "rationale": "price"})
            if role == "audit":
                return json.dumps({"audit_note": "ok"})
            return json.dumps({"u": 0.75, "e_pct": 0.90, "needs_audit": False, "rationale": "high"})

        result = run_daily_evaluation(
            db_path=self.db_path,
            trading_client=tc,
            data_client=dc,
            news_client=nc,
            eval_date=self.eval_date,
            tickers=["BBB"],
            mode="fbpa",
            feed=DataFeed.IEX,
            config=PolicyConfig(max_positions=2, fee_bps=10.0),
            equity=None,
            stop_loss_pct=15.0,
            llm_caller=_build_fake_llm(_respond),
        )
        self.assertEqual(result["pending_orders"], [])
        self.assertEqual(result["rows"][0]["action"], "Hold")

    def test_equity_cap_and_no_compound_sizing(self):
        n = len(self.hist_days)
        bars = {
            "SPY": _make_series_bars(self.hist_days, [500.0] * n),
            "MSFT": _make_series_bars(self.hist_days, [100.0] * n, [1_000_000.0] * (n - 1) + [2_000_000.0]),
        }
        news_time = datetime(2026, 6, 10, 12, 0, tzinfo=ET_TZ)
        articles = [_make_article("MSFT", news_time, "MSFT expands cloud contracts")]

        def _buy_llm(role, payload, calls):
            if role == "fact":
                return json.dumps({"q_t": 0.85, "source_role": "official_release", "specificity": "hard_numbers_or_filing", "claims": [], "rationale": "ok"})
            if role == "price":
                return json.dumps({"p_mkt": 0.45, "rationale": "ok"})
            if role == "audit":
                return json.dumps({"audit_note": "ok"})
            return json.dumps({"u": 0.78, "e_pct": 0.90, "needs_audit": False, "rationale": "ok"})

        # Cap mode: alpaca=100k, equity=30k, compound=True -> sizing_equity=30k
        tc_cap = _mock_trading_client([self.eval_date, self.next_trade_date], equity=100_000.0)
        res_cap = run_daily_evaluation(
            db_path=self.db_path,
            trading_client=tc_cap,
            data_client=_mock_data_client(bars),
            news_client=_mock_news_client(articles),
            eval_date=self.eval_date,
            tickers=["MSFT"],
            config=PolicyConfig(max_positions=1),
            equity=30_000.0,
            compound=True,
            llm_caller=_build_fake_llm(_buy_llm),
        )
        self.assertEqual(res_cap["sizing_equity"], 30_000.0)
        self.assertEqual(res_cap["pending_orders"][0]["planned_shares"], 300)

        # No-compound mode: alpaca=10k, equity=20k, compound=False -> sizing_equity=20k
        tc_nc = _mock_trading_client([self.eval_date, self.next_trade_date], equity=10_000.0)
        res_nc = run_daily_evaluation(
            db_path=self.db_path,
            trading_client=tc_nc,
            data_client=_mock_data_client(bars),
            news_client=_mock_news_client(articles),
            eval_date=self.eval_date,
            tickers=["MSFT"],
            config=PolicyConfig(max_positions=1),
            equity=20_000.0,
            compound=False,
            llm_caller=_build_fake_llm(_buy_llm),
        )
        self.assertEqual(res_nc["sizing_equity"], 20_000.0)
        self.assertEqual(res_nc["pending_orders"][0]["planned_shares"], 200)

    def test_finbert_and_no_news_modes(self):
        n = len(self.hist_days)
        bars = {
            "SPY": _make_series_bars(self.hist_days, [500.0] * n),
            "MSFT": _make_series_bars(self.hist_days, [100.0] * (n - 1) + [105.0], [1_000_000.0] * (n - 1) + [3_000_000.0]),
        }
        news_time = datetime(2026, 6, 10, 12, 0, tzinfo=ET_TZ)
        articles = [_make_article("MSFT", news_time, "MSFT posts 20% earnings beat")]
        tc = _mock_trading_client([self.eval_date, self.next_trade_date], equity=50_000.0)

        finbert_scorer = MagicMock(
            return_value=[{"positive": 0.90, "negative": 0.05, "neutral": 0.05}]
        )
        res_fb = run_daily_evaluation(
            db_path=self.db_path,
            trading_client=tc,
            data_client=_mock_data_client(bars),
            news_client=_mock_news_client(articles),
            eval_date=self.eval_date,
            tickers=["MSFT"],
            mode="finbert",
            finbert_scorer=finbert_scorer,
        )
        self.assertEqual(res_fb["mode"], "finbert")
        self.assertEqual(len(res_fb["rows"]), 1)
        self.assertIsNotNone(res_fb["rows"][0]["q_t"])
        finbert_scorer.assert_called_once()

        def _no_news_llm(role, payload, calls):
            if role == "fact":
                raise AssertionError("Fact layer must not be called in no-news mode")
            if role == "price":
                return json.dumps({"p_mkt": 0.50, "rationale": "price"})
            return json.dumps({"u": 0.50, "e_pct": 0.0, "needs_audit": False, "rationale": "wait"})

        res_nn = run_daily_evaluation(
            db_path=self.db_path,
            trading_client=tc,
            data_client=_mock_data_client(bars),
            news_client=_mock_news_client(articles),
            eval_date=self.eval_date,
            tickers=["MSFT"],
            mode="no-news",
            llm_caller=_build_fake_llm(_no_news_llm),
        )
        self.assertEqual(res_nn["mode"], "no-news")
        self.assertEqual(len(res_nn["rows"]), 1)
        self.assertIsNone(res_nn["rows"][0]["q_t"])
        self.assertEqual(res_nn["rows"][0]["action"], "Wait")

    def test_cli_json_outputs_strict_json_on_market_closed(self):
        with (
            patch.dict(os.environ, {"ALPACA_API_KEY": "k", "ALPACA_SECRET_KEY": "s"}, clear=False),
            patch("scripts.evaluate_daily.TradingClient") as mock_tc_cls,
            patch("scripts.evaluate_daily.StockHistoricalDataClient"),
            patch("scripts.evaluate_daily.NewsClient"),
            patch("sys.stdout") as mock_stdout,
        ):
            mock_tc_cls.return_value = _mock_trading_client(calendar_dates=[date(2026, 6, 22)])
            chunks: list[str] = []
            mock_stdout.write.side_effect = chunks.append
            rc = main(["--date", "2026-06-19", "--db", self.db_path, "--json", "AAPL"])

        self.assertEqual(rc, 0)
        parsed = json.loads("".join(chunks))
        self.assertTrue(parsed["skipped"])
        self.assertEqual(parsed["run_date"], "2026-06-19")

    def test_expires_missed_eval_date_order_and_preserves_d_plus_1_on_failed_retry(self):
        conn = init_db(self.db_path)
        missed_id = insert_pending_order(
            conn,
            run_date=self.hist_days[-2].isoformat(),
            target_exec_date=self.eval_date.isoformat(),
            symbol="MISSED",
            action="Buy",
            side="buy",
            planned_shares=5,
            rank=100,
        )
        prior_d1_id = insert_pending_order(
            conn,
            run_date=self.eval_date.isoformat(),
            target_exec_date=self.next_trade_date.isoformat(),
            symbol="MSFT",
            action="Buy",
            side="buy",
            planned_shares=3,
            rank=100,
        )
        conn.commit()
        conn.close()

        n = len(self.hist_days)
        bars = {
            "SPY": _make_series_bars(self.hist_days, [500.0] * n),
            "MSFT": _make_series_bars(
                self.hist_days,
                [100.0] * (n - 1) + [105.0],
                [1_000_000.0] * (n - 1) + [3_000_000.0],
            ),
        }
        news_time = datetime(2026, 6, 10, 12, 0, tzinfo=ET_TZ)
        articles = [_make_article("MSFT", news_time, "MSFT posts strong revenue")]

        # Failed retry: missed order (target_exec_date == eval_date) expires,
        # while prior D+1 PENDING order survives intact.
        tc_fail = _mock_trading_client([self.eval_date, self.next_trade_date], equity=50_000.0)
        tc_fail.get_account.side_effect = RuntimeError("transient outage")
        with self.assertRaises(RuntimeError):
            run_daily_evaluation(
                db_path=self.db_path,
                trading_client=tc_fail,
                data_client=_mock_data_client(bars),
                news_client=_mock_news_client(articles),
                eval_date=self.eval_date,
                tickers=["MSFT"],
                llm_caller=_build_fake_llm(lambda role, payload, calls: "{}"),
            )

        conn = init_db(self.db_path)
        try:
            missed_row = conn.execute("SELECT status FROM orders WHERE id = ?", (missed_id,)).fetchone()
            prior_d1_row = conn.execute("SELECT status FROM orders WHERE id = ?", (prior_d1_id,)).fetchone()
            self.assertEqual(missed_row["status"], "EXPIRED")
            self.assertEqual(prior_d1_row["status"], "PENDING")
        finally:
            conn.close()

        # Successful retry: prior D+1 order is superseded atomically and replaced.
        def _buy_llm(role, payload, calls):
            if role == "fact":
                return json.dumps({"q_t": 0.85, "source_role": "official_release", "specificity": "hard_numbers_or_filing", "claims": [], "rationale": "ok"})
            if role == "price":
                return json.dumps({"p_mkt": 0.45, "rationale": "ok"})
            if role == "audit":
                return json.dumps({"audit_note": "ok"})
            return json.dumps({"u": 0.78, "e_pct": 0.90, "needs_audit": False, "rationale": "ok"})

        tc_ok = _mock_trading_client([self.eval_date, self.next_trade_date], equity=50_000.0)
        result = run_daily_evaluation(
            db_path=self.db_path,
            trading_client=tc_ok,
            data_client=_mock_data_client(bars),
            news_client=_mock_news_client(articles),
            eval_date=self.eval_date,
            tickers=["MSFT"],
            config=PolicyConfig(max_positions=1),
            llm_caller=_build_fake_llm(_buy_llm),
        )
        self.assertEqual(result["expired_stale_orders"], 1)
        self.assertEqual(len(result["pending_orders"]), 1)
        new_id = result["pending_orders"][0]["order_id"]
        self.assertNotEqual(new_id, prior_d1_id)

        conn = init_db(self.db_path)
        try:
            old_row = conn.execute("SELECT status, detail FROM orders WHERE id = ?", (prior_d1_id,)).fetchone()
            pending_rows = conn.execute("SELECT id, status FROM orders WHERE status = 'PENDING'").fetchall()
            self.assertEqual(old_row["status"], "EXPIRED")
            self.assertIn("superseded", old_row["detail"].lower())
            self.assertEqual([r["id"] for r in pending_rows], [new_id])
        finally:
            conn.close()

    def test_held_position_current_weight_uses_sizing_equity(self):
        conn = init_db(self.db_path)
        upsert_position_open(
            conn,
            symbol="AAA",
            entry_date=self.hist_days[-3].isoformat(),
            shares=50,
            entry_avg_price=100.0,
            entry_cost_total=5005.0,
            days_held=1,
        )
        conn.commit()
        conn.close()

        n = len(self.hist_days)
        bars = {
            "SPY": _make_series_bars(self.hist_days, [500.0] * n),
            "AAA": _make_series_bars(self.hist_days, [100.0] * n),
        }

        def _hold_llm(role, payload, calls):
            if role == "fact":
                return json.dumps({"q_t": 0.55, "source_role": "original_reporting", "specificity": "named_parties", "claims": [], "rationale": "ok"})
            if role == "price":
                return json.dumps({"p_mkt": 0.50, "rationale": "ok"})
            return json.dumps({"u": 0.52, "e_pct": 0.10, "needs_audit": False, "rationale": "hold"})

        # Cap mode: alpaca=100k, equity=20k -> sizing_equity=20k -> current_weight = 5000/20000 = 0.25
        llm_cap = _build_fake_llm(_hold_llm)
        tc_cap = _mock_trading_client(
            [self.eval_date, self.next_trade_date],
            equity=100_000.0,
            positions=[SimpleNamespace(symbol="AAA", qty="50")],
        )
        run_daily_evaluation(
            db_path=self.db_path,
            trading_client=tc_cap,
            data_client=_mock_data_client(bars),
            news_client=_mock_news_client([]),
            eval_date=self.eval_date,
            tickers=["AAA"],
            equity=20_000.0,
            compound=True,
            llm_caller=llm_cap,
        )
        price_call_cap = next(c for c in llm_cap.calls if c["role"] == "price")
        self.assertAlmostEqual(price_call_cap["payload"]["current_weight"], 0.25, places=6)

        # No-compound mode: alpaca=10k, equity=25k -> sizing_equity=25k -> current_weight = 5000/25000 = 0.20
        llm_nc = _build_fake_llm(_hold_llm)
        tc_nc = _mock_trading_client(
            [self.eval_date, self.next_trade_date],
            equity=10_000.0,
            positions=[SimpleNamespace(symbol="AAA", qty="50")],
        )
        run_daily_evaluation(
            db_path=self.db_path,
            trading_client=tc_nc,
            data_client=_mock_data_client(bars),
            news_client=_mock_news_client([]),
            eval_date=self.eval_date,
            tickers=["AAA"],
            equity=25_000.0,
            compound=False,
            llm_caller=llm_nc,
        )
        price_call_nc = next(c for c in llm_nc.calls if c["role"] == "price")
        self.assertAlmostEqual(price_call_nc["payload"]["current_weight"], 0.20, places=6)

    def test_no_sqlite_write_lock_held_during_llm_evaluation(self):
        conn = init_db(self.db_path)
        entry_d = self.hist_days[-3]
        upsert_position_open(
            conn,
            symbol="AAA",
            entry_date=entry_d.isoformat(),
            shares=10,
            entry_avg_price=100.0,
            entry_cost_total=1001.0,
            peak_close=100.0,
            days_held=1,
        )
        conn.commit()
        conn.close()

        n = len(self.hist_days)
        bars = {
            "SPY": _make_series_bars(self.hist_days, [500.0] * n),
            "AAA": _make_series_bars(self.hist_days, [100.0] * (n - 1) + [108.0]),
        }
        tc = _mock_trading_client(
            [self.eval_date, self.next_trade_date],
            equity=50_000.0,
            positions=[SimpleNamespace(symbol="AAA", qty="10")],
        )

        lock_probes_ok: list[bool] = []

        def _probe_and_respond(role, payload, calls):
            probe = sqlite3.connect(self.db_path, timeout=0.2)
            try:
                probe.execute("BEGIN IMMEDIATE")
                probe.execute("UPDATE positions SET days_held = days_held WHERE 0")
                probe.rollback()
                lock_probes_ok.append(True)
            finally:
                probe.close()
            if role == "fact":
                return json.dumps({"q_t": 0.55, "source_role": "original_reporting", "specificity": "named_parties", "claims": [], "rationale": "ok"})
            if role == "price":
                return json.dumps({"p_mkt": 0.50, "rationale": "ok"})
            return json.dumps({"u": 0.52, "e_pct": 0.10, "needs_audit": False, "rationale": "hold"})

        result = run_daily_evaluation(
            db_path=self.db_path,
            trading_client=tc,
            data_client=_mock_data_client(bars),
            news_client=_mock_news_client([]),
            eval_date=self.eval_date,
            tickers=["AAA"],
            llm_caller=_build_fake_llm(_probe_and_respond),
        )
        self.assertGreaterEqual(len(lock_probes_ok), 5)
        self.assertTrue(all(lock_probes_ok))
        self.assertEqual(result["rows"][0]["action"], "Hold")

        conn = init_db(self.db_path)
        try:
            row = conn.execute("SELECT peak_close, days_held, last_card_json FROM positions WHERE symbol = 'AAA'").fetchone()
            self.assertAlmostEqual(row["peak_close"], 108.0, places=4)
            self.assertEqual(row["days_held"], 2)
            self.assertIsNotNone(row["last_card_json"])
        finally:
            conn.close()

    def test_reconciles_submitted_buy_filled_post_open_and_places_gtc_stop(self):
        conn = init_db(self.db_path)
        buy_id = insert_pending_order(
            conn,
            run_date=self.hist_days[-2].isoformat(),
            target_exec_date=self.eval_date.isoformat(),
            symbol="MSFT",
            action="Buy",
            side="buy",
            planned_shares=10,
            rank=100,
            stop_loss_pct=15.0,
        )
        conn.execute(
            """
            UPDATE orders
            SET status = 'SUBMITTED', filled_shares = 0, fill_price = 199.0,
                alpaca_order_id = 'alp-buy-1',
                detail = 'SUBMITTED Buy MSFT fill 0/10 @ $199.00 (no position/stop opened); awaiting EOD reconciliation'
            WHERE id = ?
            """,
            (buy_id,),
        )
        conn.commit()
        conn.close()

        filled_buy = SimpleNamespace(
            id="alp-buy-1",
            client_order_id="fbpa_20260610_MSFT_buy_1",
            symbol="MSFT",
            side="buy",
            type="market",
            status="filled",
            filled_qty="10",
            filled_avg_price="200.0",
            filled_at=datetime(2026, 6, 10, 13, 35, tzinfo=timezone.utc),
        )
        tc = _mock_trading_client(
            calendar_dates=[self.eval_date, self.next_trade_date],
            equity=50_000.0,
            positions=[SimpleNamespace(symbol="MSFT", qty="10")],
            orders=[filled_buy],
        )
        tc.submit_order.return_value = SimpleNamespace(id="alp-stop-msft-rec")

        n = len(self.hist_days)
        bars = {
            "SPY": _make_series_bars(self.hist_days, [500.0] * n),
            "MSFT": _make_series_bars(self.hist_days, [200.0] * n),
        }

        def _hold_llm(role, payload, calls):
            if role == "fact":
                return json.dumps({"q_t": 0.55, "source_role": "original_reporting", "specificity": "named_parties", "claims": [], "rationale": "ok"})
            if role == "price":
                return json.dumps({"p_mkt": 0.50, "rationale": "ok"})
            return json.dumps({"u": 0.52, "e_pct": 0.10, "needs_audit": False, "rationale": "hold"})

        result = run_daily_evaluation(
            db_path=self.db_path,
            trading_client=tc,
            data_client=_mock_data_client(bars),
            news_client=_mock_news_client([]),
            eval_date=self.eval_date,
            tickers=["AAPL"],  # MSFT only appears via SUBMITTED order, verifying bar fetch & non-external handling
            fee_bps=10.0,
            llm_caller=_build_fake_llm(_hold_llm),
        )

        # MSFT must be evaluated as held (not treated as external).
        self.assertEqual([r["symbol"] for r in result["rows"]], ["MSFT"])
        self.assertEqual(result["rows"][0]["role"], "held")

        tc.submit_order.assert_called_once()
        stop_req = tc.submit_order.call_args.kwargs["order_data"]
        self.assertIsInstance(stop_req, StopOrderRequest)
        self.assertEqual(stop_req.symbol, "MSFT")
        self.assertEqual(stop_req.qty, 10)
        self.assertEqual(stop_req.side, OrderSide.SELL)
        self.assertEqual(stop_req.time_in_force, TimeInForce.GTC)
        self.assertAlmostEqual(stop_req.stop_price, 170.0, places=2)
        self.assertTrue(stop_req.client_order_id.startswith("fbpa_"))
        self.assertIn("_rec_", stop_req.client_order_id)
        self.assertNotIn("_stop_", stop_req.client_order_id)

        conn = init_db(self.db_path)
        try:
            ord_row = conn.execute("SELECT * FROM orders WHERE id = ?", (buy_id,)).fetchone()
            self.assertEqual(ord_row["status"], "FILLED")
            self.assertEqual(ord_row["filled_shares"], 10)
            self.assertAlmostEqual(ord_row["fill_price"], 200.0, places=4)
            self.assertEqual(ord_row["stop_order_id"], "alp-stop-msft-rec")

            pos = conn.execute("SELECT * FROM positions WHERE symbol = 'MSFT'").fetchone()
            self.assertIsNotNone(pos)
            self.assertEqual(pos["state"], "OPEN")
            self.assertEqual(pos["shares"], 10)
            self.assertAlmostEqual(pos["entry_avg_price"], 200.0, places=4)
            self.assertAlmostEqual(pos["entry_cost_total"], 2002.0, places=4)
            self.assertEqual(pos["stop_order_id"], "alp-stop-msft-rec")
            self.assertAlmostEqual(pos["current_stop"], 170.0, places=2)
        finally:
            conn.close()

    def test_reconciles_submitted_partial_buy_and_replaces_undersized_stop(self):
        conn = init_db(self.db_path)
        upsert_position_open(
            conn,
            symbol="MSFT",
            entry_date=self.eval_date.isoformat(),
            shares=3,
            entry_avg_price=200.0,
            entry_cost_total=600.6,
            stop_order_id="stop-partial-3",
            current_stop=170.0,
            stop_loss_pct=15.0,
            days_held=0,
        )
        buy_id = insert_pending_order(
            conn,
            run_date=self.hist_days[-2].isoformat(),
            target_exec_date=self.eval_date.isoformat(),
            symbol="MSFT",
            action="Buy",
            side="buy",
            planned_shares=10,
            rank=100,
            stop_loss_pct=15.0,
        )
        conn.execute(
            """
            UPDATE orders
            SET status = 'SUBMITTED', filled_shares = 3, fill_price = 200.0,
                alpaca_order_id = 'alp-buy-partial', stop_order_id = 'stop-partial-3',
                detail = 'SUBMITTED Buy MSFT fill 3/10 @ $200.00 (held_now=3); awaiting EOD reconciliation'
            WHERE id = ?
            """,
            (buy_id,),
        )
        conn.commit()
        conn.close()

        tc = _mock_trading_client(
            calendar_dates=[self.eval_date, self.next_trade_date],
            equity=50_000.0,
            positions=[SimpleNamespace(symbol="MSFT", qty="10")],
            orders=[],
        )
        tc.get_order_by_id.side_effect = lambda oid: {
            "alp-buy-partial": SimpleNamespace(
                id="alp-buy-partial",
                status="filled",
                filled_qty="10",
                filled_avg_price="200.0",
                filled_at=datetime(2026, 6, 10, 13, 35, tzinfo=timezone.utc),
            ),
            "stop-partial-3": SimpleNamespace(
                id="stop-partial-3",
                status="new",
                qty="3",
            ),
        }[oid]
        tc.submit_order.return_value = SimpleNamespace(id="stop-full-10")

        n = len(self.hist_days)
        bars = {
            "SPY": _make_series_bars(self.hist_days, [500.0] * n),
            "MSFT": _make_series_bars(self.hist_days, [200.0] * n),
        }

        def _hold_llm(role, payload, calls):
            if role == "fact":
                return json.dumps({"q_t": 0.55, "source_role": "original_reporting", "specificity": "named_parties", "claims": [], "rationale": "ok"})
            if role == "price":
                return json.dumps({"p_mkt": 0.50, "rationale": "ok"})
            return json.dumps({"u": 0.52, "e_pct": 0.10, "needs_audit": False, "rationale": "hold"})

        run_daily_evaluation(
            db_path=self.db_path,
            trading_client=tc,
            data_client=_mock_data_client(bars),
            news_client=_mock_news_client([]),
            eval_date=self.eval_date,
            tickers=["MSFT"],
            fee_bps=10.0,
            llm_caller=_build_fake_llm(_hold_llm),
        )

        tc.cancel_order_by_id.assert_called_once_with("stop-partial-3")
        stop_req = tc.submit_order.call_args.kwargs["order_data"]
        self.assertIsInstance(stop_req, StopOrderRequest)
        self.assertEqual(stop_req.qty, 10)
        self.assertTrue(stop_req.client_order_id.startswith("fbpa_"))
        self.assertIn("_rec_", stop_req.client_order_id)
        self.assertNotIn("_stop_", stop_req.client_order_id)

        conn = init_db(self.db_path)
        try:
            ord_row = conn.execute("SELECT status, filled_shares, stop_order_id FROM orders WHERE id = ?", (buy_id,)).fetchone()
            self.assertEqual(ord_row["status"], "FILLED")
            self.assertEqual(ord_row["filled_shares"], 10)
            self.assertEqual(ord_row["stop_order_id"], "stop-full-10")
            pos = conn.execute("SELECT shares, entry_cost_total, stop_order_id FROM positions WHERE symbol = 'MSFT'").fetchone()
            self.assertEqual(pos["shares"], 10)
            self.assertAlmostEqual(pos["entry_cost_total"], 2002.0, places=4)
            self.assertEqual(pos["stop_order_id"], "stop-full-10")
        finally:
            conn.close()

    def test_reconciles_submitted_topup_filled_post_open_anchors_entry_and_updates_stop(self):
        entry_d = self.hist_days[-3]
        conn = init_db(self.db_path)
        upsert_position_open(
            conn,
            symbol="NVDA",
            entry_date=entry_d.isoformat(),
            shares=10,
            entry_avg_price=100.0,
            entry_cost_total=1001.0,
            stop_order_id="stop-nvda-old",
            current_stop=85.0,
            stop_loss_pct=15.0,
            days_held=1,
        )
        topup_id = insert_pending_order(
            conn,
            run_date=self.hist_days[-2].isoformat(),
            target_exec_date=self.eval_date.isoformat(),
            symbol="NVDA",
            action="TopUp",
            side="buy",
            planned_shares=5,
            rank=1,
            stop_loss_pct=15.0,
        )
        conn.execute(
            """
            UPDATE orders
            SET status = 'SUBMITTED', filled_shares = 0, fill_price = 120.0,
                alpaca_order_id = 'alp-topup-1',
                detail = 'SUBMITTED TopUp NVDA fill 0/5 @ $120.00 (held_now=10); awaiting EOD reconciliation'
            WHERE id = ?
            """,
            (topup_id,),
        )
        conn.commit()
        conn.close()

        filled_topup = SimpleNamespace(
            id="alp-topup-1",
            status="filled",
            filled_qty="5",
            filled_avg_price="120.0",
            filled_at=datetime(2026, 6, 10, 13, 35, tzinfo=timezone.utc),
        )
        tc = _mock_trading_client(
            calendar_dates=[self.eval_date, self.next_trade_date],
            equity=50_000.0,
            positions=[SimpleNamespace(symbol="NVDA", qty="15")],
            orders=[filled_topup],
        )
        tc.submit_order.return_value = SimpleNamespace(id="stop-nvda-new")

        n = len(self.hist_days)
        bars = {
            "SPY": _make_series_bars(self.hist_days, [500.0] * n),
            "NVDA": _make_series_bars(self.hist_days, [120.0] * n),
        }

        def _hold_llm(role, payload, calls):
            if role == "fact":
                return json.dumps({"q_t": 0.55, "source_role": "original_reporting", "specificity": "named_parties", "claims": [], "rationale": "ok"})
            if role == "price":
                return json.dumps({"p_mkt": 0.50, "rationale": "ok"})
            return json.dumps({"u": 0.52, "e_pct": 0.10, "needs_audit": False, "rationale": "hold"})

        run_daily_evaluation(
            db_path=self.db_path,
            trading_client=tc,
            data_client=_mock_data_client(bars),
            news_client=_mock_news_client([]),
            eval_date=self.eval_date,
            tickers=["NVDA"],
            fee_bps=10.0,
            llm_caller=_build_fake_llm(_hold_llm),
        )

        tc.cancel_order_by_id.assert_called_once_with("stop-nvda-old")
        stop_req = tc.submit_order.call_args.kwargs["order_data"]
        self.assertIsInstance(stop_req, StopOrderRequest)
        self.assertEqual(stop_req.qty, 15)
        self.assertTrue(stop_req.client_order_id.startswith("fbpa_"))
        self.assertIn("_rec_", stop_req.client_order_id)
        self.assertNotIn("_stop_", stop_req.client_order_id)

        conn = init_db(self.db_path)
        try:
            ord_row = conn.execute("SELECT status, filled_shares, stop_order_id FROM orders WHERE id = ?", (topup_id,)).fetchone()
            self.assertEqual(ord_row["status"], "FILLED")
            self.assertEqual(ord_row["filled_shares"], 5)
            self.assertEqual(ord_row["stop_order_id"], "stop-nvda-new")

            pos = conn.execute("SELECT * FROM positions WHERE symbol = 'NVDA'").fetchone()
            self.assertEqual(pos["entry_date"], entry_d.isoformat())
            self.assertEqual(pos["shares"], 15)
            # 1001.0 + 5 * 120 * 1.001 = 1601.6
            self.assertAlmostEqual(pos["entry_cost_total"], 1601.6, places=4)
            self.assertAlmostEqual(pos["entry_avg_price"], (10 * 100.0 + 5 * 120.0) / 15.0, places=4)
            self.assertEqual(pos["stop_order_id"], "stop-nvda-new")
        finally:
            conn.close()

    def test_reconciles_submitted_sell_filled_post_open_closes_position(self):
        entry_d = self.hist_days[-3]
        conn = init_db(self.db_path)
        upsert_position_open(
            conn,
            symbol="AAPL",
            entry_date=entry_d.isoformat(),
            shares=10,
            entry_avg_price=100.0,
            entry_cost_total=1001.0,
            stop_order_id=None,
            current_stop=None,
            stop_loss_pct=15.0,
            days_held=1,
        )
        sell_id = insert_pending_order(
            conn,
            run_date=self.hist_days[-2].isoformat(),
            target_exec_date=self.eval_date.isoformat(),
            symbol="AAPL",
            action="Sell",
            side="sell",
            planned_shares=10,
            rank=0,
        )
        conn.execute(
            """
            UPDATE orders
            SET status = 'SUBMITTED', filled_shares = 0, fill_price = 120.0,
                alpaca_order_id = 'alp-sell-1',
                detail = 'SUBMITTED Sell AAPL fill 0/10 @ $120.00 (remaining=10); awaiting EOD reconciliation'
            WHERE id = ?
            """,
            (sell_id,),
        )
        conn.commit()
        conn.close()

        filled_sell = SimpleNamespace(
            id="alp-sell-1",
            client_order_id="fbpa_20260610_AAPL_sell_1",
            symbol="AAPL",
            side="sell",
            type="market",
            status="filled",
            filled_qty="10",
            filled_avg_price="125.0",
            filled_at=datetime(2026, 6, 10, 14, 0, tzinfo=timezone.utc),
        )
        tc = _mock_trading_client(
            calendar_dates=[self.eval_date, self.next_trade_date],
            equity=50_000.0,
            positions=[],
            orders=[filled_sell],
        )

        n = len(self.hist_days)
        bars = {
            "SPY": _make_series_bars(self.hist_days, [500.0] * n),
            "AAPL": _make_series_bars(self.hist_days, [125.0] * n),
        }

        result = run_daily_evaluation(
            db_path=self.db_path,
            trading_client=tc,
            data_client=_mock_data_client(bars),
            news_client=_mock_news_client([]),
            eval_date=self.eval_date,
            tickers=["AAPL"],
            fee_bps=10.0,
            llm_caller=_build_fake_llm(lambda role, payload, calls: "{}"),
        )

        self.assertEqual(len(result["reconciled_closures"]), 1)
        self.assertEqual(result["reconciled_closures"][0]["symbol"], "AAPL")
        self.assertEqual(result["reconciled_closures"][0]["exit_reason"], "reconciled_sell")
        self.assertAlmostEqual(result["reconciled_closures"][0]["exit_price"], 125.0, places=4)
        # proceeds = 10 * 125 * (1 - 0.001) = 1248.75; net_pnl = 1248.75 - 1001.0 = 247.75
        self.assertAlmostEqual(result["reconciled_closures"][0]["net_pnl"], 247.75, places=4)

        conn = init_db(self.db_path)
        try:
            ord_row = conn.execute("SELECT status, filled_shares, fill_price FROM orders WHERE id = ?", (sell_id,)).fetchone()
            self.assertEqual(ord_row["status"], "FILLED")
            self.assertEqual(ord_row["filled_shares"], 10)
            self.assertAlmostEqual(ord_row["fill_price"], 125.0, places=4)

            pos = conn.execute("SELECT * FROM positions WHERE symbol = 'AAPL'").fetchone()
            self.assertEqual(pos["state"], "CLOSED")
            self.assertEqual(pos["exit_reason"], "reconciled_sell")
            self.assertAlmostEqual(pos["exit_price"], 125.0, places=4)
            self.assertAlmostEqual(pos["net_pnl"], 247.75, places=4)
        finally:
            conn.close()

    def test_reconciles_submitted_buy_and_sell_expired_zero_fill_and_restores_stop(self):
        entry_d = self.hist_days[-3]
        conn = init_db(self.db_path)
        buy_id = insert_pending_order(
            conn,
            run_date=self.hist_days[-2].isoformat(),
            target_exec_date=self.eval_date.isoformat(),
            symbol="GOOG",
            action="Buy",
            side="buy",
            planned_shares=5,
            rank=100,
            stop_loss_pct=15.0,
        )
        conn.execute(
            "UPDATE orders SET status = 'SUBMITTED', filled_shares = 0, alpaca_order_id = 'alp-buy-exp' WHERE id = ?",
            (buy_id,),
        )
        upsert_position_open(
            conn,
            symbol="AAPL",
            entry_date=entry_d.isoformat(),
            shares=10,
            entry_avg_price=100.0,
            entry_cost_total=1001.0,
            stop_order_id=None,
            current_stop=None,
            stop_loss_pct=15.0,
            days_held=1,
        )
        sell_id = insert_pending_order(
            conn,
            run_date=self.hist_days[-2].isoformat(),
            target_exec_date=self.eval_date.isoformat(),
            symbol="AAPL",
            action="Sell",
            side="sell",
            planned_shares=10,
            rank=0,
        )
        conn.execute(
            "UPDATE orders SET status = 'SUBMITTED', filled_shares = 0, alpaca_order_id = 'alp-sell-exp' WHERE id = ?",
            (sell_id,),
        )
        conn.commit()
        conn.close()

        expired_buy = SimpleNamespace(id="alp-buy-exp", status="expired", filled_qty="0", filled_avg_price=None)
        expired_sell = SimpleNamespace(id="alp-sell-exp", status="canceled", filled_qty="0", filled_avg_price=None)
        tc = _mock_trading_client(
            calendar_dates=[self.eval_date, self.next_trade_date],
            equity=50_000.0,
            positions=[SimpleNamespace(symbol="AAPL", qty="10")],
            orders=[expired_buy, expired_sell],
        )
        tc.submit_order.return_value = SimpleNamespace(id="stop-aapl-restored")

        n = len(self.hist_days)
        bars = {
            "SPY": _make_series_bars(self.hist_days, [500.0] * n),
            "AAPL": _make_series_bars(self.hist_days, [100.0] * n),
            "GOOG": _make_series_bars(self.hist_days, [180.0] * n),
        }

        def _hold_llm(role, payload, calls):
            if role == "fact":
                return json.dumps({"q_t": 0.55, "source_role": "original_reporting", "specificity": "named_parties", "claims": [], "rationale": "ok"})
            if role == "price":
                return json.dumps({"p_mkt": 0.50, "rationale": "ok"})
            return json.dumps({"u": 0.52, "e_pct": 0.10, "needs_audit": False, "rationale": "hold"})

        result = run_daily_evaluation(
            db_path=self.db_path,
            trading_client=tc,
            data_client=_mock_data_client(bars),
            news_client=_mock_news_client([]),
            eval_date=self.eval_date,
            tickers=["AAPL", "GOOG"],
            fee_bps=10.0,
            llm_caller=_build_fake_llm(_hold_llm),
        )

        self.assertEqual(result["reconciled_closures"], [])
        tc.submit_order.assert_called_once()
        stop_req = tc.submit_order.call_args.kwargs["order_data"]
        self.assertIsInstance(stop_req, StopOrderRequest)
        self.assertEqual(stop_req.symbol, "AAPL")
        self.assertEqual(stop_req.qty, 10)
        self.assertAlmostEqual(stop_req.stop_price, 85.0, places=2)
        self.assertTrue(stop_req.client_order_id.startswith("fbpa_"))
        self.assertIn("_rec_", stop_req.client_order_id)
        self.assertNotIn("_stop_", stop_req.client_order_id)

        conn = init_db(self.db_path)
        try:
            self.assertEqual(conn.execute("SELECT status FROM orders WHERE id = ?", (buy_id,)).fetchone()["status"], "EXPIRED")
            self.assertIsNone(conn.execute("SELECT * FROM positions WHERE symbol = 'GOOG'").fetchone())
            self.assertEqual(conn.execute("SELECT status FROM orders WHERE id = ?", (sell_id,)).fetchone()["status"], "EXPIRED")
            aapl = conn.execute("SELECT * FROM positions WHERE symbol = 'AAPL'").fetchone()
            self.assertEqual(aapl["state"], "OPEN")
            self.assertEqual(aapl["shares"], 10)
            self.assertEqual(aapl["stop_order_id"], "stop-aapl-restored")
            self.assertAlmostEqual(aapl["current_stop"], 85.0, places=2)
        finally:
            conn.close()

    def test_reconciles_submitted_buy_warns_when_gtc_stop_submission_fails(self):
        conn = init_db(self.db_path)
        buy_id = insert_pending_order(
            conn,
            run_date=self.hist_days[-2].isoformat(),
            target_exec_date=self.eval_date.isoformat(),
            symbol="MSFT",
            action="Buy",
            side="buy",
            planned_shares=10,
            rank=100,
            stop_loss_pct=15.0,
        )
        conn.execute(
            "UPDATE orders SET status = 'SUBMITTED', filled_shares = 0, alpaca_order_id = 'alp-buy-warn' WHERE id = ?",
            (buy_id,),
        )
        conn.commit()
        conn.close()

        filled_buy = SimpleNamespace(
            id="alp-buy-warn",
            status="filled",
            filled_qty="10",
            filled_avg_price="200.0",
            filled_at=datetime(2026, 6, 10, 13, 35, tzinfo=timezone.utc),
        )
        tc = _mock_trading_client(
            calendar_dates=[self.eval_date, self.next_trade_date],
            equity=50_000.0,
            positions=[SimpleNamespace(symbol="MSFT", qty="10")],
            orders=[filled_buy],
        )
        tc.submit_order.side_effect = RuntimeError("stop rejected after hours")

        n = len(self.hist_days)
        bars = {
            "SPY": _make_series_bars(self.hist_days, [500.0] * n),
            "MSFT": _make_series_bars(self.hist_days, [200.0] * n),
        }

        def _hold_llm(role, payload, calls):
            if role == "fact":
                return json.dumps({"q_t": 0.55, "source_role": "original_reporting", "specificity": "named_parties", "claims": [], "rationale": "ok"})
            if role == "price":
                return json.dumps({"p_mkt": 0.50, "rationale": "ok"})
            return json.dumps({"u": 0.52, "e_pct": 0.10, "needs_audit": False, "rationale": "hold"})

        result = run_daily_evaluation(
            db_path=self.db_path,
            trading_client=tc,
            data_client=_mock_data_client(bars),
            news_client=_mock_news_client([]),
            eval_date=self.eval_date,
            tickers=["MSFT"],
            fee_bps=10.0,
            llm_caller=_build_fake_llm(_hold_llm),
        )

        self.assertIn("Warnings:", result["summary"])
        self.assertIn("stop rejected after hours", result["summary"])
        conn = init_db(self.db_path)
        try:
            self.assertEqual(conn.execute("SELECT status FROM orders WHERE id = ?", (buy_id,)).fetchone()["status"], "FILLED")
            pos = conn.execute("SELECT state, shares, stop_order_id FROM positions WHERE symbol = 'MSFT'").fetchone()
            self.assertEqual(pos["state"], "OPEN")
            self.assertEqual(pos["shares"], 10)
            self.assertIsNone(pos["stop_order_id"])
        finally:
            conn.close()

    def test_hybrid_mode_evaluates_without_deepseek_key_and_forwards_hf_llm_flags(self):
        from scripts.evaluate_daily import build_arg_parser, main, validate_args

        args = build_arg_parser().parse_args(
            [
                "NVDA",
                "--mode",
                "hybrid",
                "--hf-llm-model",
                "Qwen/Qwen2.5-3B-Instruct",
                "--hf-llm-device",
                "cpu",
            ]
        )
        validate_args(args)

        n = len(self.hist_days)
        bars = {
            "SPY": _make_series_bars(self.hist_days, [500.0] * n),
            "NVDA": _make_series_bars(self.hist_days, [100.0] * (n - 1) + [106.0]),
        }
        news_item = SimpleNamespace(
            symbols=["NVDA"],
            headline="NVDA announces $500M guidance raise",
            summary="Official filing.",
            created_at=datetime(2026, 6, 10, 14, 0, tzinfo=timezone.utc),
            source="prnewswire",
        )
        tc = _mock_trading_client(calendar_dates=[self.eval_date, self.next_trade_date], equity=50_000.0)
        hf_calls: list[str] = []

        def fake_hf_caller(system_prompt, user_payload, model, temperature, api_key):
            hf_calls.append(model)
            if "Market Strategist" in system_prompt:
                return json.dumps({"p_mkt": 0.40, "rationale": "Unpriced"})
            return json.dumps({"u": 0.65, "e_pct": 0.75, "needs_audit": False, "rationale": "Buy"})

        with patch("scripts.fbpa_engine.call_deepseek_json", side_effect=AssertionError("DeepSeek must not be called")):
            result = run_daily_evaluation(
                db_path=self.db_path,
                trading_client=tc,
                data_client=_mock_data_client(bars),
                news_client=_mock_news_client([news_item]),
                eval_date=self.eval_date,
                tickers=["NVDA"],
                mode="hybrid",
                finbert_scorer=lambda texts: [{"positive": 0.90, "negative": 0.05, "neutral": 0.05} for _ in texts],
                hf_llm_caller=fake_hf_caller,
                hf_llm_model="Qwen/Qwen2.5-3B-Instruct",
                hf_llm_device="cpu",
            )

        self.assertEqual(result["mode"], "hybrid")
        self.assertTrue(result["has_pending_orders"])
        self.assertEqual(result["pending_orders"][0]["action"], "Buy")
        self.assertEqual(result["pending_orders"][0]["symbol"], "NVDA")
        self.assertTrue(hf_calls)
        self.assertTrue(all(m == "Qwen/Qwen2.5-3B-Instruct" for m in hf_calls))

        # CLI main() forwards --hf-llm-model and --hf-llm-device without DEEPSEEK_API_KEY
        with (
            patch.dict(os.environ, {"ALPACA_API_KEY": "k", "ALPACA_SECRET_KEY": "s"}, clear=True),
            patch("scripts.evaluate_daily.TradingClient"),
            patch("scripts.evaluate_daily.StockHistoricalDataClient"),
            patch("scripts.evaluate_daily.NewsClient"),
            patch("scripts.evaluate_daily.run_daily_evaluation", return_value={"skipped": True, "telegram_text": "skip"}) as mock_eval,
        ):
            rc = main(["NVDA", "--mode", "hybrid", "--hf-llm-model", "Qwen/Qwen2.5-3B-Instruct", "--hf-llm-device", "cpu", "--json"])
        self.assertEqual(rc, 0)
        self.assertEqual(mock_eval.call_args.kwargs["mode"], "hybrid")
        self.assertEqual(mock_eval.call_args.kwargs["hf_llm_model"], "Qwen/Qwen2.5-3B-Instruct")
        self.assertEqual(mock_eval.call_args.kwargs["hf_llm_device"], "cpu")


if __name__ == "__main__":
    unittest.main()
