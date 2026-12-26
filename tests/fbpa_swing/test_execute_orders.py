import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

_WORKTREE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_FBPA_SWING_DIR = os.path.join(_WORKTREE_ROOT, "n8n", "fbpa-swing")
if _FBPA_SWING_DIR not in sys.path:
    sys.path.insert(0, _FBPA_SWING_DIR)

from alpaca.data.enums import DataFeed
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest, ReplaceOrderRequest, StopOrderRequest

from scripts.execute_orders import (
    build_arg_parser,
    execute_pending_orders,
    get_effective_buying_power,
    main,
)
from scripts.log_run import (
    CLIENT_ORDER_PREFIX,
    init_db,
    insert_pending_order,
    upsert_position_open,
)


def _make_account(
    effective_bp: float | None = 20_000.0,
    non_marginable_bp: float | None = 10_000.0,
    buying_power: float | None = None,
    cash: float | None = 10_000.0,
    equity: float | None = 25_000.0,
) -> SimpleNamespace:
    return SimpleNamespace(
        effective_buying_power=effective_bp,
        non_marginable_buying_power=non_marginable_bp,
        buying_power=buying_power,
        cash=cash,
        equity=equity,
    )


def _make_trade_map(prices: dict[str, float]) -> dict[str, SimpleNamespace]:
    return {sym: SimpleNamespace(price=px) for sym, px in prices.items()}


def _make_order_resp(
    order_id: str,
    status: str = "filled",
    filled_qty: float | str = 0,
    filled_avg_price: float | str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        id=order_id,
        status=status,
        filled_qty=filled_qty,
        filled_avg_price=filled_avg_price,
    )


class TestGetEffectiveBuyingPower(unittest.TestCase):
    def test_uses_min_of_effective_and_non_marginable_bp(self):
        self.assertEqual(
            get_effective_buying_power(_make_account(effective_bp=40_000.0, non_marginable_bp=10_000.0, cash=12_000.0)),
            10_000.0,
        )
        self.assertEqual(
            get_effective_buying_power(_make_account(effective_bp=7_500.0, non_marginable_bp=10_000.0, cash=12_000.0)),
            7_500.0,
        )

    def test_falls_back_to_cash_and_clamps_negative(self):
        acct_cash = SimpleNamespace(
            effective_buying_power=None,
            non_marginable_buying_power=None,
            buying_power=None,
            cash=8_200.5,
        )
        self.assertEqual(get_effective_buying_power(acct_cash), 8_200.5)

        acct_partial = SimpleNamespace(
            effective_buying_power=25_000.0,
            non_marginable_buying_power=None,
            buying_power=None,
            cash=6_000.0,
        )
        self.assertEqual(get_effective_buying_power(acct_partial), 6_000.0)

        acct_neg = SimpleNamespace(
            effective_buying_power=-500.0,
            non_marginable_buying_power=10_000.0,
            cash=10_000.0,
        )
        self.assertEqual(get_effective_buying_power(acct_neg), 0.0)

        acct_nan = SimpleNamespace(
            effective_buying_power=float("nan"),
            non_marginable_buying_power=float("inf"),
            buying_power=None,
            cash=4_000.0,
        )
        self.assertEqual(get_effective_buying_power(acct_nan), 4_000.0)


class TestExecuteOrders(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmpdir.name, "fbpa_logs.db")
        conn = init_db(self.db_path)
        conn.close()

    def tearDown(self):
        self._tmpdir.cleanup()

    def _query_order(self, order_id: int) -> sqlite3.Row:
        conn = init_db(self.db_path)
        try:
            return conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
        finally:
            conn.close()

    def _query_positions(self, symbol: str | None = None) -> list[sqlite3.Row]:
        conn = init_db(self.db_path)
        try:
            if symbol:
                return conn.execute(
                    "SELECT * FROM positions WHERE symbol = ? ORDER BY id ASC", (symbol,)
                ).fetchall()
            return conn.execute("SELECT * FROM positions ORDER BY id ASC").fetchall()
        finally:
            conn.close()

    def test_expires_stale_pending_orders_without_force(self):
        # Review Focus #3: PENDING order target_exec_date="2026-12-28" on today="2026-12-29"
        # marked EXPIRED and no Alpaca orders submitted.
        conn = init_db(self.db_path)
        order_id = insert_pending_order(
            conn,
            run_date="2026-12-25",
            target_exec_date="2026-12-28",
            symbol="MSFT",
            action="Buy",
            side="buy",
            planned_shares=10,
            rank=100,
            stop_loss_pct=15.0,
        )
        conn.commit()
        conn.close()

        trading = MagicMock()
        trading.get_clock.return_value = SimpleNamespace(is_open=True)
        trading.get_all_positions.return_value = []
        trading.get_account.return_value = _make_account()
        data = MagicMock()

        res = execute_pending_orders(
            db_path=self.db_path,
            trading_client=trading,
            data_client=data,
            today_et="2026-12-29",
            feed=DataFeed.IEX,
            fee_bps=10.0,
            fill_timeout_sec=1.0,
            execute=True,
            force=False,
        )

        self.assertFalse(res["skipped"])
        self.assertEqual(res["expired_count"], 1)
        self.assertEqual(res["executed_count"], 0)
        trading.submit_order.assert_not_called()
        row = self._query_order(order_id)
        self.assertEqual(row["status"], "EXPIRED")
        self.assertIn("2026-12-29", row["detail"])

    def test_expires_stale_pending_orders_in_dry_run_too(self):
        conn = init_db(self.db_path)
        order_id = insert_pending_order(
            conn,
            run_date="2026-12-25",
            target_exec_date="2026-12-28",
            symbol="AAPL",
            action="Buy",
            side="buy",
            planned_shares=5,
            rank=100,
            stop_loss_pct=15.0,
        )
        conn.commit()
        conn.close()

        trading = MagicMock()
        trading.get_all_positions.return_value = []
        trading.get_account.return_value = _make_account()
        data = MagicMock()

        res = execute_pending_orders(
            db_path=self.db_path,
            trading_client=trading,
            data_client=data,
            today_et="2026-12-29",
            execute=False,
            force=False,
        )

        self.assertTrue(res["dry_run"])
        self.assertEqual(res["expired_count"], 1)
        self.assertEqual(res["executed_count"], 0)
        self.assertEqual(len(res["orders"]), 1)
        self.assertEqual(res["orders"][0]["status"], "WOULD_EXPIRE")
        self.assertIn("WOULD_EXPIRE", res["telegram_text"])
        trading.submit_order.assert_not_called()
        self.assertEqual(self._query_order(order_id)["status"], "PENDING")

    def test_skips_when_market_closed_without_force(self):
        conn = init_db(self.db_path)
        order_id = insert_pending_order(
            conn,
            run_date="2026-12-28",
            target_exec_date="2026-12-29",
            symbol="MSFT",
            action="Buy",
            side="buy",
            planned_shares=5,
            rank=100,
        )
        conn.commit()
        conn.close()

        trading = MagicMock()
        trading.get_clock.return_value = SimpleNamespace(is_open=False)
        data = MagicMock()

        res = execute_pending_orders(
            db_path=self.db_path,
            trading_client=trading,
            data_client=data,
            today_et="2026-12-29",
            execute=True,
            force=False,
        )

        self.assertTrue(res["skipped"])
        self.assertEqual(res["reason"], "market_closed")
        self.assertEqual(res["executed_count"], 0)
        self.assertEqual(res["expired_count"], 0)
        trading.submit_order.assert_not_called()
        self.assertEqual(self._query_order(order_id)["status"], "PENDING")

    def test_force_executes_latest_pending_batch_even_when_closed_or_stale(self):
        conn = init_db(self.db_path)
        old_id = insert_pending_order(
            conn,
            run_date="2026-12-24",
            target_exec_date="2026-12-28",
            symbol="OLD",
            action="Buy",
            side="buy",
            planned_shares=2,
            rank=100,
            stop_loss_pct=15.0,
        )
        latest_id = insert_pending_order(
            conn,
            run_date="2026-12-28",
            target_exec_date="2026-12-29",
            symbol="NEW",
            action="Buy",
            side="buy",
            planned_shares=4,
            rank=100,
            stop_loss_pct=15.0,
        )
        conn.commit()
        conn.close()

        trading = MagicMock()
        trading.get_clock.return_value = SimpleNamespace(is_open=False)
        trading.get_all_positions.return_value = []
        trading.get_account.return_value = _make_account(effective_bp=5_000.0, non_marginable_bp=5_000.0)
        trading.submit_order.side_effect = [
            _make_order_resp("alp-buy-1", "filled", 4, 100.0),
            _make_order_resp("alp-stop-1", "new", 0, None),
        ]
        data = MagicMock()
        data.get_stock_latest_trade.return_value = _make_trade_map({"NEW": 100.0})

        res = execute_pending_orders(
            db_path=self.db_path,
            trading_client=trading,
            data_client=data,
            today_et="2026-12-30",
            fee_bps=10.0,
            fill_timeout_sec=1.0,
            execute=True,
            force=True,
        )

        self.assertFalse(res["skipped"])
        self.assertEqual(res["executed_count"], 1)
        self.assertEqual(self._query_order(old_id)["status"], "PENDING")
        self.assertEqual(self._query_order(latest_id)["status"], "FILLED")

    def test_dry_run_previews_without_submitting_orders(self):
        conn = init_db(self.db_path)
        upsert_position_open(
            conn,
            symbol="AAPL",
            entry_date="2026-12-22",
            shares=10,
            entry_avg_price=150.0,
            entry_cost_total=1501.5,
            stop_order_id="stop-aapl-1",
            current_stop=127.5,
            stop_loss_pct=15.0,
            days_held=4,
        )
        sell_id = insert_pending_order(
            conn,
            run_date="2026-12-28",
            target_exec_date="2026-12-29",
            symbol="AAPL",
            action="Sell",
            side="sell",
            planned_shares=10,
            rank=0,
        )
        buy_id = insert_pending_order(
            conn,
            run_date="2026-12-28",
            target_exec_date="2026-12-29",
            symbol="MSFT",
            action="Buy",
            side="buy",
            planned_shares=50,
            rank=100,
            stop_loss_pct=15.0,
        )
        conn.commit()
        conn.close()

        trading = MagicMock()
        trading.get_all_positions.return_value = [SimpleNamespace(symbol="AAPL", qty="10")]
        trading.get_account.return_value = _make_account(effective_bp=5_000.0, non_marginable_bp=2_000.0)
        data = MagicMock()
        data.get_stock_latest_trade.side_effect = lambda req: _make_trade_map(
            {"AAPL": 160.0, "MSFT": 400.0}
        )

        res = execute_pending_orders(
            db_path=self.db_path,
            trading_client=trading,
            data_client=data,
            today_et="2026-12-29",
            fee_bps=10.0,
            execute=False,
        )

        self.assertTrue(res["dry_run"])
        self.assertEqual(res["executed_count"], 0)
        self.assertEqual(len(res["orders"]), 2)
        self.assertEqual([o["status"] for o in res["orders"]], ["DRY_RUN", "DRY_RUN"])
        self.assertIn("DRY-RUN", res["summary"])
        self.assertIn("DRY-RUN", res["telegram_text"])
        trading.submit_order.assert_not_called()
        trading.cancel_order_by_id.assert_not_called()
        trading.replace_order_by_id.assert_not_called()

        self.assertEqual(self._query_order(sell_id)["status"], "PENDING")
        self.assertEqual(self._query_order(buy_id)["status"], "PENDING")
        positions = self._query_positions()
        self.assertEqual(len(positions), 1)
        self.assertEqual(positions[0]["symbol"], "AAPL")
        self.assertEqual(positions[0]["state"], "OPEN")

    def test_dry_run_followed_by_execute_executes_all_pending_orders(self):
        conn = init_db(self.db_path)
        upsert_position_open(
            conn,
            symbol="AAPL",
            entry_date="2026-12-22",
            shares=10,
            entry_avg_price=100.0,
            entry_cost_total=1001.0,
            stop_order_id="stop-aapl-1",
            current_stop=85.0,
            stop_loss_pct=15.0,
            days_held=4,
        )
        stale_id = insert_pending_order(
            conn,
            run_date="2026-12-25",
            target_exec_date="2026-12-28",
            symbol="OLD",
            action="Buy",
            side="buy",
            planned_shares=3,
            rank=100,
            stop_loss_pct=15.0,
        )
        sell_id = insert_pending_order(
            conn,
            run_date="2026-12-28",
            target_exec_date="2026-12-29",
            symbol="AAPL",
            action="Sell",
            side="sell",
            planned_shares=10,
            rank=0,
            detail="horizon_limit",
        )
        buy_id = insert_pending_order(
            conn,
            run_date="2026-12-28",
            target_exec_date="2026-12-29",
            symbol="MSFT",
            action="Buy",
            side="buy",
            planned_shares=5,
            rank=100,
            stop_loss_pct=15.0,
        )
        conn.commit()
        conn.close()

        trading = MagicMock()
        trading.get_clock.return_value = SimpleNamespace(is_open=True)
        trading.get_all_positions.return_value = [SimpleNamespace(symbol="AAPL", qty="10")]
        trading.get_account.return_value = _make_account(effective_bp=5_000.0, non_marginable_bp=5_000.0)
        data = MagicMock()
        data.get_stock_latest_trade.side_effect = lambda req: _make_trade_map(
            {req.symbol_or_symbols: 120.0 if req.symbol_or_symbols == "AAPL" else 200.0}
        )

        dry_res = execute_pending_orders(
            db_path=self.db_path,
            trading_client=trading,
            data_client=data,
            today_et="2026-12-29",
            fee_bps=10.0,
            execute=False,
        )
        self.assertTrue(dry_res["dry_run"])
        self.assertEqual(dry_res["expired_count"], 1)
        self.assertEqual(dry_res["executed_count"], 0)
        self.assertEqual({o["symbol"]: o["status"] for o in dry_res["orders"]}, {
            "OLD": "WOULD_EXPIRE",
            "AAPL": "DRY_RUN",
            "MSFT": "DRY_RUN",
        })
        self.assertEqual(self._query_order(stale_id)["status"], "PENDING")
        self.assertEqual(self._query_order(sell_id)["status"], "PENDING")
        self.assertEqual(self._query_order(buy_id)["status"], "PENDING")
        self.assertEqual(self._query_positions("AAPL")[0]["state"], "OPEN")

        def _get_order(oid):
            if oid == "stop-aapl-1":
                return _make_order_resp(oid, "canceled", 0, None)
            return _make_order_resp(oid, "filled", 0, None)

        def _submit(order_data):
            if isinstance(order_data, MarketOrderRequest) and order_data.side == OrderSide.SELL:
                return _make_order_resp("alp-sell-1", "filled", 10, 120.0)
            if isinstance(order_data, MarketOrderRequest) and order_data.side == OrderSide.BUY:
                return _make_order_resp("alp-buy-1", "filled", 5, 200.0)
            if isinstance(order_data, StopOrderRequest):
                return _make_order_resp("alp-stop-msft-1", "new", 0, None)
            raise AssertionError(f"Unexpected order request: {order_data!r}")

        trading.get_order_by_id.side_effect = _get_order
        trading.submit_order.side_effect = _submit

        exec_res = execute_pending_orders(
            db_path=self.db_path,
            trading_client=trading,
            data_client=data,
            today_et="2026-12-29",
            fee_bps=10.0,
            fill_timeout_sec=1.0,
            execute=True,
            poll_interval_sec=0.0,
        )
        self.assertFalse(exec_res["dry_run"])
        self.assertEqual(exec_res["expired_count"], 1)
        self.assertEqual(exec_res["executed_count"], 2)
        self.assertEqual(exec_res["errors"], [])
        self.assertEqual(self._query_order(stale_id)["status"], "EXPIRED")
        self.assertEqual(self._query_order(sell_id)["status"], "FILLED")
        self.assertEqual(self._query_order(buy_id)["status"], "FILLED")
        self.assertEqual(self._query_positions("AAPL")[0]["state"], "CLOSED")
        self.assertEqual(self._query_positions("MSFT")[0]["state"], "OPEN")

    def test_sells_cancel_gtc_stop_first_and_buys_clamp_and_attach_gtc_stop(self):
        # Review Focus #4:
        # Pending Sell on AAPL cancels stop_order_id before MarketOrderRequest(SELL) and marks CLOSED.
        # Pending Buy on MSFT clamps qty to 1x min(effective_bp, non_marginable_bp) and submits StopOrderRequest(GTC) at 15% stop.
        conn = init_db(self.db_path)
        upsert_position_open(
            conn,
            symbol="AAPL",
            entry_date="2026-12-22",
            shares=10,
            entry_avg_price=100.0,
            entry_cost_total=1001.0,
            stop_order_id="stop-aapl-1",
            current_stop=85.0,
            stop_loss_pct=15.0,
            days_held=4,
        )
        sell_id = insert_pending_order(
            conn,
            run_date="2026-12-28",
            target_exec_date="2026-12-29",
            symbol="AAPL",
            action="Sell",
            side="sell",
            planned_shares=10,
            rank=0,
            detail="horizon_limit",
        )
        buy_id = insert_pending_order(
            conn,
            run_date="2026-12-28",
            target_exec_date="2026-12-29",
            symbol="MSFT",
            action="Buy",
            side="buy",
            planned_shares=20,
            rank=100,
            stop_loss_pct=15.0,
            trailing_stop=False,
        )
        conn.commit()
        conn.close()

        events: list[tuple[str, object]] = []
        trading = MagicMock()
        trading.get_clock.return_value = SimpleNamespace(is_open=True)
        trading.get_all_positions.return_value = [SimpleNamespace(symbol="AAPL", qty="10")]
        # effective_bp=20000 vs non_marginable_bp=1005 -> clamped to 1005
        # With live_px=200.0 and fee_bps=10 (unit_cost=200.20) -> floor(1005 / 200.20) = 5 shares
        trading.get_account.return_value = _make_account(
            effective_bp=20_000.0,
            non_marginable_bp=1_005.0,
            cash=1_005.0,
        )

        def _cancel(order_id):
            events.append(("cancel", order_id))

        def _get_order(order_id):
            events.append(("get_order", order_id))
            if order_id == "stop-aapl-1":
                return _make_order_resp(order_id, "canceled", 0, None)
            return _make_order_resp(order_id, "filled", 0, None)

        def _submit(order_data):
            events.append(("submit", order_data))
            if isinstance(order_data, MarketOrderRequest) and order_data.side == OrderSide.SELL:
                return _make_order_resp("alp-sell-1", "filled", 10, 120.0)
            if isinstance(order_data, MarketOrderRequest) and order_data.side == OrderSide.BUY:
                return _make_order_resp("alp-buy-1", "filled", 5, 200.0)
            if isinstance(order_data, StopOrderRequest):
                return _make_order_resp("alp-stop-msft-1", "new", 0, None)
            raise AssertionError(f"Unexpected order request: {order_data!r}")

        trading.cancel_order_by_id.side_effect = _cancel
        trading.get_order_by_id.side_effect = _get_order
        trading.submit_order.side_effect = _submit

        data = MagicMock()
        data.get_stock_latest_trade.side_effect = lambda req: _make_trade_map(
            {req.symbol_or_symbols: 120.0 if req.symbol_or_symbols == "AAPL" else 200.0}
        )

        res = execute_pending_orders(
            db_path=self.db_path,
            trading_client=trading,
            data_client=data,
            today_et="2026-12-29",
            feed=DataFeed.IEX,
            fee_bps=10.0,
            fill_timeout_sec=1.0,
            execute=True,
            poll_interval_sec=0.0,
        )

        self.assertFalse(res["skipped"])
        self.assertEqual(res["executed_count"], 2)
        self.assertEqual(res["errors"], [])

        # Verify exact call sequence: cancel stop -> submit SELL -> submit BUY -> submit GTC STOP
        action_seq = [
            (kind, getattr(obj, "symbol", obj), type(obj).__name__)
            for kind, obj in events
            if kind in ("cancel", "submit")
        ]
        self.assertEqual(
            action_seq,
            [
                ("cancel", "stop-aapl-1", "str"),
                ("submit", "AAPL", "MarketOrderRequest"),
                ("submit", "MSFT", "MarketOrderRequest"),
                ("submit", "MSFT", "StopOrderRequest"),
            ],
        )

        sell_req = [obj for kind, obj in events if kind == "submit" and obj.symbol == "AAPL"][0]
        self.assertEqual(sell_req.side, OrderSide.SELL)
        self.assertEqual(sell_req.qty, 10)
        self.assertEqual(sell_req.client_order_id, f"{CLIENT_ORDER_PREFIX}20261229_AAPL_sell_{sell_id}")

        buy_req = [obj for kind, obj in events if kind == "submit" and isinstance(obj, MarketOrderRequest) and obj.symbol == "MSFT"][0]
        self.assertEqual(buy_req.side, OrderSide.BUY)
        self.assertEqual(buy_req.qty, 5)
        self.assertEqual(buy_req.client_order_id, f"{CLIENT_ORDER_PREFIX}20261229_MSFT_buy_{buy_id}")

        stop_req = [obj for kind, obj in events if kind == "submit" and isinstance(obj, StopOrderRequest)][0]
        self.assertEqual(stop_req.symbol, "MSFT")
        self.assertEqual(stop_req.side, OrderSide.SELL)
        self.assertEqual(stop_req.qty, 5)
        self.assertEqual(stop_req.time_in_force, TimeInForce.GTC)
        self.assertAlmostEqual(stop_req.stop_price, 170.0, places=2)
        self.assertEqual(stop_req.client_order_id, f"{CLIENT_ORDER_PREFIX}20261229_MSFT_stop_{buy_id}")

        # Verify SQLite state
        aapl_pos = self._query_positions("AAPL")[0]
        self.assertEqual(aapl_pos["state"], "CLOSED")
        self.assertEqual(aapl_pos["exit_date"], "2026-12-29")
        self.assertAlmostEqual(aapl_pos["exit_price"], 120.0)
        # Proceeds = 10 * 120 * (1 - 0.001) = 1198.8; entry_cost = 1001.0; net_pnl = 197.8
        self.assertAlmostEqual(aapl_pos["net_pnl"], 197.8, places=4)
        self.assertEqual(self._query_order(sell_id)["status"], "FILLED")

        msft_pos = self._query_positions("MSFT")[0]
        self.assertEqual(msft_pos["state"], "OPEN")
        self.assertEqual(msft_pos["entry_date"], "2026-12-29")
        self.assertEqual(msft_pos["shares"], 5)
        self.assertAlmostEqual(msft_pos["entry_avg_price"], 200.0)
        self.assertAlmostEqual(msft_pos["entry_cost_total"], 1001.0, places=4)
        self.assertEqual(msft_pos["stop_order_id"], "alp-stop-msft-1")
        self.assertAlmostEqual(msft_pos["current_stop"], 170.0, places=2)
        self.assertAlmostEqual(msft_pos["stop_loss_pct"], 15.0)

        msft_ord = self._query_order(buy_id)
        self.assertEqual(msft_ord["status"], "FILLED")
        self.assertEqual(msft_ord["filled_shares"], 5)
        self.assertEqual(msft_ord["stop_order_id"], "alp-stop-msft-1")

    def test_topup_anchors_entry_date_and_replaces_unified_gtc_stop(self):
        conn = init_db(self.db_path)
        upsert_position_open(
            conn,
            symbol="NVDA",
            entry_date="2026-12-22",
            shares=10,
            entry_avg_price=100.0,
            entry_cost_total=1001.0,
            peak_close=115.0,
            stop_order_id="stop-nvda-old",
            current_stop=85.0,
            stop_loss_pct=15.0,
            trailing_stop=False,
            days_held=4,
        )
        topup_id = insert_pending_order(
            conn,
            run_date="2026-12-28",
            target_exec_date="2026-12-29",
            symbol="NVDA",
            action="TopUp",
            side="buy",
            planned_shares=5,
            rank=1,
            stop_loss_pct=15.0,
        )
        conn.commit()
        conn.close()

        events: list[tuple[str, object]] = []
        trading = MagicMock()
        trading.get_clock.return_value = SimpleNamespace(is_open=True)
        trading.get_all_positions.return_value = [SimpleNamespace(symbol="NVDA", qty="10")]
        trading.get_account.return_value = _make_account(effective_bp=10_000.0, non_marginable_bp=10_000.0)

        trading.cancel_order_by_id.side_effect = lambda oid: events.append(("cancel", oid))
        trading.get_order_by_id.side_effect = lambda oid: _make_order_resp(oid, "canceled", 0, None)

        def _submit(order_data):
            events.append(("submit", order_data))
            if isinstance(order_data, MarketOrderRequest):
                return _make_order_resp("alp-topup-1", "filled", 5, 130.0)
            return _make_order_resp("alp-stop-nvda-new", "new", 0, None)

        trading.submit_order.side_effect = _submit
        data = MagicMock()
        data.get_stock_latest_trade.return_value = _make_trade_map({"NVDA": 130.0})

        res = execute_pending_orders(
            db_path=self.db_path,
            trading_client=trading,
            data_client=data,
            today_et="2026-12-29",
            fee_bps=10.0,
            fill_timeout_sec=1.0,
            execute=True,
            poll_interval_sec=0.0,
        )

        self.assertEqual(res["executed_count"], 1)
        self.assertEqual(res["errors"], [])

        action_seq = [(k, type(v).__name__) for k, v in events]
        self.assertEqual(
            action_seq,
            [
                ("cancel", "str"),
                ("submit", "MarketOrderRequest"),
                ("submit", "StopOrderRequest"),
            ],
        )

        buy_req = events[1][1]
        self.assertEqual(buy_req.qty, 5)
        self.assertEqual(buy_req.client_order_id, f"{CLIENT_ORDER_PREFIX}20261229_NVDA_topup_{topup_id}")

        stop_req = events[2][1]
        self.assertEqual(stop_req.qty, 15)
        self.assertEqual(stop_req.time_in_force, TimeInForce.GTC)
        # Weighted avg = (10*100 + 5*130)/15 = 110.0; 15% stop = 93.50
        self.assertAlmostEqual(stop_req.stop_price, 93.50, places=2)
        self.assertEqual(stop_req.client_order_id, f"{CLIENT_ORDER_PREFIX}20261229_NVDA_stop_{topup_id}")

        nvda_pos = self._query_positions("NVDA")[0]
        self.assertEqual(nvda_pos["state"], "OPEN")
        self.assertEqual(nvda_pos["entry_date"], "2026-12-22")
        self.assertEqual(nvda_pos["days_held"], 4)
        self.assertEqual(nvda_pos["shares"], 15)
        self.assertAlmostEqual(nvda_pos["entry_avg_price"], 110.0, places=4)
        # 1001.0 + 5*130*1.001 = 1651.65
        self.assertAlmostEqual(nvda_pos["entry_cost_total"], 1651.65, places=4)
        self.assertEqual(nvda_pos["stop_order_id"], "alp-stop-nvda-new")
        self.assertAlmostEqual(nvda_pos["current_stop"], 93.50, places=2)

    def test_trailing_stop_advances_monotonically_only_within_bounds(self):
        # Review Focus #5:
        # Advances stop via replace_order_by_id when new_stop > current_stop + 0.01 and new_stop < live_px - 0.01;
        # skips replacement when new_stop <= current_stop + 0.01 or new_stop >= live_px - 0.01.
        conn = init_db(self.db_path)
        upsert_position_open(
            conn,
            symbol="AMD",
            entry_date="2026-12-20",
            shares=10,
            entry_avg_price=100.0,
            peak_close=120.0,
            stop_order_id="stop-amd-old",
            current_stop=100.0,
            stop_loss_pct=10.0,
            trailing_stop=True,
            days_held=5,
        )
        upsert_position_open(
            conn,
            symbol="INTC",
            entry_date="2026-12-20",
            shares=10,
            entry_avg_price=100.0,
            peak_close=120.0,
            stop_order_id="stop-intc-old",
            current_stop=107.99,  # new_stop=108.00 <= 107.99 + 0.01 -> skip
            stop_loss_pct=10.0,
            trailing_stop=True,
            days_held=5,
        )
        upsert_position_open(
            conn,
            symbol="QCOM",
            entry_date="2026-12-20",
            shares=10,
            entry_avg_price=100.0,
            peak_close=120.0,
            stop_order_id="stop-qcom-old",
            current_stop=90.0,  # new_stop=108.00 >= live_px(108.01) - 0.01 -> skip
            stop_loss_pct=10.0,
            trailing_stop=True,
            days_held=5,
        )
        conn.commit()
        conn.close()

        trading = MagicMock()
        trading.get_clock.return_value = SimpleNamespace(is_open=True)
        trading.get_all_positions.return_value = [
            SimpleNamespace(symbol="AMD", qty="10"),
            SimpleNamespace(symbol="INTC", qty="10"),
            SimpleNamespace(symbol="QCOM", qty="10"),
        ]
        trading.get_account.return_value = _make_account()
        trading.replace_order_by_id.return_value = SimpleNamespace(id="stop-amd-new")

        data = MagicMock()
        data.get_stock_latest_trade.side_effect = lambda req: _make_trade_map(
            {
                req.symbol_or_symbols: {
                    "AMD": 115.0,
                    "INTC": 115.0,
                    "QCOM": 108.01,
                }[req.symbol_or_symbols]
            }
        )

        res = execute_pending_orders(
            db_path=self.db_path,
            trading_client=trading,
            data_client=data,
            today_et="2026-12-29",
            execute=True,
            poll_interval_sec=0.0,
        )

        self.assertEqual(len(res["trailing_updates"]), 1)
        update = res["trailing_updates"][0]
        self.assertEqual(update["symbol"], "AMD")
        self.assertAlmostEqual(update["old_stop"], 100.0, places=2)
        self.assertAlmostEqual(update["new_stop"], 108.0, places=2)
        self.assertEqual(update["new_stop_order_id"], "stop-amd-new")

        trading.replace_order_by_id.assert_called_once()
        call_args = trading.replace_order_by_id.call_args[0]
        self.assertEqual(call_args[0], "stop-amd-old")
        self.assertIsInstance(call_args[1], ReplaceOrderRequest)
        self.assertAlmostEqual(call_args[1].stop_price, 108.0, places=2)
        self.assertIsNotNone(call_args[1].client_order_id)
        self.assertTrue(call_args[1].client_order_id.startswith("fbpa_"))
        self.assertLessEqual(len(call_args[1].client_order_id), 48)

        amd = self._query_positions("AMD")[0]
        self.assertEqual(amd["stop_order_id"], "stop-amd-new")
        self.assertAlmostEqual(amd["current_stop"], 108.0, places=2)
        intc = self._query_positions("INTC")[0]
        self.assertEqual(intc["stop_order_id"], "stop-intc-old")
        qcom = self._query_positions("QCOM")[0]
        self.assertEqual(qcom["stop_order_id"], "stop-qcom-old")

    def test_sell_skips_when_gtc_stop_already_filled(self):
        conn = init_db(self.db_path)
        upsert_position_open(
            conn,
            symbol="TSLA",
            entry_date="2026-12-22",
            shares=5,
            entry_avg_price=200.0,
            entry_cost_total=1001.0,
            stop_order_id="stop-tsla-filled",
            current_stop=170.0,
            stop_loss_pct=15.0,
        )
        sell_id = insert_pending_order(
            conn,
            run_date="2026-12-28",
            target_exec_date="2026-12-29",
            symbol="TSLA",
            action="Sell",
            side="sell",
            planned_shares=5,
            rank=0,
        )
        conn.commit()
        conn.close()

        trading = MagicMock()
        trading.get_clock.return_value = SimpleNamespace(is_open=True)
        trading.get_all_positions.return_value = [SimpleNamespace(symbol="TSLA", qty="5")]
        trading.get_account.return_value = _make_account()
        trading.cancel_order_by_id.side_effect = RuntimeError("order already filled")
        trading.get_order_by_id.return_value = _make_order_resp("stop-tsla-filled", "filled", 5, 170.0)
        data = MagicMock()

        res = execute_pending_orders(
            db_path=self.db_path,
            trading_client=trading,
            data_client=data,
            today_et="2026-12-29",
            execute=True,
            poll_interval_sec=0.0,
        )

        trading.submit_order.assert_not_called()
        self.assertEqual(res["executed_count"], 0)
        self.assertEqual(len(res["errors"]), 1)
        self.assertEqual(self._query_order(sell_id)["status"], "ERROR")
        self.assertEqual(self._query_positions("TSLA")[0]["state"], "OPEN")

    def test_sell_restores_stop_if_market_sell_raises(self):
        conn = init_db(self.db_path)
        upsert_position_open(
            conn,
            symbol="META",
            entry_date="2026-12-22",
            shares=5,
            entry_avg_price=500.0,
            entry_cost_total=2502.5,
            stop_order_id="stop-meta-1",
            current_stop=425.0,
            stop_loss_pct=15.0,
        )
        sell_id = insert_pending_order(
            conn,
            run_date="2026-12-28",
            target_exec_date="2026-12-29",
            symbol="META",
            action="Sell",
            side="sell",
            planned_shares=5,
            rank=0,
        )
        conn.commit()
        conn.close()

        trading = MagicMock()
        trading.get_clock.return_value = SimpleNamespace(is_open=True)
        trading.get_all_positions.return_value = [SimpleNamespace(symbol="META", qty="5")]
        trading.get_account.return_value = _make_account()
        trading.get_order_by_id.return_value = _make_order_resp("stop-meta-1", "canceled", 0, None)
        trading.submit_order.side_effect = [
            RuntimeError("sell rejected"),
            _make_order_resp("stop-meta-restored", "new", 0, None),
        ]
        data = MagicMock()
        data.get_stock_latest_trade.return_value = _make_trade_map({"META": 510.0})

        res = execute_pending_orders(
            db_path=self.db_path,
            trading_client=trading,
            data_client=data,
            today_et="2026-12-29",
            execute=True,
            poll_interval_sec=0.0,
        )

        self.assertEqual(res["executed_count"], 0)
        self.assertEqual(len(res["errors"]), 1)
        self.assertEqual(self._query_order(sell_id)["status"], "ERROR")
        pos = self._query_positions("META")[0]
        self.assertEqual(pos["state"], "OPEN")
        self.assertEqual(pos["stop_order_id"], "stop-meta-restored")

    def test_buy_expired_on_insufficient_buying_power(self):
        conn = init_db(self.db_path)
        buy_id = insert_pending_order(
            conn,
            run_date="2026-12-28",
            target_exec_date="2026-12-29",
            symbol="GOOG",
            action="Buy",
            side="buy",
            planned_shares=5,
            rank=100,
            stop_loss_pct=15.0,
        )
        conn.commit()
        conn.close()

        trading = MagicMock()
        trading.get_clock.return_value = SimpleNamespace(is_open=True)
        trading.get_all_positions.return_value = []
        trading.get_account.return_value = _make_account(effective_bp=100.0, non_marginable_bp=100.0)
        data = MagicMock()
        data.get_stock_latest_trade.return_value = _make_trade_map({"GOOG": 180.0})

        res = execute_pending_orders(
            db_path=self.db_path,
            trading_client=trading,
            data_client=data,
            today_et="2026-12-29",
            execute=True,
            poll_interval_sec=0.0,
        )

        trading.submit_order.assert_not_called()
        self.assertEqual(res["executed_count"], 0)
        self.assertEqual(res["expired_count"], 1)
        row = self._query_order(buy_id)
        self.assertEqual(row["status"], "EXPIRED")
        self.assertIn("Insufficient buying power", row["detail"])

    def test_buy_atr_stop_uses_evaluations_close_to_derive_entry_atr(self):
        conn = init_db(self.db_path)
        run_id = conn.execute(
            "INSERT INTO runs (run_date, pass_type, status, started_at, summary) VALUES ('2026-12-28', 'eval_1605', 'success', '2026-12-28T21:05:00+00:00', 'ok')"
        ).lastrowid
        conn.execute(
            "INSERT INTO evaluations (run_id, run_date, symbol, close_px, action, created_at) VALUES (?, '2026-12-28', 'AVGO', 100.0, 'Buy', '2026-12-28T21:05:00+00:00')",
            (run_id,),
        )
        buy_id = insert_pending_order(
            conn,
            run_date="2026-12-28",
            target_exec_date="2026-12-29",
            symbol="AVGO",
            action="Buy",
            side="buy",
            planned_shares=2,
            rank=100,
            stop_price=92.0,
            stop_loss_pct=0.0,
            stop_atr_mult=2.0,
        )
        conn.commit()
        conn.close()

        trading = MagicMock()
        trading.get_clock.return_value = SimpleNamespace(is_open=True)
        trading.get_all_positions.return_value = []
        trading.get_account.return_value = _make_account(effective_bp=10_000.0, non_marginable_bp=10_000.0)
        submitted: list = []

        def _submit(order_data):
            submitted.append(order_data)
            if isinstance(order_data, MarketOrderRequest):
                return _make_order_resp("alp-avgo-buy", "filled", 2, 102.0)
            return _make_order_resp("alp-avgo-stop", "new", 0, None)

        trading.submit_order.side_effect = _submit
        data = MagicMock()
        data.get_stock_latest_trade.return_value = _make_trade_map({"AVGO": 102.0})

        execute_pending_orders(
            db_path=self.db_path,
            trading_client=trading,
            data_client=data,
            today_et="2026-12-29",
            execute=True,
            poll_interval_sec=0.0,
        )

        stop_req = [o for o in submitted if isinstance(o, StopOrderRequest)][0]
        # entry_atr = (100 - 92) / 2 = 4.0 -> fill 102.0 - 2 * 4.0 = 94.0
        self.assertAlmostEqual(stop_req.stop_price, 94.0, places=2)
        pos = self._query_positions("AVGO")[0]
        self.assertAlmostEqual(pos["entry_atr"], 4.0, places=4)
        self.assertAlmostEqual(pos["current_stop"], 94.0, places=2)
        self.assertEqual(self._query_order(buy_id)["status"], "FILLED")

    def test_sell_partial_fill_timeout_keeps_position_open_with_remaining_shares(self):
        conn = init_db(self.db_path)
        upsert_position_open(
            conn,
            symbol="AAPL",
            entry_date="2026-12-22",
            shares=10,
            entry_avg_price=100.0,
            entry_cost_total=1001.0,
            stop_order_id="stop-aapl-1",
            current_stop=85.0,
            stop_loss_pct=15.0,
            days_held=4,
        )
        sell_id = insert_pending_order(
            conn,
            run_date="2026-12-28",
            target_exec_date="2026-12-29",
            symbol="AAPL",
            action="Sell",
            side="sell",
            planned_shares=10,
            rank=0,
        )
        conn.commit()
        conn.close()

        trading = MagicMock()
        trading.get_clock.return_value = SimpleNamespace(is_open=True)
        trading.get_all_positions.return_value = [SimpleNamespace(symbol="AAPL", qty="10")]
        trading.get_order_by_id.return_value = _make_order_resp("stop-aapl-1", "canceled", 0, None)
        trading.submit_order.return_value = _make_order_resp("alp-sell-partial", "partially_filled", 3, 120.0)
        data = MagicMock()
        data.get_stock_latest_trade.return_value = _make_trade_map({"AAPL": 120.0})

        res = execute_pending_orders(
            db_path=self.db_path,
            trading_client=trading,
            data_client=data,
            today_et="2026-12-29",
            fee_bps=10.0,
            fill_timeout_sec=1.0,
            execute=True,
            poll_interval_sec=0.0,
        )

        self.assertEqual(res["executed_count"], 1)
        self.assertEqual(res["errors"], [])
        ord_row = self._query_order(sell_id)
        self.assertEqual(ord_row["status"], "SUBMITTED")
        self.assertEqual(ord_row["filled_shares"], 3)
        self.assertIn("awaiting EOD reconciliation", ord_row["detail"])

        pos = self._query_positions("AAPL")[0]
        self.assertEqual(pos["state"], "OPEN")
        self.assertEqual(pos["shares"], 7)
        self.assertAlmostEqual(pos["entry_cost_total"], 700.7, places=4)
        self.assertIsNone(pos["exit_date"])
        self.assertIsNone(pos["net_pnl"])
        self.assertIsNone(pos["stop_order_id"])
        self.assertIsNone(pos["current_stop"])

    def test_buy_partial_fill_timeout_protects_actual_filled_only_and_warns(self):
        conn = init_db(self.db_path)
        buy_id = insert_pending_order(
            conn,
            run_date="2026-12-28",
            target_exec_date="2026-12-29",
            symbol="MSFT",
            action="Buy",
            side="buy",
            planned_shares=10,
            rank=100,
            stop_loss_pct=15.0,
        )
        conn.commit()
        conn.close()

        trading = MagicMock()
        trading.get_clock.return_value = SimpleNamespace(is_open=True)
        trading.get_all_positions.return_value = []
        trading.get_account.return_value = _make_account(effective_bp=10_000.0, non_marginable_bp=10_000.0)
        submitted: list = []
        held_qty = 0

        def _submit(order_data):
            nonlocal held_qty
            submitted.append(order_data)
            if isinstance(order_data, MarketOrderRequest):
                held_qty = 3
                return _make_order_resp("alp-buy-partial", "partially_filled", 3, 200.0)
            if isinstance(order_data, StopOrderRequest) and order_data.qty > held_qty:
                raise RuntimeError(f"insufficient qty available: requested {order_data.qty}, held {held_qty}")
            return _make_order_resp("alp-stop-msft-1", "new", 0, None)

        trading.submit_order.side_effect = _submit
        data = MagicMock()
        data.get_stock_latest_trade.return_value = _make_trade_map({"MSFT": 200.0})

        res = execute_pending_orders(
            db_path=self.db_path,
            trading_client=trading,
            data_client=data,
            today_et="2026-12-29",
            fee_bps=10.0,
            fill_timeout_sec=1.0,
            execute=True,
            poll_interval_sec=0.0,
        )

        self.assertEqual(res["executed_count"], 1)
        self.assertEqual(res["errors"], [])
        ord_row = self._query_order(buy_id)
        self.assertEqual(ord_row["status"], "SUBMITTED")
        self.assertEqual(ord_row["filled_shares"], 3)
        self.assertIn("awaiting EOD reconciliation", ord_row["detail"])

        stop_req = [o for o in submitted if isinstance(o, StopOrderRequest)][0]
        self.assertEqual(stop_req.qty, 3)
        self.assertAlmostEqual(stop_req.stop_price, 170.0, places=2)

        pos = self._query_positions("MSFT")[0]
        self.assertEqual(pos["state"], "OPEN")
        self.assertEqual(pos["shares"], 3)
        self.assertAlmostEqual(pos["entry_cost_total"], 600.6, places=4)
        self.assertEqual(pos["stop_order_id"], "alp-stop-msft-1")
        self.assertAlmostEqual(pos["current_stop"], 170.0, places=2)

    def test_buy_zero_fill_timeout_skips_position_and_stop(self):
        conn = init_db(self.db_path)
        buy_id = insert_pending_order(
            conn,
            run_date="2026-12-28",
            target_exec_date="2026-12-29",
            symbol="MSFT",
            action="Buy",
            side="buy",
            planned_shares=10,
            rank=100,
            stop_loss_pct=15.0,
        )
        conn.commit()
        conn.close()

        trading = MagicMock()
        trading.get_clock.return_value = SimpleNamespace(is_open=True)
        trading.get_all_positions.return_value = []
        trading.get_account.return_value = _make_account(effective_bp=10_000.0, non_marginable_bp=10_000.0)
        submitted: list = []

        def _submit(order_data):
            submitted.append(order_data)
            if isinstance(order_data, StopOrderRequest):
                raise AssertionError("Must not submit SELL stop when 0 shares filled")
            return _make_order_resp("alp-buy-zero", "accepted", 0, None)

        trading.submit_order.side_effect = _submit
        data = MagicMock()
        data.get_stock_latest_trade.return_value = _make_trade_map({"MSFT": 200.0})

        res = execute_pending_orders(
            db_path=self.db_path,
            trading_client=trading,
            data_client=data,
            today_et="2026-12-29",
            fee_bps=10.0,
            fill_timeout_sec=1.0,
            execute=True,
            poll_interval_sec=0.0,
        )

        self.assertEqual(res["executed_count"], 1)
        self.assertEqual(res["errors"], [])
        self.assertEqual(len(submitted), 1)
        self.assertIsInstance(submitted[0], MarketOrderRequest)

        ord_row = self._query_order(buy_id)
        self.assertEqual(ord_row["status"], "SUBMITTED")
        self.assertEqual(ord_row["filled_shares"], 0)
        self.assertIn("awaiting EOD reconciliation", ord_row["detail"])
        self.assertEqual(self._query_positions("MSFT"), [])

    def test_sell_zero_fill_timeout_leaves_position_open_with_full_shares(self):
        conn = init_db(self.db_path)
        upsert_position_open(
            conn,
            symbol="AAPL",
            entry_date="2026-12-22",
            shares=10,
            entry_avg_price=100.0,
            entry_cost_total=1001.0,
            stop_order_id="stop-aapl-1",
            current_stop=85.0,
            stop_loss_pct=15.0,
            days_held=4,
        )
        sell_id = insert_pending_order(
            conn,
            run_date="2026-12-28",
            target_exec_date="2026-12-29",
            symbol="AAPL",
            action="Sell",
            side="sell",
            planned_shares=10,
            rank=0,
        )
        conn.commit()
        conn.close()

        trading = MagicMock()
        trading.get_clock.return_value = SimpleNamespace(is_open=True)
        trading.get_all_positions.return_value = [SimpleNamespace(symbol="AAPL", qty="10")]
        trading.get_order_by_id.return_value = _make_order_resp("stop-aapl-1", "canceled", 0, None)
        trading.submit_order.return_value = _make_order_resp("alp-sell-zero", "accepted", 0, None)
        data = MagicMock()
        data.get_stock_latest_trade.return_value = _make_trade_map({"AAPL": 120.0})

        res = execute_pending_orders(
            db_path=self.db_path,
            trading_client=trading,
            data_client=data,
            today_et="2026-12-29",
            fee_bps=10.0,
            fill_timeout_sec=1.0,
            execute=True,
            poll_interval_sec=0.0,
        )

        self.assertEqual(res["executed_count"], 1)
        self.assertEqual(res["errors"], [])
        ord_row = self._query_order(sell_id)
        self.assertEqual(ord_row["status"], "SUBMITTED")
        self.assertEqual(ord_row["filled_shares"], 0)
        self.assertIn("awaiting EOD reconciliation", ord_row["detail"])

        pos = self._query_positions("AAPL")[0]
        self.assertEqual(pos["state"], "OPEN")
        self.assertEqual(pos["shares"], 10)
        self.assertAlmostEqual(pos["entry_cost_total"], 1001.0, places=4)
        self.assertIsNone(pos["exit_date"])
        self.assertIsNone(pos["net_pnl"])
        self.assertIsNone(pos["stop_order_id"])
        self.assertIsNone(pos["current_stop"])

    def test_topup_partial_fill_timeout_protects_held_now_and_anchors_entry(self):
        conn = init_db(self.db_path)
        upsert_position_open(
            conn,
            symbol="NVDA",
            entry_date="2026-12-22",
            shares=10,
            entry_avg_price=100.0,
            entry_cost_total=1001.0,
            peak_close=115.0,
            stop_order_id="stop-nvda-old",
            current_stop=85.0,
            stop_loss_pct=15.0,
            days_held=4,
        )
        topup_id = insert_pending_order(
            conn,
            run_date="2026-12-28",
            target_exec_date="2026-12-29",
            symbol="NVDA",
            action="TopUp",
            side="buy",
            planned_shares=5,
            rank=1,
            stop_loss_pct=15.0,
        )
        conn.commit()
        conn.close()

        trading = MagicMock()
        trading.get_clock.return_value = SimpleNamespace(is_open=True)
        trading.get_all_positions.return_value = [SimpleNamespace(symbol="NVDA", qty="10")]
        trading.get_account.return_value = _make_account(effective_bp=10_000.0, non_marginable_bp=10_000.0)
        trading.get_order_by_id.return_value = _make_order_resp("stop-nvda-old", "canceled", 0, None)
        submitted: list = []
        held_qty = 10

        def _submit(order_data):
            nonlocal held_qty
            submitted.append(order_data)
            if isinstance(order_data, MarketOrderRequest):
                held_qty = 12
                return _make_order_resp("alp-topup-partial", "partially_filled", 2, 130.0)
            if isinstance(order_data, StopOrderRequest) and order_data.qty > held_qty:
                raise RuntimeError(f"insufficient qty available: requested {order_data.qty}, held {held_qty}")
            return _make_order_resp("alp-stop-nvda-new", "new", 0, None)

        trading.submit_order.side_effect = _submit
        data = MagicMock()
        data.get_stock_latest_trade.return_value = _make_trade_map({"NVDA": 130.0})

        res = execute_pending_orders(
            db_path=self.db_path,
            trading_client=trading,
            data_client=data,
            today_et="2026-12-29",
            fee_bps=10.0,
            fill_timeout_sec=1.0,
            execute=True,
            poll_interval_sec=0.0,
        )

        self.assertEqual(res["executed_count"], 1)
        self.assertEqual(res["errors"], [])
        ord_row = self._query_order(topup_id)
        self.assertEqual(ord_row["status"], "SUBMITTED")
        self.assertEqual(ord_row["filled_shares"], 2)
        self.assertIn("awaiting EOD reconciliation", ord_row["detail"])

        stop_req = [o for o in submitted if isinstance(o, StopOrderRequest)][0]
        self.assertEqual(stop_req.qty, 12)

        pos = self._query_positions("NVDA")[0]
        self.assertEqual(pos["entry_date"], "2026-12-22")
        self.assertEqual(pos["days_held"], 4)
        self.assertEqual(pos["shares"], 12)
        # 1001.0 + 2*130*1.001 = 1261.26
        self.assertAlmostEqual(pos["entry_cost_total"], 1261.26, places=4)
        self.assertEqual(pos["stop_order_id"], "alp-stop-nvda-new")

    def test_failed_sell_and_topup_skip_trailing_stop_replacement(self):
        conn = init_db(self.db_path)
        upsert_position_open(
            conn,
            symbol="TSLA",
            entry_date="2026-12-20",
            shares=5,
            entry_avg_price=200.0,
            entry_cost_total=1001.0,
            peak_close=250.0,
            stop_order_id="stop-tsla-dead",
            current_stop=170.0,
            stop_loss_pct=15.0,
            trailing_stop=True,
            days_held=5,
        )
        upsert_position_open(
            conn,
            symbol="AMD",
            entry_date="2026-12-20",
            shares=10,
            entry_avg_price=100.0,
            entry_cost_total=1001.0,
            peak_close=150.0,
            stop_order_id="stop-amd-old",
            current_stop=100.0,
            stop_loss_pct=10.0,
            trailing_stop=True,
            days_held=5,
        )
        sell_id = insert_pending_order(
            conn,
            run_date="2026-12-28",
            target_exec_date="2026-12-29",
            symbol="TSLA",
            action="Sell",
            side="sell",
            planned_shares=5,
            rank=0,
        )
        topup_id = insert_pending_order(
            conn,
            run_date="2026-12-28",
            target_exec_date="2026-12-29",
            symbol="AMD",
            action="TopUp",
            side="buy",
            planned_shares=5,
            rank=1,
            stop_loss_pct=10.0,
        )
        conn.commit()
        conn.close()

        trading = MagicMock()
        trading.get_clock.return_value = SimpleNamespace(is_open=True)
        trading.get_all_positions.return_value = [
            SimpleNamespace(symbol="TSLA", qty="5"),
            SimpleNamespace(symbol="AMD", qty="10"),
        ]
        trading.get_account.return_value = _make_account(effective_bp=10_000.0, non_marginable_bp=10_000.0)

        def _cancel(oid):
            if oid == "stop-tsla-dead":
                raise RuntimeError("already filled")

        def _get_order(oid):
            if oid == "stop-tsla-dead":
                return _make_order_resp(oid, "filled", 5, 170.0)
            return _make_order_resp(oid, "canceled", 0, None)

        trading.cancel_order_by_id.side_effect = _cancel
        trading.get_order_by_id.side_effect = _get_order
        trading.submit_order.side_effect = [
            RuntimeError("topup rejected"),
            _make_order_resp("stop-amd-restored", "new", 0, None),
        ]
        data = MagicMock()
        data.get_stock_latest_trade.side_effect = lambda req: _make_trade_map(
            {req.symbol_or_symbols: 240.0 if req.symbol_or_symbols == "TSLA" else 145.0}
        )

        res = execute_pending_orders(
            db_path=self.db_path,
            trading_client=trading,
            data_client=data,
            today_et="2026-12-29",
            execute=True,
            poll_interval_sec=0.0,
        )

        self.assertEqual(self._query_order(sell_id)["status"], "ERROR")
        self.assertEqual(self._query_order(topup_id)["status"], "ERROR")
        self.assertEqual(len(res["errors"]), 2)
        self.assertEqual(res["trailing_updates"], [])
        trading.replace_order_by_id.assert_not_called()

    def test_cli_defaults_to_dry_run_and_enforces_paper_true(self):
        parser = build_arg_parser()
        args = parser.parse_args([])
        self.assertFalse(args.execute)
        self.assertFalse(args.force)
        self.assertEqual(args.feed, "iex")

        fake_trading = MagicMock()
        fake_trading.get_all_positions.return_value = []
        fake_trading.get_account.return_value = _make_account()
        fake_data = MagicMock()

        env = {
            "ALPACA_API_KEY": "test-key",
            "ALPACA_SECRET_KEY": "test-secret",
        }
        buf = io.StringIO()
        with patch.dict(os.environ, env, clear=True), \
             patch("scripts.execute_orders.TradingClient", return_value=fake_trading) as mock_tc, \
             patch("scripts.execute_orders.StockHistoricalDataClient", return_value=fake_data), \
             redirect_stdout(buf):
            code = main(["--db", self.db_path, "--json"])

        self.assertEqual(code, 0)
        mock_tc.assert_called_once_with("test-key", "test-secret", paper=True)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["dry_run"])
        self.assertFalse(payload["skipped"])
        for key in (
            "skipped",
            "run_date",
            "dry_run",
            "executed_count",
            "expired_count",
            "trailing_updates",
            "orders",
            "summary",
            "telegram_text",
        ):
            self.assertIn(key, payload)


if __name__ == "__main__":
    unittest.main()
