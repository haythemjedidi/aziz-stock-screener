import importlib.util
import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd
from alpaca.data.enums import DataFeed
from alpaca.trading.enums import OrderSide, OrderStatus, OrderType, TimeInForce
from alpaca.trading.requests import MarketOrderRequest, ReplaceOrderRequest, StopOrderRequest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_MANAGE_PATH = os.path.join(_REPO_ROOT, "n8n", "one-hour-trade", "scripts", "manage_position.py")
_ET = ZoneInfo("America/New_York")


def _load_manage_position():
    spec = importlib.util.spec_from_file_location("one_hour_manage_position", _MANAGE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec for {_MANAGE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["one_hour_manage_position"] = module
    spec.loader.exec_module(module)
    return module


manage_position = _load_manage_position()


def _make_bars(symbol: str, rows: list[tuple[str, float, float, float, float]]) -> pd.DataFrame:
    """Builds a MultiIndex (symbol, timestamp) 1m bars DataFrame like Alpaca's BarSet.df."""
    timestamps = [pd.Timestamp(ts, tz=_ET) for ts, *_ in rows]
    data = [
        {"open": o, "high": h, "low": l, "close": c, "volume": 10000.0}
        for _, o, h, l, c in rows
    ]
    idx = pd.MultiIndex.from_arrays(
        [[symbol] * len(rows), timestamps],
        names=["symbol", "timestamp"],
    )
    return pd.DataFrame(data, index=idx)


def _bar_set(df: pd.DataFrame) -> SimpleNamespace:
    return SimpleNamespace(df=df)


def _order(
    order_id: str,
    symbol: str,
    side: OrderSide,
    order_type: OrderType,
    status: OrderStatus,
    client_order_id: str = "",
    stop_price: float | None = None,
    qty: str = "100",
    filled_qty: str = "0",
    filled_avg_price: str | None = None,
    filled_at: datetime | None = None,
    time_in_force: TimeInForce = TimeInForce.DAY,
    legs: list | None = None,
):
    return SimpleNamespace(
        id=order_id,
        symbol=symbol,
        side=side,
        order_type=order_type,
        status=status,
        client_order_id=client_order_id,
        stop_price=None if stop_price is None else str(stop_price),
        qty=qty,
        filled_qty=filled_qty,
        filled_avg_price=filled_avg_price,
        filled_at=filled_at,
        time_in_force=time_in_force,
        legs=legs,
    )


def _position(symbol: str, qty: str = "100", avg_entry_price: str = "5.16", current_price: str = "5.32"):
    return SimpleNamespace(
        symbol=symbol,
        qty=qty,
        avg_entry_price=avg_entry_price,
        current_price=current_price,
    )


def _seed_trade(
    db_path: str,
    symbol: str = "DGLY",
    entry_order_id: str = "entry-1",
    stop_order_id: str = "stop-1",
    client_order_id: str = "1hr_DGLY_20261223_094500",
    qty: int = 100,
    entry_price: float = 5.16,
    initial_stop: float = 4.89,
    current_stop: float = 4.89,
    be_moved: int = 0,
    highest_hod: float = 5.16,
    next_resistance: float | None = 6.20,
    state: str = "OPEN",
) -> None:
    conn = manage_position.init_trades_db(db_path)
    try:
        conn.execute(
            """
            INSERT INTO trades (
                run_date, symbol, entry_order_id, stop_order_id, client_order_id,
                qty, entry_price, initial_stop, current_stop, be_moved,
                highest_hod, next_resistance, state, last_action, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "2026-12-23",
                symbol,
                entry_order_id,
                stop_order_id,
                client_order_id,
                qty,
                entry_price,
                initial_stop,
                current_stop,
                be_moved,
                highest_hod,
                next_resistance,
                state,
                "entry_submitted",
                "2026-12-23T09:46:00-05:00",
                "2026-12-23T09:46:00-05:00",
            ),
        )
        conn.commit()
    finally:
        conn.close()


class TestEvaluateStopAction(unittest.TestCase):
    def test_advance_to_breakeven_after_pullback_resumption(self):
        trade = {
            "symbol": "DGLY",
            "entry_price": 5.16,
            "current_stop": 4.89,
            "be_moved": False,
            "highest_hod": 5.16,
        }
        bars = _make_bars(
            "DGLY",
            [
                ("2026-12-23 09:46:00", 5.16, 5.30, 5.15, 5.28),
                ("2026-12-23 09:47:00", 5.28, 5.28, 5.18, 5.20),
                ("2026-12-23 09:48:00", 5.20, 5.32, 5.19, 5.32),
            ],
        )
        result = manage_position.evaluate_stop_action(
            trade=trade,
            bars_1m=bars,
            current_price=5.32,
            next_resistance=6.20,
        )
        self.assertEqual(result["action"], "move_breakeven")
        self.assertEqual(result["new_stop"], 5.16)
        self.assertTrue(result["be_moved"])
        self.assertEqual(result["new_highest_hod"], 5.32)
        self.assertTrue(result["reason"])

    def test_no_breakeven_before_pullback_or_when_price_too_close(self):
        trade = {
            "symbol": "DGLY",
            "entry_price": 5.16,
            "current_stop": 4.89,
            "be_moved": False,
            "highest_hod": 5.16,
        }
        # Strictly monotonic climb with no pullback bar
        monotonic_bars = _make_bars(
            "DGLY",
            [
                ("2026-12-23 09:46:00", 5.16, 5.20, 5.16, 5.19),
                ("2026-12-23 09:47:00", 5.19, 5.25, 5.19, 5.24),
                ("2026-12-23 09:48:00", 5.24, 5.30, 5.24, 5.29),
            ],
        )
        res_mono = manage_position.evaluate_stop_action(
            trade=trade,
            bars_1m=monotonic_bars,
            current_price=5.30,
            next_resistance=6.20,
        )
        self.assertEqual(res_mono["action"], "none")
        self.assertIsNone(res_mono["new_stop"])
        self.assertFalse(res_mono["be_moved"])

        # Pullback occurred earlier, but current_price dropped to <= entry_price
        pullback_bars = _make_bars(
            "DGLY",
            [
                ("2026-12-23 09:46:00", 5.16, 5.30, 5.15, 5.28),
                ("2026-12-23 09:47:00", 5.28, 5.28, 5.18, 5.20),
                ("2026-12-23 09:48:00", 5.20, 5.21, 5.14, 5.16),
            ],
        )
        res_close = manage_position.evaluate_stop_action(
            trade=trade,
            bars_1m=pullback_bars,
            current_price=5.16,
            next_resistance=6.20,
        )
        self.assertEqual(res_close["action"], "none")
        self.assertIsNone(res_close["new_stop"])
        self.assertFalse(res_close["be_moved"])

        # Also when current_price is 5.10 (below entry)
        res_below = manage_position.evaluate_stop_action(
            trade=trade,
            bars_1m=pullback_bars,
            current_price=5.10,
            next_resistance=6.20,
        )
        self.assertEqual(res_below["action"], "none")
        self.assertIsNone(res_below["new_stop"])

    def test_no_breakeven_on_lower_high_bounce_or_expansion_bar(self):
        trade = {
            "symbol": "DGLY",
            "entry_price": 5.16,
            "current_stop": 4.89,
            "be_moved": False,
            "highest_hod": 5.16,
        }
        # Push to 5.30, pull back to H=5.28 L=5.18 C=5.20, then only bounce to 5.29 (< 5.30)
        bounce_bars = _make_bars(
            "DGLY",
            [
                ("2026-12-23 09:46:00", 5.16, 5.30, 5.15, 5.28),
                ("2026-12-23 09:47:00", 5.28, 5.28, 5.18, 5.20),
                ("2026-12-23 09:48:00", 5.20, 5.29, 5.19, 5.29),
            ],
        )
        res_bounce = manage_position.evaluate_stop_action(
            trade=trade,
            bars_1m=bounce_bars,
            current_price=5.29,
            next_resistance=6.20,
        )
        self.assertEqual(res_bounce["action"], "none")
        self.assertIsNone(res_bounce["new_stop"])
        self.assertFalse(res_bounce["be_moved"])

        # Expansion bar with slightly lower wick (5.15 < 5.16) but higher high and higher close
        expansion_bars = _make_bars(
            "DGLY",
            [
                ("2026-12-23 09:46:00", 5.16, 5.22, 5.16, 5.21),
                ("2026-12-23 09:47:00", 5.20, 5.30, 5.15, 5.29),
            ],
        )
        res_expansion = manage_position.evaluate_stop_action(
            trade=trade,
            bars_1m=expansion_bars,
            current_price=5.32,
            next_resistance=6.20,
        )
        self.assertEqual(res_expansion["action"], "none")
        self.assertIsNone(res_expansion["new_stop"])
        self.assertFalse(res_expansion["be_moved"])

    def test_trail_hod_after_breakeven_monotonic(self):
        trade = {
            "symbol": "DGLY",
            "entry_price": 5.16,
            "current_stop": 5.16,
            "be_moved": True,
            "highest_hod": 5.40,
        }
        # Same 5-minute bucket (09:50..09:52): 1m wick must NOT trigger premature 5m HOD trailing
        bars_same_5m = _make_bars(
            "DGLY",
            [
                ("2026-12-23 09:50:00", 5.30, 5.40, 5.28, 5.39),
                ("2026-12-23 09:51:00", 5.39, 5.39, 5.36, 5.37),
                ("2026-12-23 09:52:00", 5.37, 5.65, 5.37, 5.62),
            ],
        )
        res_1m_ignored = manage_position.evaluate_stop_action(
            trade=trade,
            bars_1m=bars_same_5m,
            current_price=5.62,
            next_resistance=6.20,
        )
        self.assertEqual(res_1m_ignored["action"], "none")
        self.assertIsNone(res_1m_ignored["new_stop"])
        self.assertEqual(res_1m_ignored["new_highest_hod"], 5.65)

        # Distinct 5-minute candles (09:50 push, 09:55 5m pullback to 5.36, 10:00 5m breakout to 5.65)
        bars_5m = _make_bars(
            "DGLY",
            [
                ("2026-12-23 09:50:00", 5.30, 5.40, 5.28, 5.39),
                ("2026-12-23 09:55:00", 5.39, 5.39, 5.36, 5.37),
                ("2026-12-23 10:00:00", 5.37, 5.65, 5.37, 5.62),
            ],
        )
        result = manage_position.evaluate_stop_action(
            trade=trade,
            bars_1m=bars_5m,
            current_price=5.62,
            next_resistance=6.20,
        )
        self.assertEqual(result["action"], "trail_hod")
        self.assertEqual(result["new_stop"], 5.35)
        self.assertEqual(result["new_highest_hod"], 5.65)
        self.assertTrue(result["be_moved"])

        # Monotonic guard: if current_stop is already 5.40 (>= 5.35), never lower it
        higher_stop_trade = dict(trade, current_stop=5.40)
        res_no_lower = manage_position.evaluate_stop_action(
            trade=higher_stop_trade,
            bars_1m=bars_5m,
            current_price=5.62,
            next_resistance=6.20,
        )
        self.assertEqual(res_no_lower["action"], "none")
        self.assertIsNone(res_no_lower["new_stop"])
        self.assertEqual(res_no_lower["new_highest_hod"], 5.65)

    def test_resistance_tighten_vs_exit(self):
        trade = {
            "symbol": "DGLY",
            "entry_price": 5.16,
            "current_stop": 5.35,
            "be_moved": True,
            "highest_hod": 5.65,
        }
        # Resistance 6.00 -> threshold 6.00 * 0.995 = 5.97
        bars = _make_bars(
            "DGLY",
            [
                ("2026-12-23 09:55:00", 5.80, 5.92, 5.79, 5.90),
                ("2026-12-23 09:56:00", 5.90, 5.98, 5.89, 5.95),
            ],
        )
        tighten_res = manage_position.evaluate_stop_action(
            trade=trade,
            bars_1m=bars,
            current_price=5.95,
            next_resistance=6.00,
            resistance_action="tighten",
        )
        self.assertEqual(tighten_res["action"], "tighten_resistance")
        # max(prev_1m_low - 0.01 = 5.78, 5.95 * 0.985 = 5.86075 -> 5.86)
        self.assertEqual(tighten_res["new_stop"], 5.86)
        self.assertLessEqual(tighten_res["new_stop"], 5.94)
        self.assertGreater(tighten_res["new_stop"], trade["current_stop"])

        exit_res = manage_position.evaluate_stop_action(
            trade=trade,
            bars_1m=bars,
            current_price=5.95,
            next_resistance=6.00,
            resistance_action="exit",
        )
        self.assertEqual(exit_res["action"], "exit_resistance")
        self.assertIsNone(exit_res["new_stop"])


class TestRunManagementCycle(unittest.TestCase):
    def test_run_management_cycle_skips_unfilled_parent_and_cancels_stale_after_1015(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "one_hour_logs.db")
            _seed_trade(
                db_path,
                symbol="WAIT",
                entry_order_id="parent-unfilled-1",
                stop_order_id="child-held-1",
                client_order_id="1hr_WAIT_20261223_094500",
                entry_price=4.10,
                initial_stop=3.85,
                current_stop=3.85,
                state="PENDING_ENTRY",
            )
            unfilled_parent = _order(
                order_id="parent-unfilled-1",
                symbol="WAIT",
                side=OrderSide.BUY,
                order_type=OrderType.STOP_LIMIT,
                status=OrderStatus.NEW,
                client_order_id="1hr_WAIT_20261223_094500",
                stop_price=4.10,
                filled_qty="0",
            )

            trading_client = MagicMock()
            trading_client.get_all_positions.return_value = []
            trading_client.get_orders.return_value = [unfilled_parent]
            data_client = MagicMock()

            # At 09:55 ET: unfilled 1hr_ parent is NOT touched
            res_early = manage_position.run_management_cycle(
                trading_client=trading_client,
                data_client=data_client,
                db_path=db_path,
                now_et=datetime(2026, 12, 23, 9, 55, tzinfo=_ET),
                feed=DataFeed.IEX,
                cancel_stale_after="10:15",
                execute=True,
            )
            trading_client.replace_order_by_id.assert_not_called()
            trading_client.cancel_order_by_id.assert_not_called()
            self.assertEqual(res_early["actions"], [])

            # At 10:16 ET: unfilled 1hr_ parent IS cancelled when execute=True
            res_stale = manage_position.run_management_cycle(
                trading_client=trading_client,
                data_client=data_client,
                db_path=db_path,
                now_et=datetime(2026, 12, 23, 10, 16, tzinfo=_ET),
                feed=DataFeed.IEX,
                cancel_stale_after="10:15",
                execute=True,
            )
            trading_client.replace_order_by_id.assert_not_called()
            trading_client.cancel_order_by_id.assert_called_once_with("parent-unfilled-1")
            self.assertEqual(len(res_stale["actions"]), 1)
            self.assertEqual(res_stale["actions"][0]["action"], "cancel_stale_entry")
            self.assertEqual(res_stale["actions"][0]["symbol"], "WAIT")

            conn = sqlite3.connect(db_path)
            state_row = conn.execute(
                "SELECT state, last_action FROM trades WHERE symbol = 'WAIT'"
            ).fetchone()
            conn.close()
            self.assertEqual(state_row, ("CANCELED", "cancel_stale_entry"))

            # Filled position with open child STOP order calls replace_order_by_id
            db_path_2 = os.path.join(tmpdir, "one_hour_logs_2.db")
            _seed_trade(
                db_path_2,
                symbol="DGLY",
                entry_order_id="entry-1",
                stop_order_id="stop-1",
                client_order_id="1hr_DGLY_20261223_094500",
                entry_price=5.16,
                initial_stop=4.89,
                current_stop=4.89,
                be_moved=0,
                highest_hod=5.16,
                next_resistance=6.20,
                state="OPEN",
            )
            child_stop = _order(
                order_id="stop-1",
                symbol="DGLY",
                side=OrderSide.SELL,
                order_type=OrderType.STOP,
                status=OrderStatus.NEW,
                stop_price=4.89,
                qty="100",
            )
            filled_parent = _order(
                order_id="entry-1",
                symbol="DGLY",
                side=OrderSide.BUY,
                order_type=OrderType.STOP_LIMIT,
                status=OrderStatus.FILLED,
                client_order_id="1hr_DGLY_20261223_094500",
                filled_qty="100",
                filled_avg_price="5.16",
                filled_at=datetime(2026, 12, 23, 9, 46, tzinfo=_ET),
                legs=[child_stop],
            )
            trading_client_2 = MagicMock()
            trading_client_2.get_all_positions.return_value = [
                _position("DGLY", qty="100", avg_entry_price="5.16", current_price="5.32")
            ]
            trading_client_2.get_orders.return_value = [filled_parent]
            trading_client_2.replace_order_by_id.return_value = SimpleNamespace(id="stop-2")

            data_client_2 = MagicMock()
            data_client_2.get_stock_bars.return_value = _bar_set(
                _make_bars(
                    "DGLY",
                    [
                        ("2026-12-23 09:46:00", 5.16, 5.30, 5.15, 5.28),
                        ("2026-12-23 09:47:00", 5.28, 5.28, 5.18, 5.20),
                        ("2026-12-23 09:48:00", 5.20, 5.32, 5.19, 5.32),
                    ],
                )
            )

            res_fill = manage_position.run_management_cycle(
                trading_client=trading_client_2,
                data_client=data_client_2,
                db_path=db_path_2,
                now_et=datetime(2026, 12, 23, 9, 49, tzinfo=_ET),
                feed=DataFeed.IEX,
                execute=True,
            )
            trading_client_2.replace_order_by_id.assert_called_once()
            call_args = trading_client_2.replace_order_by_id.call_args
            self.assertEqual(call_args.args[0], "stop-1")
            req = call_args.args[1]
            self.assertIsInstance(req, ReplaceOrderRequest)
            self.assertEqual(req.stop_price, 5.16)
            self.assertEqual(res_fill["actions"][0]["action"], "move_breakeven")
            self.assertEqual(res_fill["actions"][0]["new_stop"], 5.16)
            self.assertTrue(res_fill["has_updates"])

            conn = sqlite3.connect(db_path_2)
            row = conn.execute(
                "SELECT stop_order_id, current_stop, be_moved, highest_hod, last_action FROM trades WHERE symbol = 'DGLY'"
            ).fetchone()
            conn.close()
            self.assertEqual(row, ("stop-2", 5.16, 1, 5.32, "move_breakeven"))

    def test_resistance_exit_cancels_stop_and_submits_market_sell(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "one_hour_logs.db")
            _seed_trade(
                db_path,
                symbol="DGLY",
                entry_price=5.16,
                initial_stop=4.89,
                current_stop=5.35,
                be_moved=1,
                highest_hod=5.65,
                next_resistance=6.00,
            )
            child_stop = _order(
                order_id="stop-1",
                symbol="DGLY",
                side=OrderSide.SELL,
                order_type=OrderType.STOP,
                status=OrderStatus.NEW,
                stop_price=5.35,
                qty="100",
            )
            filled_parent = _order(
                order_id="entry-1",
                symbol="DGLY",
                side=OrderSide.BUY,
                order_type=OrderType.STOP_LIMIT,
                status=OrderStatus.FILLED,
                client_order_id="1hr_DGLY_20261223_094500",
                filled_qty="100",
                filled_avg_price="5.16",
                filled_at=datetime(2026, 12, 23, 9, 46, tzinfo=_ET),
                legs=[child_stop],
            )
            trading_client = MagicMock()
            trading_client.get_all_positions.return_value = [
                _position("DGLY", qty="100", avg_entry_price="5.16", current_price="5.98")
            ]
            trading_client.get_orders.return_value = [filled_parent]
            trading_client.submit_order.return_value = SimpleNamespace(id="exit-mkt-1")

            data_client = MagicMock()
            data_client.get_stock_bars.return_value = _bar_set(
                _make_bars(
                    "DGLY",
                    [
                        ("2026-12-23 09:56:00", 5.85, 5.98, 5.84, 5.98),
                    ],
                )
            )

            res = manage_position.run_management_cycle(
                trading_client=trading_client,
                data_client=data_client,
                db_path=db_path,
                now_et=datetime(2026, 12, 23, 9, 57, tzinfo=_ET),
                feed=DataFeed.IEX,
                resistance_action="exit",
                execute=True,
            )
            trading_client.cancel_order_by_id.assert_called_once_with("stop-1")
            trading_client.submit_order.assert_called_once()
            mkt_req = trading_client.submit_order.call_args.kwargs["order_data"]
            self.assertIsInstance(mkt_req, MarketOrderRequest)
            self.assertEqual(mkt_req.symbol, "DGLY")
            self.assertEqual(mkt_req.qty, 100)
            self.assertEqual(mkt_req.side, OrderSide.SELL)
            self.assertEqual(mkt_req.time_in_force, TimeInForce.DAY)
            self.assertEqual(res["actions"][0]["action"], "exit_resistance")

            conn = sqlite3.connect(db_path)
            row = conn.execute(
                "SELECT state, last_action FROM trades WHERE symbol = 'DGLY'"
            ).fetchone()
            conn.close()
            self.assertEqual(row, ("CLOSED", "exit_resistance"))

    def test_resistance_exit_restores_stop_and_logs_error_when_market_sell_fails(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Case 1: market sell raises, stop restoration succeeds
            db_path = os.path.join(tmpdir, "one_hour_logs_restore.db")
            _seed_trade(
                db_path,
                symbol="DGLY",
                entry_price=5.16,
                initial_stop=4.89,
                current_stop=5.35,
                be_moved=1,
                highest_hod=5.65,
                next_resistance=6.00,
            )
            child_stop = _order(
                order_id="stop-1",
                symbol="DGLY",
                side=OrderSide.SELL,
                order_type=OrderType.STOP,
                status=OrderStatus.NEW,
                stop_price=5.35,
                qty="100",
            )
            filled_parent = _order(
                order_id="entry-1",
                symbol="DGLY",
                side=OrderSide.BUY,
                order_type=OrderType.STOP_LIMIT,
                status=OrderStatus.FILLED,
                client_order_id="1hr_DGLY_20261223_094500",
                filled_qty="100",
                filled_avg_price="5.16",
                filled_at=datetime(2026, 12, 23, 9, 46, tzinfo=_ET),
                legs=[child_stop],
            )
            trading_client = MagicMock()
            trading_client.get_all_positions.return_value = [
                _position("DGLY", qty="100", avg_entry_price="5.16", current_price="5.98")
            ]
            trading_client.get_orders.return_value = [filled_parent]
            trading_client.submit_order.side_effect = [
                RuntimeError("market order rejected"),
                SimpleNamespace(id="stop-restored-1"),
            ]
            data_client = MagicMock()
            data_client.get_stock_bars.return_value = _bar_set(
                _make_bars("DGLY", [("2026-12-23 09:56:00", 5.85, 5.98, 5.84, 5.98)])
            )

            stderr_buf = io.StringIO()
            with redirect_stderr(stderr_buf):
                res = manage_position.run_management_cycle(
                    trading_client=trading_client,
                    data_client=data_client,
                    db_path=db_path,
                    now_et=datetime(2026, 12, 23, 9, 57, tzinfo=_ET),
                    feed=DataFeed.IEX,
                    resistance_action="exit",
                    execute=True,
                )

            trading_client.cancel_order_by_id.assert_called_once_with("stop-1")
            self.assertEqual(trading_client.submit_order.call_count, 2)
            restore_req = trading_client.submit_order.call_args_list[1].kwargs["order_data"]
            self.assertIsInstance(restore_req, StopOrderRequest)
            self.assertEqual(restore_req.symbol, "DGLY")
            self.assertEqual(restore_req.qty, 100)
            self.assertEqual(restore_req.side, OrderSide.SELL)
            self.assertEqual(restore_req.stop_price, 5.35)
            self.assertEqual(restore_req.time_in_force, TimeInForce.DAY)
            self.assertIn("UNPROTECTED POSITION", stderr_buf.getvalue())
            self.assertEqual(res["actions"], [])
            self.assertEqual(len(res["errors"]), 1)
            self.assertEqual(res["errors"][0]["order_id"], "stop-restored-1")
            self.assertIn("market order rejected", res["errors"][0]["error"])

            conn = sqlite3.connect(db_path)
            row = conn.execute(
                "SELECT stop_order_id, state, last_action FROM trades WHERE symbol = 'DGLY'"
            ).fetchone()
            conn.close()
            self.assertEqual(row, ("stop-restored-1", "OPEN", "exit_resistance_failed_stop_restored"))

            # Case 2: market sell raises AND stop restoration also raises
            db_path_2 = os.path.join(tmpdir, "one_hour_logs_unprotected.db")
            _seed_trade(
                db_path_2,
                symbol="DGLY",
                entry_price=5.16,
                initial_stop=4.89,
                current_stop=5.35,
                be_moved=1,
                highest_hod=5.65,
                next_resistance=6.00,
            )
            trading_client_2 = MagicMock()
            trading_client_2.get_all_positions.return_value = [
                _position("DGLY", qty="100", avg_entry_price="5.16", current_price="5.98")
            ]
            trading_client_2.get_orders.return_value = [filled_parent]
            trading_client_2.submit_order.side_effect = [
                RuntimeError("market order rejected"),
                RuntimeError("stop restore rejected"),
            ]

            stderr_buf_2 = io.StringIO()
            with redirect_stderr(stderr_buf_2):
                res_2 = manage_position.run_management_cycle(
                    trading_client=trading_client_2,
                    data_client=data_client,
                    db_path=db_path_2,
                    now_et=datetime(2026, 12, 23, 9, 57, tzinfo=_ET),
                    feed=DataFeed.IEX,
                    resistance_action="exit",
                    execute=True,
                )

            self.assertIn("UNPROTECTED POSITION", stderr_buf_2.getvalue())
            self.assertEqual(res_2["actions"], [])
            self.assertEqual(len(res_2["errors"]), 1)
            self.assertIn("stop restore rejected", res_2["errors"][0]["error"])

            conn = sqlite3.connect(db_path_2)
            row_2 = conn.execute(
                "SELECT stop_order_id, state, last_action FROM trades WHERE symbol = 'DGLY'"
            ).fetchone()
            conn.close()
            self.assertEqual(row_2, (None, "UNPROTECTED", "exit_resistance_failed_unprotected"))

    def test_leaves_day_stop_open_after_1030_and_ignores_non_1hr_positions(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "one_hour_logs.db")
            _seed_trade(
                db_path,
                symbol="DGLY",
                entry_price=5.16,
                initial_stop=4.89,
                current_stop=5.16,
                be_moved=1,
                highest_hod=5.40,
                next_resistance=6.20,
            )
            dgly_stop = _order(
                order_id="stop-dgly",
                symbol="DGLY",
                side=OrderSide.SELL,
                order_type=OrderType.STOP,
                status=OrderStatus.NEW,
                stop_price=5.16,
                qty="100",
            )
            aziz_order = _order(
                order_id="aziz-entry-1",
                symbol="AZIZ",
                side=OrderSide.BUY,
                order_type=OrderType.LIMIT,
                status=OrderStatus.FILLED,
                client_order_id="aziz_AZIZ_20261223",
                filled_qty="50",
            )
            aziz_stop = _order(
                order_id="stop-aziz",
                symbol="AZIZ",
                side=OrderSide.SELL,
                order_type=OrderType.STOP,
                status=OrderStatus.NEW,
                stop_price=18.00,
                qty="50",
            )
            trading_client = MagicMock()
            trading_client.get_all_positions.return_value = [
                _position("DGLY", qty="100", avg_entry_price="5.16", current_price="5.30"),
                _position("AZIZ", qty="50", avg_entry_price="20.00", current_price="21.00"),
            ]
            trading_client.get_orders.return_value = [dgly_stop, aziz_order, aziz_stop]
            data_client = MagicMock()
            data_client.get_stock_bars.return_value = _bar_set(
                _make_bars(
                    "DGLY",
                    [("2026-12-23 10:31:00", 5.29, 5.32, 5.28, 5.30)],
                )
            )

            res = manage_position.run_management_cycle(
                trading_client=trading_client,
                data_client=data_client,
                db_path=db_path,
                now_et=datetime(2026, 12, 23, 10, 32, tzinfo=_ET),
                feed=DataFeed.IEX,
                execute=True,
            )
            trading_client.cancel_order_by_id.assert_not_called()
            trading_client.submit_order.assert_not_called()
            trading_client.replace_order_by_id.assert_not_called()
            self.assertEqual(res["actions"], [])
            # Only DGLY bars were fetched; AZIZ was untouched
            self.assertEqual(data_client.get_stock_bars.call_count, 1)
            self.assertEqual(
                data_client.get_stock_bars.call_args.args[0].symbol_or_symbols, "DGLY"
            )

    def test_dry_run_makes_no_broker_or_db_mutations(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "one_hour_logs.db")
            _seed_trade(
                db_path,
                symbol="DGLY",
                entry_price=5.16,
                initial_stop=4.89,
                current_stop=4.89,
                be_moved=0,
                highest_hod=5.16,
                next_resistance=6.20,
            )
            child_stop = _order(
                order_id="stop-1",
                symbol="DGLY",
                side=OrderSide.SELL,
                order_type=OrderType.STOP,
                status=OrderStatus.NEW,
                stop_price=4.89,
                qty="100",
            )
            trading_client = MagicMock()
            trading_client.get_all_positions.return_value = [
                _position("DGLY", qty="100", avg_entry_price="5.16", current_price="5.32")
            ]
            trading_client.get_orders.return_value = [child_stop]
            data_client = MagicMock()
            data_client.get_stock_bars.return_value = _bar_set(
                _make_bars(
                    "DGLY",
                    [
                        ("2026-12-23 09:46:00", 5.16, 5.30, 5.15, 5.28),
                        ("2026-12-23 09:47:00", 5.28, 5.28, 5.18, 5.20),
                        ("2026-12-23 09:48:00", 5.20, 5.32, 5.19, 5.32),
                    ],
                )
            )

            res = manage_position.run_management_cycle(
                trading_client=trading_client,
                data_client=data_client,
                db_path=db_path,
                now_et=datetime(2026, 12, 23, 9, 49, tzinfo=_ET),
                feed=DataFeed.IEX,
                execute=False,
            )
            trading_client.replace_order_by_id.assert_not_called()
            trading_client.cancel_order_by_id.assert_not_called()
            trading_client.submit_order.assert_not_called()
            self.assertEqual(len(res["actions"]), 1)
            self.assertFalse(res["actions"][0]["executed"])

            conn = sqlite3.connect(db_path)
            row = conn.execute(
                "SELECT current_stop, be_moved FROM trades WHERE symbol = 'DGLY'"
            ).fetchone()
            conn.close()
            self.assertEqual(row, (4.89, 0))

    def test_discovers_filled_1hr_position_without_db_row_and_inserts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "one_hour_logs.db")
            child_stop = _order(
                order_id="stop-99",
                symbol="RUNR",
                side=OrderSide.SELL,
                order_type=OrderType.STOP,
                status=OrderStatus.NEW,
                stop_price=4.89,
                qty="100",
            )
            filled_parent = _order(
                order_id="entry-99",
                symbol="RUNR",
                side=OrderSide.BUY,
                order_type=OrderType.STOP_LIMIT,
                status=OrderStatus.FILLED,
                client_order_id="1hr_RUNR_20261223_094500",
                filled_qty="100",
                filled_avg_price="5.16",
                filled_at=datetime(2026, 12, 23, 9, 46, tzinfo=_ET),
                legs=[child_stop],
            )
            trading_client = MagicMock()
            trading_client.get_all_positions.return_value = [
                _position("RUNR", qty="100", avg_entry_price="5.16", current_price="5.32")
            ]
            trading_client.get_orders.return_value = [filled_parent]
            trading_client.replace_order_by_id.return_value = SimpleNamespace(id="stop-100")
            data_client = MagicMock()
            data_client.get_stock_bars.return_value = _bar_set(
                _make_bars(
                    "RUNR",
                    [
                        ("2026-12-23 09:46:00", 5.16, 5.30, 5.15, 5.28),
                        ("2026-12-23 09:47:00", 5.28, 5.28, 5.18, 5.20),
                        ("2026-12-23 09:48:00", 5.20, 5.32, 5.19, 5.32),
                    ],
                )
            )

            res = manage_position.run_management_cycle(
                trading_client=trading_client,
                data_client=data_client,
                db_path=db_path,
                now_et=datetime(2026, 12, 23, 9, 49, tzinfo=_ET),
                feed=DataFeed.IEX,
                execute=True,
            )
            self.assertEqual(res["actions"][0]["symbol"], "RUNR")
            self.assertEqual(res["actions"][0]["action"], "move_breakeven")

            conn = sqlite3.connect(db_path)
            journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            cols = [r[1] for r in conn.execute("PRAGMA table_info(trades)").fetchall()]
            row = conn.execute(
                "SELECT symbol, stop_order_id, current_stop, be_moved, state FROM trades"
            ).fetchone()
            conn.close()
            self.assertEqual(journal_mode.lower(), "wal")
            self.assertEqual(
                cols,
                [
                    "id",
                    "run_date",
                    "symbol",
                    "entry_order_id",
                    "stop_order_id",
                    "client_order_id",
                    "qty",
                    "entry_price",
                    "initial_stop",
                    "current_stop",
                    "be_moved",
                    "highest_hod",
                    "next_resistance",
                    "state",
                    "last_action",
                    "created_at",
                    "updated_at",
                ],
            )
            self.assertEqual(row, ("RUNR", "stop-100", 5.16, 1, "OPEN"))

    def test_ignores_prior_day_orders_and_stale_db_rows_and_keeps_newest_fill(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "one_hour_logs.db")
            # Seed a stale OPEN row from yesterday for STAL
            conn = manage_position.init_trades_db(db_path)
            conn.execute(
                """
                INSERT INTO trades (
                    run_date, symbol, entry_order_id, stop_order_id, client_order_id,
                    qty, entry_price, initial_stop, current_stop, be_moved,
                    highest_hod, next_resistance, state, last_action, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "2026-12-22",
                    "STAL",
                    "old-entry-stal",
                    "old-stop-stal",
                    "1hr_STAL_20261222_094500",
                    100,
                    5.00,
                    4.70,
                    4.70,
                    0,
                    5.20,
                    6.00,
                    "OPEN",
                    "entry_submitted",
                    "2026-12-22T09:46:00-05:00",
                    "2026-12-22T09:46:00-05:00",
                ),
            )
            conn.commit()
            conn.close()

            # Yesterday's filled 1hr_ order for DGLY (another strategy now holds DGLY)
            old_dgly_fill = _order(
                order_id="old-dgly-entry",
                symbol="DGLY",
                side=OrderSide.BUY,
                order_type=OrderType.STOP_LIMIT,
                status=OrderStatus.FILLED,
                client_order_id="1hr_DGLY_20261222_094500",
                filled_qty="100",
                filled_avg_price="5.00",
                filled_at=datetime(2026, 12, 22, 9, 46, tzinfo=_ET),
            )
            dgly_other_stop = _order(
                order_id="other-stop-dgly",
                symbol="DGLY",
                side=OrderSide.SELL,
                order_type=OrderType.STOP,
                status=OrderStatus.NEW,
                stop_price=4.90,
                qty="100",
            )
            stal_other_stop = _order(
                order_id="other-stop-stal",
                symbol="STAL",
                side=OrderSide.SELL,
                order_type=OrderType.STOP,
                status=OrderStatus.NEW,
                stop_price=4.90,
                qty="100",
            )

            # DESC order list: newer filled order arrives before older filled order for NEWR
            newer_stop = _order(
                order_id="stop-newr-2",
                symbol="NEWR",
                side=OrderSide.SELL,
                order_type=OrderType.STOP,
                status=OrderStatus.NEW,
                stop_price=5.10,
                qty="100",
            )
            newer_fill = _order(
                order_id="entry-newr-2",
                symbol="NEWR",
                side=OrderSide.BUY,
                order_type=OrderType.STOP_LIMIT,
                status=OrderStatus.FILLED,
                client_order_id="1hr_NEWR_20261223_095000",
                filled_qty="100",
                filled_avg_price="5.30",
                filled_at=datetime(2026, 12, 23, 9, 50, tzinfo=_ET),
                legs=[newer_stop],
            )
            older_fill = _order(
                order_id="entry-newr-1",
                symbol="NEWR",
                side=OrderSide.BUY,
                order_type=OrderType.STOP_LIMIT,
                status=OrderStatus.FILLED,
                client_order_id="1hr_NEWR_20261223_094500",
                filled_qty="100",
                filled_avg_price="5.00",
                filled_at=datetime(2026, 12, 23, 9, 45, tzinfo=_ET),
            )

            trading_client = MagicMock()
            trading_client.get_all_positions.return_value = [
                _position("DGLY", qty="100", avg_entry_price="5.16", current_price="5.40"),
                _position("STAL", qty="100", avg_entry_price="5.16", current_price="5.40"),
                _position("NEWR", qty="100", avg_entry_price="5.30", current_price="5.46"),
            ]
            trading_client.get_orders.return_value = [
                old_dgly_fill,
                dgly_other_stop,
                stal_other_stop,
                newer_fill,
                older_fill,
            ]
            trading_client.replace_order_by_id.return_value = SimpleNamespace(id="stop-newr-3")
            data_client = MagicMock()
            data_client.get_stock_bars.return_value = _bar_set(
                _make_bars(
                    "NEWR",
                    [
                        ("2026-12-23 09:50:00", 5.30, 5.44, 5.29, 5.42),
                        ("2026-12-23 09:51:00", 5.42, 5.42, 5.32, 5.34),
                        ("2026-12-23 09:52:00", 5.34, 5.46, 5.33, 5.46),
                    ],
                )
            )

            now_et = datetime(2026, 12, 23, 9, 53, tzinfo=_ET)
            res = manage_position.run_management_cycle(
                trading_client=trading_client,
                data_client=data_client,
                db_path=db_path,
                now_et=now_et,
                feed=DataFeed.IEX,
                execute=True,
            )

            # Verify GetOrdersRequest is scoped with start-of-day ET after=
            orders_req = trading_client.get_orders.call_args.args[0]
            self.assertEqual(
                orders_req.after,
                datetime(2026, 12, 23, 0, 0, 0, tzinfo=_ET),
            )

            # DGLY (yesterday's order) and STAL (yesterday's DB row) must NOT be touched
            self.assertEqual(len(res["actions"]), 1)
            self.assertEqual(res["actions"][0]["symbol"], "NEWR")
            self.assertEqual(data_client.get_stock_bars.call_count, 1)
            self.assertEqual(
                data_client.get_stock_bars.call_args.args[0].symbol_or_symbols, "NEWR"
            )
            # Newer fill (entry-newr-2, 09:50) must be kept over older fill (entry-newr-1, 09:45)
            conn = sqlite3.connect(db_path)
            newr_row = conn.execute(
                "SELECT entry_order_id, stop_order_id, current_stop FROM trades WHERE symbol = 'NEWR'"
            ).fetchone()
            conn.close()
            self.assertEqual(newr_row, ("entry-newr-2", "stop-newr-3", 5.30))

    def test_discovers_partially_filled_1hr_entry_without_db_row(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "one_hour_logs.db")
            child_stop = _order(
                order_id="stop-part-1",
                symbol="PART",
                side=OrderSide.SELL,
                order_type=OrderType.STOP,
                status=OrderStatus.NEW,
                stop_price=4.89,
                qty="40",
            )
            partial_parent = _order(
                order_id="entry-part-1",
                symbol="PART",
                side=OrderSide.BUY,
                order_type=OrderType.STOP_LIMIT,
                status=OrderStatus.PARTIALLY_FILLED,
                client_order_id="1hr_PART_20261223_094500",
                qty="100",
                filled_qty="40",
                filled_avg_price="5.16",
                filled_at=datetime(2026, 12, 23, 9, 46, tzinfo=_ET),
                legs=[child_stop],
            )
            trading_client = MagicMock()
            trading_client.get_all_positions.return_value = [
                _position("PART", qty="40", avg_entry_price="5.16", current_price="5.32")
            ]
            trading_client.get_orders.return_value = [partial_parent]
            trading_client.replace_order_by_id.return_value = SimpleNamespace(id="stop-part-2")
            data_client = MagicMock()
            data_client.get_stock_bars.return_value = _bar_set(
                _make_bars(
                    "PART",
                    [
                        ("2026-12-23 09:46:00", 5.16, 5.30, 5.15, 5.28),
                        ("2026-12-23 09:47:00", 5.28, 5.28, 5.18, 5.20),
                        ("2026-12-23 09:48:00", 5.20, 5.32, 5.19, 5.32),
                    ],
                )
            )

            res = manage_position.run_management_cycle(
                trading_client=trading_client,
                data_client=data_client,
                db_path=db_path,
                now_et=datetime(2026, 12, 23, 10, 16, tzinfo=_ET),
                feed=DataFeed.IEX,
                cancel_stale_after="10:15",
                execute=True,
            )
            # Must manage the filled shares, NOT cancel as stale unfilled parent
            trading_client.cancel_order_by_id.assert_not_called()
            trading_client.replace_order_by_id.assert_called_once()
            self.assertEqual(len(res["actions"]), 1)
            self.assertEqual(res["actions"][0]["symbol"], "PART")
            self.assertEqual(res["actions"][0]["action"], "move_breakeven")

            conn = sqlite3.connect(db_path)
            row = conn.execute(
                "SELECT symbol, qty, stop_order_id, current_stop, be_moved FROM trades WHERE symbol = 'PART'"
            ).fetchone()
            conn.close()
            self.assertEqual(row, ("PART", 40, "stop-part-2", 5.16, 1))

    def test_get_clients_enforces_paper_true(self):
        with patch.dict(
            os.environ,
            {"ALPACA_API_KEY": "k", "ALPACA_SECRET_KEY": "s"},
            clear=False,
        ), patch.object(manage_position, "TradingClient") as mock_tc, patch.object(
            manage_position, "StockHistoricalDataClient"
        ) as mock_dc:
            manage_position.get_clients()
            mock_tc.assert_called_once_with("k", "s", paper=True)
            mock_dc.assert_called_once_with("k", "s")

    def test_cli_json_outputs_structured_result(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "one_hour_logs.db")
            trading_client = MagicMock()
            trading_client.get_all_positions.return_value = []
            trading_client.get_orders.return_value = []
            data_client = MagicMock()

            buf = io.StringIO()
            with patch.object(
                manage_position, "get_clients", return_value=(trading_client, data_client)
            ), patch.object(
                sys,
                "argv",
                [
                    "manage_position.py",
                    "--db",
                    db_path,
                    "--feed",
                    "sip",
                    "--cancel-stale-after",
                    "10:15",
                    "--resistance-action",
                    "tighten",
                    "--json",
                ],
            ), redirect_stdout(buf):
                manage_position.main()

            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["feed"], "sip")
            self.assertFalse(payload["execute"])
            self.assertEqual(payload["actions"], [])
            self.assertFalse(payload["has_updates"])


if __name__ == "__main__":
    unittest.main()
