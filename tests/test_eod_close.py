import types
import unittest
from datetime import date
from unittest.mock import MagicMock, call

from alpaca.trading.enums import OrderSide, OrderStatus, PositionSide

from n8n.aziz.scripts.eod_close import run_eod_close


def _ord(oid: str, cid: str, sym: str, side: OrderSide, status: OrderStatus, filled_qty="0", filled_avg="0", legs=None):
    return types.SimpleNamespace(
        id=oid,
        client_order_id=cid,
        symbol=sym,
        side=side,
        status=status,
        filled_qty=filled_qty,
        filled_avg_price=filled_avg,
        legs=legs or [],
    )


def _pos(sym: str, qty: str, side, avg_entry: str, current_price: str, unrealized_pl: str):
    return types.SimpleNamespace(
        symbol=sym,
        qty=qty,
        side=side,
        avg_entry_price=avg_entry,
        current_price=current_price,
        unrealized_pl=unrealized_pl,
    )


class TestEodClose(unittest.TestCase):
    def test_eod_close_cancels_oto_child_legs_handles_enums_and_reconciles_stopped_trades(self):
        trading_client = MagicMock()
        child_open_sl = _ord("o-sl-aapl", "auto-alpaca-sl-1", "AAPL", OrderSide.SELL, OrderStatus.HELD)
        child_filled_sl = _ord("o-sl-nvda", "auto-alpaca-sl-2", "NVDA", OrderSide.BUY, OrderStatus.FILLED, "10", "140.50")

        trading_client.get_orders.return_value = [
            _ord("o-open", "aziz_orb_20261110_MSFT", "MSFT", OrderSide.BUY, OrderStatus.NEW),
            _ord(
                "o-fill-aapl",
                "aziz_orb_20261110_AAPL",
                "AAPL",
                OrderSide.BUY,
                OrderStatus.FILLED,
                "20",
                "100.00",
                legs=[child_open_sl],
            ),
            _ord(
                "o-fill-nvda",
                "aziz_orb_20261110_NVDA",
                "NVDA",
                OrderSide.SELL,
                OrderStatus.FILLED,
                "10",
                "140.00",
                legs=[child_filled_sl],
            ),
            _ord("o-other", "fbpa_swing_SPY", "SPY", OrderSide.BUY, OrderStatus.NEW),
        ]
        trading_client.get_all_positions.return_value = [
            _pos("AAPL", "20", PositionSide.LONG, "100.00", "102.50", "50.00"),
            _pos("TSLA", "-15", PositionSide.SHORT, "250.00", "248.00", "30.00"),
            _pos("SPY", "10", PositionSide.LONG, "500.00", "505.00", "50.00"),
        ]
        # Add TSLA as filled aziz_orb_ short with no open leg to verify PositionSide.SHORT & abs(qty)
        trading_client.get_orders.return_value.append(
            _ord("o-fill-tsla", "aziz_orb_20261110_TSLA", "TSLA", OrderSide.SELL, OrderStatus.FILLED, "15", "250.00")
        )
        trading_client.close_position.side_effect = lambda sym: types.SimpleNamespace(
            id=f"close-{sym.lower()}", status="accepted"
        )

        # Dry-run makes no mutating API calls
        dry = run_eod_close(trading_client, run_date=date(2026, 11, 10), execute=False)
        trading_client.cancel_order_by_id.assert_not_called()
        trading_client.close_position.assert_not_called()
        self.assertEqual(dry["mode"], "dry_run")
        # Request must use nested=True
        req_used = trading_client.get_orders.call_args[0][0]
        self.assertTrue(getattr(req_used, "nested", False))
        # NVDA short 10 @ 140 covered at 140.50 -> -$5.00 realized + AAPL +$50 + TSLA +$30 = +$75.00
        self.assertAlmostEqual(dry["realized_intraday_pnl"], -5.0, places=2)
        self.assertAlmostEqual(dry["total_pnl"], 75.0, places=2)

        # Execute cancels open MSFT entry AND open AAPL OTO stop leg before close_position
        live = run_eod_close(trading_client, run_date=date(2026, 11, 10), execute=True)
        cancel_calls = [c[0][0] for c in trading_client.cancel_order_by_id.call_args_list]
        self.assertEqual(set(cancel_calls), {"o-open", "o-sl-aapl"})
        # Confirm child stop leg was cancelled BEFORE closing AAPL
        method_seq = [m[0] for m in trading_client.method_calls]
        self.assertLess(method_seq.index("cancel_order_by_id"), method_seq.index("close_position"))

        by_sym = {p["symbol"]: p for p in live["closed_positions"]}
        self.assertEqual(set(by_sym.keys()), {"AAPL", "TSLA"})
        self.assertEqual(by_sym["AAPL"]["side"], "long")
        self.assertEqual(by_sym["TSLA"]["side"], "short")
        self.assertAlmostEqual(by_sym["TSLA"]["qty"], 15.0, places=2)
        self.assertEqual(len(live["realized_intraday_trades"]), 1)
        self.assertEqual(live["realized_intraday_trades"][0]["symbol"], "NVDA")


if __name__ == "__main__":
    unittest.main()
