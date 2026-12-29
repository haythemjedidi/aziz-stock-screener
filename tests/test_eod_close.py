import types
import unittest
from datetime import date
from unittest.mock import MagicMock

from alpaca.trading.enums import OrderSide, OrderStatus

from n8n.aziz.scripts.eod_close import run_eod_close


def _ord(oid: str, cid: str, sym: str, side: OrderSide, status: OrderStatus, filled_qty="0", filled_avg="0"):
    return types.SimpleNamespace(
        id=oid,
        client_order_id=cid,
        symbol=sym,
        side=side,
        status=status,
        filled_qty=filled_qty,
        filled_avg_price=filled_avg,
    )


def _pos(sym: str, qty: str, side: str, avg_entry: str, current_price: str, unrealized_pl: str):
    return types.SimpleNamespace(
        symbol=sym,
        qty=qty,
        side=side,
        avg_entry_price=avg_entry,
        current_price=current_price,
        unrealized_pl=unrealized_pl,
    )


class TestEodClose(unittest.TestCase):
    def test_eod_close_cancels_unfilled_aziz_orders_and_closes_only_aziz_positions(self):
        trading_client = MagicMock()
        trading_client.get_orders.return_value = [
            _ord("o-open", "aziz_orb_20261110_MSFT", "MSFT", OrderSide.BUY, OrderStatus.NEW),
            _ord("o-fill", "aziz_orb_20261110_AAPL", "AAPL", OrderSide.BUY, OrderStatus.FILLED, "20", "100.00"),
            _ord("o-other", "fbpa_swing_SPY", "SPY", OrderSide.BUY, OrderStatus.NEW),
        ]
        trading_client.get_all_positions.return_value = [
            _pos("AAPL", "20", "long", "100.00", "102.50", "50.00"),
            _pos("SPY", "10", "long", "500.00", "505.00", "50.00"),
        ]
        trading_client.close_position.return_value = types.SimpleNamespace(id="close-aapl", status="accepted")

        # Dry-run makes no mutating API calls
        dry = run_eod_close(trading_client, run_date=date(2026, 11, 10), execute=False)
        trading_client.cancel_order_by_id.assert_not_called()
        trading_client.close_position.assert_not_called()
        self.assertEqual(dry["mode"], "dry_run")
        self.assertEqual(dry["cancelled_orders"], ["MSFT"])
        self.assertEqual([p["symbol"] for p in dry["closed_positions"]], ["AAPL"])
        self.assertAlmostEqual(dry["total_unrealized_pnl"], 50.0, places=2)

        # Execute cancels unfilled aziz order MSFT and closes AAPL, leaving SPY untouched
        live = run_eod_close(trading_client, run_date=date(2026, 11, 10), execute=True)
        trading_client.cancel_order_by_id.assert_called_once_with("o-open")
        trading_client.close_position.assert_called_once_with("AAPL")
        self.assertEqual(live["mode"], "executed")
        self.assertEqual([p["symbol"] for p in live["closed_positions"]], ["AAPL"])
        self.assertNotIn("SPY", [p["symbol"] for p in live["closed_positions"]])


if __name__ == "__main__":
    unittest.main()
