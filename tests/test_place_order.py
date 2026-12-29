import sys
import types
import unittest
from unittest.mock import MagicMock, patch

import n8n.aziz.scripts.place_order as place_order


def _acct(
    equity="98252.56",
    buying_power="393010.24",
    non_marginable_buying_power="98252.56",
    effective_buying_power=None,
):
    return types.SimpleNamespace(
        equity=equity,
        buying_power=buying_power,
        non_marginable_buying_power=non_marginable_buying_power,
        effective_buying_power=effective_buying_power,
    )


def _asset(
    marginable=True,
    margin_requirement_long=None,
    margin_requirement_short=None,
    maintenance_margin_requirement=30.0,
):
    return types.SimpleNamespace(
        marginable=marginable,
        margin_requirement_long=margin_requirement_long,
        margin_requirement_short=margin_requirement_short,
        maintenance_margin_requirement=maintenance_margin_requirement,
    )


class TestPlaceOrderBuyingPower(unittest.TestCase):
    def test_non_marginable_asset_caps_buying_power_to_1x(self):
        acct = _acct()
        asset = _asset(marginable=False, margin_requirement_long="100", maintenance_margin_requirement=100.0)
        bp = place_order.get_effective_buying_power(acct, asset, is_long=True)
        self.assertAlmostEqual(bp, 98252.56, places=2)

    def test_margin_requirements_scale_and_fallback_cleanly(self):
        acct = _acct()
        bp_50 = place_order.get_effective_buying_power(
            acct, _asset(marginable=True, margin_requirement_long="50"), is_long=True
        )
        self.assertAlmostEqual(bp_50, 196505.12, places=2)

        bp_25 = place_order.get_effective_buying_power(
            acct, _asset(marginable=True, margin_requirement_long="25"), is_long=True
        )
        self.assertAlmostEqual(bp_25, 393010.24, places=2)

        bp_maint_100 = place_order.get_effective_buying_power(
            acct, _asset(marginable=True, margin_requirement_long=None, maintenance_margin_requirement=100.0), is_long=True
        )
        self.assertAlmostEqual(bp_maint_100, 98252.56, places=2)

        bp_none = place_order.get_effective_buying_power(acct, None, is_long=True)
        self.assertAlmostEqual(bp_none, 393010.24, places=2)

    def test_short_uses_short_margin_requirement(self):
        acct = _acct()
        asset = _asset(marginable=True, margin_requirement_long="25", margin_requirement_short="100")
        bp_short = place_order.get_effective_buying_power(acct, asset, is_long=False)
        self.assertAlmostEqual(bp_short, 98252.56, places=2)

    def test_main_caps_qty_to_non_marginable_buying_power_on_tight_stop(self):
        trading_client = MagicMock()
        trading_client.get_account.return_value = _acct()
        trading_client.get_asset.return_value = _asset(
            marginable=False, margin_requirement_long="100", maintenance_margin_requirement=100.0
        )
        trading_client.submit_order.return_value = types.SimpleNamespace(id="ord-1", status="accepted")
        data_client = MagicMock()

        with (
            patch.object(place_order, "get_clients", return_value=(trading_client, data_client)),
            patch.object(place_order, "get_live_price", return_value=10.00),
            patch.object(sys, "argv", ["place_order.py", "TEST", "long", "--stop", "9.95", "--execute"]),
        ):
            place_order.main()

        trading_client.get_asset.assert_called_once_with("TEST")
        submitted_req = trading_client.submit_order.call_args.kwargs["order_data"]
        self.assertEqual(submitted_req.qty, 9825)
        self.assertLessEqual(submitted_req.qty * submitted_req.limit_price, 98252.56)


class TestPlaceOrderOrbOto(unittest.TestCase):
    def test_paper_mode_defaults_true_and_blocks_unconfirmed_live(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertTrue(place_order.is_paper_mode())
        with patch.dict("os.environ", {"PAPER_MODE": "false"}, clear=True):
            with self.assertRaises(RuntimeError):
                place_order.is_paper_mode(allow_live=False)
            self.assertFalse(place_order.is_paper_mode(allow_live=True))

    def test_execute_orb_batch_submits_oto_without_take_profit_and_respects_dry_run(self):
        import json
        import os
        import tempfile
        from alpaca.trading.enums import OrderClass, OrderSide
        from alpaca.trading.requests import MarketOrderRequest, StopOrderRequest

        scan_payload = {
            "run_date": "2026-11-10",
            "actionable_rows": [
                {
                    "Ticker": "AAPL",
                    "Side": "buy",
                    "Bias": "LONG",
                    "Entry": 101.20,
                    "Stop": 100.80,
                    "Qty": 25,
                    "Actionable": True,
                },
                {
                    "Ticker": "NVDA",
                    "Side": "sell",
                    "Bias": "SHORT",
                    "Entry": 140.00,
                    "Stop": 140.50,
                    "Qty": 10,
                    "Actionable": True,
                },
            ],
        }
        trading_client = MagicMock()
        trading_client.submit_order.return_value = types.SimpleNamespace(id="oto-1", status="accepted")
        data_client = MagicMock()

        with tempfile.TemporaryDirectory() as tmpdir:
            orb_path = os.path.join(tmpdir, "open.json")
            with open(orb_path, "w", encoding="utf-8") as fh:
                json.dump(scan_payload, fh)

            # Dry-run default submits nothing, blocks short when allow_short=False
            dry = place_order.execute_orb_batch(
                trading_client=trading_client,
                data_client=data_client,
                open_scan_path=orb_path,
                execute=False,
                allow_short=False,
            )
            trading_client.submit_order.assert_not_called()
            self.assertEqual([r["order_action"] for r in dry["orders"]], ["dry_run", "skipped"])

            # Live paper execute: AAPL price < trigger -> StopOrder OTO; NVDA price <= trigger -> MarketOrder OTO
            with patch.object(place_order, "get_live_price", side_effect=[101.00, 139.90]):
                live = place_order.execute_orb_batch(
                    trading_client=trading_client,
                    data_client=data_client,
                    open_scan_path=orb_path,
                    execute=True,
                    allow_short=True,
                )
            self.assertEqual([r["order_action"] for r in live["orders"]], ["submitted", "submitted"])
            self.assertEqual(trading_client.submit_order.call_count, 2)

            req_long = trading_client.submit_order.call_args_list[0].kwargs["order_data"]
            self.assertIsInstance(req_long, StopOrderRequest)
            self.assertEqual(req_long.order_class, OrderClass.OTO)
            self.assertEqual(req_long.side, OrderSide.BUY)
            self.assertAlmostEqual(float(req_long.stop_price), 101.20)
            self.assertAlmostEqual(float(req_long.stop_loss.stop_price), 100.80)
            self.assertIsNone(req_long.take_profit)
            self.assertEqual(req_long.client_order_id, "aziz_orb_20261110_AAPL")

            req_short = trading_client.submit_order.call_args_list[1].kwargs["order_data"]
            self.assertIsInstance(req_short, MarketOrderRequest)
            self.assertEqual(req_short.order_class, OrderClass.OTO)
            self.assertEqual(req_short.side, OrderSide.SELL)
            self.assertAlmostEqual(float(req_short.stop_loss.stop_price), 140.50)
            self.assertIsNone(req_short.take_profit)
            self.assertEqual(req_short.client_order_id, "aziz_orb_20261110_NVDA")


if __name__ == "__main__":
    unittest.main()
