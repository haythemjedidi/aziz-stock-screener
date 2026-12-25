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


if __name__ == "__main__":
    unittest.main()
