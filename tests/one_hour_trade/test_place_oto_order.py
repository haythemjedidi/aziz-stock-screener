import importlib.util
import io
import json
import math
import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from alpaca.data.enums import DataFeed
from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
from alpaca.trading.requests import StopLimitOrderRequest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PLACE_OTO_PATH = os.path.join(_REPO_ROOT, "n8n", "one-hour-trade", "scripts", "place_oto_order.py")


def _load_place_oto():
    spec = importlib.util.spec_from_file_location("one_hour_place_oto_order", _PLACE_OTO_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec for {_PLACE_OTO_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["one_hour_place_oto_order"] = module
    spec.loader.exec_module(module)
    return module


place_oto = _load_place_oto()


def _acct(
    equity="50000.00",
    buying_power="200000.00",
    non_marginable_buying_power="50000.00",
    effective_buying_power=None,
):
    return SimpleNamespace(
        equity=equity,
        buying_power=buying_power,
        non_marginable_buying_power=non_marginable_buying_power,
        effective_buying_power=effective_buying_power,
    )


def _asset(
    marginable=False,
    margin_requirement_long="100",
    margin_requirement_short="100",
    maintenance_margin_requirement=100.0,
):
    return SimpleNamespace(
        marginable=marginable,
        margin_requirement_long=margin_requirement_long,
        margin_requirement_short=margin_requirement_short,
        maintenance_margin_requirement=maintenance_margin_requirement,
    )


class TestPlaceOtoOrder(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(place_oto.CLIENT_ORDER_PREFIX, "1hr_")
        self.assertEqual(place_oto.MIN_STOP_DISTANCE, 0.05)
        self.assertEqual(place_oto.MIN_RISK_PCT, 1.0)
        self.assertEqual(place_oto.MAX_RISK_PCT, 3.0)
        self.assertEqual(place_oto.MIN_RR, 3.0)

    def test_build_oto_plan_calculates_stop_limit_and_size(self):
        plan = place_oto.build_oto_plan(
            symbol="dgly",
            hod_15m=5.15,
            pullback_low=4.90,
            live_price=5.08,
            equity=50_000.0,
            buying_power=100_000.0,
            risk_pct=2.0,
        )
        self.assertEqual(plan["symbol"], "DGLY")
        self.assertEqual(plan["entry_stop"], 5.16)
        self.assertEqual(plan["entry_limit"], 5.16)
        self.assertEqual(plan["stop_loss"], 4.89)
        self.assertEqual(plan["risk_per_share"], 0.27)
        self.assertEqual(plan["qty"], math.floor(1000 / 0.27))
        self.assertEqual(plan["qty"], 3703)
        self.assertEqual(plan["pdt_warning"], "")

        bp_capped = place_oto.build_oto_plan(
            symbol="DGLY",
            hod_15m=5.15,
            pullback_low=4.90,
            live_price=5.08,
            equity=50_000.0,
            buying_power=10_000.0,
            risk_pct=2.0,
            limit_offset=0.02,
        )
        self.assertEqual(bp_capped["entry_stop"], 5.16)
        self.assertEqual(bp_capped["entry_limit"], 5.18)
        self.assertEqual(bp_capped["qty"], math.floor(10_000.0 / 5.18))

    def test_build_oto_plan_pdt_warning_under_25k(self):
        plan = place_oto.build_oto_plan(
            symbol="DGLY",
            hod_15m=5.15,
            pullback_low=4.90,
            live_price=5.08,
            equity=15_000.0,
            buying_power=15_000.0,
            risk_pct=2.0,
        )
        self.assertIn("PDT", plan["pdt_warning"])
        self.assertIn("3-day cash-settlement", plan["pdt_warning"])

    def test_build_oto_plan_rejects_already_extended_or_tight_stop_or_invalid_risk(self):
        for bad_live in (5.16, 5.25):
            with self.assertRaises(ValueError) as ctx:
                place_oto.build_oto_plan(
                    symbol="DGLY",
                    hod_15m=5.15,
                    pullback_low=4.90,
                    live_price=bad_live,
                    equity=50_000.0,
                    buying_power=100_000.0,
                )
            self.assertIn("already extended", str(ctx.exception).lower())

        with self.assertRaises(ValueError):
            place_oto.build_oto_plan(
                symbol="DGLY",
                hod_15m=5.15,
                pullback_low=5.13,
                live_price=5.08,
                equity=50_000.0,
                buying_power=100_000.0,
            )

        for bad_risk in (0.5, 0.99, 3.01, 4.0):
            with self.assertRaises(ValueError):
                place_oto.build_oto_plan(
                    symbol="DGLY",
                    hod_15m=5.15,
                    pullback_low=4.90,
                    live_price=5.08,
                    equity=50_000.0,
                    buying_power=100_000.0,
                    risk_pct=bad_risk,
                )

        # Defense-in-depth R:R check when next_resistance is provided
        with self.assertRaises(ValueError):
            place_oto.build_oto_plan(
                symbol="DGLY",
                hod_15m=5.15,
                pullback_low=4.90,
                live_price=5.08,
                equity=50_000.0,
                buying_power=100_000.0,
                next_resistance=5.90,
            )

        valid_rr = place_oto.build_oto_plan(
            symbol="DGLY",
            hod_15m=5.15,
            pullback_low=4.90,
            live_price=5.08,
            equity=50_000.0,
            buying_power=100_000.0,
            next_resistance=6.00,
        )
        self.assertGreaterEqual(valid_rr["rr_ratio"], 3.0)

    def test_build_oto_plan_enforces_max_open_positions_and_duplicate_symbol(self):
        with self.assertRaises(ValueError):
            place_oto.build_oto_plan(
                symbol="DGLY",
                hod_15m=5.15,
                pullback_low=4.90,
                live_price=5.08,
                equity=50_000.0,
                buying_power=100_000.0,
                active_1hr_count=2,
                max_open_positions=2,
            )

        with self.assertRaises(ValueError):
            place_oto.build_oto_plan(
                symbol="DGLY",
                hod_15m=5.15,
                pullback_low=4.90,
                live_price=5.08,
                equity=50_000.0,
                buying_power=100_000.0,
                open_1hr_symbols={"DGLY"},
                active_1hr_count=1,
                max_open_positions=2,
            )

    def test_count_active_1hr_exposure_and_non_marginable_bp(self):
        trading_client = MagicMock()
        trading_client.get_all_positions.return_value = [
            SimpleNamespace(symbol="MULN"),
            SimpleNamespace(symbol="SOFI"),  # non-1hr position
            SimpleNamespace(symbol="SQLT"),
        ]
        trading_client.get_orders.return_value = [
            SimpleNamespace(symbol="DGLY", client_order_id="1hr_DGLY_20261223_094500", status="new"),
            SimpleNamespace(symbol="MULN", client_order_id="1hr_MULN_20261223_094501", status="filled"),
            SimpleNamespace(symbol="CANC", client_order_id="1hr_CANC_20261223_094502", status="canceled"),
            SimpleNamespace(symbol="SOFI", client_order_id="aziz_SOFI_1", status="new"),
        ]

        with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
            conn = sqlite3.connect(tmp.name)
            conn.execute(
                "CREATE TABLE trades (id INTEGER PRIMARY KEY, symbol TEXT, state TEXT)"
            )
            conn.execute("INSERT INTO trades (symbol, state) VALUES ('SQLT', 'ACTIVE')")
            conn.execute("INSERT INTO trades (symbol, state) VALUES ('DONE', 'CLOSED')")
            conn.commit()
            conn.close()

            count, symbols = place_oto.count_active_1hr_exposure(trading_client, db_path=tmp.name)

        self.assertEqual(symbols, {"DGLY", "MULN", "SQLT"})
        self.assertEqual(count, 3)

        bp = place_oto.get_effective_buying_power(_acct(), _asset(marginable=False), is_long=True)
        self.assertEqual(bp, 50_000.0)

        bp_missing_asset = place_oto.get_effective_buying_power(_acct(), None, is_long=True)
        self.assertEqual(bp_missing_asset, 50_000.0)

    def test_get_effective_buying_power_avoids_deprecated_maint_req_when_side_req_present(self):
        class _StrictAsset:
            marginable = True
            margin_requirement_long = "25.0"
            margin_requirement_short = "30.0"

            @property
            def maintenance_margin_requirement(self):
                raise AssertionError("Should not access deprecated maintenance_margin_requirement when side_req exists")

        bp = place_oto.get_effective_buying_power(_acct(), _StrictAsset(), is_long=True)
        self.assertEqual(bp, 200_000.0)

        bp_fallback = place_oto.get_effective_buying_power(
            _acct(), _asset(marginable=True, margin_requirement_long=None, maintenance_margin_requirement=100.0), is_long=True
        )
        self.assertEqual(bp_fallback, 50_000.0)

    def test_limit_offset_accounts_for_worst_case_risk_and_rr(self):
        # hod_15m=5.15 -> entry_stop=5.16; limit_offset=0.05 -> entry_limit=5.21; stop_loss=4.89
        # risk_per_share = 5.21 - 4.89 = 0.32; max_dollar_risk=1000 -> floor(1000 / 0.32) = 3125
        plan = place_oto.build_oto_plan(
            symbol="DGLY",
            hod_15m=5.15,
            pullback_low=4.90,
            live_price=5.08,
            equity=50_000.0,
            buying_power=100_000.0,
            risk_pct=2.0,
            limit_offset=0.05,
            next_resistance=6.20,
        )
        self.assertEqual(plan["entry_stop"], 5.16)
        self.assertEqual(plan["entry_limit"], 5.21)
        self.assertEqual(plan["risk_per_share"], 0.32)
        self.assertEqual(plan["qty"], math.floor(1000.0 / 0.32))
        self.assertEqual(plan["risk_dollars"], round(3125 * 0.32, 2))
        self.assertAlmostEqual(plan["rr_ratio"], round((6.20 - 5.21) / 0.32, 2))

        # (6.10 - 5.21) / 0.32 = 2.78 < 3.0 even though (6.10 - 5.16) / 0.27 = 3.48 >= 3.0
        with self.assertRaises(ValueError):
            place_oto.build_oto_plan(
                symbol="DGLY",
                hod_15m=5.15,
                pullback_low=4.90,
                live_price=5.08,
                equity=50_000.0,
                buying_power=100_000.0,
                risk_pct=2.0,
                limit_offset=0.05,
                next_resistance=6.10,
            )

    def test_main_asset_lookup_failure_falls_back_to_1x_buying_power(self):
        trading_client = MagicMock()
        trading_client.get_account.return_value = _acct(
            equity="50000.00",
            buying_power="200000.00",
            non_marginable_buying_power="50000.00",
        )
        trading_client.get_asset.side_effect = RuntimeError("transient metadata error")
        trading_client.get_all_positions.return_value = []
        trading_client.get_orders.return_value = []

        data_client = MagicMock()
        data_client.get_stock_latest_trade.return_value = {"DGLY": SimpleNamespace(price=5.08)}

        # Tight stop (risk_per_share=0.05 -> by_risk=20,000 sh) so buying power caps qty:
        # 1x BP ($50,000) / $5.16 = 9,689 shares (NOT 4x BP $200,000 / $5.16 = 38,759 shares)
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with (
            patch.object(place_oto, "get_clients", return_value=(trading_client, data_client)),
            patch.object(
                sys,
                "argv",
                [
                    "place_oto_order.py",
                    "DGLY",
                    "--hod-15m",
                    "5.15",
                    "--pullback-low",
                    "5.12",
                    "--json",
                ],
            ),
            redirect_stdout(stdout_buf),
            redirect_stderr(stderr_buf),
        ):
            place_oto.main()

        payload = json.loads(stdout_buf.getvalue())
        self.assertEqual(payload["qty"], math.floor(50_000.0 / 5.16))
        self.assertIn("Warning: Could not fetch asset metadata", stderr_buf.getvalue())

    def test_execute_submits_paper_oto_stop_limit_and_dry_run_skips(self):
        trading_client = MagicMock()
        trading_client.get_account.return_value = _acct(
            equity="50000.00",
            buying_power="100000.00",
            non_marginable_buying_power="100000.00",
        )
        trading_client.get_asset.return_value = _asset(marginable=True, margin_requirement_long="25")
        trading_client.get_all_positions.return_value = []
        trading_client.get_orders.return_value = []
        trading_client.submit_order.return_value = SimpleNamespace(id="oto-order-1", status="accepted")

        data_client = MagicMock()
        data_client.get_stock_latest_trade.return_value = {"DGLY": SimpleNamespace(price=5.08)}

        # 1. Dry-run with --json
        dry_stdout = io.StringIO()
        dry_stderr = io.StringIO()
        with (
            patch.object(place_oto, "get_clients", return_value=(trading_client, data_client)),
            patch.object(
                sys,
                "argv",
                [
                    "place_oto_order.py",
                    "DGLY",
                    "--hod-15m",
                    "5.15",
                    "--pullback-low",
                    "4.90",
                    "--json",
                ],
            ),
            redirect_stdout(dry_stdout),
            redirect_stderr(dry_stderr),
        ):
            place_oto.main()

        trading_client.submit_order.assert_not_called()
        dry_payload = json.loads(dry_stdout.getvalue())
        self.assertFalse(dry_payload["executed"])
        self.assertEqual(dry_payload["status"], "dry_run")
        self.assertEqual(dry_payload["symbol"], "DGLY")
        self.assertEqual(dry_payload["qty"], 3703)
        self.assertEqual(dry_payload["entry_stop"], 5.16)
        self.assertEqual(dry_payload["entry_limit"], 5.16)
        self.assertEqual(dry_payload["stop_loss"], 4.89)
        req_arg = data_client.get_stock_latest_trade.call_args[0][0]
        self.assertEqual(req_arg.feed, DataFeed.IEX)

        # 2. Live paper execution with --execute --feed sip --json
        exec_stdout = io.StringIO()
        exec_stderr = io.StringIO()
        with (
            patch.object(place_oto, "get_clients", return_value=(trading_client, data_client)),
            patch.object(
                sys,
                "argv",
                [
                    "place_oto_order.py",
                    "DGLY",
                    "--hod-15m",
                    "5.15",
                    "--pullback-low",
                    "4.90",
                    "--feed",
                    "sip",
                    "--execute",
                    "--json",
                ],
            ),
            redirect_stdout(exec_stdout),
            redirect_stderr(exec_stderr),
        ):
            place_oto.main()

        trading_client.submit_order.assert_called_once()
        submitted_req = trading_client.submit_order.call_args.kwargs["order_data"]
        self.assertIsInstance(submitted_req, StopLimitOrderRequest)
        self.assertEqual(submitted_req.symbol, "DGLY")
        self.assertEqual(submitted_req.qty, 3703)
        self.assertEqual(submitted_req.side, OrderSide.BUY)
        self.assertEqual(submitted_req.order_class, OrderClass.OTO)
        self.assertEqual(submitted_req.stop_price, 5.16)
        self.assertEqual(submitted_req.limit_price, 5.16)
        self.assertEqual(submitted_req.stop_loss.stop_price, 4.89)
        self.assertEqual(submitted_req.time_in_force, TimeInForce.DAY)
        self.assertTrue(submitted_req.client_order_id.startswith("1hr_DGLY_"))

        exec_payload = json.loads(exec_stdout.getvalue())
        self.assertTrue(exec_payload["executed"])
        self.assertEqual(exec_payload["order_id"], "oto-order-1")
        self.assertEqual(exec_payload["status"], "accepted")
        self.assertTrue(exec_payload["client_order_id"].startswith("1hr_DGLY_"))
        sip_req_arg = data_client.get_stock_latest_trade.call_args[0][0]
        self.assertEqual(sip_req_arg.feed, DataFeed.SIP)

    def test_cli_exits_nonzero_and_blocks_submit_on_extended_price(self):
        trading_client = MagicMock()
        trading_client.get_account.return_value = _acct()
        trading_client.get_asset.return_value = _asset(marginable=False)
        trading_client.get_all_positions.return_value = []
        trading_client.get_orders.return_value = []
        data_client = MagicMock()
        data_client.get_stock_latest_trade.return_value = {"DGLY": SimpleNamespace(price=5.20)}

        stderr_buf = io.StringIO()
        with (
            patch.object(place_oto, "get_clients", return_value=(trading_client, data_client)),
            patch.object(
                sys,
                "argv",
                [
                    "place_oto_order.py",
                    "DGLY",
                    "--hod-15m",
                    "5.15",
                    "--pullback-low",
                    "4.90",
                    "--execute",
                ],
            ),
            redirect_stderr(stderr_buf),
        ):
            with self.assertRaises(SystemExit) as ctx:
                place_oto.main()

        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("already extended", stderr_buf.getvalue().lower())
        trading_client.submit_order.assert_not_called()

    def test_get_clients_uses_paper_true(self):
        with (
            patch.dict(os.environ, {"ALPACA_API_KEY": "k", "ALPACA_SECRET_KEY": "s"}, clear=False),
            patch.object(place_oto, "TradingClient") as mock_tc,
            patch.object(place_oto, "StockHistoricalDataClient") as mock_dc,
        ):
            place_oto.get_clients()
        mock_tc.assert_called_once_with("k", "s", paper=True)
        mock_dc.assert_called_once_with("k", "s")


if __name__ == "__main__":
    unittest.main()
