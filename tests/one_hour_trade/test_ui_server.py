import importlib.util
import json
import os
import re
import tempfile
import threading
import unittest
import unittest.mock
from urllib.error import HTTPError
from urllib.request import urlopen

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_LOG_RUN_PATH = os.path.join(_REPO_ROOT, "n8n", "one-hour-trade", "scripts", "log_run.py")
_UI_SERVER_PATH = os.path.join(_REPO_ROOT, "n8n", "one-hour-trade", "ui", "server.py")

_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]")


def _load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec for {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


log_run = _load_module("one_hour_log_run_for_ui_test", _LOG_RUN_PATH)


def _load_ui_server():
    return _load_module("one_hour_ui_server", _UI_SERVER_PATH)


class TestOneHourUIServer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "one_hour_logs.db")

    def tearDown(self):
        self.tmp.cleanup()

    def _seed_sample_data(self):
        # 1. pre_or_scan on 2026-12-22 with QUALIFIED + FILTERED OUT
        log_run.handle_event(
            self.db_path,
            "log-scan",
            {
                "run_date": "2026-12-22",
                "execution_id": "101",
                "pass_type": "pre_or_scan",
                "has_candidates": True,
                "summary": "1 qualified, 1 filtered",
                "rows": [
                    {
                        "Ticker": "NVDA",
                        "Scan Match": "PRIMARY+SECONDARY",
                        "Price": 140.5,
                        "Gain %": 8.4,
                        "Gap %": 4.2,
                        "Today Vol": 15000000,
                        "TOD RVOL": 34.5,
                        "OR Ready": False,
                        "15m HOD": 141.0,
                        "Pullback Low": 138.5,
                        "Entry Stop": 141.02,
                        "Entry Limit": 141.22,
                        "Stop Loss": 138.48,
                        "Risk/Share": 2.54,
                        "R:R": 2.8,
                        "Next Resistance": 148.10,
                        "Green Flags": "High TOD RVOL; Above VWAP",
                        "Red Flags": "",
                        "Candles": "3 green 5m",
                        "Size": "393 sh",
                        "Status": "QUALIFIED",
                        "Rejection Reasons": "",
                    },
                    {
                        "Ticker": "WEAK",
                        "Scan Match": "SECONDARY (+6%)",
                        "Price": 18.2,
                        "Gain %": 6.1,
                        "Gap %": 1.0,
                        "Today Vol": 400000,
                        "TOD RVOL": 2.1,
                        "OR Ready": False,
                        "Status": "FILTERED OUT",
                        "Rejection Reasons": "RVOL below threshold",
                    },
                ],
            },
        )

        # 2. orb_entry on 2026-12-23 with AI kept + OTO order + registered trade
        log_run.handle_event(
            self.db_path,
            "log-scan",
            {
                "run_date": "2026-12-23",
                "execution_id": "102",
                "pass_type": "orb_entry",
                "has_candidates": True,
                "summary": "1 qualified ORB candidate",
                "rows": [
                    {
                        "Ticker": "NVDA",
                        "Scan Match": "PRIMARY+SECONDARY",
                        "Price": 142.0,
                        "Gain %": 9.5,
                        "Gap %": 4.2,
                        "Today Vol": 22000000,
                        "TOD RVOL": 38.0,
                        "OR Ready": True,
                        "15m HOD": 142.5,
                        "Pullback Low": 139.8,
                        "Entry Stop": 142.52,
                        "Entry Limit": 142.72,
                        "Stop Loss": 139.78,
                        "Risk/Share": 2.74,
                        "R:R": 2.6,
                        "Next Resistance": 149.65,
                        "Green Flags": "Clean 15m OR breakout",
                        "Red Flags": "",
                        "Candles": "Strong opening drive",
                        "Size": "364 sh",
                        "Status": "QUALIFIED",
                        "Rejection Reasons": "",
                    }
                ],
            },
        )
        log_run.handle_event(
            self.db_path,
            "log-ai",
            {
                "run_date": "2026-12-23",
                "execution_id": "102",
                "pass_type": "orb_entry",
                "has_candidates": True,
                "ai_output": "Kept:\n- NVDA: Strong 38x RVOL catalyst\nDiscarded:\n- None",
            },
        )
        log_run.handle_event(
            self.db_path,
            "log-order",
            {
                "run_date": "2026-12-23",
                "execution_id": "102",
                "pass_type": "orb_entry",
                "ticker": "NVDA",
                "order_action": "submitted",
                "order_id": "ord-nvda-1",
                "order_detail": "PAPER OTO ORDER SUBMITTED! Order ID: ord-nvda-1",
            },
        )
        log_run.handle_event(
            self.db_path,
            "register-trade",
            {
                "run_date": "2026-12-23",
                "execution_id": "102",
                "pass_type": "orb_entry",
                "symbol": "NVDA",
                "entry_order_id": "ord-nvda-1",
                "stop_order_id": "stp-nvda-1",
                "client_order_id": "1hr_NVDA_20261223",
                "qty": 364,
                "entry_price": 142.52,
                "initial_stop": 139.78,
                "current_stop": 139.78,
                "be_moved": 0,
                "highest_hod": 142.50,
                "next_resistance": 149.65,
                "state": "OPEN",
            },
        )

        # 3. manage_loop on 2026-12-23 advancing stop to breakeven
        log_run.handle_event(
            self.db_path,
            "log-manage",
            {
                "run_date": "2026-12-23",
                "execution_id": "103",
                "pass_type": "manage_loop",
                "execute": True,
                "summary": "Moved NVDA stop to breakeven",
                "actions": [
                    {
                        "symbol": "NVDA",
                        "action": "move_breakeven",
                        "new_stop": 142.52,
                        "be_moved": 1,
                        "highest_hod": 145.60,
                        "order_id": "stp-nvda-2",
                        "executed": True,
                    }
                ],
            },
        )

        # 4. error pass on 2026-12-23
        log_run.handle_event(
            self.db_path,
            "log-error",
            {
                "run_date": "2026-12-23",
                "execution_id": "104",
                "pass_type": "error",
                "node_name": "Execute Paper OTO Order",
                "error_message": "Buying power exhausted",
            },
        )

    def test_constants_and_open_db(self):
        ui_server = _load_ui_server()
        self.assertEqual(ui_server.DEFAULT_DB_PATH, "/workspace/logs/one-hour-trade/one_hour_logs.db")
        self.assertEqual(ui_server.DEFAULT_PORT, 5681)

        conn = ui_server.open_db(self.db_path)
        try:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            tables = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
        finally:
            conn.close()

        self.assertEqual(mode.lower(), "wal")
        self.assertTrue({"runs", "node_events", "stock_picks", "trades"}.issubset(tables))

    def test_query_filters_by_pass_type_status_and_ticker(self):
        ui_server = _load_ui_server()
        self._seed_sample_data()

        conn = ui_server.open_db(self.db_path)
        try:
            # Filter by pass=orb_entry and ticker=NVDA
            f_orb = ui_server.parse_filters("pass=orb_entry&stock=NVDA")
            data_orb = ui_server.query_dashboard_data(conn, f_orb)
            self.assertEqual([d["run_date"] for d in data_orb["days"]], ["2026-12-23"])
            self.assertEqual(len(data_orb["days"][0]["picks"]), 1)
            self.assertEqual(data_orb["days"][0]["picks"][0]["ticker"], "NVDA")
            self.assertEqual(data_orb["days"][0]["picks"][0]["order_id"], "ord-nvda-1")
            self.assertTrue(
                all(n["pass_type"] == "orb_entry" for n in data_orb["days"][0]["nodes"])
            )

            # Filter by node status=error and date range
            f_err = ui_server.parse_filters("from=2026-12-23&to=2026-12-23&status=error")
            data_err = ui_server.query_dashboard_data(conn, f_err)
            self.assertEqual([d["run_date"] for d in data_err["days"]], ["2026-12-23"])
            self.assertEqual(len(data_err["days"][0]["nodes"]), 1)
            self.assertEqual(data_err["days"][0]["nodes"][0]["pass_type"], "error")
            self.assertEqual(data_err["days"][0]["nodes"][0]["status"], "error")

            # Filter by qualification status FILTERED OUT
            f_filt = ui_server.parse_filters("qual=FILTERED+OUT")
            data_filt = ui_server.query_dashboard_data(conn, f_filt)
            self.assertEqual([d["run_date"] for d in data_filt["days"]], ["2026-12-22"])
            self.assertEqual([p["ticker"] for p in data_filt["days"][0]["picks"]], ["WEAK"])

            # Filter by scan_match + outcome=ordered
            f_ord = ui_server.parse_filters(
                "scan_match=PRIMARY%2BSECONDARY&outcome=ordered"
            )
            data_ord = ui_server.query_dashboard_data(conn, f_ord)
            self.assertEqual([d["run_date"] for d in data_ord["days"]], ["2026-12-23"])
            self.assertEqual(data_ord["days"][0]["picks"][0]["ai_decision"], "kept")

            # Verify Active Trades & Stop-Advance state reflects manage_loop update
            f_all = ui_server.parse_filters("")
            data_all = ui_server.query_dashboard_data(conn, f_all)
            self.assertEqual(len(data_all["trades"]), 1)
            trade = data_all["trades"][0]
            self.assertEqual(trade["symbol"], "NVDA")
            self.assertAlmostEqual(trade["current_stop"], 142.52)
            self.assertEqual(trade["be_moved"], 1)
            self.assertAlmostEqual(trade["highest_hod"], 145.60)
            self.assertEqual(trade["last_action"], "move_breakeven")
        finally:
            conn.close()

    def test_render_html_escapes_values_and_has_no_emojis(self):
        ui_server = _load_ui_server()
        log_run.handle_event(
            self.db_path,
            "log-scan",
            {
                "run_date": "2026-12-23",
                "execution_id": "200",
                "pass_type": "orb_entry",
                "has_candidates": True,
                "rows": [
                    {
                        "Ticker": "<script>alert('t')</script>",
                        "Scan Match": "PRIMARY+SECONDARY",
                        "Price": 25.0,
                        "Status": "QUALIFIED",
                        "Green Flags": "<img src=x onerror=alert(1)>",
                    }
                ],
            },
        )
        log_run.handle_event(
            self.db_path,
            "log-error",
            {
                "run_date": "2026-12-23",
                "execution_id": "201",
                "pass_type": "error",
                "node_name": "Execute <Paper> Node",
                "error_message": "<script>alert('xss')</script> & \"quote\"",
            },
        )

        conn = ui_server.open_db(self.db_path)
        try:
            filters = ui_server.parse_filters("")
            data = ui_server.query_dashboard_data(conn, filters)
            html_out = ui_server.render_dashboard_html(data, filters)
        finally:
            conn.close()

        self.assertNotIn("<script>alert", html_out)
        self.assertNotIn("<img src=x", html_out)
        self.assertIn("&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;", html_out)
        self.assertIn("Active Trades &amp; Stop-Advance", html_out)
        self.assertIsNone(_EMOJI_RE.search(html_out), "Rendered HTML must not contain emojis")

    def test_empty_db_renders_cleanly(self):
        ui_server = _load_ui_server()
        conn = ui_server.open_db(self.db_path)
        try:
            filters = ui_server.parse_filters("")
            data = ui_server.query_dashboard_data(conn, filters)
            html_out = ui_server.render_dashboard_html(data, filters)
        finally:
            conn.close()
        self.assertEqual(data["days"], [])
        self.assertEqual(data["trades"], [])
        self.assertIn("No matching runs", html_out)
        self.assertIn("No trades match filter", html_out)
        self.assertIsNone(_EMOJI_RE.search(html_out))

    def test_http_server_health_and_root(self):
        ui_server = _load_ui_server()
        self._seed_sample_data()

        srv = ui_server.create_server(self.db_path, 0)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with unittest.mock.patch.object(
                ui_server, "open_db", side_effect=AssertionError("open_db called on GET")
            ):
                with urlopen(f"http://127.0.0.1:{port}/health") as resp:
                    self.assertEqual(resp.status, 200)
                    health = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(health.get("ok"))

                with urlopen(f"http://127.0.0.1:{port}/?pass=orb_entry") as resp:
                    self.assertEqual(resp.status, 200)
                    body = resp.read().decode("utf-8")
                    self.assertIn("NVDA", body)
                    self.assertIn("orb_entry: success", body)
                    self.assertNotIn("2026-12-22", body)
                    self.assertNotIn("RVOL below threshold", body)
                    self.assertIsNone(_EMOJI_RE.search(body))

                with self.assertRaises(HTTPError) as ctx:
                    urlopen(f"http://127.0.0.1:{port}/missing")
                self.assertEqual(ctx.exception.code, 404)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
