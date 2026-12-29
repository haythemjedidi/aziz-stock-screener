import os
import tempfile
import threading
import unittest
import unittest.mock
from urllib.request import urlopen

from n8n.aziz.scripts.log_run import handle_event, init_db
from n8n.aziz.ui.server import create_app_handler, parse_filters, query_dashboard, render_page
from http.server import ThreadingHTTPServer


class TestLogUI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "screener_logs.db")

    def tearDown(self):
        self.tmp.cleanup()

    def test_empty_db_renders_cleanly(self):
        conn = init_db(self.db_path)
        data = query_dashboard(conn, parse_filters(""))
        html_out = render_page(data, parse_filters(""))
        conn.close()
        self.assertEqual(data["days"], [])
        self.assertIn("No matching runs", html_out)
        self.assertIn('name="stock_q" placeholder="e.g. MCHP" value=""', html_out)

    def test_filters_by_type_bias_outcome_and_stock_checkboxes(self):
        handle_event(
            self.db_path,
            "log-premarket",
            {
                "run_date": "2026-12-19",
                "execution_id": "66",
                "rows": [
                    {"Ticker": "MCHP", "Bias": "LONG (Buy)", "Notes": "In Play"},
                    {"Ticker": "XYZ", "Bias": "FILTERED OUT", "Notes": "ATR < 0.50"},
                ],
                "has_candidates": True,
            },
        )
        handle_event(
            self.db_path,
            "log-open",
            {
                "run_date": "2026-12-19",
                "execution_id": "67",
                "rows": [{"Ticker": "MCHP", "Bias": "LONG (Buy)", "Notes": "In Play"}],
                "has_actionable": True,
            },
        )
        handle_event(
            self.db_path,
            "log-order",
            {
                "run_date": "2026-12-19",
                "execution_id": "67",
                "ticker": "MCHP",
                "order_action": "submitted",
                "order_detail": "Order ID: ord-1 | Status: accepted",
            },
        )
        conn = init_db(self.db_path)
        f_stock = parse_filters("stock=MCHP&outcome=ordered&pass_type=09%3A35+ET")
        data = query_dashboard(conn, f_stock)
        conn.close()
        self.assertEqual(len(data["days"]), 1)
        picks = data["days"][0]["picks"]
        self.assertEqual([p["ticker"] for p in picks], ["MCHP"])
        self.assertEqual(picks[0]["order_id"], "ord-1")

    def test_filters_by_date_range_status_and_stock_search(self):
        handle_event(
            self.db_path,
            "log-premarket",
            {
                "run_date": "2026-12-18",
                "execution_id": "60",
                "rows": [{"Ticker": "IREN", "Bias": "WATCH / WAIT", "Notes": "In Play"}],
                "has_candidates": True,
            },
        )
        handle_event(
            self.db_path,
            "log-error",
            {
                "run_date": "2026-12-20",
                "execution_id": "70",
                "node_name": "Execute Paper Bracket Order",
                "error_message": "BP exhausted",
            },
        )
        conn = init_db(self.db_path)
        f_err = parse_filters("from=2026-12-19&to=2026-12-20&status=error")
        data_err = query_dashboard(conn, f_err)
        self.assertEqual([d["run_date"] for d in data_err["days"]], ["2026-12-20"])
        self.assertEqual(data_err["days"][0]["nodes"][0]["status"], "error")

        f_search = parse_filters("stock_q=iren")
        data_search = query_dashboard(conn, f_search)
        conn.close()
        self.assertEqual([d["run_date"] for d in data_search["days"]], ["2026-12-18"])
        self.assertEqual(data_search["days"][0]["picks"][0]["ticker"], "IREN")

    def test_html_escaping_in_rendered_output(self):
        handle_event(
            self.db_path,
            "log-error",
            {
                "run_date": "2026-12-20",
                "execution_id": "70",
                "node_name": "Execute Paper Bracket Order",
                "error_message": "<script>alert('xss')</script> & \"quote\"",
            },
        )
        conn = init_db(self.db_path)
        f = parse_filters("")
        html_out = render_page(query_dashboard(conn, f), f)
        conn.close()
        self.assertNotIn("<script>alert", html_out)
        self.assertIn("&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;", html_out)

    def test_renders_targets_and_both_message_and_error_detail(self):
        handle_event(
            self.db_path,
            "log-open",
            {
                "run_date": "2026-12-20",
                "execution_id": "71",
                "rows": [
                    {
                        "Ticker": "TSLA",
                        "Bias": "SHORT",
                        "VWAP Stop (Risk/sh)": "$250.05 ($1.00)",
                        "Size": "2,000 sh",
                        "2:1 / 3:1 Targets": "$248.05 / $247.05 [3R > Full ATR]",
                        "Notes": "In Play",
                    }
                ],
                "has_actionable": True,
            },
        )
        handle_event(
            self.db_path,
            "log-order",
            {
                "run_date": "2026-12-20",
                "execution_id": "71",
                "ticker": "TSLA",
                "order_action": "submitted",
                "order_detail": "PAPER ORDER SUBMITTED! Order ID: short-99",
                "error_detail": "WARNING: short TP warning",
            },
        )
        conn = init_db(self.db_path)
        f = parse_filters("")
        html_out = render_page(query_dashboard(conn, f), f)
        conn.close()
        self.assertIn("Stop / Size / Targets", html_out)
        self.assertIn("$248.05 / $247.05 [3R &gt; Full ATR]", html_out)
        self.assertIn("PAPER ORDER SUBMITTED! Order ID: short-99", html_out)
        self.assertIn("WARNING: short TP warning", html_out)

    def test_http_get_works_read_only_without_per_request_ddl(self):
        init_db(self.db_path).close()
        srv = ThreadingHTTPServer(("127.0.0.1", 0), create_app_handler(self.db_path))
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with unittest.mock.patch("n8n.aziz.ui.server.open_db", side_effect=AssertionError("open_db called on GET")):
                with urlopen(f"http://127.0.0.1:{srv.server_address[1]}/") as resp:
                    self.assertEqual(resp.status, 200)
                    body = resp.read().decode("utf-8")
                    self.assertIn("No matching runs", body)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_supports_1559_et_pass_and_zba_bias_filters(self):
        handle_event(
            self.db_path,
            "log-eod",
            {
                "run_date": "2026-11-10",
                "execution_id": "201",
                "mode": "executed",
                "closed_positions": [{"symbol": "AAPL", "qty": 10, "side": "long", "pnl": 25.0, "order_id": "c1"}],
                "summary": "EoD P&L +$25.00",
            },
        )
        conn = init_db(self.db_path)
        f = parse_filters("pass_type=15%3A59+ET")
        data = query_dashboard(conn, f)
        html_out = render_page(data, f)
        conn.close()
        self.assertEqual(len(data["days"]), 1)
        self.assertIn("15:59 ET", html_out)
        self.assertIn("SKIP (Short Disabled)", html_out)
        self.assertIn("SKIP (Doji)", html_out)
        self.assertIn("ID: c1", html_out)
        self.assertIn("EoD P&amp;L: $+25.00 (executed)", html_out)
