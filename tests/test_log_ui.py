import os
import tempfile
import unittest

from scripts.log_run import handle_event, init_db
from n8n.ui.server import parse_filters, query_dashboard, render_page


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
