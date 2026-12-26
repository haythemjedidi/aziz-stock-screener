import http.client
import importlib.util
import json
import os
import re
import sqlite3
import tempfile
import threading
import unittest
import unittest.mock

_WORKTREE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_LOG_RUN_PATH = os.path.join(_WORKTREE_ROOT, "n8n", "fbpa-swing", "scripts", "log_run.py")
_UI_SERVER_PATH = os.path.join(_WORKTREE_ROOT, "n8n", "fbpa-swing", "ui", "server.py")

_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]")


def _load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec for {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


log_run = _load_module("fbpa_log_run_for_ui_test", _LOG_RUN_PATH)


def _load_ui_server():
    import sys

    fbpa_dir = os.path.join(_WORKTREE_ROOT, "n8n", "fbpa-swing")
    if fbpa_dir not in sys.path:
        sys.path.insert(0, fbpa_dir)
    import ui.server as ui_server

    return ui_server


class TestFbpaUiServer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "fbpa_logs.db")

    def tearDown(self):
        self.tmp.cleanup()

    def _seed_sample_data(self):
        # Closed historical position from earlier week
        conn = log_run.init_db(self.db_path)
        try:
            tsla_id = log_run.upsert_position_open(
                conn,
                symbol="TSLA",
                entry_date="2026-12-15",
                shares=10,
                entry_avg_price=250.0,
                entry_cost_total=2500.0,
                entry_atr=8.5,
                peak_close=265.0,
                stop_order_id="stp-tsla-1",
                current_stop=225.0,
                stop_loss_pct=15.0,
                stop_atr_mult=0.0,
                trailing_stop=1,
                days_held=4,
            )
            log_run.close_position(
                conn,
                position_id=tsla_id,
                exit_date="2026-12-19",
                exit_price=270.0,
                exit_reason="signal_sell",
                net_pnl=194.80,
                days_held=4,
            )

            # Open position held across 2026-12-22
            log_run.upsert_position_open(
                conn,
                symbol="AAPL",
                entry_date="2026-12-20",
                shares=20,
                entry_avg_price=190.0,
                entry_cost_total=3800.0,
                entry_atr=3.2,
                peak_close=194.5,
                stop_order_id="stp-aapl-1",
                current_stop=161.5,
                stop_loss_pct=15.0,
                stop_atr_mult=0.0,
                trailing_stop=0,
                days_held=2,
            )

            # Pending orders created on 2026-12-22 targeting 2026-12-23
            nvda_ord_id = log_run.insert_pending_order(
                conn,
                run_date="2026-12-22",
                target_exec_date="2026-12-23",
                symbol="NVDA",
                action="Buy",
                side="buy",
                planned_shares=15,
                rank=1,
                stop_price=119.0,
                trailing_stop=True,
                stop_loss_pct=15.0,
                client_order_id="fbpa_2026-12-22_NVDA_buy_1",
                detail="Queued Buy from eval",
            )
            msft_ord_id = log_run.insert_pending_order(
                conn,
                run_date="2026-12-22",
                target_exec_date="2026-12-23",
                symbol="MSFT",
                action="TopUp",
                side="buy",
                planned_shares=5,
                rank=2,
                stop_price=360.0,
                trailing_stop=False,
                stop_loss_pct=15.0,
                client_order_id="fbpa_2026-12-22_MSFT_topup_2",
                detail="Queued TopUp from eval",
            )
            stale_ord_id = log_run.insert_pending_order(
                conn,
                run_date="2026-12-21",
                target_exec_date="2026-12-22",
                symbol="AMD",
                action="Buy",
                side="buy",
                planned_shares=12,
                rank=3,
                client_order_id="fbpa_2026-12-21_AMD_buy_3",
                detail="Missed open",
            )
            conn.execute(
                "UPDATE orders SET status = 'EXPIRED', detail = 'Expired: missed target_exec_date' WHERE id = ?",
                (stale_ord_id,),
            )
            conn.commit()
        finally:
            conn.close()

        # Pass 1: eval_1605 on 2026-12-22
        log_run.handle_event(
            self.db_path,
            "log-eval",
            {
                "run_date": "2026-12-22",
                "execution_id": "201",
                "pass_type": "eval_1605",
                "mode": "fbpa",
                "universe": "spus",
                "status": "success",
                "summary": "Evaluated 3 symbols: 1 Buy, 1 Hold, 1 Wait",
                "has_pending_orders": True,
                "rows": [
                    {
                        "symbol": "AAPL",
                        "role": "held",
                        "rank": 0,
                        "close_px": 194.5,
                        "r_1d_pct": 1.2,
                        "r_spy_1d_pct": 0.4,
                        "rvol": 1.35,
                        "r_exc_5d": 0.021,
                        "ar_t": 0.015,
                        "q_t": 0.68,
                        "source_role": "primary",
                        "specificity": 0.80,
                        "p_mkt_t": 0.55,
                        "delta_misprice": 0.13,
                        "u_hat": 0.14,
                        "u_tilde": 0.11,
                        "e_hat": 0.022,
                        "e_min": 0.011,
                        "action": "Hold",
                        "target_weight": 0.20,
                        "planned_shares": 0,
                        "days_held": 2,
                        "used_fallback": False,
                        "rationale": "Steady product demand; maintain position",
                    },
                    {
                        "symbol": "NVDA",
                        "role": "candidate",
                        "rank": 1,
                        "close_px": 140.0,
                        "r_1d_pct": 3.4,
                        "r_spy_1d_pct": 0.4,
                        "rvol": 2.40,
                        "r_exc_5d": 0.045,
                        "ar_t": 0.030,
                        "q_t": 0.82,
                        "source_role": "primary",
                        "specificity": 0.90,
                        "p_mkt_t": 0.60,
                        "delta_misprice": 0.22,
                        "u_hat": 0.21,
                        "u_tilde": 0.18,
                        "e_hat": 0.035,
                        "e_min": 0.019,
                        "action": "Buy",
                        "target_weight": 0.20,
                        "planned_shares": 15,
                        "days_held": 0,
                        "used_fallback": False,
                        "rationale": "Data center guidance beat with strong RVOL",
                    },
                    {
                        "symbol": "META",
                        "role": "candidate",
                        "rank": 2,
                        "close_px": 510.0,
                        "r_1d_pct": -0.5,
                        "r_spy_1d_pct": 0.4,
                        "rvol": 0.95,
                        "r_exc_5d": -0.010,
                        "ar_t": -0.009,
                        "q_t": 0.45,
                        "source_role": "commentary",
                        "specificity": 0.40,
                        "p_mkt_t": 0.50,
                        "delta_misprice": -0.05,
                        "u_hat": 0.30,
                        "u_tilde": 0.32,
                        "e_hat": -0.004,
                        "e_min": -0.018,
                        "action": "Wait",
                        "target_weight": 0.0,
                        "planned_shares": 0,
                        "days_held": 0,
                        "used_fallback": True,
                        "rationale": "Low edge and high belief uncertainty",
                    },
                ],
            },
        )

        # Pass 2: exec_0931 on 2026-12-23 filling NVDA order and keeping MSFT pending/dry-run
        log_run.handle_event(
            self.db_path,
            "log-exec",
            {
                "run_date": "2026-12-23",
                "execution_id": "202",
                "pass_type": "exec_0931",
                "mode": "fbpa",
                "universe": "spus",
                "status": "success",
                "executed_count": 1,
                "summary": "Filled 1 order: Buy NVDA x15 @ $141.00",
                "order_updates": [
                    {
                        "order_id": nvda_ord_id,
                        "status": "FILLED",
                        "filled_shares": 15,
                        "fill_price": 141.00,
                        "alpaca_order_id": "alp-nvda-1",
                        "stop_order_id": "stp-nvda-1",
                        "detail": "FILLED Buy NVDA x15 @ $141.00",
                    },
                    {
                        "order_id": msft_ord_id,
                        "status": "DRY_RUN",
                        "detail": "Dry-run preview TopUp MSFT x5",
                    },
                ],
            },
        )

        # Open NVDA position created on 2026-12-23
        conn = log_run.init_db(self.db_path)
        try:
            log_run.upsert_position_open(
                conn,
                symbol="NVDA",
                entry_date="2026-12-23",
                shares=15,
                entry_avg_price=141.00,
                entry_cost_total=2115.0,
                entry_atr=4.1,
                peak_close=141.00,
                stop_order_id="stp-nvda-1",
                current_stop=119.85,
                stop_loss_pct=15.0,
                stop_atr_mult=0.0,
                trailing_stop=1,
                days_held=0,
            )
            conn.commit()
        finally:
            conn.close()

        # Pass 3: workflow error on 2026-12-23
        log_run.handle_event(
            self.db_path,
            "log-error",
            {
                "run_date": "2026-12-23",
                "execution_id": "203",
                "pass_type": "error",
                "node_name": "Execute Pending FBPA Orders",
                "error_message": "Simulated Alpaca timeout",
            },
        )

    def test_constants_stdlib_only_and_open_db_schema(self):
        ui_server = _load_ui_server()
        self.assertEqual(ui_server.DEFAULT_DB_PATH, "/workspace/logs/fbpa-swing/fbpa_logs.db")
        self.assertEqual(ui_server.DEFAULT_PORT, 5682)

        with open(_UI_SERVER_PATH, "r", encoding="utf-8") as fh:
            source = fh.read()
        self.assertNotIn("log_run", source)
        self.assertIsNone(_EMOJI_RE.search(source))

        conn = ui_server.open_db(self.db_path)
        ref_conn = log_run.init_db(":memory:")
        try:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            fk_enabled = conn.execute("PRAGMA foreign_keys").fetchone()[0]
            self.assertEqual(mode.lower(), "wal")
            self.assertEqual(fk_enabled, 1)

            for table in ("runs", "node_events", "evaluations", "positions", "orders"):
                ui_cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]
                ref_cols = [r[1] for r in ref_conn.execute(f"PRAGMA table_info({table})").fetchall()]
                self.assertEqual(ui_cols, ref_cols, f"Column mismatch on {table}")
        finally:
            conn.close()
            ref_conn.close()

    def test_parse_filters_and_query_dashboard(self):
        ui_server = _load_ui_server()
        self._seed_sample_data()

        conn = ui_server.open_db(self.db_path)
        try:
            # Unfiltered dashboard & KPI totals
            f_all = ui_server.parse_filters("")
            d_all = ui_server.query_dashboard(conn, f_all)
            self.assertEqual(d_all["totals"]["runs"], 3)
            self.assertEqual(d_all["totals"]["evaluations"], 3)
            self.assertEqual(d_all["totals"]["open_positions"], 2)
            self.assertEqual(d_all["totals"]["closed_trades"], 1)
            self.assertAlmostEqual(d_all["totals"]["closed_net_pnl"], 194.80)
            self.assertEqual(d_all["totals"]["errors"], 1)
            self.assertEqual(
                d_all["available_tickers"], ["AAPL", "AMD", "META", "MSFT", "NVDA", "TSLA"]
            )

            # Filter by pass_type=eval_1605
            f_eval = ui_server.parse_filters("pass=eval_1605")
            d_eval = ui_server.query_dashboard(conn, f_eval)
            self.assertEqual([d["run_date"] for d in d_eval["days"]], ["2026-12-22"])
            self.assertEqual(len(d_eval["evaluations"]), 3)
            self.assertTrue(all(n["pass_type"] == "eval_1605" for n in d_eval["node_events"]))

            # Filter by status=error
            f_err = ui_server.parse_filters("status=error")
            d_err = ui_server.query_dashboard(conn, f_err)
            self.assertEqual([d["run_date"] for d in d_err["days"]], ["2026-12-23"])
            self.assertEqual(len(d_err["node_events"]), 1)
            self.assertEqual(d_err["node_events"][0]["node_name"], "Execute Pending FBPA Orders")

            # Filter by role=held and action=Hold
            f_held = ui_server.parse_filters("role=held&action=Hold")
            d_held = ui_server.query_dashboard(conn, f_held)
            self.assertEqual([e["symbol"] for e in d_held["evaluations"]], ["AAPL"])

            # Filter by action=Buy
            f_buy = ui_server.parse_filters("action=Buy")
            d_buy = ui_server.query_dashboard(conn, f_buy)
            self.assertEqual([e["symbol"] for e in d_buy["evaluations"]], ["NVDA"])
            self.assertEqual({o["symbol"] for o in d_buy["orders"]}, {"AMD", "NVDA"})

            # Filter by order_status=FILLED
            f_filled = ui_server.parse_filters("order_status=FILLED")
            d_filled = ui_server.query_dashboard(conn, f_filled)
            self.assertEqual([o["symbol"] for o in d_filled["orders"]], ["NVDA"])
            self.assertEqual(d_filled["orders"][0]["alpaca_order_id"], "alp-nvda-1")

            # Filter by position_state=OPEN vs CLOSED
            f_open = ui_server.parse_filters("position_state=OPEN")
            d_open = ui_server.query_dashboard(conn, f_open)
            self.assertEqual({p["symbol"] for p in d_open["positions"]}, {"AAPL", "NVDA"})

            f_closed = ui_server.parse_filters("position_state=CLOSED")
            d_closed = ui_server.query_dashboard(conn, f_closed)
            self.assertEqual([p["symbol"] for p in d_closed["positions"]], ["TSLA"])

            # Filter by ticker checkbox & date range
            f_ticker = ui_server.parse_filters("ticker=NVDA&from=2026-12-22&to=2026-12-22")
            d_ticker = ui_server.query_dashboard(conn, f_ticker)
            self.assertEqual([e["symbol"] for e in d_ticker["evaluations"]], ["NVDA"])
            self.assertEqual([o["symbol"] for o in d_ticker["orders"]], ["NVDA"])
            # NVDA position opened 2026-12-23 is outside to=2026-12-22
            self.assertEqual(d_ticker["positions"], [])

            # Unknown filter values ignored safely
            f_bad = ui_server.parse_filters(
                "pass=bogus&status=nope&role=bad&action=Jump&order_status=FAKE&position_state=MAYBE"
            )
            self.assertEqual(f_bad["pass_types"], [])
            self.assertEqual(f_bad["statuses"], [])
            self.assertEqual(f_bad["roles"], [])
            self.assertEqual(f_bad["actions"], [])
            self.assertEqual(f_bad["order_statuses"], [])
            self.assertEqual(f_bad["position_states"], [])

            # Text search filter ticker_q and case-insensitive action parsing
            f_search = ui_server.parse_filters("ticker_q=nv&action=buy")
            d_search = ui_server.query_dashboard(conn, f_search)
            self.assertEqual([e["symbol"] for e in d_search["evaluations"]], ["NVDA"])
            self.assertEqual([o["symbol"] for o in d_search["orders"]], ["NVDA"])
            self.assertEqual([p["symbol"] for p in d_search["positions"]], ["NVDA"])
        finally:
            conn.close()

    def test_env_config_resolution_and_uninitialized_db_get(self):
        ui_server = _load_ui_server()
        with unittest.mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(ui_server.resolve_db_path(), ui_server.DEFAULT_DB_PATH)
            self.assertEqual(ui_server.resolve_port(), ui_server.DEFAULT_PORT)

        with unittest.mock.patch.dict(
            os.environ,
            {"LOG_DB_PATH": "/tmp/alt.db", "PORT": "5799"},
            clear=True,
        ):
            self.assertEqual(ui_server.resolve_db_path(), "/tmp/alt.db")
            self.assertEqual(ui_server.resolve_port(), 5799)

        with unittest.mock.patch.dict(
            os.environ,
            {"FBPA_DB_PATH": "/tmp/fbpa_primary.db", "LOG_DB_PATH": "/tmp/alt.db"},
            clear=True,
        ):
            self.assertEqual(ui_server.resolve_db_path(), "/tmp/fbpa_primary.db")

        # Simulate server pointed at a DB file created after startup without schema
        lazy_db = os.path.join(self.tmp.name, "lazy.db")
        srv = ui_server.ThreadingHTTPServer(("127.0.0.1", 0), ui_server.create_app_handler(lazy_db))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            conn_http = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                conn_http.request("GET", "/")
                resp = conn_http.getresponse()
                body = resp.read().decode("utf-8")
                self.assertEqual(resp.status, 200)
                self.assertIn("FBPA Swing", body)
            finally:
                conn_http.close()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_render_html_escapes_dynamic_values_and_has_no_emojis(self):
        ui_server = _load_ui_server()
        log_run.handle_event(
            self.db_path,
            "log-eval",
            {
                "run_date": "2026-12-23",
                "execution_id": "301",
                "pass_type": "eval_1605",
                "mode": "fbpa",
                "universe": "spus",
                "summary": "<script>alert('sum')</script>",
                "rows": [
                    {
                        "symbol": "NVDA",
                        "role": "candidate",
                        "rank": 1,
                        "close_px": 140.0,
                        "q_t": 0.80,
                        "p_mkt_t": 0.60,
                        "delta_misprice": 0.20,
                        "u_tilde": 0.15,
                        "e_hat": 0.03,
                        "e_min": 0.01,
                        "action": "Buy",
                        "rationale": "<img src=x onerror=alert(1)> & \"quote\"",
                    }
                ],
            },
        )
        log_run.handle_event(
            self.db_path,
            "log-error",
            {
                "run_date": "2026-12-23",
                "execution_id": "302",
                "pass_type": "error",
                "node_name": "Evaluate <Daily> Node",
                "error_message": "<script>alert('xss')</script>",
            },
        )

        conn = ui_server.open_db(self.db_path)
        try:
            filters = ui_server.parse_filters("")
            data = ui_server.query_dashboard(conn, filters)
            html_out = ui_server.render_html(data, filters)
        finally:
            conn.close()

        self.assertNotIn("<script>alert", html_out)
        self.assertNotIn("<img src=x", html_out)
        self.assertIn("&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;", html_out)
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;", html_out)
        self.assertIn("Positions", html_out)
        self.assertIn("Orders", html_out)
        self.assertIn("Daily Evaluations", html_out)
        self.assertIn("Node Execution Events", html_out)
        self.assertIsNone(_EMOJI_RE.search(html_out))

    def test_empty_db_renders_cleanly(self):
        ui_server = _load_ui_server()
        conn = ui_server.open_db(self.db_path)
        try:
            filters = ui_server.parse_filters("")
            data = ui_server.query_dashboard(conn, filters)
            html_out = ui_server.render_html(data, filters)
        finally:
            conn.close()

        self.assertEqual(data["positions"], [])
        self.assertEqual(data["orders"], [])
        self.assertEqual(data["evaluations"], [])
        self.assertEqual(data["days"], [])
        self.assertIn("No positions match filter", html_out)
        self.assertIn("No orders match filter", html_out)
        self.assertIn("No matching runs", html_out)
        self.assertIsNone(_EMOJI_RE.search(html_out))

    def test_http_server_health_root_and_404(self):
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
                conn_http = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    conn_http.request("GET", "/health")
                    resp_health = conn_http.getresponse()
                    health_body = resp_health.read().decode("utf-8")
                    self.assertEqual(resp_health.status, 200)
                    self.assertEqual(json.loads(health_body), {"ok": True})

                    conn_http.request("GET", "/?pass=eval_1605&role=candidate&action=Buy")
                    resp_root = conn_http.getresponse()
                    html_body = resp_root.read().decode("utf-8")
                    self.assertEqual(resp_root.status, 200)
                    self.assertIn("NVDA", html_body)
                    self.assertIn("Data center guidance beat with strong RVOL", html_body)
                    self.assertNotIn("Steady product demand; maintain position", html_body)
                    self.assertIsNone(_EMOJI_RE.search(html_body))

                    conn_http.request("GET", "/does-not-exist")
                    resp_404 = conn_http.getresponse()
                    resp_404.read()
                    self.assertEqual(resp_404.status, 404)
                finally:
                    conn_http.close()
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
