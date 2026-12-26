import base64
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest

_WORKTREE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_FBPA_SWING_DIR = os.path.join(_WORKTREE_ROOT, "n8n", "fbpa-swing")
_LOG_RUN_PATH = os.path.join(_FBPA_SWING_DIR, "scripts", "log_run.py")

if _FBPA_SWING_DIR not in sys.path:
    sys.path.insert(0, _FBPA_SWING_DIR)

from scripts.log_run import (
    CLIENT_ORDER_PREFIX,
    DEFAULT_DB_PATH,
    PASS_ERROR,
    PASS_EVAL,
    PASS_EXEC,
    close_position,
    expire_stale_orders,
    fetch_open_positions,
    handle_event,
    init_db,
    insert_pending_order,
    upsert_position_open,
)


class TestFbpaLogRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "fbpa_logs.db")

    def tearDown(self):
        self.tmp.cleanup()

    def test_init_db_creates_wal_and_five_tables(self):
        self.assertEqual(DEFAULT_DB_PATH, "/workspace/logs/fbpa-swing/fbpa_logs.db")
        self.assertEqual(CLIENT_ORDER_PREFIX, "fbpa_")
        self.assertEqual(PASS_EVAL, "eval_1605")
        self.assertEqual(PASS_EXEC, "exec_0931")
        self.assertEqual(PASS_ERROR, "error")

        conn = init_db(self.db_path)
        try:
            journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            fk_enabled = conn.execute("PRAGMA foreign_keys").fetchone()[0]
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            runs_cols = {row[1] for row in conn.execute("PRAGMA table_info(runs)").fetchall()}
            node_cols = {row[1] for row in conn.execute("PRAGMA table_info(node_events)").fetchall()}
            eval_cols = {row[1] for row in conn.execute("PRAGMA table_info(evaluations)").fetchall()}
            pos_cols = {row[1] for row in conn.execute("PRAGMA table_info(positions)").fetchall()}
            ord_cols = {row[1] for row in conn.execute("PRAGMA table_info(orders)").fetchall()}
        finally:
            conn.close()

        self.assertEqual(journal_mode.lower(), "wal")
        self.assertEqual(fk_enabled, 1)
        self.assertTrue(
            {"runs", "node_events", "evaluations", "positions", "orders"}.issubset(tables)
        )

        self.assertEqual(
            runs_cols,
            {
                "id",
                "run_date",
                "pass_type",
                "execution_id",
                "mode",
                "universe",
                "status",
                "started_at",
                "summary",
            },
        )
        self.assertEqual(
            node_cols,
            {
                "id",
                "run_id",
                "run_date",
                "pass_type",
                "node_name",
                "status",
                "item_count",
                "message",
                "error_detail",
                "created_at",
            },
        )
        self.assertEqual(
            eval_cols,
            {
                "id",
                "run_id",
                "run_date",
                "symbol",
                "role",
                "rank",
                "close_px",
                "r_1d_pct",
                "r_spy_1d_pct",
                "rvol",
                "r_exc_5d",
                "ar_t",
                "q_t",
                "source_role",
                "specificity",
                "p_mkt_t",
                "delta_misprice",
                "u_hat",
                "u_tilde",
                "e_hat",
                "e_min",
                "action",
                "target_weight",
                "planned_shares",
                "days_held",
                "used_fallback",
                "rationale",
                "claims_json",
                "created_at",
            },
        )
        self.assertEqual(
            pos_cols,
            {
                "id",
                "symbol",
                "state",
                "entry_date",
                "shares",
                "entry_avg_price",
                "entry_cost_total",
                "entry_atr",
                "peak_close",
                "stop_order_id",
                "current_stop",
                "stop_loss_pct",
                "stop_atr_mult",
                "trailing_stop",
                "days_held",
                "exit_date",
                "exit_price",
                "exit_reason",
                "net_pnl",
                "last_card_json",
                "created_at",
                "updated_at",
            },
        )
        self.assertEqual(
            ord_cols,
            {
                "id",
                "run_id",
                "run_date",
                "target_exec_date",
                "symbol",
                "action",
                "side",
                "rank",
                "planned_shares",
                "filled_shares",
                "fill_price",
                "stop_price",
                "trailing_stop",
                "stop_loss_pct",
                "stop_atr_mult",
                "client_order_id",
                "alpaca_order_id",
                "stop_order_id",
                "status",
                "detail",
                "created_at",
                "updated_at",
            },
        )

    def test_log_eval_exec_and_error_roundtrip(self):
        eval_payload = {
            "run_date": "2026-12-28",
            "execution_id": "exec-eval-1",
            "mode": "fbpa",
            "universe": "spus",
            "has_pending_orders": True,
            "summary": "Evaluated 2 symbols: 1 Buy, 1 Hold",
            "telegram_node": "Send Post-Close Plan (Telegram)",
            "telegram_message": "1 Buy queued for 2026-12-29",
            "rows": [
                {
                    "symbol": "AAPL",
                    "role": "candidate",
                    "rank": 1,
                    "close_px": 240.5,
                    "r_1d_pct": 2.4,
                    "r_spy_1d_pct": 0.6,
                    "rvol": 1.9,
                    "r_exc_5d": 0.032,
                    "ar_t": 0.018,
                    "q_t": 0.72,
                    "source_role": "primary",
                    "specificity": 0.85,
                    "p_mkt_t": 0.45,
                    "delta_misprice": 0.27,
                    "u_hat": 0.8,
                    "u_tilde": 0.76,
                    "e_hat": 0.205,
                    "e_min": 0.14,
                    "action": "Buy",
                    "target_weight": 0.20,
                    "planned_shares": 8,
                    "days_held": 0,
                    "used_fallback": False,
                    "rationale": "Strong primary earnings catalyst underpriced.",
                    "claims": ["Revenue grew 14% YoY"],
                },
                {
                    "symbol": "MSFT",
                    "role": "held",
                    "rank": 0,
                    "close_px": 430.0,
                    "action": "Hold",
                    "target_weight": 0.20,
                    "planned_shares": 0,
                    "days_held": 2,
                    "used_fallback": True,
                    "rationale": "Thesis intact.",
                },
            ],
        }
        eval_run_id = handle_event(self.db_path, "log-eval", eval_payload)
        self.assertGreater(eval_run_id, 0)

        exec_payload = {
            "run_date": "2026-12-29",
            "execution_id": "exec-open-1",
            "mode": "fbpa",
            "summary": "Filled 1 Buy order (AAPL)",
            "executed_count": 1,
            "telegram_message": "Bought 8 AAPL @ 241.00",
        }
        exec_run_id = handle_event(self.db_path, "log-exec", exec_payload)
        self.assertGreater(exec_run_id, eval_run_id)

        err_payload = {
            "run_date": "2026-12-29",
            "execution_id": "exec-err-1",
            "node_name": "Evaluate FBPA Daily",
            "error_message": "Alpaca timeout after 30s",
        }
        err_run_id = handle_event(self.db_path, "log-error", err_payload)
        self.assertGreater(err_run_id, exec_run_id)

        skip_run_id = handle_event(
            self.db_path,
            "log-eval",
            {
                "run_date": "2026-12-25",
                "skipped": True,
                "reason": "market_closed",
                "summary": "Skipped non-trading day",
            },
        )
        self.assertGreater(skip_run_id, err_run_id)

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            runs = {r["id"]: dict(r) for r in conn.execute("SELECT * FROM runs").fetchall()}
            self.assertEqual(runs[eval_run_id]["pass_type"], PASS_EVAL)
            self.assertEqual(runs[eval_run_id]["status"], "success")
            self.assertEqual(runs[eval_run_id]["mode"], "fbpa")
            self.assertEqual(runs[eval_run_id]["universe"], "spus")

            self.assertEqual(runs[exec_run_id]["pass_type"], PASS_EXEC)
            self.assertEqual(runs[exec_run_id]["status"], "success")

            self.assertEqual(runs[err_run_id]["pass_type"], PASS_ERROR)
            self.assertEqual(runs[err_run_id]["status"], "error")

            self.assertEqual(runs[skip_run_id]["pass_type"], PASS_EVAL)
            self.assertEqual(runs[skip_run_id]["status"], "skipped")

            eval_rows = conn.execute(
                "SELECT * FROM evaluations WHERE run_id = ? ORDER BY id ASC", (eval_run_id,)
            ).fetchall()
            self.assertEqual(len(eval_rows), 2)
            self.assertEqual(eval_rows[0]["symbol"], "AAPL")
            self.assertEqual(eval_rows[0]["action"], "Buy")
            self.assertEqual(eval_rows[0]["used_fallback"], 0)
            self.assertEqual(json.loads(eval_rows[0]["claims_json"]), ["Revenue grew 14% YoY"])
            self.assertEqual(eval_rows[1]["symbol"], "MSFT")
            self.assertEqual(eval_rows[1]["used_fallback"], 1)

            err_nodes = conn.execute(
                "SELECT * FROM node_events WHERE run_id = ?", (err_run_id,)
            ).fetchall()
            self.assertEqual(len(err_nodes), 1)
            self.assertEqual(err_nodes[0]["status"], "error")
            self.assertIn("Alpaca timeout", err_nodes[0]["error_detail"])
        finally:
            conn.close()

        with self.assertRaises(ValueError):
            handle_event(self.db_path, "unknown-cmd", {})

    def test_position_lifecycle_helpers_preserve_entry_on_topup(self):
        conn = init_db(self.db_path)
        try:
            pos_id = upsert_position_open(
                conn,
                symbol="aapl",
                entry_date="2026-12-28",
                shares=10,
                entry_avg_price=200.0,
                entry_cost_total=2002.0,
                entry_atr=4.5,
                peak_close=201.0,
                stop_order_id="stop-1",
                current_stop=170.0,
                stop_loss_pct=15.0,
                stop_atr_mult=0.0,
                trailing_stop=True,
                days_held=0,
                last_card_json={"symbol": "AAPL", "action": "Buy"},
            )
            self.assertGreater(pos_id, 0)

            open_rows = fetch_open_positions(conn)
            self.assertEqual(len(open_rows), 1)
            self.assertIsInstance(open_rows[0], sqlite3.Row)
            self.assertEqual(open_rows[0]["symbol"], "AAPL")
            self.assertEqual(open_rows[0]["trailing_stop"], 1)
            self.assertEqual(open_rows[0]["stop_loss_pct"], 15.0)

            # Simulate 2 days held before TopUp
            conn.execute("UPDATE positions SET days_held = 2 WHERE id = ?", (pos_id,))

            topup_id = upsert_position_open(
                conn,
                symbol="AAPL",
                entry_date="2026-12-30",
                shares=15,
                entry_avg_price=205.0,
                entry_cost_total=3078.0,
                stop_order_id="stop-2",
                current_stop=175.0,
                days_held=0,
            )
            self.assertEqual(topup_id, pos_id)
            updated = fetch_open_positions(conn)[0]
            self.assertEqual(updated["entry_date"], "2026-12-28")
            self.assertEqual(updated["days_held"], 2)
            self.assertEqual(updated["shares"], 15)
            self.assertEqual(updated["stop_order_id"], "stop-2")
            self.assertEqual(updated["trailing_stop"], 1)

            close_position(
                conn,
                symbol="AAPL",
                exit_date="2026-12-31",
                exit_price=220.0,
                exit_reason="sell_signal",
                net_pnl=218.0,
                days_held=3,
            )
            conn.commit()
            self.assertEqual(fetch_open_positions(conn), [])
            closed = conn.execute(
                "SELECT * FROM positions WHERE id = ?", (pos_id,)
            ).fetchone()
            self.assertEqual(closed["state"], "CLOSED")
            self.assertEqual(closed["exit_reason"], "sell_signal")
            self.assertEqual(closed["net_pnl"], 218.0)
            self.assertEqual(closed["days_held"], 3)
        finally:
            conn.close()

    def test_expire_stale_orders_strict_vs_non_strict(self):
        conn = init_db(self.db_path)
        try:
            stale_id = insert_pending_order(
                conn,
                run_date="2026-12-27",
                target_exec_date="2026-12-28",
                symbol="NVDA",
                action="Buy",
                side="buy",
                planned_shares=5,
                rank=1,
                stop_loss_pct=15.0,
                trailing_stop=True,
                client_order_id="fbpa_2026-12-28_NVDA_Buy_1",
            )
            today_id = insert_pending_order(
                conn,
                run_date="2026-12-28",
                target_exec_date="2026-12-29",
                symbol="MSFT",
                action="Sell",
                side="sell",
                planned_shares=4,
                rank=0,
                client_order_id="fbpa_2026-12-29_MSFT_Sell_2",
            )
            conn.commit()

            # Non-strict (--force): keeps stale PENDING order intact
            expired_non_strict = expire_stale_orders(conn, current_date="2026-12-29", strict=False)
            self.assertEqual(expired_non_strict, 0)
            stale_row = conn.execute("SELECT status FROM orders WHERE id = ?", (stale_id,)).fetchone()
            self.assertEqual(stale_row["status"], "PENDING")

            # Strict: expires target_exec_date != today ("2026-12-28" != "2026-12-29")
            expired_strict = expire_stale_orders(conn, current_date="2026-12-29", strict=True)
            conn.commit()
            self.assertEqual(expired_strict, 1)

            stale_row = conn.execute("SELECT status FROM orders WHERE id = ?", (stale_id,)).fetchone()
            today_row = conn.execute("SELECT status FROM orders WHERE id = ?", (today_id,)).fetchone()
            self.assertEqual(stale_row["status"], "EXPIRED")
            self.assertEqual(today_row["status"], "PENDING")
        finally:
            conn.close()

    def test_cli_subcommands_payload_b64_file_rows_file_and_stdin(self):
        payload_b64 = base64.b64encode(
            json.dumps(
                {
                    "run_date": "2026-12-28",
                    "mode": "no-news",
                    "universe": "spus",
                    "summary": "CLI b64 eval",
                    "rows": [{"symbol": "SPY", "role": "candidate", "action": "Wait"}],
                }
            ).encode("utf-8")
        ).decode("ascii")

        res1 = subprocess.run(
            [
                sys.executable,
                _LOG_RUN_PATH,
                "log-eval",
                "--db",
                self.db_path,
                "--payload-b64",
                payload_b64,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        out1 = json.loads(res1.stdout)
        self.assertTrue(out1["ok"])
        self.assertEqual(out1["command"], "log-eval")

        payload_file = os.path.join(self.tmp.name, "exec_payload.json")
        rows_file = os.path.join(self.tmp.name, "rows.json")
        with open(payload_file, "w", encoding="utf-8") as fh:
            json.dump({"run_date": "2026-12-29", "summary": "CLI file exec"}, fh)
        with open(rows_file, "w", encoding="utf-8") as fh:
            json.dump([{"symbol": "AAPL", "action": "Buy"}], fh)

        res2 = subprocess.run(
            [
                sys.executable,
                _LOG_RUN_PATH,
                "log-exec",
                "--db",
                self.db_path,
                "--payload-file",
                payload_file,
                "--rows-file",
                rows_file,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        out2 = json.loads(res2.stdout)
        self.assertTrue(out2["ok"])
        self.assertEqual(out2["command"], "log-exec")

        res3 = subprocess.run(
            [sys.executable, _LOG_RUN_PATH, "log-error", "--db", self.db_path],
            input=json.dumps(
                {
                    "run_date": "2026-12-29",
                    "node_name": "Execute Pending FBPA Orders",
                    "error_message": "Simulated CLI error",
                }
            ),
            capture_output=True,
            text=True,
            check=True,
        )
        out3 = json.loads(res3.stdout)
        self.assertTrue(out3["ok"])
        self.assertEqual(out3["command"], "log-error")

        conn = sqlite3.connect(self.db_path)
        try:
            count = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
            self.assertEqual(count, 3)
        finally:
            conn.close()

    def test_order_updates_close_fallback_pnl_and_env_db_resolution(self):
        conn = init_db(self.db_path)
        try:
            pos_id = upsert_position_open(
                conn,
                symbol="MSFT",
                entry_date="2026-12-28",
                shares=10,
                entry_avg_price=100.0,
                entry_cost_total=1005.0,
            )
            order_id = insert_pending_order(
                conn,
                run_date="2026-12-28",
                target_exec_date="2026-12-29",
                symbol="NVDA",
                action="Buy",
                side="buy",
                planned_shares=5,
                rank=1,
            )
            conn.commit()

            # close_position by position_id with net_pnl=None computes exit_price*shares - entry_cost_total
            close_position(
                conn,
                position_id=pos_id,
                exit_date="2026-12-29",
                exit_price=110.0,
                exit_reason="stop_loss",
            )
            conn.commit()
            closed = conn.execute("SELECT net_pnl, state FROM positions WHERE id = ?", (pos_id,)).fetchone()
            self.assertEqual(closed["state"], "CLOSED")
            self.assertAlmostEqual(closed["net_pnl"], 95.0)
        finally:
            conn.close()

        handle_event(
            self.db_path,
            "log-exec",
            {
                "run_date": "2026-12-29",
                "summary": "Updated NVDA fill",
                "order_updates": [
                    {
                        "order_id": order_id,
                        "status": "FILLED",
                        "filled_shares": 5,
                        "fill_price": 135.5,
                        "alpaca_order_id": "alp-123",
                        "stop_order_id": "stp-456",
                        "detail": "Filled at open",
                    }
                ],
            },
        )

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            ord_row = conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
            self.assertEqual(ord_row["status"], "FILLED")
            self.assertEqual(ord_row["filled_shares"], 5)
            self.assertAlmostEqual(ord_row["fill_price"], 135.5)
            self.assertEqual(ord_row["alpaca_order_id"], "alp-123")
            self.assertEqual(ord_row["stop_order_id"], "stp-456")
        finally:
            conn.close()

        # Verify FBPA_DB_PATH env resolution and parse_error handling for invalid b64
        env = os.environ.copy()
        env["FBPA_DB_PATH"] = self.db_path
        res_err = subprocess.run(
            [sys.executable, _LOG_RUN_PATH, "log-eval", "--payload-b64", "!!!invalid-base64!!!"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        out_err = json.loads(res_err.stdout)
        self.assertTrue(out_err["ok"])

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            err_run = conn.execute(
                "SELECT status FROM runs WHERE id = ?", (out_err["run_id"],)
            ).fetchone()
            self.assertEqual(err_run["status"], "error")
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
