import base64
import importlib.util
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import unittest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_LOG_RUN_PATH = os.path.join(_REPO_ROOT, "n8n", "one-hour-trade", "scripts", "log_run.py")
_MANAGE_PATH = os.path.join(_REPO_ROOT, "n8n", "one-hour-trade", "scripts", "manage_position.py")


def _load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


log_run = _load_module("one_hour_log_run", _LOG_RUN_PATH)
manage_position = _load_module("one_hour_manage_position_for_log_test", _MANAGE_PATH)


class TestOneHourLogRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "one_hour_logs.db")

    def tearDown(self):
        self.tmp.cleanup()

    def test_init_db_creates_wal_tables(self):
        self.assertEqual(log_run.DEFAULT_DB_PATH, "/workspace/logs/one-hour-trade/one_hour_logs.db")

        conn = log_run.init_db(self.db_path)
        try:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            tables = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            trades_cols = [
                r[1] for r in conn.execute("PRAGMA table_info(trades)").fetchall()
            ]
            picks_cols = {
                r[1] for r in conn.execute("PRAGMA table_info(stock_picks)").fetchall()
            }
        finally:
            conn.close()

        self.assertEqual(mode.lower(), "wal")
        self.assertTrue({"runs", "node_events", "stock_picks", "trades"}.issubset(tables))

        # Must match manage_position.py trades schema verbatim
        manage_conn = manage_position.init_trades_db(":memory:")
        try:
            expected_trades_cols = [
                r[1] for r in manage_conn.execute("PRAGMA table_info(trades)").fetchall()
            ]
        finally:
            manage_conn.close()
        self.assertEqual(trades_cols, expected_trades_cols)

        required_pick_cols = {
            "scan_match",
            "tod_rvol",
            "or_ready",
            "hod_15m",
            "pullback_low",
            "entry_stop",
            "stop_loss",
            "rr_ratio",
            "next_resistance",
            "green_flags",
            "red_flags",
            "candles",
            "size_info",
            "status",
            "rejection_reasons",
            "ai_decision",
            "ai_note",
            "order_action",
            "order_id",
            "order_detail",
        }
        self.assertTrue(required_pick_cols.issubset(picks_cols))

    def test_log_scan_and_log_ai_and_log_order(self):
        scan_payload = {
            "run_date": "2026-12-23",
            "pass_type": "orb_entry",
            "execution_id": "101",
            "has_candidates": True,
            "summary": "2 runner(s): 1 QUALIFIED, 1 FILTERED OUT",
            "rows": [
                {
                    "Ticker": "DGLY",
                    "Scan Match": "PRIMARY (Gap+RVOL)",
                    "Price": 5.10,
                    "Gain %": 22.5,
                    "Gap %": 18.0,
                    "Today Vol": 4500000,
                    "TOD RVOL": 6.4,
                    "OR Ready": True,
                    "15m HOD": 5.15,
                    "Pullback Low": 4.90,
                    "Entry Stop": 5.16,
                    "Entry Limit": 5.18,
                    "Stop Loss": 4.89,
                    "Risk/Share": 0.29,
                    "Next Resistance": 6.20,
                    "R:R": 3.52,
                    "Green Flags": "Fresh daily breakout; Room to resistance",
                    "Red Flags": "",
                    "Candles": "Bullish Engulfing",
                    "Size": "689 sh",
                    "Status": "QUALIFIED",
                    "Rejection Reasons": "",
                },
                {
                    "Ticker": "ALTO",
                    "Scan Match": "SECONDARY (Vol)",
                    "Price": 4.20,
                    "Gain %": 12.1,
                    "Gap %": 5.0,
                    "Today Vol": 1500000,
                    "TOD RVOL": 3.2,
                    "OR Ready": True,
                    "15m HOD": 4.30,
                    "Pullback Low": 4.10,
                    "Entry Stop": 4.31,
                    "Entry Limit": 4.32,
                    "Stop Loss": 4.09,
                    "Risk/Share": 0.23,
                    "Next Resistance": 4.60,
                    "R:R": 1.22,
                    "Green Flags": "",
                    "Red Flags": "Overhead supply < 3:1 R:R",
                    "Candles": "",
                    "Size": "869 sh",
                    "Status": "FILTERED OUT",
                    "Rejection Reasons": "R:R 1.22 < 3.00",
                },
            ],
        }
        run_id = log_run.handle_event(self.db_path, "log-scan", scan_payload)

        ai_run_id = log_run.handle_event(
            self.db_path,
            "log-ai",
            {
                "run_date": "2026-12-23",
                "pass_type": "orb_entry",
                "execution_id": "101",
                "ai_output": "1) DGLY - strong breakout room to $6.20\nDiscarded:\nALTO - weak R:R",
                "telegram_status": "success",
                "telegram_message": "ORB scan posted",
            },
        )
        self.assertEqual(ai_run_id, run_id)

        order_run_id = log_run.handle_event(
            self.db_path,
            "log-order",
            {
                "run_date": "2026-12-23",
                "pass_type": "orb_entry",
                "execution_id": "101",
                "ticker": "DGLY",
                "order_action": "submitted",
                "order_id": "oto-999",
                "order_detail": "PAPER OTO ORDER SUBMITTED. Order ID: oto-999 | Status: accepted",
                "telegram_status": "success",
            },
        )
        self.assertEqual(order_run_id, run_id)

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            dgly = dict(
                conn.execute(
                    "SELECT * FROM stock_picks WHERE run_id=? AND ticker='DGLY'",
                    (run_id,),
                ).fetchone()
            )
            alto = dict(
                conn.execute(
                    "SELECT * FROM stock_picks WHERE run_id=? AND ticker='ALTO'",
                    (run_id,),
                ).fetchone()
            )
            nodes = [
                (r["node_name"], r["status"])
                for r in conn.execute(
                    "SELECT node_name, status FROM node_events WHERE run_id=?",
                    (run_id,),
                ).fetchall()
            ]
        finally:
            conn.close()

        self.assertEqual(dgly["scan_match"], "PRIMARY (Gap+RVOL)")
        self.assertAlmostEqual(dgly["tod_rvol"], 6.4)
        self.assertEqual(dgly["or_ready"], 1)
        self.assertAlmostEqual(dgly["hod_15m"], 5.15)
        self.assertAlmostEqual(dgly["pullback_low"], 4.90)
        self.assertAlmostEqual(dgly["entry_stop"], 5.16)
        self.assertAlmostEqual(dgly["stop_loss"], 4.89)
        self.assertAlmostEqual(dgly["rr_ratio"], 3.52)
        self.assertAlmostEqual(dgly["next_resistance"], 6.20)
        self.assertEqual(dgly["status"], "QUALIFIED")
        self.assertEqual(dgly["ai_decision"], "kept")
        self.assertEqual(dgly["order_action"], "submitted")
        self.assertEqual(dgly["order_id"], "oto-999")

        self.assertEqual(alto["status"], "FILTERED OUT")
        self.assertEqual(alto["rejection_reasons"], "R:R 1.22 < 3.00")
        self.assertEqual(alto["ai_decision"], "not_run")
        self.assertIn("Filtered", alto["ai_note"])
        self.assertTrue(any(status == "success" for _, status in nodes))

    def test_register_trade_and_log_manage(self):
        log_run.handle_event(
            self.db_path,
            "register-trade",
            {
                "run_date": "2026-12-23",
                "execution_id": "101",
                "symbol": "DGLY",
                "entry_order_id": "entry-1",
                "client_order_id": "1hr_DGLY_20261223_094500",
                "qty": 100,
                "entry_price": 5.16,
                "initial_stop": 4.89,
                "next_resistance": 6.20,
            },
        )

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            trade_before = dict(
                conn.execute("SELECT * FROM trades WHERE symbol='DGLY'").fetchone()
            )
        finally:
            conn.close()

        self.assertEqual(trade_before["state"], "OPEN")
        self.assertAlmostEqual(trade_before["current_stop"], 4.89)
        self.assertEqual(trade_before["be_moved"], 0)
        self.assertAlmostEqual(trade_before["highest_hod"], 5.16)

        manage_run_id = log_run.handle_event(
            self.db_path,
            "log-manage",
            {
                "run_date": "2026-12-23",
                "execution_id": "202",
                "execute": True,
                "actions": [
                    {
                        "symbol": "DGLY",
                        "action": "move_breakeven",
                        "order_id": "stop-2",
                        "old_stop": 4.89,
                        "new_stop": 5.16,
                        "highest_hod": 5.32,
                        "be_moved": True,
                        "executed": True,
                        "reason": "Post-entry pullback held; moving stop to break-even $5.16.",
                    }
                ],
                "unchanged": [],
                "skipped": [],
                "errors": [],
                "has_updates": True,
            },
        )

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            run_row = dict(
                conn.execute("SELECT * FROM runs WHERE id=?", (manage_run_id,)).fetchone()
            )
            trade_after = dict(
                conn.execute("SELECT * FROM trades WHERE symbol='DGLY'").fetchone()
            )
        finally:
            conn.close()

        self.assertEqual(run_row["pass_type"], "manage_loop")
        self.assertEqual(run_row["status"], "success")
        self.assertAlmostEqual(trade_after["current_stop"], 5.16)
        self.assertEqual(trade_after["be_moved"], 1)
        self.assertAlmostEqual(trade_after["highest_hod"], 5.32)
        self.assertEqual(trade_after["stop_order_id"], "stop-2")
        self.assertEqual(trade_after["last_action"], "move_breakeven")
        self.assertEqual(trade_after["state"], "OPEN")

    def test_log_manage_dry_run_does_not_mutate_trade(self):
        log_run.handle_event(
            self.db_path,
            "register-trade",
            {
                "run_date": "2026-12-23",
                "symbol": "DGLY",
                "entry_order_id": "entry-1",
                "client_order_id": "1hr_DGLY_20261223_094500",
                "qty": 100,
                "entry_price": 5.16,
                "initial_stop": 4.89,
            },
        )
        log_run.handle_event(
            self.db_path,
            "log-manage",
            {
                "run_date": "2026-12-23",
                "execute": False,
                "actions": [
                    {
                        "symbol": "DGLY",
                        "action": "move_breakeven",
                        "new_stop": 5.16,
                        "be_moved": True,
                        "executed": False,
                        "reason": "Dry-run simulation",
                    }
                ],
                "errors": [],
            },
        )
        conn = sqlite3.connect(self.db_path)
        row = conn.execute(
            "SELECT current_stop, be_moved, last_action FROM trades WHERE symbol='DGLY'"
        ).fetchone()
        conn.close()
        self.assertAlmostEqual(row[0], 4.89)
        self.assertEqual(row[1], 0)
        self.assertEqual(row[2], "entry_submitted")

    def test_log_scan_handles_corrupt_rows_file_gracefully(self):
        corrupt_rows_file = os.path.join(self.tmp.name, "corrupt_rows.json")
        with open(corrupt_rows_file, "w", encoding="utf-8") as fh:
            fh.write("{not valid json!!!")

        payload = {
            "run_date": "2026-12-23",
            "pass_type": "pre_or_scan",
            "execution_id": "303",
            "parse_error": True,
            "stderr": "scanner stderr details",
            "summary": "Parse failure",
        }
        b64 = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")

        proc = subprocess.run(
            [
                sys.executable,
                _LOG_RUN_PATH,
                "log-scan",
                "--db",
                self.db_path,
                "--payload-b64",
                b64,
                "--rows-file",
                corrupt_rows_file,
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        out = json.loads(proc.stdout.strip())
        self.assertTrue(out["ok"])

        conn = sqlite3.connect(self.db_path)
        try:
            err_nodes = conn.execute(
                "SELECT node_name, status, error_detail FROM node_events WHERE run_date='2026-12-23' AND status='error'"
            ).fetchall()
            run_status = conn.execute(
                "SELECT status, pass_type FROM runs WHERE id=?", (out["run_id"],)
            ).fetchone()
        finally:
            conn.close()

        self.assertEqual(run_status, ("error", "pre_or_scan"))
        self.assertGreaterEqual(len(err_nodes), 1)
        self.assertTrue(any("scanner stderr details" in (r[2] or "") for r in err_nodes))

    def test_log_scan_handles_missing_rows_file_gracefully(self):
        missing_path = os.path.join(self.tmp.name, "does_not_exist.json")
        b64 = base64.b64encode(
            json.dumps({"run_date": "2026-12-23", "pass_type": "pre_or_scan"}).encode("utf-8")
        ).decode("ascii")
        proc = subprocess.run(
            [
                sys.executable,
                _LOG_RUN_PATH,
                "log-scan",
                "--db",
                self.db_path,
                "--payload-b64",
                b64,
                "--rows-file",
                missing_path,
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        conn = sqlite3.connect(self.db_path)
        err_nodes = conn.execute(
            "SELECT status, error_detail FROM node_events WHERE status='error'"
        ).fetchall()
        conn.close()
        self.assertGreaterEqual(len(err_nodes), 1)

    def test_log_error_and_parse_ai_decisions(self):
        decisions_empty = log_run.parse_ai_decisions("", ["DGLY"])
        self.assertEqual(decisions_empty["DGLY"][0], "not_run")

        decisions_unparsed = log_run.parse_ai_decisions("Unable to evaluate right now.", ["DGLY"])
        self.assertEqual(decisions_unparsed["DGLY"][0], "not_run")

        decisions_mixed = log_run.parse_ai_decisions(
            "1) **DGLY** - fresh breakout\n**Discarded:** ALTO, ON",
            ["DGLY", "ALTO", "ON"],
        )
        self.assertEqual(decisions_mixed["DGLY"][0], "kept")
        self.assertEqual(decisions_mixed["ALTO"][0], "discarded")
        self.assertEqual(decisions_mixed["ON"][0], "discarded")

        err_payload = {
            "run_date": "2026-12-23",
            "execution_id": "999",
            "node_name": "Execute Paper OTO Order",
            "error_message": "Error: 'quote' $(bad) \nLine 2",
        }
        b64 = base64.b64encode(json.dumps(err_payload).encode("utf-8")).decode("ascii")
        proc = subprocess.run(
            [
                sys.executable,
                _LOG_RUN_PATH,
                "log-error",
                "--db",
                self.db_path,
                "--payload-b64",
                b64,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.returncode, 0)
        conn = sqlite3.connect(self.db_path)
        row = conn.execute(
            "SELECT pass_type, node_name, error_detail FROM node_events WHERE status='error'"
        ).fetchone()
        conn.close()
        self.assertEqual(
            row,
            ("error", "Execute Paper OTO Order", "Error: 'quote' $(bad) \nLine 2"),
        )

    def test_log_manage_lifecycle_trail_exit_and_cancel(self):
        log_run.handle_event(
            self.db_path,
            "register-trade",
            {
                "run_date": "2026-12-23",
                "symbol": "DGLY",
                "entry_order_id": "entry-1",
                "client_order_id": "1hr_DGLY_20261223_094500",
                "qty": 100,
                "entry_stop": 5.16,
                "stop_loss": 4.89,
            },
        )
        log_run.handle_event(
            self.db_path,
            "log-manage",
            {
                "run_date": "2026-12-23",
                "execute": True,
                "actions": [
                    {
                        "symbol": "DGLY",
                        "action": "trail_hod",
                        "order_id": "stop-3",
                        "new_stop": 5.44,
                        "highest_hod": 5.80,
                        "be_moved": True,
                        "executed": True,
                    }
                ],
            },
        )
        log_run.handle_event(
            self.db_path,
            "log-manage",
            {
                "run_date": "2026-12-23",
                "execute": True,
                "actions": [
                    {
                        "symbol": "DGLY",
                        "action": "exit_resistance",
                        "highest_hod": 6.18,
                        "executed": True,
                    }
                ],
            },
        )
        log_run.handle_event(
            self.db_path,
            "register-trade",
            {
                "run_date": "2026-12-23",
                "symbol": "ALTO",
                "entry_order_id": "entry-2",
                "client_order_id": "1hr_ALTO_20261223_094500",
                "qty": 50,
                "entry_price": 4.31,
                "initial_stop": 4.09,
            },
        )
        log_run.handle_event(
            self.db_path,
            "log-manage",
            {
                "run_date": "2026-12-23",
                "execute": True,
                "actions": [
                    {
                        "symbol": "ALTO",
                        "action": "cancel_stale_entry",
                        "executed": True,
                    }
                ],
            },
        )

        conn = sqlite3.connect(self.db_path)
        dgly = conn.execute(
            "SELECT current_stop, highest_hod, state, last_action FROM trades WHERE symbol='DGLY'"
        ).fetchone()
        alto = conn.execute(
            "SELECT state, last_action FROM trades WHERE symbol='ALTO'"
        ).fetchone()
        conn.close()
        self.assertEqual(dgly, (5.44, 6.18, "CLOSED", "exit_resistance"))
        self.assertEqual(alto, ("CANCELED", "cancel_stale_entry"))

    def test_corrupt_payload_b64_exits_zero_and_records_error(self):
        proc = subprocess.run(
            [
                sys.executable,
                _LOG_RUN_PATH,
                "log-ai",
                "--db",
                self.db_path,
                "--payload-b64",
                "not-valid-base64!!!",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        conn = sqlite3.connect(self.db_path)
        err_nodes = conn.execute(
            "SELECT status, error_detail FROM node_events WHERE status='error'"
        ).fetchall()
        conn.close()
        self.assertGreaterEqual(len(err_nodes), 1)

    def test_cross_date_register_trade_creates_fresh_row_preserving_prior_day(self):
        day_1 = "2026-12-23"
        day_2 = "2026-12-24"

        log_run.handle_event(
            self.db_path,
            "register-trade",
            {
                "run_date": day_1,
                "symbol": "DGLY",
                "entry_order_id": "entry-day1",
                "client_order_id": "1hr_DGLY_20261223_094500",
                "qty": 100,
                "entry_price": 5.16,
                "initial_stop": 4.89,
                "next_resistance": 6.20,
            },
        )
        log_run.handle_event(
            self.db_path,
            "register-trade",
            {
                "run_date": day_2,
                "symbol": "DGLY",
                "entry_order_id": "entry-day2",
                "client_order_id": "1hr_DGLY_20261224_094500",
                "qty": 150,
                "entry_price": 6.10,
                "initial_stop": 5.80,
                "next_resistance": 7.50,
            },
        )

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM trades WHERE symbol='DGLY' ORDER BY id ASC"
                ).fetchall()
            ]
        finally:
            conn.close()

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["run_date"], day_1)
        self.assertEqual(rows[0]["entry_order_id"], "entry-day1")
        self.assertEqual(rows[0]["client_order_id"], "1hr_DGLY_20261223_094500")
        self.assertEqual(rows[0]["qty"], 100)
        self.assertAlmostEqual(rows[0]["entry_price"], 5.16)
        self.assertEqual(rows[0]["state"], "OPEN")

        self.assertEqual(rows[1]["run_date"], day_2)
        self.assertEqual(rows[1]["entry_order_id"], "entry-day2")
        self.assertEqual(rows[1]["client_order_id"], "1hr_DGLY_20261224_094500")
        self.assertEqual(rows[1]["qty"], 150)
        self.assertAlmostEqual(rows[1]["entry_price"], 6.10)
        self.assertEqual(rows[1]["state"], "OPEN")

    def test_no_emojis_in_log_run_files(self):
        emoji_re = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
        for path in (_LOG_RUN_PATH, os.path.abspath(__file__)):
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as fh:
                    content = fh.read()
                self.assertIsNone(emoji_re.search(content), f"Emoji found in {path}")


if __name__ == "__main__":
    unittest.main()
