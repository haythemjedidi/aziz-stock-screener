import base64
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from n8n.aziz.scripts.log_run import handle_event, init_db, parse_ai_decisions


class TestLogRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "screener_logs.db")

    def tearDown(self):
        self.tmp.cleanup()

    def test_wal_mode_and_schema_initialized(self):
        conn = init_db(self.db_path)
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        conn.close()
        self.assertEqual(mode.lower(), "wal")
        self.assertTrue({"runs", "node_events", "stock_picks"}.issubset(tables))

    def test_log_premarket_stores_filtered_out_and_notes(self):
        payload = {
            "run_date": "2026-12-19",
            "execution_id": "66",
            "rows": [
                {
                    "Ticker": "MCHP",
                    "Track": "Day 2-3 Cont.",
                    "Price": 64.53,
                    "Gap %": 1.4,
                    "3D Move %": 13.73,
                    "PM Vol": 0,
                    "ATR": 3.21,
                    "VWAP": 64.5,
                    "vs VWAP": "ABOVE",
                    "5m OR": "Pre-Open",
                    "Bias": "LONG (Buy)",
                    "VWAP Stop (Risk/sh)": "$64.45 ($0.10)",
                    "Size": "6,198 sh",
                    "2:1 / 3:1 Targets": "$64.73 / $64.83",
                    "72h Catalyst Headlines": "Wells Fargo PT update",
                    "Notes": "In Play",
                },
                {
                    "Ticker": "XYZ",
                    "Track": "None",
                    "Price": 12.0,
                    "Gap %": 0.5,
                    "3D Move %": 2.0,
                    "PM Vol": 1000,
                    "ATR": 0.3,
                    "VWAP": 11.9,
                    "vs VWAP": "ABOVE",
                    "5m OR": "Pre-Open",
                    "Bias": "FILTERED OUT",
                    "VWAP Stop (Risk/sh)": "-",
                    "Size": "-",
                    "2:1 / 3:1 Targets": "-",
                    "72h Catalyst Headlines": "No 72h Alpaca headline",
                    "Notes": "ATR $0.30 < $0.50",
                },
            ],
            "has_candidates": True,
            "summary": "Pre-Market Stocks in Play (1)",
        }
        run_id = handle_event(self.db_path, "log-premarket", payload)
        conn = sqlite3.connect(self.db_path)
        picks = conn.execute(
            "SELECT ticker, bias, notes FROM stock_picks WHERE run_id=? ORDER BY ticker",
            (run_id,),
        ).fetchall()
        nodes = conn.execute(
            "SELECT node_name, status FROM node_events WHERE run_id=?", (run_id,)
        ).fetchall()
        conn.close()
        self.assertEqual(
            picks,
            [("MCHP", "LONG (Buy)", "In Play"), ("XYZ", "FILTERED OUT", "ATR $0.30 < $0.50")],
        )
        self.assertTrue(any(n[0] == "Run Pre-Market Scan" and n[1] == "success" for n in nodes))

    def test_log_ai_handles_empty_or_unstructured_text(self):
        handle_event(
            self.db_path,
            "log-premarket",
            {
                "run_date": "2026-12-19",
                "execution_id": "66",
                "rows": [{"Ticker": "BB", "Bias": "WATCH / WAIT", "Notes": "In Play"}],
                "has_candidates": True,
            },
        )
        decisions = parse_ai_decisions("", ["BB"])
        self.assertEqual(decisions["BB"][0], "not_run")
        handle_event(
            self.db_path,
            "log-ai",
            {
                "run_date": "2026-12-19",
                "execution_id": "66",
                "ai_output": "1) BB - strong Q3 earnings\nDiscarded:\nMCHP - sector drift",
                "telegram_status": "success",
            },
        )
        conn = sqlite3.connect(self.db_path)
        row = conn.execute(
            "SELECT ai_decision FROM stock_picks WHERE run_date='2026-12-19' AND ticker='BB'"
        ).fetchone()
        conn.close()
        self.assertEqual(row[0], "kept")

    def test_log_open_order_and_error_with_special_chars_b64(self):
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
                "order_detail": "PAPER ORDER SUBMITTED! Order ID: abc-123 | Status: accepted",
                "telegram_status": "success",
            },
        )
        err_payload = {
            "run_date": "2026-12-20",
            "execution_id": "70",
            "node_name": "Execute Paper Bracket Order",
            "error_message": "Error: 'quote' $(danger) \nLine 2",
        }
        b64 = base64.b64encode(json.dumps(err_payload).encode()).decode()
        proc = subprocess.run(
            [sys.executable, "n8n/aziz/scripts/log_run.py", "log-error", "--db", self.db_path, "--payload-b64", b64],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.returncode, 0)
        conn = sqlite3.connect(self.db_path)
        order_row = conn.execute(
            "SELECT order_action, order_id FROM stock_picks WHERE ticker='MCHP' AND pass_type='09:35 ET'"
        ).fetchone()
        err_row = conn.execute(
            "SELECT node_name, error_detail FROM node_events WHERE run_date='2026-12-20' AND status='error'"
        ).fetchone()
        conn.close()
        self.assertEqual(order_row, ("submitted", "abc-123"))
        self.assertEqual(err_row, ("Execute Paper Bracket Order", "Error: 'quote' $(danger) \nLine 2"))

    def test_order_fallback_is_not_submitted_when_detail_empty(self):
        handle_event(
            self.db_path,
            "log-open",
            {
                "run_date": "2026-12-19",
                "execution_id": "68",
                "rows": [{"Ticker": "MCHP", "Bias": "LONG (Buy)", "Notes": "In Play"}],
                "has_actionable": True,
            },
        )
        handle_event(
            self.db_path,
            "log-order",
            {
                "run_date": "2026-12-19",
                "execution_id": "68",
                "ticker": "MCHP",
                "order_detail": "",
            },
        )
        conn = sqlite3.connect(self.db_path)
        action = conn.execute(
            "SELECT order_action FROM stock_picks WHERE ticker='MCHP' AND pass_type='09:35 ET'"
        ).fetchone()[0]
        conn.close()
        self.assertNotEqual(action, "submitted")
        self.assertEqual(action, "error")

    def test_parse_ai_markdown_discarded_and_zero_match_fallback(self):
        decisions_md = parse_ai_decisions(
            "### Top Picks\n1) **BB** - earnings\n### **Discarded:**\n* **MCHP** - drift",
            ["BB", "MCHP"],
        )
        self.assertEqual(decisions_md["BB"][0], "kept")
        self.assertEqual(decisions_md["MCHP"][0], "discarded")

        decisions_unparsed = parse_ai_decisions(
            "I could not complete the analysis right now.",
            ["BB", "MCHP"],
        )
        self.assertEqual(decisions_unparsed["BB"][0], "not_run")
        self.assertEqual(decisions_unparsed["MCHP"][0], "not_run")

    def test_parse_ai_single_line_discarded_header_retained(self):
        all_disc = parse_ai_decisions(
            "No clean setups today.\n**Discarded:** NVDA, AMD, ON",
            ["NVDA", "AMD", "ON"],
        )
        for sym in ("NVDA", "AMD", "ON"):
            self.assertEqual(all_disc[sym][0], "discarded")
            self.assertIn("Discarded:", all_disc[sym][1])

        mixed = parse_ai_decisions(
            "1) NVDA - earnings\n**Discarded:** AMD, ON",
            ["NVDA", "AMD", "ON"],
        )
        self.assertEqual(mixed["NVDA"][0], "kept")
        self.assertEqual(mixed["AMD"], ("discarded", "**Discarded:** AMD, ON"))
        self.assertEqual(mixed["ON"], ("discarded", "**Discarded:** AMD, ON"))

    def test_mismatched_execution_id_does_not_overwrite_earlier_run(self):
        run1 = handle_event(
            self.db_path,
            "log-premarket",
            {
                "run_date": "2026-12-19",
                "execution_id": "66",
                "rows": [{"Ticker": "BB", "Bias": "WATCH / WAIT", "Notes": "In Play"}],
                "has_candidates": True,
            },
        )
        run2 = handle_event(
            self.db_path,
            "log-ai",
            {
                "run_date": "2026-12-19",
                "execution_id": "99",
                "ai_output": "1) BB - kept",
                "telegram_status": "success",
            },
        )
        self.assertNotEqual(run1, run2)
        conn = sqlite3.connect(self.db_path)
        dec1 = conn.execute(
            "SELECT ai_decision FROM stock_picks WHERE run_id=?", (run1,)
        ).fetchone()[0]
        conn.close()
        self.assertIsNone(dec1)

    def test_rows_file_cli_option(self):
        rows_file = os.path.join(self.tmp.name, "rows.json")
        with open(rows_file, "w", encoding="utf-8") as fh:
            json.dump([{"Ticker": "NVDA", "Bias": "LONG (Buy)", "Notes": "In Play"}], fh)
        b64 = base64.b64encode(
            json.dumps({"run_date": "2026-12-20", "execution_id": "80", "has_candidates": True}).encode()
        ).decode()
        proc = subprocess.run(
            [
                sys.executable,
                "n8n/aziz/scripts/log_run.py",
                "log-premarket",
                "--db",
                self.db_path,
                "--payload-b64",
                b64,
                "--rows-file",
                rows_file,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.returncode, 0)
        conn = sqlite3.connect(self.db_path)
        row = conn.execute(
            "SELECT ticker, bias FROM stock_picks WHERE run_date='2026-12-20'"
        ).fetchone()
        conn.close()
        self.assertEqual(row, ("NVDA", "LONG (Buy)"))

    def test_log_order_batch_and_log_eod_store_orb_and_close_events(self):
        handle_event(
            self.db_path,
            "log-open",
            {
                "run_date": "2026-11-10",
                "execution_id": "200",
                "rows": [
                    {"Ticker": "AAPL", "Bias": "LONG", "Notes": "Rank #1"},
                    {"Ticker": "BEAR", "Bias": "SKIP (Short Disabled)", "Notes": "bearish skipped"},
                ],
                "has_actionable": True,
            },
        )
        handle_event(
            self.db_path,
            "log-order",
            {
                "run_date": "2026-11-10",
                "execution_id": "200",
                "orders": [
                    {
                        "ticker": "AAPL",
                        "order_action": "submitted",
                        "order_id": "oto-aapl",
                        "order_detail": "PAPER OTO SUBMITTED",
                    },
                    {
                        "ticker": "BEAR",
                        "order_action": "skipped",
                        "order_detail": "SKIP (Short Disabled)",
                    },
                ],
                "summary": "Submitted 1 OTO order, skipped 1",
            },
        )
        eod_run_id = handle_event(
            self.db_path,
            "log-eod",
            {
                "run_date": "2026-11-10",
                "execution_id": "201",
                "mode": "executed",
                "cancelled_orders": ["MSFT"],
                "closed_positions": [
                    {
                        "symbol": "AAPL",
                        "qty": 25.0,
                        "side": "long",
                        "avg_entry": 101.20,
                        "exit_price": 103.20,
                        "pnl": 50.0,
                        "order_id": "close-aapl",
                    }
                ],
                "total_pnl": 50.0,
                "summary": "EoD closed 1 position | P&L: +$50.00",
            },
        )
        conn = sqlite3.connect(self.db_path)
        open_orders = conn.execute(
            "SELECT ticker, order_action, order_id FROM stock_picks WHERE run_date='2026-11-10' AND pass_type='09:35 ET' ORDER BY ticker"
        ).fetchall()
        eod_run = conn.execute("SELECT pass_type, status, summary FROM runs WHERE id=?", (eod_run_id,)).fetchone()
        eod_pick = conn.execute(
            "SELECT ticker, order_action, order_id FROM stock_picks WHERE run_id=?", (eod_run_id,)
        ).fetchone()
        conn.close()
        self.assertEqual(
            open_orders,
            [("AAPL", "submitted", "oto-aapl"), ("BEAR", "skipped", None)],
        )
        self.assertEqual(eod_run[0], "15:59 ET")
        self.assertEqual(eod_run[1], "success")
        self.assertEqual(eod_pick, ("AAPL", "closed", "close-aapl"))
