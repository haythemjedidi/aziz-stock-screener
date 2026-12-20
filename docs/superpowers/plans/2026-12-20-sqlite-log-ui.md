# SQLite Run Logging and HTML Filter UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build persistent SQLite logging (`runs`, `node_events`, `stock_picks`) and a Python stdlib HTML filter UI on port `5680` for the Andrew Aziz n8n screener, wired into the workflow and deployed live to `user-HP-PC`.

**Architecture:** A standalone Python CLI (`scripts/log_run.py`) records structured workflow checkpoints (via shell-safe base64 payloads) and `Error Trigger` failures into a shared `./logs/screener_logs.db` SQLite database (`WAL` mode). A lightweight `screener-ui` container (`n8n/ui/server.py`) serves an Option A server-rendered HTML UI with a top GET filter form (date range, ticker search/checkboxes, and type/status/bias/outcome checkboxes) above unified daily run cards linking `08:45 ET` and `09:35 ET` passes.

**Tech Stack:** Python 3.12 stdlib (`sqlite3`, `http.server`, `html`, `urllib.parse`, `json`, `base64`, `zoneinfo`), `unittest`, Docker Compose, n8n (`Execute Command`, `Error Trigger`).

**Spec:** [docs/superpowers/specs/2026-12-20-sqlite-log-ui-design.md](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/docs/superpowers/specs/2026-12-20-sqlite-log-ui-design.md)

## Global Constraints

- Writable mount `./logs:/workspace/logs:rw` on both `n8n` and `screener-ui` containers; `${SCREENER_PATH:-.}` remains `:ro` in n8n.
- SQLite database lives at `/workspace/logs/screener_logs.db` (`LOG_DB_PATH` env var override) with `PRAGMA journal_mode=WAL` and `timeout=10.0`.
- `screener-ui` uses Python 3 standard library only (`python:3.12-alpine`), listening on port `5680`, with `TZ=America/New_York`.
- Logging nodes must be non-fatal (`onError: continueRegularOutput`) so logging never blocks Telegram delivery or paper bracket orders.
- Keep `scripts/log_run.py` and `n8n/scripts/log_run.py` identical; keep `n8n/Aziz_Stock_Screener.json` and `n8n/aziz-screener-workflow.json` in structural parity (`REPLACE_WITH_*` credential placeholders in the template).
- Strictly no emojis in any code, HTML, commit messages, or documentation.

## Review Focus

- Empty or missing SQLite database when `screener-ui` starts before any workflow run -> `server.py` initializes the schema cleanly and renders an empty-state page without `OperationalError`.
- HTML/XSS injection in news headlines, AI notes, or error stack traces -> all dynamic values rendered through `html.escape(..., quote=True)`.
- Bypassed, empty, or unstructured `AI Catalyst Evaluator (Optional)` output -> `log-ai` / `parse_ai_decisions` falls back to `not_run` or neutral status without crashing.
- Concurrent reads by `screener-ui` while `n8n` writes via `log_run.py` -> `WAL` mode and `timeout=10.0` prevent `database is locked`.
- Shell special characters (`'`, `"`, `$()`, newlines) in headlines, AI outputs, or error stack traces passed through n8n `Execute Command` -> payloads encoded as base64 (`--payload-b64`) so shell interpolation cannot break.

---

### Task 1: SQLite Logger CLI (`scripts/log_run.py` and `n8n/scripts/log_run.py`)

**Files:**
- Create: `scripts/log_run.py`
- Create: `n8n/scripts/log_run.py`
- Test: `tests/test_log_run.py`

**Interfaces:**
- Produces:
  - `init_db(db_path: str) -> sqlite3.Connection`
  - `parse_ai_decisions(ai_text: str, tickers: list[str]) -> dict[str, tuple[str, str]]`
  - `handle_event(db_path: str, command: str, payload: dict) -> int` (returns `run_id`)
  - CLI entrypoint: `python3 scripts/log_run.py <log-premarket|log-ai|log-open|log-order|log-error> [--db PATH] [--payload-b64 B64 | --payload-file PATH]` (reads stdin JSON if neither flag is given)

- [ ] **Step 1: Write failing tests for schema, WAL mode, subcommands, AI parsing, and base64 special characters**

```python
import base64
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from scripts.log_run import handle_event, init_db, parse_ai_decisions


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
            [sys.executable, "scripts/log_run.py", "log-error", "--db", self.db_path, "--payload-b64", b64],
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests/test_log_run.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.log_run'`

- [ ] **Step 3: Implement `scripts/log_run.py` and copy to `n8n/scripts/log_run.py`**

Implement `init_db(db_path: str) -> sqlite3.Connection`, `parse_ai_decisions(ai_text: str, tickers: list[str]) -> dict[str, tuple[str, str]]`, `handle_event(db_path: str, command: str, payload: dict) -> int`, and `main()` in `scripts/log_run.py`:
- `init_db`: creates parent directory, opens SQLite with `timeout=10.0`, enables `PRAGMA journal_mode=WAL`, creates `runs`, `node_events`, `stock_picks` (with `notes` column) and indexes on `run_date`, `ticker`, `pass_type`, `status`.
- `parse_ai_decisions`: if `ai_text` is empty, returns `{t: ("not_run", "") for t in tickers}`. Otherwise splits on `Discarded` (case-insensitive) to classify tickers appearing in the kept section (`kept`) vs discarded section (`discarded`), extracting the matching line as `ai_note` (capped at 300 chars).
- `handle_event`:
  - Normalizes `run_date` to `America/New_York` `YYYY-MM-DD` if omitted.
  - `log-premarket`: inserts `runs` (`pass_type='08:45 ET'`, `status='error'` if `parse_error` else `'success'`), records `Run Pre-Market Scan`, `Parse Pre-Market Candidates`, `Has Pre-Market Candidates?` (`item_count = len(rows)`), and inserts every row (including `FILTERED OUT` + `Notes`) into `stock_picks`.
  - `log-ai`: finds latest `08:45 ET` `run_id` for `(run_date, execution_id)` (or creates one if absent), updates `ai_decision` and `ai_note` on matching `stock_picks`, and inserts `Save Watchlist`, `AI Catalyst Evaluator (Optional)`, and Telegram delivery (`Send Pre-Market Watchlist (Telegram)` or `Send No Pre-Market Watchlist (Telegram)`) `node_events`.
  - `log-open`: inserts `runs` (`pass_type='09:35 ET'`), records `Refresh Finalists (5m OR & ATR Check)`, `Evaluate 9:35 Setups`, `Actionable Setup Found?`, and inserts every `09:35 ET` row (including `FILTERED OUT` + `Notes`) into `stock_picks`.
  - `log-order`: finds latest `09:35 ET` `run_id`, parses `Order ID: <id>` via regex when present, updates `order_action`/`order_id`/`order_detail` on the target ticker in `stock_picks`, and records `Execute Paper Bracket Order` + Telegram delivery (`Send 9:35 Setup & Execution (Telegram)` or `Send No Actionable Setup Found`) `node_events`.
  - `log-error`: inserts `runs` (`pass_type='error'`, `status='error'`) and records the failing `node_name` + `error_message` in `node_events`.
- Copy `scripts/log_run.py` to `n8n/scripts/log_run.py` (`cp scripts/log_run.py n8n/scripts/log_run.py`).

- [ ] **Step 4: Run tests and parity check**

Run: `python3 -m unittest tests/test_log_run.py -v && diff -u scripts/log_run.py n8n/scripts/log_run.py`
Expected: PASS (all tests green, empty diff)

- [ ] **Step 5: Commit**

```bash
git add scripts/log_run.py n8n/scripts/log_run.py tests/test_log_run.py
git commit -m "Add SQLite workflow logger CLI and unit tests"
```

---

### Task 2: Lightweight HTML Filter UI (`n8n/ui/server.py`)

**Files:**
- Create: `n8n/ui/server.py`
- Test: `tests/test_log_ui.py`

**Interfaces:**
- Consumes: SQLite schema from `scripts/log_run.py` (`runs`, `node_events`, `stock_picks`)
- Produces:
  - `parse_filters(query_string: str) -> dict`
  - `query_dashboard(conn: sqlite3.Connection, filters: dict) -> dict`
  - `render_page(data: dict, filters: dict) -> str`
  - `create_app_handler(db_path: str)` and `main()` serving on `0.0.0.0:5680` (env `PORT`, `LOG_DB_PATH`)

- [ ] **Step 1: Write failing tests for empty DB, query filtering by type/stock/date, and HTML escaping**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests/test_log_ui.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'n8n.ui'`

- [ ] **Step 3: Implement `n8n/ui/server.py` (with `n8n/ui/__init__.py` empty if needed for unittest import)**

Implement Option A UI in `n8n/ui/server.py`:
- On server start and per-request, ensure SQLite schema exists (if `LOG_DB_PATH` is empty/missing, initialize schema identically so `screener-ui` never crashes before the first workflow run; keep `server.py` standalone with zero imports from `scripts/` so `/app/server.py` runs inside `python:3.12-alpine` with only `./ui:/app:ro` mounted!).
- `parse_filters(query_string)`: extracts `date_from`, `date_to`, `stock_q`, `stocks` (`stock` multi-checkboxes), `pass_types` (`pass_type`: `08:45 ET`, `09:35 ET`, `error`), `statuses` (`status`: `success`, `error`, `skipped`), `biases` (`bias`: `LONG (Buy)`, `SHORT`, `EXTREME REVERSAL SHORT`, `WATCH / WAIT`, `FILTERED OUT`), and `outcomes` (`outcome`: `ai_kept`, `ordered`).
- `query_dashboard(conn, filters)`: fetches distinct available tickers for the checkbox bar, filters `runs` / `node_events` / `stock_picks` using parameterized SQL queries, and groups results by `run_date` descending into unified daily cards (`runs`, `nodes`, `picks`, `order_count`, `pass_statuses`).
- `render_page(data, filters)`: renders clean, dependency-free HTML/CSS (`Option A` layout: top GET filter form with date inputs, ticker search + checkboxes, type/status/bias/outcome checkboxes, Apply + Reset links, followed by one card per `run_date` containing the node status strip/table and picked-stocks table). All dynamic strings pass through `html.escape(..., quote=True)`. No emojis anywhere.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m unittest tests/test_log_ui.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add n8n/ui/ tests/test_log_ui.py
git commit -m "Add lightweight SQLite log HTML UI server and tests"
```

---

### Task 3: Docker Compose, `.gitignore`, and n8n Workflows

**Files:**
- Modify: `.gitignore:1-25`
- Modify: `n8n/docker-compose.yml:1-54`
- Modify: `n8n/Aziz_Stock_Screener.json`
- Modify: `n8n/aziz-screener-workflow.json`
- Test: `tests/test_workflows.py`

**Interfaces:**
- Consumes: `scripts/log_run.py` CLI (`--payload-b64`), `n8n/ui/server.py`
- Produces: Complete `docker-compose.yml` stack (`n8n`, `aziz-searxng`, `screener-ui`) and updated n8n workflow JSONs with `--all`, `openSummary` filtering, non-fatal logging checkpoints, and `Error Trigger`

- [ ] **Step 1: Write failing workflow validation test (`tests/test_workflows.py`)**

Assert for both `n8n/Aziz_Stock_Screener.json` and `n8n/aziz-screener-workflow.json`:
- Valid JSON, `settings.timezone == "America/New_York"`, `settings.errorWorkflow == wf["id"]` (or placeholder in template if applicable — actually set `settings.errorWorkflow` to `wf["id"]` in `Aziz_Stock_Screener.json` and `REPLACE_WITH_WORKFLOW_ID` or `wf["id"]` in `aziz-screener-workflow.json`).
- `Run Pre-Market Scan` and `Refresh Finalists (5m OR & ATR Check)` commands include `--all`.
- `Evaluate 9:35 Setups` `jsCode` excludes `Bias === 'FILTERED OUT'` from `openSummary`.
- Nodes include `Error Trigger`, `Log Workflow Error`, `Log Pre-Market`, `Log AI & Pre-Market Telegram`, `Log 9:35 Refresh`, `Log 9:35 Order & Telegram`, each logging `Execute Command` node has `onError: "continueRegularOutput"` and calls `log_run.py ... --payload-b64`.
- All 4 Telegram nodes use `={{ $env.TELEGRAM_CHAT_ID }}` without trailing spaces.

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests/test_workflows.py -v`
Expected: FAIL on missing `--all`, missing logging nodes, and missing `Error Trigger`

- [ ] **Step 3: Update `.gitignore`, `n8n/docker-compose.yml`, `n8n/Aziz_Stock_Screener.json`, and `n8n/aziz-screener-workflow.json`**

1. `.gitignore`: add `.superpowers/` and `n8n/logs/`.
2. `n8n/docker-compose.yml`: add `- ./logs:/workspace/logs:rw` to `n8n.volumes` and add `screener-ui` service (`python:3.12-alpine`, `container_name: aziz-screener-ui`, `ports: ["5680:5680"]`, `volumes: ["./ui:/app:ro", "./logs:/workspace/logs:rw"]`, `environment: ["TZ=America/New_York", "LOG_DB_PATH=/workspace/logs/screener_logs.db"]`, `command: ["python3", "/app/server.py"]`, `restart: unless-stopped`).
3. `n8n/Aziz_Stock_Screener.json`:
   - Add `--all` to `Run Pre-Market Scan` and `Refresh Finalists (5m OR & ATR Check)`.
   - Update `Parse Pre-Market Candidates` to pass `allRowsJson: JSON.stringify(rows)` alongside `candidatesJson` (and `parseError` flag) so `Log Pre-Market` logs all rows including `FILTERED OUT` + `Notes`.
   - Update `Evaluate 9:35 Setups` so `openSummary` formats only `rows.filter(r => r.Bias !== 'FILTERED OUT')` while passing `allRowsJson: JSON.stringify(rows)` to `Log 9:35 Refresh`.
   - Insert non-fatal (`"onError": "continueRegularOutput"`) `Execute Command` nodes (`Log Pre-Market`, `Log AI & Pre-Market Telegram`, `Log 9:35 Refresh`, `Log 9:35 Order & Telegram`) with commands starting with `=` (`"=python3 /workspace/aziz-stock-screener/scripts/log_run.py ... --payload-b64 {{ Buffer.from(JSON.stringify(...)).toString('base64') }}"`).
   - Wire both Telegram branches (`Send Pre-Market Watchlist (Telegram)` + `Send No Pre-Market Watchlist (Telegram)` -> `Log AI & Pre-Market Telegram`, and `Send 9:35 Setup & Execution (Telegram)` + `Send No Actionable Setup Found` -> `Log 9:35 Order & Telegram`) so `AI` / `Order` / `Telegram` outcomes are always recorded regardless of `true`/`false` branch.
   - Add `Error Trigger` (`n8n-nodes-base.errorTrigger`) -> `Log Workflow Error` (`Execute Command` with `onError: "continueRegularOutput"`) and set `settings.errorWorkflow` to `"wKQ1ug4NzhzdV9Yj"` in `Aziz_Stock_Screener.json`.
4. `n8n/aziz-screener-workflow.json`: bring into structural parity with `n8n/Aziz_Stock_Screener.json` using `REPLACE_WITH_*` credential IDs and `http://searxng:8080`.

- [ ] **Step 4: Run full local test suite**

Run: `python3 -m unittest discover -s tests -v`
Expected: PASS (all tests in `test_log_run.py`, `test_log_ui.py`, `test_workflows.py`)

- [ ] **Step 5: Commit**

```bash
git add .gitignore n8n/docker-compose.yml n8n/Aziz_Stock_Screener.json n8n/aziz-screener-workflow.json tests/test_workflows.py
git commit -m "Wire SQLite logging and screener-ui service into Docker and n8n workflows"
```

---

### Task 4: Live Deployment & Verification on `user-HP-PC`

**Files:**
- Remote host `user-HP-PC` (`100.123.182.63`): `~/Desktop/n8n/docker-compose.yml`, `~/Desktop/n8n/scripts/`, `~/Desktop/n8n/ui/`, `~/Desktop/n8n/logs/`, and n8n workflow `u0tVN2Yu1Ifjf47F`
- Update `n8n/README.md` if needed for port `5680`

- [ ] **Step 1: Sync updated files to `user-HP-PC:~/Desktop/n8n/`**

Copy `n8n/docker-compose.yml`, `n8n/scripts/*`, and `n8n/ui/` to `user@100.123.182.63:~/Desktop/n8n/` and ensure `~/Desktop/n8n/logs` exists.

- [ ] **Step 2: Start/rebuild Docker stack on `user-HP-PC`**

Run on `user-HP-PC`: `cd ~/Desktop/n8n && docker compose up -d --build`
Expected: `n8n`, `aziz-searxng`, and `aziz-screener-ui` are all `Up`, and `curl -s -I http://user-hp-pc:5680` returns `200 OK`.

- [ ] **Step 3: Patch and re-publish live workflow `u0tVN2Yu1Ifjf47F` in n8n**

Export `u0tVN2Yu1Ifjf47F`, apply the exact node/connection updates from Task 3 while preserving `u0tVN2Yu1Ifjf47F`'s live credential IDs and setting `settings.errorWorkflow = "u0tVN2Yu1Ifjf47F"`, import via `n8n import:workflow`, re-publish via `n8n publish:workflow --id=u0tVN2Yu1Ifjf47F`, and `docker restart n8n`.
Verify via `n8n export:workflow --id=u0tVN2Yu1Ifjf47F` that `active: true`, `settings.timezone == "America/New_York"`, and `settings.errorWorkflow == "u0tVN2Yu1Ifjf47F"`.

- [ ] **Step 4: End-to-end live smoke test on `user-HP-PC`**

Run a non-destructive verification inside `n8n` container (`scan_gappers.py AAPL MCHP --all --json` piped into `log_run.py` or a test run cleaned up afterward, or run the `08:45 ET` scan -> `log_run.py`), verify `screener_logs.db` populates inside `~/Desktop/n8n/logs/`, and verify `http://user-hp-pc:5680/?pass_type=08%3A45+ET&stock=MCHP` returns `200 OK` with filtered HTML results.

- [ ] **Step 5: Final docs update (if needed) and push**

Update `n8n/README.md` with the port `5680` log UI instructions, re-run `python3 -m unittest discover -s tests -v`, commit, and push to `origin/main`.
