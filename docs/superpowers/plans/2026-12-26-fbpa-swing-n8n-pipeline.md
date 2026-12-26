# FBPA Swing n8n Pipeline, SQLite Logger, and HTML UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the two-pass self-hosted n8n live paper-trading pipeline (`16:05 ET` evaluation + `09:31 ET` execution), SQLite WAL logger, and filterable HTML dashboard (port `5682`) for `n8n/fbpa-swing/` defaulting to `--mode fbpa` and `--stop-loss-pct 15.0`.

**Architecture:** Python owns all FBPA evaluation, Alpaca Paper (`paper=True`) execution, native GTC stop management, and SQLite state in `/workspace/logs/fbpa-swing/fbpa_logs.db` across three scripts (`log_run.py`, `evaluate_daily.py`, `execute_orders.py`), reusing [universe.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/fbpa-swing/scripts/universe.py), [fbpa_engine.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/fbpa-swing/scripts/fbpa_engine.py), and bar/news/ranking/ATR helpers from [backtest.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/fbpa-swing/scripts/backtest.py). `FBPA_Swing.json` orchestrates the two daily cron schedules, Telegram summaries, and `Error Trigger`, while `ui/server.py` serves a stdlib HTML dashboard in [n8n/docker-compose.yml](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/docker-compose.yml).

**Tech Stack:** Python 3.12 stdlib (`sqlite3`, `http.server`, `argparse`, `json`, `unittest`), `alpaca-py`, `pandas`, n8n workflow JSON, Docker Compose (`python:3.12-alpine`).

**Spec:** [2026-12-26-fbpa-swing-n8n-pipeline-design.md](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/docs/superpowers/specs/2026-12-26-fbpa-swing-n8n-pipeline-design.md)

## Global Constraints

- **No Emojis:** Zero emojis anywhere in Python code, HTML, SQLite text, Telegram templates, n8n workflow JSON, or documentation.
- **Paper Trading Lock:** `TradingClient(..., paper=True)` is strictly enforced in all live scripts; `execute_orders.py` defaults to `--dry-run` on CLI while `FBPA_Swing.json` passes `--execute`.
- **Strategy Isolation:** Every Alpaca order uses `CLIENT_ORDER_PREFIX = "fbpa_"` on `client_order_id`; FBPA never mutates, closes, or counts non-`fbpa_` Alpaca positions (`aziz` / `1hr_`) toward FBPA's `max_positions`.
- **Container Dependencies:** Must run inside [n8n.Dockerfile](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/n8n.Dockerfile) (Python 3, `alpaca-py`, `pandas`, `tabulate`) without requiring `torch` or `transformers` for `--mode fbpa` or `--mode no-news`; `ui/server.py` must use Python 3.12 stdlib only (`python:3.12-alpine`).
- **Notebook Integrity:** Do not break `n8n/fbpa-swing/scripts/build_colab_notebook.py --check` (`universe.py`, `fbpa_engine.py`, and `backtest.py` remain cleanly importable and bundled).
- **Mode & Stop Defaults:** `evaluate_daily.py` accepts `--mode` in `{"fbpa", "no-news", "finbert"}` (rejecting `rules-only`), defaults to `--mode fbpa`, `--check spus`, `--feed iex`, `--stop-loss-pct 15.0`, and uses 100% of live Alpaca Paper equity unless `--equity` is provided (`--no-compound` requires `--equity > 0`).

## Review Focus

1. **Intraday GTC stop fill reconciliation (Task 2):** An `OPEN` SQLite position whose native `fbpa_` GTC stop order filled on Alpaca before 16:05 ET must be marked `CLOSED` with `exit_reason="stop_loss"`, freeing its slot and preventing re-evaluation or duplicate sell orders.
2. **External Alpaca position isolation (Task 2):** A symbol held on Alpaca without an `OPEN` FBPA SQLite position (e.g. owned by `aziz` or `1hr_`) must be excluded from `rank_daily_candidates()` and never sold or counted toward FBPA `max_positions`.
3. **Stale pending order expiry across missed opens (Task 3):** Any `PENDING` order whose `target_exec_date != today_et` must be marked `EXPIRED` and skipped on execution unless `--force` is explicitly supplied.
4. **Open stop cancellation prior to `Sell` / `TopUp` (Task 3):** When an `OPEN` position has an active `stop_order_id`, `execute_orders.py` must cancel that GTC stop order on Alpaca before submitting a `MarketOrderRequest(SELL)` or replacing the unified `TopUp` GTC stop.
5. **Monotonic trailing-stop safety bounds (Task 3):** On `Hold` days with `trailing_stop=1`, `execute_orders.py` must only call `replace_order_by_id` when `new_stop > current_stop + 0.01` and `new_stop < live_px - 0.01`.

---

### Task 1: SQLite WAL Schema & Logger (`scripts/log_run.py`)

**Files:**
- Create: `n8n/fbpa-swing/scripts/log_run.py`
- Test: `tests/fbpa_swing/test_log_run.py`

**Interfaces:**
- Consumes: Python 3.12 stdlib (`sqlite3`, `argparse`, `base64`, `json`).
- Produces:
  - `DEFAULT_DB_PATH = "/workspace/logs/fbpa-swing/fbpa_logs.db"`, `CLIENT_ORDER_PREFIX = "fbpa_"`
  - `PASS_EVAL = "eval_1605"`, `PASS_EXEC = "exec_0931"`, `PASS_ERROR = "error"`
  - `init_db(db_path: str) -> sqlite3.Connection`
  - `handle_event(db_path: str, command: str, payload: dict) -> int`
  - `upsert_position_open(conn: sqlite3.Connection, ...) -> int` / `close_position(conn: sqlite3.Connection, ...) -> None` / `fetch_open_positions(conn: sqlite3.Connection) -> list[sqlite3.Row]`
  - `insert_pending_order(conn: sqlite3.Connection, ...) -> int` / `expire_stale_orders(conn: sqlite3.Connection, current_date: str, strict: bool = True) -> int`
  - CLI subcommands: `log-eval`, `log-exec`, `log-error` with `--db`, `--payload-b64`, `--payload-file`, `--rows-file`.

- [ ] **Step 1: Write the failing test in `tests/fbpa_swing/test_log_run.py`**

```python
class TestFbpaLogRun(unittest.TestCase):
    def test_init_db_creates_wal_and_five_tables(self):
        # verify tables: runs, node_events, evaluations, positions, orders
        # verify positions has stop_loss_pct, stop_atr_mult, trailing_stop, last_card_json
        # verify orders has target_exec_date, stop_order_id, client_order_id

    def test_log_eval_exec_and_error_roundtrip(self):
        # handle_event(db, "log-eval", {...}) -> inserts run(eval_1605), node_events, evaluations
        # handle_event(db, "log-exec", {...}) -> inserts run(exec_0931), node_events
        # handle_event(db, "log-error", {...}) -> inserts run(error), node_event(status="error")

    def test_expire_stale_orders_strict_vs_non_strict(self):
        # pending order target_exec_date="2026-12-28" expired when today="2026-12-29"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -W error -m unittest tests.fbpa_swing.test_log_run -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'scripts.log_run'`)

- [ ] **Step 3: Implement `n8n/fbpa-swing/scripts/log_run.py`**

Implement `init_db`, WAL pragmas, schema creation for `runs`, `node_events`, `evaluations`, `positions`, and `orders` (matching all columns in the spec), `handle_event` for `log-eval` / `log-exec` / `log-error`, shared position/order SQLite helpers (`fetch_open_positions`, `insert_pending_order`, `expire_stale_orders`, `upsert_position_open`, `close_position`), and CLI `main()`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -W error -m unittest tests.fbpa_swing.test_log_run -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add n8n/fbpa-swing/scripts/log_run.py tests/fbpa_swing/test_log_run.py
git commit -m "feat(fbpa): add SQLite WAL schema and run logger"
```

---

### Task 2: Pass 1 Daily Evaluator (`scripts/evaluate_daily.py`)

**Files:**
- Create: `n8n/fbpa-swing/scripts/evaluate_daily.py`
- Modify (only if helper refactor needed, or import directly): `n8n/fbpa-swing/scripts/backtest.py`
- Test: `tests/fbpa_swing/test_evaluate_daily.py`

**Interfaces:**
- Consumes:
  - `scripts.universe.resolve_universe`
  - `scripts.fbpa_engine`: `PolicyConfig`, `DecisionCard`, `build_causal_snapshot`, `evaluate_snapshot`, `load_finbert_scorer`
  - `scripts.backtest`: `_fetch_all_bars`, `_fetch_all_news`, `_slice_news_window`, `_filter_fresh_news`, `rank_daily_candidates`, `_compute_prior_atr_lookup`, `_normalize_bar_frame`, `_BAR_COLUMNS`, `_classify_exit_reason`, `_ATR_PERIOD`
  - `scripts.log_run`: `init_db`, `fetch_open_positions`, `close_position`, `insert_pending_order`, `expire_stale_orders`, `CLIENT_ORDER_PREFIX` (`"fbpa_"`)
- Produces:
  - `run_daily_evaluation(...) -> dict[str, Any]`
  - CLI `evaluate_daily.py` returning JSON summary (`skipped`, `run_date`, `target_exec_date`, `mode`, `universe_count`, `held_count`, `candidates_evaluated`, `pending_orders`, `rows`, `summary`, `telegram_text`) and writing `evaluations` + `PENDING` `orders` to `fbpa_logs.db`.

- [ ] **Step 1: Write the failing tests in `tests/fbpa_swing/test_evaluate_daily.py`**

```python
class TestEvaluateDaily(unittest.TestCase):
    def test_rejects_rules_only_and_no_compound_without_equity(self):
        # validate_args rejects mode="rules-only" and no_compound=True when equity is None

    def test_market_closed_skips_cleanly_without_llm_calls(self):
        # mocked calendar shows eval_date not a trading day -> skipped=True, llm_caller not called

    def test_reconciles_intraday_gtc_stop_fill_and_isolates_external_positions(self):
        # Review Focus #1 & #2:
        # SQLite has OPEN position AAPL with stop_order_id="stop-1"; Alpaca get_all_positions returns only NVDA (external).
        # Alpaca get_orders shows stop-1 filled at 95.0 -> AAPL marked CLOSED exit_reason="stop_loss",
        # NVDA excluded from rank_daily_candidates and not counted toward FBPA max_positions.

    def test_evaluates_held_first_then_ranked_candidates_and_queues_pending_orders(self):
        # Held position emits Sell -> frees slot; top candidate emits Buy with stop_loss_pct=15.0;
        # target_exec_date resolved via calendar; TopUp keeps entry_date and days_held anchored;
        # 100% live Alpaca equity used when --equity omitted.
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -W error -m unittest tests.fbpa_swing.test_evaluate_daily -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'scripts.evaluate_daily'`)

- [ ] **Step 3: Implement `n8n/fbpa-swing/scripts/evaluate_daily.py`**

Implement `build_arg_parser()`, `validate_args()`, Alpaca calendar check (`GetCalendarRequest` for `eval_date` and `target_exec_date`), `reconcile_positions()` (syncing `fbpa_` intraday stop fills to `CLOSED`), `expire_stale_orders()`, bar/news fetch + `peak_close` / `days_held` updates via SPY bar count, held-first + fresh-news ranked candidate evaluation (`fbpa` / `no-news` / `finbert`), `PENDING` order queueing, and `--json` stdout formatting with zero emojis.

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -W error -m unittest tests.fbpa_swing.test_evaluate_daily -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add n8n/fbpa-swing/scripts/evaluate_daily.py tests/fbpa_swing/test_evaluate_daily.py
git commit -m "feat(fbpa): add 16:05 ET daily evaluator and reconciler"
```

---

### Task 3: Pass 2 Open Order & GTC Stop Executor (`scripts/execute_orders.py`)

**Files:**
- Create: `n8n/fbpa-swing/scripts/execute_orders.py`
- Test: `tests/fbpa_swing/test_execute_orders.py`

**Interfaces:**
- Consumes:
  - `scripts.backtest._compute_stop_price`
  - `scripts.log_run`: `init_db`, `fetch_open_positions`, `upsert_position_open`, `close_position`, `expire_stale_orders`
  - `alpaca.trading.requests`: `MarketOrderRequest`, `StopOrderRequest`, `ReplaceOrderRequest`, `GetOrdersRequest`
- Produces:
  - `execute_pending_orders(...) -> dict[str, Any]`
  - `get_effective_buying_power(acct) -> float` (`min(effective_buying_power, non_marginable_buying_power)` with `cash` fallback)
  - CLI `execute_orders.py` (`--feed`, `--fee-bps`, `--fill-timeout-sec`, `--execute`, `--force`, `--db`, `--json`), strictly `paper=True`, defaulting to `--dry-run`.

- [ ] **Step 1: Write the failing tests in `tests/fbpa_swing/test_execute_orders.py`**

```python
class TestExecuteOrders(unittest.TestCase):
    def test_expires_stale_pending_orders_without_force(self):
        # Review Focus #3: PENDING order target_exec_date="2026-12-28" on today="2026-12-29"
        # marked EXPIRED and no Alpaca orders submitted.

    def test_dry_run_previews_without_submitting_orders(self):
        # execute=False -> order status DRY_RUN, submit_order never called, position remains unchanged.

    def test_sells_cancel_gtc_stop_first_and_buys_clamp_and_attach_gtc_stop(self):
        # Review Focus #4:
        # Pending Sell on AAPL cancels stop_order_id before MarketOrderRequest(SELL) and marks CLOSED.
        # Pending Buy on MSFT clamps qty to 1x min(effective_bp, non_marginable_bp) and submits StopOrderRequest(GTC) at 15% stop.

    def test_topup_anchors_entry_date_and_replaces_unified_gtc_stop(self):
        # TopUp cancels old stop_order_id, buys shortfall, updates shares/cost while keeping entry_date & days_held,
        # submits unified GTC stop for total_shares.

    def test_trailing_stop_advances_monotonically_only_within_bounds(self):
        # Review Focus #5:
        # Advances stop via replace_order_by_id when new_stop > current_stop + 0.01 and new_stop < live_px - 0.01;
        # skips replacement when new_stop <= current_stop + 0.01 or new_stop >= live_px - 0.01.
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -W error -m unittest tests.fbpa_swing.test_execute_orders -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'scripts.execute_orders'`)

- [ ] **Step 3: Implement `n8n/fbpa-swing/scripts/execute_orders.py`**

Implement `TradingClient(..., paper=True)` client builder, `clock.is_open` check, strict `target_exec_date == today_et` expiry, Sell-first execution (cancelling existing GTC stop first, polling fill, recording `exit_price` & `net_pnl`), Buy/TopUp execution (clamping against 1x `min(effective_buying_power, non_marginable_buying_power)`, polling fill, placing `TimeInForce.GTC` `StopOrderRequest`), monotonic `ReplaceOrderRequest` trailing-stop updates, and `--json` stdout summary with zero emojis.

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -W error -m unittest tests.fbpa_swing.test_execute_orders -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add n8n/fbpa-swing/scripts/execute_orders.py tests/fbpa_swing/test_execute_orders.py
git commit -m "feat(fbpa): add 09:31 ET Alpaca Paper order and GTC stop executor"
```

---

### Task 4: Stdlib HTML Log & Positions Dashboard (`ui/server.py`)

**Files:**
- Create: `n8n/fbpa-swing/ui/__init__.py`, `n8n/fbpa-swing/ui/server.py`
- Test: `tests/fbpa_swing/test_ui_server.py`

**Interfaces:**
- Consumes: `/workspace/logs/fbpa-swing/fbpa_logs.db` schema from `scripts/log_run.py` (`runs`, `node_events`, `evaluations`, `positions`, `orders`).
- Produces:
  - `DEFAULT_DB_PATH = "/workspace/logs/fbpa-swing/fbpa_logs.db"`, `DEFAULT_PORT = 5682`
  - `open_db(db_path: str) -> sqlite3.Connection`
  - `parse_filters(query_string: str) -> dict`
  - `query_dashboard(conn: sqlite3.Connection, filters: dict) -> dict`
  - `render_html(data: dict, filters: dict) -> str`
  - `GET /health` -> `200 {"ok": true}`, `GET /` -> HTML dashboard.

- [ ] **Step 1: Write the failing tests in `tests/fbpa_swing/test_ui_server.py`**

```python
class TestFbpaUiServer(unittest.TestCase):
    def test_health_endpoint_and_dashboard_rendering_and_filters(self):
        # Seed fbpa_logs.db with runs, node_events, evaluations, positions (OPEN + CLOSED), orders;
        # verify parse_filters & query_dashboard filter by pass_type, status, role, action, order_status, position_state, ticker;
        # start ThreadingHTTPServer on port 0, check GET /health returns 200 {"ok": true} and GET / renders HTML without emojis.
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -W error -m unittest tests.fbpa_swing.test_ui_server -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'ui.server'`)

- [ ] **Step 3: Implement `n8n/fbpa-swing/ui/__init__.py` and `n8n/fbpa-swing/ui/server.py`**

Follow `n8n/one-hour-trade/ui/server.py` stdlib architecture on `DEFAULT_PORT = 5682`, exposing `/health`, KPI summary cards, filter form/checkboxes (`eval_1605`, `exec_0931`, `error`; `held`/`candidate`; `Buy`/`TopUp`/`Hold`/`Sell`/`Wait`; order statuses; position states `OPEN`/`CLOSED`; date range & ticker checkboxes), and tables for Positions, Orders, Daily Evaluations (`q_t`, `p_mkt_t`, `delta`, `u_tilde`, `e_hat`, `e_min`, `action`, `rationale`), and Node Events.

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -W error -m unittest tests.fbpa_swing.test_ui_server -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add n8n/fbpa-swing/ui/__init__.py n8n/fbpa-swing/ui/server.py tests/fbpa_swing/test_ui_server.py
git commit -m "feat(fbpa): add filterable SQLite HTML dashboard on port 5682"
```

---

### Task 5: n8n Workflow (`FBPA_Swing.json`), Compose Wiring, Docs & End-to-End Checks

**Files:**
- Create: `n8n/fbpa-swing/FBPA_Swing.json`
- Modify: `n8n/docker-compose.yml`
- Modify: `n8n/README.md`, `n8n/fbpa-swing/README.md`
- Test: `tests/fbpa_swing/test_workflow.py`

**Interfaces:**
- Consumes: `evaluate_daily.py`, `execute_orders.py`, `log_run.py`, `ui/server.py`.
- Produces:
  - Importable `FBPA_Swing.json` (`America/New_York`, `5 16 * * 1-5` + `31 9 * * 1-5` + `Error Trigger` -> `log_run.py log-error`, `evaluate_daily.py --check spus --mode fbpa --feed iex --stop-loss-pct 15.0 --json`, `execute_orders.py --execute --feed iex --json`, Telegram nodes using `TELEGRAM_CHAT_ID` / `TELEGRAM_CREDENTIAL_ID` env placeholders matching `One_Hour_Trade.json`).
  - `fbpa-ui` service on port `5682` and `FBPA_DB_PATH` in `n8n/docker-compose.yml`.

- [ ] **Step 1: Write the failing tests in `tests/fbpa_swing/test_workflow.py`**

```python
class TestFbpaWorkflow(unittest.TestCase):
    def test_workflow_structure_schedules_commands_and_connections(self):
        # Verify timezone="America/New_York", errorWorkflow == wf["id"], unique UUIDs & node names;
        # verify crons "5 16 * * 1-5" and "31 9 * * 1-5";
        # verify Evaluate FBPA Daily runs evaluate_daily.py with --mode fbpa and --stop-loss-pct 15.0;
        # verify Execute Pending FBPA Orders runs execute_orders.py with --execute;
        # verify Error Trigger connects to Log Workflow Error calling log_run.py log-error.

    def test_docker_compose_has_fbpa_ui_and_env_and_no_emojis_anywhere(self):
        # Verify n8n/docker-compose.yml includes FBPA_DB_PATH and fbpa-ui service on port 5682;
        # scan n8n/fbpa-swing/ text files for EMOJI_RE (must be 0 matches).
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -W error -m unittest tests.fbpa_swing.test_workflow -v`
Expected: FAIL (`FileNotFoundError` on `FBPA_Swing.json`)

- [ ] **Step 3: Create `n8n/fbpa-swing/FBPA_Swing.json`, update `n8n/docker-compose.yml`, `n8n/README.md`, and `n8n/fbpa-swing/README.md`**

Author `FBPA_Swing.json` mirroring `One_Hour_Trade.json` structure (unique UUIDs, `America/New_York`, `errorWorkflow`, `log_run.py` checkpoints with `onError: "continueRegularOutput"`, Telegram notifications, zero emojis), add `FBPA_DB_PATH` and `fbpa-ui` (port `5682`) to `n8n/docker-compose.yml` (and verify with `docker compose config -q` if docker CLI is available), and document the Phase 2 n8n pipeline, CLI flags, SQLite DB, and UI in both READMEs.

- [ ] **Step 4: Run all tests and Colab freshness check**

Run:
- `python3 -W error -m unittest discover -s tests/fbpa_swing -v`
- `python3 n8n/fbpa-swing/scripts/build_colab_notebook.py --check`
- `python3 -W error -m unittest discover -s tests -v`
Expected: All unit tests PASS and `--check` exits `0`.

- [ ] **Step 5: Commit**

```bash
git add n8n/fbpa-swing/FBPA_Swing.json n8n/docker-compose.yml n8n/README.md n8n/fbpa-swing/README.md tests/fbpa_swing/test_workflow.py
git commit -m "feat(fbpa): add n8n workflow, compose UI service, and workflow tests"
```
