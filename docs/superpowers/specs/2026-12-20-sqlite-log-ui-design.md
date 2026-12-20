# SQLite Run Logging and HTML Filter UI Design

## Intent & Why
[n8n/Aziz_Stock_Screener.json](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/Aziz_Stock_Screener.json) currently passes tickers through an ephemeral `/tmp/aziz_watchlist.txt` file inside the `n8n` container and leaves execution details inside n8n's internal SQLite database and Telegram messages. There is no persistent, queryable global view across trading days showing what each node did, which stocks were picked or discarded, and why runs succeeded or failed.

This design adds persistent SQLite logging and a lightweight HTML filter UI so every trading day's `08:45 ET` and `09:35 ET` passes can be inspected together and used to refine scanner filters, AI prompts, and order rules over time.

## Goals, Non-Goals, and Anti-Goals

### Goals
- Persist structured workflow logs in a host-mounted SQLite database (`n8n/logs/screener_logs.db`) that survives container recreations and n8n execution pruning.
- Link `08:45 ET` and `09:35 ET` passes by US Eastern trading date (`run_date`, `America/New_York`) so a stock's lifecycle from pre-market scan through AI catalyst filtering, `09:35 ET` refresh, and paper bracket order submission appears in one daily view.
- Record node-level status (`success`, `error`, `skipped`), item counts, summaries, and error messages, including unexpected node crashes via an n8n `Error Trigger`.
- Serve an HTML UI on port `5680` (`http://user-hp-pc:5680`) following **Option A** (Top Filter Form + Unified Daily Run Cards) with form inputs and checkboxes to filter by **type** (pass, node, status, bias/outcome) and **stock** (ticker checkboxes and search), plus date range.

### Non-Goals
- Multi-user authentication or public internet exposure (reuses the same LAN/Tailscale access model as n8n on port `5678`).
- External databases (PostgreSQL, Google Sheets, Notion) or frontend JS build toolchains.
- Background Alpaca P&L/fill polling daemon (can be added later using the stored `order_id`).

### Anti-Goals
- Logging must never abort or delay bracket order execution or break the screener flow; logging nodes must be non-fatal (`onError: continueRegularOutput` / safe exit codes).
- Avoid diverging logic between `scripts/` and `n8n/scripts/`.

## Constraints
- `n8n` runs via Docker Compose ([n8n/docker-compose.yml](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/docker-compose.yml)) where `${SCREENER_PATH:-.}` is mounted read-only at `/workspace/aziz-stock-screener:ro`. A separate writable mount (`./logs:/workspace/logs:rw`) is required.
- Both `n8n` (writer) and `screener-ui` (reader, plus SQLite WAL shared-memory access) need `./logs:/workspace/logs:rw` with SQLite `PRAGMA journal_mode=WAL` and `timeout=10.0`.
- `screener-ui` must use Python 3 standard library only (`http.server`, `sqlite3`, `html`, `urllib.parse`, `json`) so no extra dependencies or build steps are needed.
- Strictly no emojis in any code, HTML, or documentation.

## Approaches Considered

1. **Approach 1: Dedicated SQLite Logger + Lightweight UI Service in `docker-compose.yml` (Chosen)**
   - A Python CLI (`scripts/log_run.py` / `n8n/scripts/log_run.py`) writes structured records into `/workspace/logs/screener_logs.db` at workflow checkpoints and via an `Error Trigger`, while a minimal `screener-ui` container serves the HTML UI on port `5680`.
   - *Tradeoff:* Adds one lightweight container and port to `docker-compose.yml`, in exchange for clean SQLite queries, independent UI iteration, and zero clutter in n8n.
2. **Approach 2: Same SQLite Logger + HTML UI via n8n `Webhook` Node (Rejected)**
   - Serves HTML directly from an n8n `Webhook` on port `5678`.
   - *Tradeoff:* Avoids an extra container, but maintaining multi-checkbox HTML forms and SQL query building inside n8n nodes is cramped and ties viewer uptime to n8n webhooks.
3. **Approach 3: Parse n8n's Internal `database.sqlite` Directly (Rejected)**
   - Reads `execution_entity` and `execution_data` without modifying workflows.
   - *Tradeoff:* Requires zero workflow edits, but n8n's compressed pointer-indexed JSON format is brittle across versions, subject to execution pruning, and hard to query by stock ticker or bias.

## Architecture & Components

### 1. SQLite Data Model (`/workspace/logs/screener_logs.db`)
- **`runs`**:
  - `id` INTEGER PRIMARY KEY AUTOINCREMENT
  - `run_date` TEXT NOT NULL (`YYYY-MM-DD` in `America/New_York`)
  - `pass_type` TEXT NOT NULL (`08:45 ET`, `09:35 ET`, `error`)
  - `execution_id` TEXT (n8n `$execution.id`, nullable for CLI/manual runs)
  - `status` TEXT NOT NULL (`success`, `error`, `partial`)
  - `started_at` TEXT NOT NULL (ISO-8601 UTC/ET timestamp)
  - `summary` TEXT
- **`node_events`**:
  - `id` INTEGER PRIMARY KEY AUTOINCREMENT
  - `run_id` INTEGER REFERENCES `runs(id)`
  - `run_date` TEXT NOT NULL
  - `pass_type` TEXT NOT NULL
  - `node_name` TEXT NOT NULL
  - `status` TEXT NOT NULL (`success`, `error`, `skipped`)
  - `item_count` INTEGER DEFAULT 0
  - `message` TEXT
  - `error_detail` TEXT
  - `created_at` TEXT NOT NULL
- `stock_picks`:
  - `id` INTEGER PRIMARY KEY AUTOINCREMENT
  - `run_id` INTEGER REFERENCES `runs(id)`
  - `run_date` TEXT NOT NULL
  - `pass_type` TEXT NOT NULL (`08:45 ET`, `09:35 ET`)
  - `ticker` TEXT NOT NULL
  - `track` TEXT
  - `price` REAL
  - `gap_pct` REAL
  - `move_3d_pct` REAL
  - `pm_vol` INTEGER
  - `atr` REAL
  - `vwap` REAL
  - `vs_vwap` TEXT
  - `or_5m` TEXT
  - `bias` TEXT
  - `stop_info` TEXT
  - `size_info` TEXT
  - `targets_info` TEXT
  - `catalyst` TEXT
  - `notes` TEXT (scanner filter rejection reasons or `In Play`)
  - `ai_decision` TEXT (`kept`, `discarded`, `not_run`, or NULL)
  - `ai_note` TEXT
  - `order_action` TEXT (`submitted`, `dry_run`, `skipped`, `error`, or NULL)
  - `order_id` TEXT
  - `order_detail` TEXT
  - `created_at` TEXT NOT NULL

### 2. Logger CLI (`scripts/log_run.py` & `n8n/scripts/log_run.py`)
Single CLI script accepting subcommands (or `--json` payload via stdin/args) that auto-initializes the SQLite schema with `WAL` mode:
- `log-premarket`: Records the `08:45 ET` run, `Run Pre-Market Scan` + `Parse Pre-Market Candidates` + `Has Pre-Market Candidates?` node events, and all scanned rows into `stock_picks`.
- `log-ai`: Updates `stock_picks` for that `run_date` / `execution_id` with AI kept/discarded status and records `AI Catalyst Evaluator (Optional)` + `Send Pre-Market Watchlist (Telegram)` (or `Send No Pre-Market Watchlist (Telegram)`) node events.
- `log-open`: Records the `09:35 ET` run, `Refresh Finalists` + `Evaluate 9:35 Setups` + `Actionable Setup Found?` node events, and `09:35 ET` `stock_picks`.
- `log-order`: Records `Execute Paper Bracket Order` + `Send 9:35 Setup & Execution (Telegram)` (or `Send No Actionable Setup Found`) status and attaches `order_action`, `order_id`, and `order_detail` to the target ticker.
- `log-error`: Invoked by n8n's `Error Trigger` node to record failed node name, error message, and stack/context into `runs` and `node_events`.

### 3. Workflow Integration ([n8n/Aziz_Stock_Screener.json](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/Aziz_Stock_Screener.json) and [n8n/aziz-screener-workflow.json](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/aziz-screener-workflow.json))
- Pass `--all` on `Run Pre-Market Scan` and `Refresh Finalists (5m OR & ATR Check)` so `scan_gappers.py` emits all shortlisted candidates including `FILTERED OUT` rows and their `Notes` rejection reasons for SQLite logging.
- Update `Evaluate 9:35 Setups` so `openSummary` (sent to Telegram) excludes `Bias === 'FILTERED OUT'` rows when reporting finalists, while `log-open` persists all returned rows (including `FILTERED OUT` + `Notes`) into `stock_picks`.
- Add non-fatal (`onError: continueRegularOutput`) `Execute Command` logging checkpoints at the pass milestones listed above so logging never blocks Telegram notifications or bracket orders.
- Add an `Error Trigger` -> `Log Workflow Error` (`Execute Command` calling `log_run.py log-error`) branch inside the workflow, and set `settings.errorWorkflow` to the workflow's own ID (`u0tVN2Yu1Ifjf47F` on `user-HP-PC` / `wKQ1ug4NzhzdV9Yj` in [n8n/Aziz_Stock_Screener.json](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/Aziz_Stock_Screener.json)) so unexpected failures (such as Alpaca timeouts or zero-share errors) are captured in SQLite.
- Keep [n8n/aziz-screener-workflow.json](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/aziz-screener-workflow.json) in structural parity with [n8n/Aziz_Stock_Screener.json](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/Aziz_Stock_Screener.json) using `REPLACE_WITH_*` credential placeholders.

### 4. Docker Compose & HTML UI (`n8n/docker-compose.yml` & `n8n/ui/server.py`)
- Add `./logs:/workspace/logs:rw` volume mount to `n8n` in [n8n/docker-compose.yml](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/docker-compose.yml).
- Add `screener-ui` service in [n8n/docker-compose.yml](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/docker-compose.yml):
  - Image: `python:3.12-alpine`
  - Port: `5680:5680`
  - Volumes: `./ui:/app:ro` and `./logs:/workspace/logs:rw`
  - Environment: `TZ=America/New_York`, `LOG_DB_PATH=/workspace/logs/screener_logs.db`
  - Command: `python3 /app/server.py`
  - Restart policy: `unless-stopped`
- **HTML UI (Option A Layout)**:
  - `GET /` renders a single clean HTML page (all dynamic values escaped with `html.escape`) using standard GET query parameters so filters are bookmarkable:
    - **Top Filter Form:**
      - Date range (`from`, `to`, defaulting to recent runs)
      - Stock ticker search box + dynamically populated ticker checkboxes (`stock=...`)
      - Type checkboxes (`pass_type`: `08:45 ET`, `09:35 ET`, `error`; `status`: `success`, `error`, `skipped`; `bias`: `LONG (Buy)`, `SHORT`, `EXTREME REVERSAL SHORT`, `WATCH / WAIT`, `FILTERED OUT`; `outcome`: `ai_kept`, `ordered`)
      - Apply / Reset buttons
    - **Unified Daily Run Cards:** Grouped by `run_date` descending (most recent day first):
      - Card header: `run_date`, `08:45 ET` status badge, `09:35 ET` status badge, and order count.
      - Node status strip/table: every logged node in chronological order with status, item count, and expandable/inline error or summary text.
      - Picked stocks table: Ticker, Pass, Track, Price, Gap %, 3D %, Bias, AI Decision/Note, Stop/Size/Targets, and Order Status/ID.

### 5. Deployment Scope
- Update repository files and verify with local unit/integration tests for `log_run.py` and `server.py`.
- Deploy live to `user-HP-PC`: sync updated scripts, UI, and `docker-compose.yml`, rebuild/start `n8n` and `screener-ui` (`http://user-hp-pc:5680`), export/update and re-publish live workflow `u0tVN2Yu1Ifjf47F` with `errorWorkflow` wired, and verify live SQLite logging + UI rendering.

### 6. Repo Housekeeping
- Add `.superpowers/` and `n8n/logs/` to `.gitignore` so brainstorm session files and live SQLite database files are never committed.

## Left to the Builder
- Exact SQLite indexes (`run_date`, `ticker`, `pass_type`, `status`) and empty-DB initialization handling on first UI load.
- Parsing logic to extract `kept`/`discarded` ticker classifications from `AI Catalyst Evaluator (Optional)` output text cleanly without crashing if the optional AI node is bypassed.
- CSS layout styling and responsive table formatting without external CDNs.
- Unit tests for `log_run.py` and `server.py` query filtering.
