# The 1-Hour Trade n8n Automation Setup

This folder provides a standalone self-hosted n8n workflow, Docker Compose stack, SearXNG search sidecar, and SQLite dashboard for **The 1-Hour Trade** high-volume runner strategy (Alpaca Paper Trading).

> Note: `Execute Command` nodes require a **self-hosted** n8n instance (`Execute Command` is disabled on n8n Cloud).

## Contents

```text
n8n/one-hour-trade/
├── One_Hour_Trade.json               # Importable n8n workflow (Pre-ORB + 15m ORB + Manage loop)
├── README.md
├── one_hour_trade_backtest_colab.ipynb
├── scripts/
│   ├── scan_runners.py               # Phase 1-2 runner scanner & multi-timeframe gate evaluator
│   ├── place_oto_order.py            # Phase 3 Stop-Limit OTO order placer (paper=True)
│   ├── manage_position.py            # Phase 4 monotonic stop-advance & stale entry manager
│   ├── log_run.py                    # SQLite WAL run/node/pick/trade logger
│   ├── backtest.py                   # Point-in-time historical strategy backtester
│   └── build_colab_notebook.py       # Colab bundle generator
└── ui/
    └── server.py                     # Lightweight HTML dashboard on port 5681
```

Shared infrastructure (`docker-compose.yml`, `n8n.Dockerfile`, `.env`, and `searxng/`) lives at `n8n/`.

## 1. Shared Docker Compose Stack (`n8n/`)

Start the shared stack from `n8n/` (`docker compose up -d --build`):
- **n8n UI:** `http://localhost:5678` (shared container `n8n`)
- **1-Hour Trade Dashboard:** `http://localhost:5681` (SQLite at `/workspace/logs/one-hour-trade/one_hour_logs.db`)
- **SearXNG JSON API:** `http://127.0.0.1:8080` (`http://searxng:8080/` inside Docker)

Setup steps:
1. Copy `n8n/.env.example` to `n8n/.env` and fill in your Alpaca Paper API keys, DeepSeek key, and Telegram chat ID.
2. Generate a random secret key and update `server.secret_key` in `n8n/searxng/settings.yml`:
   ```bash
   openssl rand -hex 32
   ```
3. Build and start the stack:
   ```bash
   cd n8n
   docker compose up -d --build
   ```
   `n8n/docker-compose.yml` mounts `${SCREENER_PATH:-..}:/workspace/aziz-stock-screener` and `./one-hour-trade/logs:/workspace/logs/one-hour-trade:rw` so all workflow `Execute Command` paths resolve automatically without colliding with `screener_logs.db`.
4. Verify SearXNG JSON search and dashboard health:
   ```bash
   curl "http://127.0.0.1:8080/search?q=stock+catalyst&format=json"
   curl "http://127.0.0.1:5681/health"
   ```

## 2. Import and Configure the Workflow

1. Open n8n (`http://localhost:5678`), create a new workflow, and choose **Import from File** -> `n8n/one-hour-trade/One_Hour_Trade.json`.
2. Attach credentials on the placeholder nodes:
   - **Telegram** (`Send Pre-ORB Preview (Telegram)`, `Send No Qualified Setups (Telegram)`, `Send AI Discarded Alert (Telegram)`, `Send Entry & OTO Summary (Telegram)`, `Send Stop Update (Telegram)`): attach your Telegram Bot credential. Chat ID is read from `={{ $env.TELEGRAM_CHAT_ID }}`.
   - **SearXNG Web Search**: point to `http://searxng:8080/` (Docker service network) or `http://127.0.0.1:8080/` (host).
   - **DeepSeek Chat Model**: attach your DeepSeek API credential (or swap for another LangChain chat model sub-node).
3. Verify **Settings -> Timezone** is `America/New_York` and **Error Workflow** references this workflow's ID so `Error Trigger` calls `Log Workflow Error`.
4. Leave the workflow inactive until credentials and dry-run behavior are confirmed, then activate it.

## 4. Workflow Schedules (US Eastern Time)

- **Branch 1 (`35,40 9 * * 1-5`):** Pre-ORB preview scan via `scan_runners.py --all --json`. Allows `OR Ready === false`, logs to `pre_or_scan`, and sends a Telegram preview with no orders.
- **Branch 2 (`45,47,50 9 * * 1-5`):** 15m ORB entry pass via `scan_runners.py --all --json`. Requires `OR Ready === true` and `Status === 'QUALIFIED'` before entering the optional AI check, `Parse AI Selection`, `place_oto_order.py --execute --json`, SQLite trade registration (only when `executed === true`), Telegram summary, and logging.
- **Branch 3 (`46-59 9 * * 1-5` and `0-30 10 * * 1-5`):** Active position management loop via `manage_position.py --execute --json`. Sends Telegram updates only when stops advance, stale entries cancel, or exits trigger; quiet ticks skip Telegram while still logging and updating `highest_hod`.
- **Error Trigger:** Captures unhandled node failures into `log_run.py log-error`.

## 5. Disabling / Bypassing the Optional AI Agent Node

To run with zero LLM usage and purely deterministic scanner ranking:
1. Disable or disconnect `AI Flag & Catalyst Sanity Check (Optional)`, `DeepSeek Chat Model`, and `SearXNG Web Search`. **Keep the `AI Flag & Catalyst Sanity Check (Optional)` node on the canvas** so the `isExecuted` checks in `Log AI Evaluation` and `Log AI Discard Telegram` remain valid.
2. Connect the true branch of `Has Qualified Setups?` directly to `Parse AI Selection` (not directly to `Place Stop-Limit OTO Order`). `Parse AI Selection` detects the missing AI output, falls back deterministically to the #1 `QUALIFIED` candidate (`usedFallback: true`), and populates `--hod-15m`, `--pullback-low`, and optional `--next-resistance`.

When enabled, `AI Flag & Catalyst Sanity Check (Optional)` uses `onError: continueRegularOutput`. If it errors, times out, or returns unparseable text, `Parse AI Selection` falls back deterministically to the #1 `QUALIFIED` candidate. If it explicitly places every candidate under `Discarded:`, `hasSelection` becomes `false` and no order is placed.

## 6. Execution & Safety Behavior

- **Paper-only clients:** `place_oto_order.py` and `manage_position.py` instantiate Alpaca `TradingClient(..., paper=True)`.
- **Order isolation:** Entry orders use the `1hr_` `client_order_id` prefix so active position management and max-open-position caps never touch unrelated holdings.
- **Dry-run testing:** Remove `--execute` from `Place Stop-Limit OTO Order` or `Manage Positions` if you want dry-run previews before enabling live paper execution.
- **Non-fatal logging:** All `log_run.py` nodes and `Place Stop-Limit OTO Order` set `onError: continueRegularOutput` so logging issues never block Telegram notifications.
- **Stale entries & stops:** Unfilled `1hr_` entry orders are never modified; they are canceled at or after `10:15 ET`. Active `DAY` protective sell-stop orders remain open after `10:30 ET`.

## 7. Historical Backtesting

Run point-in-time historical simulations using `n8n/one-hour-trade/scripts/backtest.py` (defaults: `--feed sip`, `--equity 100000`, `--risk-pct 2.0`, `--max-open-positions 1` trade per day, `--resistance-action tighten`, `--no-use-ai`):

```bash
set -a && source .env && set +a

# Backtest specific tickers over a date range
python3 n8n/one-hour-trade/scripts/backtest.py DGLY GIGA --start-date 2026-11-01 --end 2026-12-18 --equity 25000

# Full US market scan (--start and --start-date are aliases), exporting CSV, SQLite, and JSON
python3 n8n/one-hour-trade/scripts/backtest.py --start-date 2026-12-01 --end 2026-12-18 --equity 100000 --risk-pct 2.0 --max-open-positions 1 --csv n8n/one-hour-trade/logs/backtest.csv --db /tmp/one_hour_backtest.db --json

# Optional flags: --feed iex, --no-compound, --limit-offset 0.02, --resistance-action exit, --use-ai, --log-file /path.log, --no-log-file, -v, -q
```

Inside the Docker container:

```bash
docker exec n8n python3 /workspace/aziz-stock-screener/n8n/one-hour-trade/scripts/backtest.py --start-date 2026-12-01 --end 2026-12-18 --equity 100000
```

### Google Colab Notebook

Upload `n8n/one-hour-trade/one_hour_trade_backtest_colab.ipynb` to Google Colab to run the backtester standalone without cloning the repository:

1. Add `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` (and optional `DEEPSEEK_API_KEY` if enabling `use_ai`) in Colab Secrets (or paste them into Cell 2).
2. Run Cell 1 to install dependencies and unpack the bundled `n8n/one-hour-trade/scripts/` modules.
3. Configure tickers, dates, feed (`sip`/`iex`), equity, risk %, and strategy flags in Cell 3, then run Cell 4 and Cell 5 for the summary, charts, and CSV download.

After modifying any strategy script in `n8n/one-hour-trade/scripts/`, rebuild and verify the notebook:

```bash
python3 n8n/one-hour-trade/scripts/build_colab_notebook.py
python3 n8n/one-hour-trade/scripts/build_colab_notebook.py --check
```
