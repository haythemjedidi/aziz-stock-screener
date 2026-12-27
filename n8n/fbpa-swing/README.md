# FBPA Daily/Multi-Day Swing Pipeline & Backtester

Covers both the Phase 1 standalone Python backtester and the Phase 2 self-hosted n8n paper-trading pipeline (two-pass daily schedule, SQLite WAL logger, and HTML dashboard on port `5682`) for the Fact-Belief-Price-Action (FBPA) news-driven swing strategy.

## Architecture

- `scripts/universe.py` - Resolves `--check spus`, `--check sp500`, `--universe-file`, or explicit `[TICKERS ...]` with 24-hour CSV caching and optional Alpaca tradability filtering.
- `scripts/fbpa_engine.py` - Builds causal snapshots strictly bounded to `<= D 16:00 ET` (with headline deduplication and optional ticker de-identification), runs decoupled DeepSeek Fact / Price / Action layers (`K=3`, `temperature=0.3`, at most one targeted audit), a local HuggingFace FinBERT Fact layer (`--mode finbert`) with deterministic Price / Action layers, or a local hybrid multi-model pipeline (`--mode hybrid`: FinBERT Fact encoder(s) + local causal instruct LLM for Price / Audit / Action), and applies strict entry and hysteretic exit rules.
- `scripts/backtest.py` - Batches historical Alpaca daily bars and bounded news, ranks daily event candidates, executes a next-open portfolio state machine (sells before buys, gap-up cash clamping, anchored `days_held` and `entry_date` across top-ups, settlement at `--end` close), supports `fbpa`, `no-news`, `finbert`, `hybrid`, and `rules-only` modes, computes `SPY Buy-and-Hold` and `SPY 1/20-Day MA` baselines, and exports summary tables, CSV trades, strict JSON (`allow_nan=False`), and execution logs.
- `scripts/build_colab_notebook.py` & `fbpa_swing_backtest_colab.ipynb` - Bundles `universe.py`, `fbpa_engine.py`, and `backtest.py` into a standalone 5-cell Google Colab backtest notebook with `--check` freshness verification.
- `scripts/log_run.py` - Phase 2 SQLite WAL schema and event logger (`runs`, `node_events`, `evaluations`, `positions`, `orders`) storing state at `/workspace/logs/fbpa-swing/fbpa_logs.db` (`FBPA_DB_PATH` / `LOG_DB_PATH`).
- `scripts/evaluate_daily.py` - Phase 2 Pass 1 (`16:05 ET`) evaluator that reconciles open `fbpa_` positions against Alpaca Paper, expires stale orders, evaluates held positions and fresh-news candidates, and queues next-open `PENDING` orders.
- `scripts/execute_orders.py` - Phase 2 Pass 2 (`09:31 ET`) Alpaca Paper (`paper=True`) order executor with 1x buying-power clamping, native GTC protective stop placement/cancellation, and monotonic trailing stop advances (defaults to `--dry-run`; pass `--execute` for live paper orders).
- `ui/server.py` - Phase 2 stdlib HTML dashboard served on port `5682` (`GET /` filterable dashboard, `GET /health` health check).
- `FBPA_Swing.json` - Importable self-hosted n8n workflow scheduling Pass 1 (`5 16 * * 1-5`), Pass 2 (`31 9 * * 1-5`), and `Error Trigger` -> `log_run.py log-error` in `America/New_York`.

## Requirements

- Python 3.12+
- `alpaca-py` and `pandas` (already listed in root `requirements.txt`)
- Optional `tabulate` (falls back cleanly to plain-text tables if not installed)
- Optional `transformers` and `torch` (required for `--mode finbert` and `--mode hybrid`; `fbpa`, `no-news`, and `rules-only` modes do not import them)

Export credentials before running:

```bash
export ALPACA_API_KEY="your_alpaca_key"
export ALPACA_SECRET_KEY="your_alpaca_secret"
export DEEPSEEK_API_KEY="your_deepseek_key"   # required for --mode fbpa and --mode no-news only
```

## Phase 1 CLI Examples

Full FBPA run on the SPUS universe with CSV export and strict JSON output:

```bash
python3 n8n/fbpa-swing/scripts/backtest.py \
  --check spus \
  --start 2026-06-01 --end 2026-12-01 \
  --horizon 5 --equity 100000 --max-positions 5 \
  --fee-bps 10 --mode fbpa --feed sip \
  --csv n8n/fbpa-swing/logs/spus_fbpa.csv --json
```

Full FBPA run on the S&P 500 universe with ticker de-identification and free IEX feed:

```bash
python3 n8n/fbpa-swing/scripts/backtest.py \
  --check sp500 \
  --start 2026-06-01 --end 2026-12-01 \
  --mode fbpa --deidentify --feed iex \
  --csv n8n/fbpa-swing/logs/sp500_fbpa.csv
```

Local HuggingFace FinBERT run on the SPUS universe (`DEEPSEEK_API_KEY` not required; requires `transformers` and `torch`):

```bash
python3 n8n/fbpa-swing/scripts/backtest.py \
  --check spus \
  --start 2026-06-01 --end 2026-12-01 \
  --mode finbert --finbert-model ProsusAI/finbert --finbert-device auto \
  --fee-bps 10 --feed sip \
  --csv n8n/fbpa-swing/logs/spus_finbert.csv
```

Local hybrid multi-model `transformers` run (FinBERT Fact encoder(s) + local instruct LLM for Price, Targeted Audit, and `K=3` Action; `DEEPSEEK_API_KEY` not required):

```bash
python3 n8n/fbpa-swing/scripts/backtest.py \
  --check spus \
  --start 2026-06-01 --end 2026-12-01 \
  --mode hybrid \
  --finbert-model ProsusAI/finbert --finbert-device auto \
  --hf-llm-model Qwen/Qwen2.5-3B-Instruct --hf-llm-device auto \
  --fee-bps 10 --feed sip \
  --csv n8n/fbpa-swing/logs/spus_hybrid.csv
```

No-news ablation (same daily news-filtered candidates, headlines stripped, News Analyst call skipped):

```bash
python3 n8n/fbpa-swing/scripts/backtest.py \
  --check spus \
  --start 2026-06-01 --end 2026-12-01 \
  --mode no-news --fee-bps 10 --feed sip
```

Zero-LLM deterministic baseline (`SPY Buy-and-Hold` and `SPY 1/20-Day MA`; `DEEPSEEK_API_KEY` not required):

```bash
python3 n8n/fbpa-swing/scripts/backtest.py \
  --check spus \
  --start 2026-06-01 --end 2026-12-01 \
  --mode rules-only --fee-bps 10 --no-log-file
```

Fast smoke test on explicit tickers (mutually exclusive with `--check` and `--universe-file`):

```bash
python3 n8n/fbpa-swing/scripts/backtest.py AAPL MSFT NVDA \
  --start 2026-11-01 --end 2026-11-30 \
  --mode fbpa --feed iex -v
```

Use `--universe-file path/to/constituents.csv` to override remote SPUS / S&P 500 CSV downloads.

## Key Flags & Defaults

| Flag | Default | Purpose |
| --- | --- | --- |
| `--check {spus,sp500}` | none | Constituent universe preset (or pass `--universe-file` or positional `TICKERS`) |
| `--start` / `--end` | required | Backtest evaluation window (`YYYY-MM-DD`); bars load with a 45-day warmup |
| `--mode {fbpa,no-news,finbert,hybrid,rules-only}` | `fbpa` | Decision pipeline mode (`finbert`, `hybrid`, and `rules-only` do not require `DEEPSEEK_API_KEY`) |
| `--horizon` | `5` | Maximum holding period in trading days |
| `--equity` | `100000.0` | Starting account equity |
| `--no-compound` | off | Size positions from starting equity instead of MTM equity |
| `--max-positions` | `5` | Maximum concurrent open positions |
| `--fee-bps` | `10.0` | One-sided proportional transaction fee in basis points |
| `--stop-loss-pct` | `0.0` | Optional protective stop-loss % in `(0, 100)` (`0` disables); checks daily bar open (gap) and low |
| `--stop-atr-mult` | `0.0` | Optional entry-locked 14-day ATR stop multiplier (`> 0`, mutually exclusive with `--stop-loss-pct`) |
| `--trailing-stop` | off | Trail stop from highest prior close since entry instead of average entry price |
| `--max-candidates-per-day` | `10` | Maximum fresh-news candidates evaluated per day |
| `--max-news-symbols` | `3` | Exclude broad multi-symbol articles exceeding this count |
| `--k-samples` / `--temperature` | `3` / `0.3` | Portfolio Manager sampling count and temperature |
| `--delta-0` / `--lambda-mom` | `0.005` / `0.12` | Upside calibration offset and 5-day excess return coefficient |
| `--entry-u-min` / `--entry-e-min` / `--entry-worst-min` | `0.52` / `0.15` / `0.18` | Strict entry gates on calibrated upside, median return %, and worst-case return % |
| `--high-u-min` | `0.57` | Threshold for full `1.0x` slot weight (otherwise `0.8x`) |
| `--exit-u-max` / `--exit-e-max` | `0.45` / `-0.10` | Hysteretic exit floors |
| `--deidentify` | off | Replace ticker symbol mentions in news text with `[ENTITY_0]` |
| `--feed {sip,iex}` | `sip` | Alpaca historical bar feed |
| `--deepseek-model` | `deepseek-v4-pro` | DeepSeek chat completion model |
| `--finbert-model` | `ProsusAI/finbert` | HuggingFace 3-class sentiment model(s), comma-separated, for `--mode finbert` / `--mode hybrid` |
| `--finbert-device {auto,cpu,cuda,mps}` | `auto` | Inference device for `--mode finbert` / `--mode hybrid` Fact encoder |
| `--hf-llm-model` | `Qwen/Qwen2.5-3B-Instruct` | HuggingFace causal instruct model for `--mode hybrid` Price / Audit / Action layers |
| `--hf-llm-device {auto,cpu,cuda,mps}` | `auto` | Inference device for `--mode hybrid` causal instruct LLM |
| `--csv` | none | Export closed trades CSV (includes header row even with zero trades) |
| `--json` | off | Emit strict JSON report to stdout (`allow_nan=False`) |
| `--log-file` / `--no-log-file` | auto `.log` | Override or disable DEBUG file log in `n8n/fbpa-swing/logs/` |
| `-v` / `-q` | INFO | Set stderr log verbosity to DEBUG or WARNING |

## Causality & Accounting Rules

- Snapshots on trading day `D` include only bars `<= D` and Alpaca news in `[D-3d 16:00 ET, D 16:00 ET]`.
- Fresh candidate screening uses `[D-1d 16:00 ET, D 16:00 ET]` and ranks unheld symbols by `abs(r_D - r_SPY_D) * clamp(RVOL, 0.1, 20.0)`.
- Orders decided after close on `D` execute at `D+1` bar open: all `Sell` orders execute first, then `Buy` and `TopUp` orders execute in rank order with share counts clamped to available cash including fees.
- `TopUp` orders keep `entry_date` and `days_held` anchored to the initial entry date so positions cannot bypass `--horizon`.
- Positions still open at `--end` close settle at `--end` close with exit fees applied.
- On `--mode fbpa`, `--mode no-news`, `--mode finbert`, and `--mode hybrid`, per-snapshot malformed model outputs or runtime inference/API errors fall back safely to `Hold` (if holding) or `Wait` (if flat); on `--mode finbert` and `--mode hybrid`, missing `transformers`/`torch` or an unavailable explicit device (`cuda`/`mps`) raises `RuntimeError` up front (fail-fast).

## Phase 2: n8n Automation, SQLite DB & Dashboard UI

The shared stack at `n8n/docker-compose.yml` sets `FBPA_DB_PATH=/workspace/logs/fbpa-swing/fbpa_logs.db`, mounts `./fbpa-swing/logs:/workspace/logs/fbpa-swing:rw`, and runs the `fbpa-ui` service (`container_name: fbpa-swing-ui`) on port `5682`.

### Workflow Import & Schedules (`FBPA_Swing.json`)

1. Start the shared stack from `n8n/`:
   ```bash
   cd n8n
   docker compose up -d --build
   curl "http://127.0.0.1:5682/health"
   ```
2. Open n8n (`http://localhost:5678`) and import `n8n/fbpa-swing/FBPA_Swing.json`.
3. Configure Telegram notifications: the workflow uses `chatId: "={{ $env.TELEGRAM_CHAT_ID }}"` and credential ID placeholder `={{ $env.TELEGRAM_CREDENTIAL_ID }}`. Set both in `n8n/.env`, or re-select your Telegram Bot credential on the four Telegram nodes in the n8n UI after importing.
4. Confirm workflow **Settings -> Timezone** is `America/New_York` and **Error Workflow** matches the imported workflow ID.

Schedules (US Eastern Time, weekdays):

- **Pass 1 (`5 16 * * 1-5`, 16:05 ET):** `Evaluate FBPA Daily` runs `evaluate_daily.py --check spus --mode fbpa --feed iex --stop-loss-pct 15.0 --json`, writes the `rows` array to `/tmp/fbpa_eval_rows.json`, and hands off to `Parse Daily Evaluation` -> `Market Day?`. Closed market days or parse errors branch to `Log Skipped Market Day` (`log_run.py log-eval`). Open market days branch on `Has Pending Orders?` to `Send Post-Close Plan (Telegram)` or `Send Post-Close Hold/Wait (Telegram)`, then `Log Daily Evaluation` (`log_run.py log-eval --rows-file /tmp/fbpa_eval_rows.json`).
- **Pass 2 (`31 9 * * 1-5`, 09:31 ET):** `Execute Pending FBPA Orders` runs `execute_orders.py --execute --feed iex --json` -> `Parse Open Execution` -> `Has Execution Activity?` -> `Send Open Execution (Telegram)` or `Send No Pending Orders (Telegram)` -> `Log Open Execution` (`log_run.py log-exec`).
- **Error Handling:** `Error Trigger` -> `Log Workflow Error` (`log_run.py log-error`).

All `log_run.py` and Telegram nodes use `onError: "continueRegularOutput"` so logging or notification errors do not abort the pipeline.

### Phase 2 CLI Scripts & Flags

Pass 1 post-close evaluation (`scripts/evaluate_daily.py`):

```bash
python3 n8n/fbpa-swing/scripts/evaluate_daily.py \
  --check spus --mode fbpa --feed iex --stop-loss-pct 15.0 --json
```

Key flags: positional `[TICKERS ...]`, `--check {spus,sp500}` (defaults to `spus`), `--universe-file`, `--mode {fbpa,no-news,finbert,hybrid}` (default `fbpa`), `--feed {sip,iex}` (default `iex`), `--horizon 5`, `--max-positions 5`, `--equity FLOAT`, `--no-compound` (requires explicit `--equity > 0`), `--fee-bps 10.0`, `--stop-loss-pct 15.0` (`0` disables; mutually exclusive with `--stop-atr-mult > 0`), `--stop-atr-mult 0.0`, `--trailing-stop`, `--max-candidates-per-day 10`, `--max-news-symbols 3`, `--deidentify`, `--deepseek-model deepseek-v4-pro`, `--finbert-model ProsusAI/finbert`, `--finbert-device auto`, `--hf-llm-model Qwen/Qwen2.5-3B-Instruct`, `--hf-llm-device auto`, `--date YYYY-MM-DD`, `--db PATH`, `--json`.

Pass 2 market-open execution (`scripts/execute_orders.py`, defaults to `--dry-run`):

```bash
# Dry-run preview (does not submit orders)
python3 n8n/fbpa-swing/scripts/execute_orders.py --feed iex --json

# Live Alpaca Paper execution (used by FBPA_Swing.json)
python3 n8n/fbpa-swing/scripts/execute_orders.py --execute --feed iex --json
```

Key flags: `--feed {iex,sip}` (default `iex`), `--fee-bps 10.0`, `--fill-timeout-sec 15`, `--execute`, `--force` (bypasses market-open check and runs the latest `PENDING` batch), `--db PATH`, `--json`.

SQLite run/event logger (`scripts/log_run.py`):

```bash
python3 n8n/fbpa-swing/scripts/log_run.py log-eval --rows-file /tmp/fbpa_eval_rows.json --payload-b64 <b64>
python3 n8n/fbpa-swing/scripts/log_run.py log-exec --payload-file /tmp/exec_payload.json
python3 n8n/fbpa-swing/scripts/log_run.py log-error --payload-b64 <b64>
```

Supports `--db` (defaulting to `FBPA_DB_PATH`, then `LOG_DB_PATH`, then `/workspace/logs/fbpa-swing/fbpa_logs.db`), `--payload-b64`, `--payload-file`, `--rows-file`, or stdin JSON.

### SQLite Database & Dashboard UI (`fbpa_logs.db`, Port `5682`)

The database runs in WAL mode with `foreign_keys=ON` and five tables:
- `runs`: pass metadata (`eval_1605`, `exec_0931`, `error`), mode, universe, status, and summary.
- `node_events`: per-node execution events, item counts, messages, and error details.
- `evaluations`: daily held and candidate feature/belief/action rows with fallback flag and rationale.
- `positions`: persistent `OPEN` / `CLOSED` FBPA positions with locked stop settings (`stop_loss_pct`, `stop_atr_mult`, `trailing_stop`), `entry_date`, `peak_close`, `days_held`, `current_stop`, and realized `net_pnl`.
- `orders`: `PENDING` / `DRY_RUN` / `SUBMITTED` / `FILLED` / `EXPIRED` / `ERROR` order history including `target_exec_date`, `client_order_id`, `alpaca_order_id`, and `stop_order_id`.

Open `http://localhost:5682` to inspect KPI totals (runs, evaluations, open positions, closed trades + net P&L, errors) and filter Positions, Orders, Daily Evaluations, and Node Execution Events by date range, pass, node status, role, action, order status, position state, and ticker.

Safety invariants:
- Strictly paper-only (`TradingClient(..., paper=True)`).
- Order isolation via `client_order_id` prefix `fbpa_`; external Alpaca holdings are never modified or closed.
- Stale `PENDING` orders whose `target_exec_date` does not match today's US trading date are automatically marked `EXPIRED` (unless `--force`).
- Buys and top-ups clamp integer share counts to 1x `min(effective_buying_power, non_marginable_buying_power)`.
- `TopUp` keeps `entry_date` and `days_held` anchored to initial entry.

## Google Colab Notebook

Upload `n8n/fbpa-swing/fbpa_swing_backtest_colab.ipynb` to Google Colab to run the backtester standalone without cloning the repository:

1. For `finbert` (the notebook default) or `hybrid` mode, select a GPU runtime (`Runtime -> Change runtime type -> T4 GPU`) for faster headline scoring and local LLM generation.
2. Run **Cell 1** to install any missing dependencies (`alpaca-py`, `pandas`, `tabulate`, `matplotlib`, `transformers`, `torch`) and unpack the bundled `universe.py`, `fbpa_engine.py`, and `backtest.py` modules.
3. Add `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` (plus optional `DEEPSEEK_API_KEY` if switching `mode` to `fbpa` or `no-news`) in Colab Secrets or paste them into **Cell 2**.
4. Configure universe (`spus`, `sp500`, or `custom_tickers`), date range, `mode` (`finbert`, `hybrid`, `fbpa`, `no-news`, `rules-only`), `feed` (`sip`/`iex`), equity, horizon, max positions, fees, and `finbert_model` / `finbert_device` / `hf_llm_model` / `hf_llm_device` / `deepseek_model` in **Cell 3**.
5. Run **Cell 4** to execute the backtest and print the summary/trades, then **Cell 5** for the equity curve, drawdown, closed-trade net P&L charts, and `fbpa_trades.csv` download.

After modifying `n8n/fbpa-swing/scripts/universe.py`, `fbpa_engine.py`, or `backtest.py`, rebuild and verify the notebook:

```bash
python3 n8n/fbpa-swing/scripts/build_colab_notebook.py
python3 n8n/fbpa-swing/scripts/build_colab_notebook.py --check
```

## Tests

Run the full unit test suite from the repository root:

```bash
python3 -W error -m unittest discover -s tests/fbpa_swing -v
```
