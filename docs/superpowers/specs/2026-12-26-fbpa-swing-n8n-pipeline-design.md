# FBPA Swing n8n Pipeline, SQLite Logger, and HTML UI Design

## Intent & Why
Automate Phase 2 daily execution and observability for the Fact-Belief-Price-Action (FBPA) swing strategy inside [n8n/fbpa-swing](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/fbpa-swing), matching the self-hosted `n8n` + Python `alpaca-py` + SQLite WAL logger + stdlib HTML dashboard + Telegram pattern used by [n8n/aziz](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/aziz) and [n8n/one-hour-trade](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/one-hour-trade).

The pipeline runs in `--mode fbpa` by default (using DeepSeek via stdlib `urllib.request`, so it runs inside the existing [n8n.Dockerfile](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/n8n.Dockerfile) container without `torch` or `transformers`) while allowing `--mode no-news` or `--mode finbert` (if dependencies are installed) via CLI flags.

## Goals, Non-Goals, and Anti-Goals
- **Goals:**
  - **Two-Pass Daily Schedule (Strict Causality Parity with `backtest.py`):**
    - **Pass 1 (`16:05 ET`, Mon-Fri post-close) — `scripts/evaluate_daily.py`:** Reconcile open `fbpa_`-managed positions against Alpaca Paper, resolve the universe (`--check spus` default, `sp500`, `--universe-file`, or explicit tickers), fetch trailing daily bars and bounded 72h Alpaca news (`<= D 16:00 ET`), re-evaluate held positions (`Sell` / `TopUp` / `Hold`) and top fresh-news candidates (`Buy` / `Wait`) via [fbpa_engine.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/fbpa-swing/scripts/fbpa_engine.py), persist pending next-open orders and `DecisionCard` state in SQLite, log to `fbpa_logs.db`, and send a Telegram summary.
    - **Pass 2 (`09:31 ET`, Mon-Fri market open) — `scripts/execute_orders.py`:** Execute today's pending `Sell` orders first, then `Buy` and `TopUp` orders in rank order on Alpaca Paper (`paper=True`), attach or update native Alpaca `TimeInForce.GTC` protective stop orders when `--stop-loss-pct` or `--stop-atr-mult` is enabled, update SQLite positions/orders, log via `log_run.py`, and send execution results to Telegram.
  - **Observability & Safety:**
    - Dedicated SQLite WAL logger (`scripts/log_run.py`) writing `runs`, `node_events`, `evaluations`, `positions`, and `orders` to `/workspace/logs/fbpa-swing/fbpa_logs.db`.
    - Filterable Python stdlib HTML dashboard (`ui/server.py`) running on port `5682` in [n8n/docker-compose.yml](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/docker-compose.yml).
    - `Error Trigger` node in `FBPA_Swing.json` calling `log_run.py log-error`.
    - Strategy isolation via `CLIENT_ORDER_PREFIX = "fbpa_"` on all Alpaca `client_order_id` values and SQLite position tracking so FBPA never touches `aziz` or `1hr_` positions sharing the same Alpaca Paper account.
- **Non-Goals:**
  - Live real-money trading (`TradingClient(..., paper=True)` is strictly enforced).
  - Bundling CPU `torch` or `transformers` into [n8n/n8n.Dockerfile](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/n8n.Dockerfile) as part of this task.
  - Changing the quantitative strategy formulas in [fbpa_engine.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/fbpa-swing/scripts/fbpa_engine.py) (e.g., momentum gating from Phase 1 remains separate).
- **Anti-Goals:**
  - Never mutate or close Alpaca positions that were not opened by `fbpa_`.
  - Never let stale `PENDING` orders from a prior trading day execute on a later day.
  - Never allow `TopUp` to reset `entry_date` or `days_held` (must remain anchored to initial entry, matching `backtest.py`).
  - No emojis anywhere in code, SQLite values, Telegram messages, UI HTML, workflow labels, or documentation.

## Constraints
- **Container Dependencies:** [n8n/n8n.Dockerfile](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/n8n.Dockerfile) provides Python 3, `alpaca-py`, `pandas`, and `tabulate`. `--mode fbpa` uses stdlib `urllib.request` with `DEEPSEEK_API_KEY`; `--mode no-news` works identically; `--mode finbert` stays supported via CLI flag and fails fast with a clear `RuntimeError` if `torch`/`transformers` are absent. (`--mode rules-only` is intentionally omitted because it is a SPY-only benchmark mode in `backtest.py`, matching `fbpa_engine._VALID_MODES`.)
- **Docker Compose Integration:** [n8n/docker-compose.yml](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/docker-compose.yml) already mounts `./fbpa-swing/logs:/workspace/logs/fbpa-swing:rw` and `${SCREENER_PATH:-..}:/workspace/aziz-stock-screener`. Adding `FBPA_DB_PATH=/workspace/logs/fbpa-swing/fbpa_logs.db` to `n8n` and adding service `fbpa-ui` on port `5682` integrates directly without colliding with `5680` (`aziz`) or `5681` (`one-hour-trade`).
- **Alpaca GTC Stop Mechanics:** Native Alpaca `StopOrderRequest` with `TimeInForce.GTC` requires positive integer `qty` (already satisfied by `math.floor(...)` integer share sizing). Protective stops are placed/updated by `execute_orders.py` after entry/top-up fills and cancelled prior to any `Sell` order so shares are not locked by an open stop order.
- **Workflow Default vs CLI Default:** `execute_orders.py` defaults to `--dry-run` on the CLI for safety, while `FBPA_Swing.json` passes `--execute` in its `Execute Pending FBPA Orders` node (matching `Aziz_Stock_Screener.json` and `One_Hour_Trade.json`).

## Approaches Considered
1. **Approach A (Chosen): Python-owned FBPA engine + two-pass n8n orchestration**
   Reuse [universe.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/fbpa-swing/scripts/universe.py), [fbpa_engine.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/fbpa-swing/scripts/fbpa_engine.py), and bar/news/ranking/ATR helpers from [backtest.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/fbpa-swing/scripts/backtest.py) inside `evaluate_daily.py` (`16:05 ET`) and `execute_orders.py` (`09:31 ET`), backed by `log_run.py`, `ui/server.py`, and `FBPA_Swing.json`. Preserves exact causality parity and unit testability.
2. **Approach B: n8n-native LangChain DeepSeek nodes (Rejected)**
   Duplicates `fbpa_engine.py` prompts into n8n Agent nodes, losing `K=3` sampling, median/min aggregation, targeted-audit conflict logic, `fact_cache`, and `--mode` parity.
3. **Approach C: Single-pass 09:31 ET evaluation + execution (Rejected)**
   Breaks the `D <= 16:00 ET` snapshot -> `D+1 open` execution boundary and eliminates the post-close Telegram preview.

## Architecture & Component Design

### Directory Layout
```text
n8n/fbpa-swing/
├── FBPA_Swing.json                 # Importable n8n workflow (16:05 ET eval + 09:31 ET exec + Error Trigger)
├── README.md                       # Updated with n8n automation, SQLite DB, and UI docs
├── fbpa_swing_backtest_colab.ipynb # Existing Phase 1 notebook (unchanged by Phase 2 scripts)
├── logs/                           # fbpa_logs.db + optional script logs
├── scripts/
│   ├── __init__.py
│   ├── universe.py                 # Existing
│   ├── fbpa_engine.py              # Existing
│   ├── backtest.py                 # Existing (shared helpers imported or lightly factored)
│   ├── build_colab_notebook.py     # Existing
│   ├── evaluate_daily.py           # New: Pass 1 (16:05 ET) evaluation & pending order queue
│   ├── execute_orders.py           # New: Pass 2 (09:31 ET) Alpaca Paper & GTC stop execution
│   └── log_run.py                  # New: SQLite WAL schema & event logger
└── ui/
    ├── __init__.py                 # New
    └── server.py                   # New: Stdlib HTTP SQLite dashboard (port 5682)
```

### 1. SQLite Schema (`scripts/log_run.py` & `ui/server.py`)
Database path resolves from `--db`, `FBPA_DB_PATH`, `LOG_DB_PATH`, or default `/workspace/logs/fbpa-swing/fbpa_logs.db` (WAL mode, `foreign_keys=ON`):

- **`runs`**: `id`, `run_date` (`YYYY-MM-DD` ET), `pass_type` (`eval_1605`, `exec_0931`, `error`), `execution_id`, `mode`, `universe`, `status` (`success`, `skipped`, `error`), `started_at`, `summary`.
- **`node_events`**: `id`, `run_id` (FK), `run_date`, `pass_type`, `node_name`, `status` (`success`, `error`, `skipped`), `item_count`, `message`, `error_detail`, `created_at`.
- **`evaluations`**: `id`, `run_id` (FK), `run_date`, `symbol`, `role` (`held`, `candidate`), `rank`, `close_px`, `r_1d_pct`, `r_spy_1d_pct`, `rvol`, `r_exc_5d`, `ar_t`, `q_t`, `source_role`, `specificity`, `p_mkt_t`, `delta_misprice`, `u_hat`, `u_tilde`, `e_hat`, `e_min`, `action` (`Buy`, `TopUp`, `Hold`, `Sell`, `Wait`), `target_weight`, `planned_shares`, `days_held`, `used_fallback` (INTEGER 0/1), `rationale`, `claims_json`, `created_at`.
- **`positions`**: `id`, `symbol`, `state` (`OPEN`, `CLOSED`), `entry_date`, `shares`, `entry_avg_price`, `entry_cost_total`, `entry_atr`, `peak_close`, `stop_order_id`, `current_stop`, `stop_loss_pct`, `stop_atr_mult`, `trailing_stop` (INTEGER 0/1), `days_held`, `exit_date`, `exit_price`, `exit_reason`, `net_pnl`, `last_card_json`, `created_at`, `updated_at`.
- **`orders`**: `id`, `run_id` (FK), `run_date` (signal date `D`), `target_exec_date` (exact next US equity trading day resolved via Alpaca calendar), `symbol`, `action` (`Sell`, `Buy`, `TopUp`), `side` (`sell`, `buy`), `rank`, `planned_shares`, `filled_shares`, `fill_price`, `stop_price`, `trailing_stop` (INTEGER 0/1), `stop_loss_pct`, `stop_atr_mult`, `client_order_id`, `alpaca_order_id`, `stop_order_id`, `status` (`PENDING`, `DRY_RUN`, `SUBMITTED`, `FILLED`, `EXPIRED`, `ERROR`), `detail`, `created_at`, `updated_at`.

**`log_run.py` CLI Commands:**
- `log-eval`: inserts `runs` (`eval_1605`), node events (`Evaluate FBPA Daily`, `Has Pending Orders?`, `Send Post-Close Summary (Telegram)`), and `evaluations` rows.
- `log-exec`: inserts `runs` (`exec_0931`), node events (`Execute Pending FBPA Orders`, `Send Open Execution Summary (Telegram)`), and records/updates execution outcome metadata.
- `log-error`: inserts `runs` (`error`) and `node_events` (`status='error'`), invoked by n8n `Error Trigger`.
- Supports `--payload-b64`, `--payload-file`, `--rows-file`, or stdin JSON (matching `aziz/scripts/log_run.py` and `one-hour-trade/scripts/log_run.py`).

### 2. Pass 1 — `scripts/evaluate_daily.py` (`16:05 ET`)
- **CLI Interface:**
  `python3 evaluate_daily.py [TICKERS ...] [--check spus|sp500] [--universe-file PATH] [--mode fbpa|no-news|finbert] [--feed sip|iex] [--horizon 5] [--max-positions 5] [--equity FLOAT] [--no-compound] [--fee-bps 10.0] [--stop-loss-pct 15.0] [--stop-atr-mult 0.0] [--trailing-stop] [--max-candidates-per-day 10] [--max-news-symbols 3] [--deidentify] [--deepseek-model deepseek-chat] [--finbert-model ProsusAI/finbert] [--finbert-device auto] [--date YYYY-MM-DD] [--db PATH] [--json]`
  - Default universe: `--check spus` when no `TICKERS`, `--check`, or `--universe-file` is specified.
  - Default mode: `--mode fbpa`, default feed: `--feed iex` (override `--feed sip` if paid Alpaca SIP subscription is active).
  - Default stop-loss: `--stop-loss-pct 15.0` (changeable via CLI flag or n8n command args; `--stop-loss-pct 0.0` disables stops; mutually exclusive with `--stop-atr-mult > 0`).
  - `--no-compound` requires an explicit `--equity > 0` (raises `ValueError` otherwise).
- **Execution Flow:**
  1. **Market-Day Guard & Reconciliation:**
     - Determine `eval_date` (default today in `America/New_York`, or `--date`), and query Alpaca's trading calendar (`GetCalendarRequest`) to confirm `eval_date` is a trading day and resolve `target_exec_date` to the exact next US equity trading day. If `eval_date` is not a trading day or `SPY` has no bar for `eval_date` yet, emit `{ "skipped": true, "reason": "market_closed", ... }` JSON cleanly so n8n skips DeepSeek and logs a `skipped` run.
     - Reconcile all `OPEN` rows in SQLite `positions` against live Alpaca Paper positions (`trading_client.get_all_positions()`) and closed/filled `fbpa_`-prefixed orders (`trading_client.get_orders(...)`):
       - If an `OPEN` FBPA position no longer exists on Alpaca (e.g., its native GTC protective stop order filled intraday), mark it `CLOSED` with `exit_reason = "stop_loss"`, fill price/date from the Alpaca stop order (or latest bar close fallback), and compute `net_pnl`.
       - If `OPEN` qty on Alpaca differs unexpectedly, sync shares or log a reconciliation warning.
     - Expire any leftover `PENDING` rows in `orders` from prior dates (`status = 'EXPIRED'`) so stale signals cannot execute on a future open.
  2. **Data Fetch & `days_held` / `peak_close` Update:**
     - Resolve universe via `resolve_universe(..., trading_client=trading_client)` plus all currently `OPEN` FBPA symbols and `SPY`.
     - Fetch 45-day trailing daily bars (`<= eval_date`) and bounded 72h news (`[eval_date - 3d 16:00 ET, eval_date 16:00 ET]`), reusing helpers from [backtest.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/fbpa-swing/scripts/backtest.py).
     - For each `OPEN` FBPA position: update `peak_close = max(peak_close, close_d)` and compute `days_held` from the count of `SPY` trading dates strictly after `entry_date` and `<= eval_date` (matching `backtest.py`).
  3. **Sizing Equity & Policy Evaluation:**
     - Fetch live Alpaca Paper account equity. When `--equity` is omitted, `sizing_equity = alpaca_equity` (100% of live Alpaca Paper equity); when `--equity` is provided without `--no-compound`, `sizing_equity = min(alpaca_equity, args.equity)`; when `--no-compound` is set, `sizing_equity = args.equity`.
     - **Step A (Held positions first):** Run `build_causal_snapshot` + `evaluate_snapshot` (supporting `fbpa`, `no-news`, and `finbert` per `fbpa_engine._VALID_MODES`).
     - Queue `Sell` (for `action == "Sell"`) or `TopUp` (for `action == "TopUp"` when `shortfall >= 1`, inheriting the position's locked stop parameters or updating `stop_atr_mult` / `entry_atr` if configured) into `orders` as `PENDING`; update `last_card_json` on `Hold` in `positions`.
     - **Step B (Fresh-news candidates):** Filter `[eval_date - 1d 16:00 ET, eval_date 16:00 ET]` via `_filter_fresh_news`, rank unheld symbols (excluding both `OPEN` FBPA positions and any externally held Alpaca positions so FBPA does not collide on the same ticker) via `rank_daily_candidates()`, evaluate up to `--max-candidates-per-day`, and queue `Buy` orders (`planned_shares >= 1`, carrying `--stop-loss-pct`, `--stop-atr-mult`, and `--trailing-stop`) respecting `projected_open < max_positions`.
  4. **Persistence & Output:**
     - Write `evaluations` and `PENDING` `orders` into `fbpa_logs.db` and emit structured JSON to stdout for n8n `Parse Daily Evaluation` and `log_run.py log-eval`.

### 3. Pass 2 — `scripts/execute_orders.py` (`09:31 ET`)
- **CLI Interface:**
  `python3 execute_orders.py [--feed iex|sip] [--fee-bps 10.0] [--fill-timeout-sec 15] [--execute] [--force] [--db PATH] [--json]`
- **Execution Flow:**
  1. **Market Open Check & Pending Load:**
     - Check `trading_client.get_clock()`. If `--execute` is set and `not clock.is_open` (unless `--force`), skip cleanly without submitting orders.
     - Query `PENDING` rows from `orders`:
       - Strict expiry: any `PENDING` order where `target_exec_date != today_et` (unless `--force` is passed) is immediately marked `EXPIRED` so missed signals never execute stale on a later day.
       - Active queue: `PENDING` rows matching `target_exec_date == today_et` (or latest unexecuted batch when `--force` is set), ordered `Sell` first (`rank = 0`), then `Buy`/`TopUp` ascending by `rank`.
     - Also inspect all `OPEN` FBPA `positions` (using each position's stored `stop_loss_pct`, `stop_atr_mult`, and `trailing_stop` columns) to check if trailing stop advancement is needed when `peak_close` increased on the prior close.
  2. **Execute `Sell` Orders First:**
     - For each pending `Sell`:
       - Verify FBPA `OPEN` position exists in SQLite and on Alpaca.
       - If `--execute`: if `pos.stop_order_id` is open on Alpaca, cancel that GTC stop order first and confirm cancellation before submitting `MarketOrderRequest(symbol=sym, qty=actual_qty, side=OrderSide.SELL, time_in_force=TimeInForce.DAY, client_order_id=f"fbpa_{today}_{sym}_sell_{order_id}")`.
       - Poll briefly (`--fill-timeout-sec`) for fill price (`filled_avg_price`) to record exact `exit_price` and `net_pnl` and close the `positions` row (`state = 'CLOSED'`).
       - If `--dry-run` (default when `--execute` is omitted): simulate/preview against latest trade price (`get_stock_latest_trade`) and mark order `DRY_RUN` without touching Alpaca or closing the live position.
  3. **Execute `Buy` & `TopUp` Orders (1x Buying-Power Clamped):**
     - Refresh Alpaca account `effective_bp = min(effective_buying_power, non_marginable_buying_power)` (using `cash` / `non_marginable_buying_power` fallback if fields are absent, matching `aziz` and `one-hour-trade` non-leveraged 1x cash clamping) after sells settle/cancel.
     - For each pending `Buy` / `TopUp`:
       - Fetch live price via `StockLatestTradeRequest`.
       - Compute `max_affordable = math.floor(available_bp / (live_px * (1.0 + fee_rate)))` and clamp `qty = min(planned_shares, max_affordable)`. Mark `EXPIRED` (`"Insufficient buying power"`) if `qty < 1`.
       - If `--execute`:
         - For `TopUp` with an existing `pos.stop_order_id`, cancel the old GTC stop order first so a unified GTC stop covering `old_shares + new_shares` can be placed after fill.
         - Submit `MarketOrderRequest(symbol=sym, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.DAY, client_order_id=f"fbpa_{today}_{sym}_{action}_{order_id}")`, poll for `filled_avg_price` (fallback to live quote if still pending fill).
         - Create (`Buy`, storing `stop_loss_pct`, `stop_atr_mult`, `trailing_stop` on `positions`) or update (`TopUp`: keeping `entry_date` and `days_held` anchored) the `positions` row in SQLite.
         - If `pos.stop_loss_pct > 0` or `pos.stop_atr_mult > 0`: compute `stop_px = _compute_stop_price(ref_px, entry_atr, pos.stop_loss_pct, pos.stop_atr_mult)` (rounded to `$0.01`, clamped `< fill_px - $0.01`), submit `StopOrderRequest(symbol=sym, qty=total_shares, side=OrderSide.SELL, time_in_force=TimeInForce.GTC, stop_price=round(stop_px, 2), client_order_id=f"fbpa_{today}_{sym}_stop_{order_id}")`, and save `stop_order_id` and `current_stop` in `positions`.
  4. **Trailing Stop Advance on Held `OPEN` Positions:**
     - For any remaining `OPEN` position not sold or topped up today, if `pos.trailing_stop` is enabled and `pos.stop_order_id` exists, compute `new_stop = round(_compute_stop_price(max(pos.entry_avg_price, pos.peak_close), pos.entry_atr, pos.stop_loss_pct, pos.stop_atr_mult), 2)`.
     - Only advance monotonically (`new_stop > current_stop + 0.01` and `new_stop < live_px - 0.01`): call `trading_client.replace_order_by_id(stop_order_id, ReplaceOrderRequest(stop_price=new_stop))` (updating `stop_order_id` to the replacement order's `id` returned by Alpaca) and persist `current_stop` in SQLite.

### 4. n8n Workflow (`n8n/fbpa-swing/FBPA_Swing.json`)
Timezone: `America/New_York`. Nodes:
- **Pass 1 (`16:05 ET`, cron `5 16 * * 1-5`):**
  1. `Post-Close Schedule (16:05 ET)` (`scheduleTrigger`)
  2. `Evaluate FBPA Daily` (`executeCommand` -> `python3 /workspace/aziz-stock-screener/n8n/fbpa-swing/scripts/evaluate_daily.py --check spus --mode fbpa --feed iex --stop-loss-pct 15.0 --json`)
  3. `Parse Daily Evaluation` (`code`)
  4. `Market Day?` (`if` -> false branch logs skipped run and ends quietly)
  5. `Log Daily Evaluation` (`executeCommand` -> `log_run.py log-eval`)
  6. `Has Actionable Orders?` (`if`) -> branches to `Send Post-Close Plan (Telegram)` vs `Send Post-Close Hold/Wait (Telegram)`
- **Pass 2 (`09:31 ET`, cron `31 9 * * 1-5`):**
  1. `Market Open Schedule (09:31 ET)` (`scheduleTrigger`)
  2. `Execute Pending FBPA Orders` (`executeCommand` -> `python3 /workspace/aziz-stock-screener/n8n/fbpa-swing/scripts/execute_orders.py --execute --feed iex --json`)
  3. `Parse Open Execution` (`code`)
  4. `Log Open Execution` (`executeCommand` -> `log_run.py log-exec`)
  5. `Has Execution Activity?` (`if`) -> branches to `Send Open Execution (Telegram)` vs `Send No Pending Orders (Telegram)`
- **Error Handling:**
  - `Error Trigger` (`errorTrigger`) -> `Log Workflow Error` (`executeCommand` -> `log_run.py log-error`)

## Engineering Calls Made (From Builder Check)
- **Allowed `--mode` set:** Restricted `evaluate_daily.py` to `fbpa`, `no-news`, and `finbert` (matching `fbpa_engine._VALID_MODES`), excluding `rules-only` because it is a SPY-only benchmark in `backtest.py`.
- **Strict next-day order expiry:** `evaluate_daily.py` resolves `target_exec_date` via Alpaca's trading calendar and `execute_orders.py` expires any `PENDING` order where `target_exec_date != today_et` (unless `--force` is passed).
- **Per-position stop persistence & `--no-compound` validation:** `stop_loss_pct`, `stop_atr_mult`, and `trailing_stop` are locked per position in `positions` so future CLI stop changes apply to new entries without breaking active trailing stops; `--no-compound` requires explicit `--equity > 0`.
- **1x buying-power clamping:** `execute_orders.py` clamps share counts against `min(effective_buying_power, non_marginable_buying_power)` (no margin leverage).

### 5. HTML Dashboard (`n8n/fbpa-swing/ui/server.py`, Port `5682`)
- Pure Python 3.12 stdlib (`http.server.ThreadingHTTPServer`, `sqlite3`, `html`, `urllib.parse`), matching `aziz/ui/server.py` and `one-hour-trade/ui/server.py`.
- `GET /health` -> `200 {"ok": true}`
- `GET /` -> Filterable dashboard with:
  - **KPI Summary Cards:** Runs, Evaluations, Open Positions, Closed Trades + Net P&L, Workflow Errors.
  - **Filters:** Date range (`from`, `to`), Pass (`eval_1605`, `exec_0931`, `error`), Node Status (`success`, `error`, `skipped`), Role (`held`, `candidate`), Action (`Buy`, `TopUp`, `Hold`, `Sell`, `Wait`), Order Status, Position State (`OPEN`, `CLOSED`), and Ticker search/checkboxes.
  - **Tables:** Positions (Active & Closed with `entry_date`, `entry_avg_price`, `peak_close`, `current_stop`, `days_held`, `exit_reason`, `net_pnl`), Orders (pending, submitted, filled, dry-run, stop IDs), Daily Evaluations (`q_t`, `p_mkt_t`, `delta_misprice`, `u_tilde`, `e_hat`, `e_min`, `action`, `rationale`), and Node Execution Events.

### 6. Docker Compose & Documentation Updates
- [n8n/docker-compose.yml](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/docker-compose.yml):
  - Add `FBPA_DB_PATH=/workspace/logs/fbpa-swing/fbpa_logs.db` to `n8n` environment.
  - Add `fbpa-ui` service (`python:3.12-alpine`, `user: "1000:1000"`, port `5682:5682`, `LOG_DB_PATH=/workspace/logs/fbpa-swing/fbpa_logs.db`, mounting `./fbpa-swing/ui:/app:ro` and `./fbpa-swing/logs:/workspace/logs/fbpa-swing:rw`, healthcheck on `http://127.0.0.1:5682/health`).
- [n8n/README.md](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/README.md) & [n8n/fbpa-swing/README.md](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/fbpa-swing/README.md): document the new `fbpa-swing` workflow, CLI flags, SQLite DB, and UI port `5682`.

## What Is Left to the Builder
- Exact HTML/CSS styling and table column formatting in `ui/server.py` (following the existing clean dark/light table style of `one-hour-trade/ui/server.py`).
- Exact helper extraction vs direct imports between `backtest.py` and `evaluate_daily.py` (`_fetch_all_bars`, `_fetch_all_news`, `_filter_fresh_news`, `rank_daily_candidates`, `_compute_prior_atr_lookup`, `_compute_stop_price`) so `build_colab_notebook.py` remains unbroken and `--check` continues to pass!
- Unit test fixtures and mocks in `tests/fbpa_swing/` covering `evaluate_daily.py`, `execute_orders.py`, `log_run.py`, `ui/server.py`, and `FBPA_Swing.json` schema/wiring validation.
