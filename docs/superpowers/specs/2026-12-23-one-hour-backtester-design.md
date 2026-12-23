# 1-Hour Trade Historical Backtester Design

## Intent & Why
Provide a historical point-in-time backtester in [n8n-1-hour-trade/scripts/backtest.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n-1-hour-trade/scripts/backtest.py) modeled on [n8n/scripts/backtest.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/scripts/backtest.py), letting the user evaluate *The 1-Hour Trade* strategy across any date range, ticker universe, and starting equity before deploying live paper capital.

The backtester imports and reuses the production strategy functions from `scan_runners.py`, `place_oto_order.py`, `manage_position.py`, and `log_run.py` so backtested rules cannot drift from live execution.

## Goals, Non-Goals, and Anti-Goals
- **Goals:**
  - Support CLI arguments matching [n8n/scripts/backtest.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/scripts/backtest.py) plus user-requested aliases: `[TICKERS ...]`, `--start-date` / `--start`, `--end` / `--end-date`, `--equity` (default `100000.0`), `--risk-pct` (default `2.0`, validated `1.0–3.0`), `--feed` (`sip` default, `iex` option), `--max-open-positions` (default `1` trade/day), `--no-compound`, `--limit-offset` (default `0.0`), `--resistance-action` (`tighten` default or `exit`), `--use-ai` / `--no-use-ai` + `--deepseek-model`, `--json`, `--csv`, `--db`, `--log-file`, `--no-log-file`, `-v`/`--quiet`.
  - Replay each trading day point-in-time with zero lookahead bias across the `09:45`, `09:47`, and `09:50 ET` ORB scan checkpoints (stopping once `max_open_positions` trades have been entered for the day).
  - Simulate Stop-Limit OTO entry fills (`entry_stop = 15m HOD + $0.01`, `entry_limit = entry_stop + limit_offset`), stale cancellation at `10:15 ET`, `09:46–10:30 ET` minute-by-minute stop advancement via `evaluate_stop_action`, and holding any open `DAY` trailing stop through `15:59 ET` close.
  - Report portfolio metrics (starting/ending equity, total return %, signals, filled trades, no-fills, invalid, win rate %, avg R, profit factor, max drawdown %) and export optional CSV, strict JSON (`allow_nan=False`), SQLite (`one_hour_logs.db` schema), and `.log` files.
- **Non-Goals:**
  - Modifying [n8n/scripts/backtest.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/scripts/backtest.py) or existing Aziz strategy rules.
  - Short selling (1-Hour Trade is long breakout only).
- **Anti-Goals:**
  - Never introduce lookahead bias (2y weekly and 1y daily bars strictly exclude the current week/day; `09:45`/`09:47`/`09:50 ET` scans see only completed `1m` bars `< cp_dt`; stop updates only apply to bars *after* the bar that triggered the move).
  - Never write backtest data into the live `/workspace/logs/one_hour_logs.db` unless `--db` explicitly points there.

## Approaches Considered
1. **Approach 1 (Chosen): Dedicated `n8n-1-hour-trade/scripts/backtest.py`** — Reuses `scan_runners.py`, `place_oto_order.py`, `manage_position.py`, and `log_run.py` directly inside `n8n-1-hour-trade/`, matching `n8n/scripts/backtest.py`'s CLI UX while remaining decoupled from Aziz logic.
2. **Approach 2: Add `--strategy one-hour` to `n8n/scripts/backtest.py` (Rejected)** — Bloats a 1,469-line file and mixes incompatible schemas and strategy constraints.

## Architecture & Simulation Details

### 1. CLI & Defaults
- `--start-date` / `--start` (`dest="start"`, default `end - 30 days`, `YYYY-MM-DD`).
- `--end` / `--end-date` (`dest="end"`, default yesterday ET, `YYYY-MM-DD`).
- `--equity` (default `100000.0`).
- `--risk-pct` (default `2.0`, validated `1.0 <= risk_pct <= 3.0`).
- `--feed` (`choices=["sip", "iex"]`, default `"sip"`).
- `--max-open-positions` (default `1`, `>= 1`; caps total entries placed per trading day, pending or filled, and prevents duplicate re-selection of any symbol already attempted that day).
- `--limit-offset` (default `0.0`, `>= 0.0`).
- `--resistance-action` (`choices=["tighten", "exit"]`, default `"tighten"`).
- `--no-compound`, `--use-ai` (`BooleanOptionalAction`, default `False`), `--deepseek-model` (default `"deepseek-chat"`), `--json`, `--csv`, `--db`, `--log-file` (default `n8n-1-hour-trade/logs/backtest_YYYYMMDD_HHMMSS.log` or `/workspace/logs/...`), `--no-log-file`, `-v`, `-q`.
- Strict no-emoji rule across all output, logs, CSV, and docs.

### 2. Zero-Lookahead Data Loading & Pre-Filtering
- Resolve universe via `get_runner_universe(trading_client)` unless `tickers` positional arguments are provided.
- Fetch trading calendar days `[start_date, end_date]` (via Alpaca calendar or daily SPY benchmark bars, matching `n8n/scripts/backtest.py`).
- Fetch batched daily bars (`[start_date - 380d, end_date]`) and weekly bars (`[start_date - 735d, end_date]`) once upfront (`BARS_BATCH_SIZE = 200`).
- On each trading day `D` (for full-market scans without `custom_symbols`): use a **superset** pre-filter on day `D`'s daily bar (`day_low <= 10.0`, `day_high >= 1.0`, `day_volume >= 30_000`, `day_high >= prev_close * 1.04`). Because this only eliminates symbols that mathematically *could never* meet `$1–$10`, `>= 30k` volume, and `+4%` at any point on day `D`, it introduces zero lookahead bias while reducing 1m bar fetches to only active daily movers.
- Fetch `1m` bars in batched chunks covering `[D - 32 calendar days, D 15:59 ET]` (cached per `(symbol, date)` across the backtest window so overlapping 20-day RVOL windows are not re-downloaded).

### 3. Point-in-Time Scan & Qualification (`09:45`, `09:47`, `09:50 ET`)
- Because Alpaca `1m` bars are timestamped at bar **open** time (the `09:45:00` bar spans `09:45:00–09:45:59 ET`), each checkpoint `cp_time` in `(09:45, 09:47, 09:50)` slices strictly **completed** bars `bar_time < cp_dt` (e.g., `09:30..09:44` at `09:45`) and passes `cp_dt - timedelta(minutes=1)` to `compute_tod_rvol`:
  - Derive snapshot price/vol from the latest completed `1m` bar `< cp_dt` and cumulative `09:30..cp_dt` volume.
  - When `custom_symbols` is NOT set: enforce `$1.00 <= price <= $10.00`, `cum_vol >= 30_000`, `pct_change >= 4.0%`, and require `scan_match is not None`.
  - When `custom_symbols` IS set: bypass the `$1–$10` / `30k` / `+4%` prefilter and allow `"MANUAL"` `scan_match` fallback (matching `scan_runners.py::_snapshot_to_candidate`).
  - Slice `sym_weekly` strictly `< week_start` (Monday of `D`) and `sym_daily` strictly `< D`, resample completed `1m` bars `< cp_dt` to `5m`, and call `extract_opening_range(today_1m_completed, cp_dt)` and `evaluate_flags_and_levels(...)`.
  - Rank `QUALIFIED` candidates (`Status == "QUALIFIED"`) by Green Flag count, `PRIMARY` RVOL priority, and `rr_ratio` (excluding any symbol already attempted earlier on day `D`).
  - If `--use-ai` is enabled, fetch bounded `72h` Alpaca news up to `cp_dt` and evaluate with DeepSeek (falling back to deterministic ranking on error).
  - Track `committed_notional` across active slots on day `D` and pass `buying_power = max(0.0, sim_equity - committed_notional)` to `build_oto_plan(..., equity=sim_equity, ...)`.

### 4. Intraday Stop-Limit OTO + Stop-Advance Simulation
- Each entered trade simulates `1m` bars starting at `bar_time >= cp_dt` (so the `09:45` bar is the first active bar after the `09:45` scan) through `15:59 ET`:
  - **Pending Entry (unfilled):**
    - If `bar_time >= 10:15 ET` (`cancel_stale_after`): cancel unfilled order (`status = "no_fill"`, `exit_time = "10:15"`).
    - Check Stop-Limit trigger: triggers when `bar.high >= entry_stop` AND fills only if `bar.low <= entry_limit` (if `bar.open > entry_limit`, price gapped above limit and does not fill on that bar). Fill price = `round(min(entry_limit, max(entry_stop, bar.open)), 2)`.
    - Same-bar conservative stop priority: on the fill bar, if `bar.low <= stop_loss`, exit immediately at `stop_loss` (`status = "loss"`).
  - **Filled Position:**
    - First check stop hit on current bar: if `bar.low <= current_stop`, exit at `round(min(bar.open, current_stop), 2)` (`status = "win"` if `exit_price > fill_price` else `"loss"`).
    - If still open and `bar_time <= 10:30 ET`: pass `1m` bars from `fill_dt` through `bar_ts` to `evaluate_stop_action(trade_state, bars_slice, bar.close, next_resistance, resistance_action)`:
      - `"move_breakeven"` / `"trail_hod"` / `"tighten_resistance"`: advance `current_stop = new_stop` (applies starting on the *next* bar), update `be_moved`, `highest_hod`.
      - `"exit_resistance"`: exit at `round(bar.close, 2)` (`status = "win"` if `exit_price > fill_price` else `"loss"`).
    - After `10:30 ET`: keep `current_stop` active without advancing; if still open at the final bar (`<= 15:59 ET`), close at that bar's `close` (`status = "eod_close"`).
- Compute `pnl = round((exit_price - fill_price) * qty, 2)` and `r_multiple = round((exit_price - fill_price) / risk_per_share, 2)`.

### 5. Outputs & Artifacts
- Files:
  - Create: `n8n-1-hour-trade/scripts/backtest.py`
  - Create: `tests/one_hour_trade/test_backtest.py`
  - Modify: `n8n-1-hour-trade/README.md` (add Historical Backtesting section with CLI examples).

## What's Left to the Builder
- Exact 1m bar caching granularity (e.g., per-symbol date-range fetch coalescing across consecutive trading days) and table formatting (`tabulate` with plain-text fallback).
