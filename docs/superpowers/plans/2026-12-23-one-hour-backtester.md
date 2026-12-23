# 1-Hour Trade Historical Backtester Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a zero-lookahead historical backtester in `n8n-1-hour-trade/scripts/backtest.py` that replays *The 1-Hour Trade* 15m ORB strategy (`$1–$10`, `30x` TOD RVOL / `+6%`, strict Green/Red flags, `3:1` R:R, OTO stop-limit fill, and `09:46–10:30 ET` stop advancing) with `--start-date`/`--start`, `--end`, `--equity`, `--feed sip`, `--max-open-positions 1`, CSV/JSON/SQLite/log outputs, and unit tests.

**Architecture:** `n8n-1-hour-trade/scripts/backtest.py` imports and reuses `scan_runners.py`, `place_oto_order.py`, `manage_position.py`, and `log_run.py` cleanly via `importlib` / relative module loading (no `sys.modules["scripts"]` collision). Daily and weekly bars load upfront in batches, a zero-lookahead daily superset filter narrows the full US market universe to active movers, `1m` bars are fetched/cached for `09:30–16:00 ET` + trailing 20 trading days, and each day runs an interleaved `09:45` -> `09:47` -> `09:50` simulation.

**Tech Stack:** Python 3.12, `alpaca-py`, `pandas`, `tabulate` (optional fallback), `sqlite3`, `unittest`.

**Spec:** [docs/superpowers/specs/2026-12-23-one-hour-backtester-design.md](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/docs/superpowers/specs/2026-12-23-one-hour-backtester-design.md)

## Global Constraints
- Strictly no emojis anywhere in code, logs, CSV, JSON, tests, or `README.md`.
- Never write backtest data into live `/workspace/logs/one_hour_logs.db` unless `--db` explicitly specifies it.
- Default `--feed sip`, `--equity 100000.0`, `--risk-pct 2.0` (`1.0 <= risk_pct <= 3.0`), `--max-open-positions 1`, `--resistance-action tighten`, `--limit-offset 0.0`, `--use-ai False`.
- Support `--start-date` / `--start` (`dest="start"`) and `--end` / `--end-date` (`dest="end"`).
- Strict zero lookahead: checkpoint `cp_dt` slices `bar_time < cp_dt` (`09:30..09:44` at `09:45`), `compute_tod_rvol` receives `cp_dt - timedelta(minutes=1)`, simulation starts at `bar_time >= cp_dt`, weekly bars strictly `< week_start`, daily bars strictly `< trade_date`, and stop updates take effect on bars strictly after the triggering bar.
- Test loader in `tests/one_hour_trade/test_backtest.py` must load `n8n-1-hour-trade/scripts/*.py` via `importlib.util.spec_from_file_location` with unique module names (matching sibling tests in `tests/one_hour_trade/`).
- Use `python3 -m unittest` (not `pytest`).

## Review Focus
- Gap above `entry_limit` on entry bar (`bar.open > entry_limit` and `bar.low > entry_limit`): Stop-Limit entry must NOT fill when price never trades `<= entry_limit`; if `bar.low <= entry_limit` and `bar.low <= stop_loss` on the fill bar, exit conservatively at `stop_loss` (`status="loss"`). (Pinned in Task 1)
- Completed-bar scan boundary (`< cp_dt`) and non-retroactive stop advance: `09:45:00` bar must NOT leak into the `09:45` scan, and raising `current_stop` at bar `t` must only apply on bars `> t`. (Pinned in Task 1)
- Interleaved `--max-open-positions 2` buying power and duplicate symbol guard: slot 2 must receive `max(0.0, sim_equity - committed_notional)` and never re-enter a symbol already attempted on the same day. (Pinned in Task 2)
- Superset pre-filter with gap-ups from `< $1.00` (`prev_close = $0.80` -> `day_low=$1.05, day_high=$2.20`): daily pre-filter must evaluate `day_low <= 10.0 and day_high >= 1.0`, not `prev_close >= 1.0`. (Pinned in Task 2)
- CLI alias/bounds & zero emojis: `--start-date` and `--start` both work; `--start > --end` or `--risk-pct` outside `[1.0, 3.0]` exits non-zero; zero emojis in `backtest.py`, `test_backtest.py`, and `README.md`. (Pinned in Task 2 & Task 3)

---

### Task 1: Core Simulation, Point-in-Time Checkpoint Evaluator & Portfolio Metrics (`backtest.py`)

**Files:**
- Create: `n8n-1-hour-trade/scripts/backtest.py`
- Create: `tests/one_hour_trade/test_backtest.py`

**Interfaces:**
- Consumes: `scan_runners.py` (`compute_tod_rvol`, `classify_scan_match`, `extract_opening_range`, `evaluate_flags_and_levels`, `validate_risk_pct`, `MIN_PRICE`, `MAX_PRICE`, `MIN_TODAY_VOL`, `PRIMARY_GAIN_PCT`, `ET_TZ`); `place_oto_order.py` (`build_oto_plan`); `manage_position.py` (`evaluate_stop_action`).
- Produces (in `n8n-1-hour-trade/scripts/backtest.py`):
  - `load_sibling_module(module_filename: str, alias: str)` (loads sibling scripts cleanly without `sys.modules["scripts"]` collision)
  - `simulate_one_hour_trade(symbol: str, plan: dict, day_1m_bars: pd.DataFrame, submit_dt: datetime, next_resistance: float | None, resistance_action: str = "tighten", cancel_stale_time: time = time(10, 15)) -> dict`
  - `evaluate_checkpoint(trade_date: date, cp_time: time, day_1m_bars_by_sym: dict[str, pd.DataFrame], hist_1m_by_sym: dict[str, pd.DataFrame], weekly_by_sym: dict[str, pd.DataFrame], daily_by_sym: dict[str, pd.DataFrame], prev_close_map: dict[str, float], custom_symbols: list[str] | None = None, max_rvol_days: int = 20) -> list[dict]`
  - `compute_portfolio_metrics(trades: list[dict], starting_equity: float) -> dict`

- [ ] **Step 1: Write failing unit tests for simulation, checkpoint evaluation, and metrics**

In `tests/one_hour_trade/test_backtest.py`, test:
- `test_simulate_stop_limit_gap_skip_and_conservative_fill_and_stale_cancel`:
  - Bar `09:45` gaps over `entry_limit` (`open=5.25, low=5.20 > entry_limit=5.16`) -> does NOT fill.
  - Bar `09:46` touches `entry_limit` (`open=5.10, high=5.18, low=5.09`) -> fills at `5.16`; verifies same-bar `low <= stop_loss` exits immediately at `stop_loss` (`status="loss"`).
  - Unfilled order reaching `10:15 ET` bar -> cancels as `status="no_fill"`, `exit_time="10:15"`.
- `test_simulate_advances_breakeven_trails_hod_and_holds_day_stop_past_1030`:
  - Verifies `evaluate_stop_action` advances stop to break-even after pullback resumption, raises stop on new HOD (applying only to bars *after* the triggering bar), stops trailing after `10:30 ET`, and carries the `DAY` stop to `15:59 ET` `eod_close` (or hits raised stop -> `status="win"`).
  - Also tests `resistance_action="exit"` closing at bar `close`.
- `test_evaluate_checkpoint_excludes_cp_dt_bar_and_handles_custom_symbols`:
  - Includes a `09:45:00` bar with `high=9.99`; asserts `evaluate_checkpoint(..., cp_time=time(9, 45))` strictly slices `< 09:45:00` (`15m HOD` unaffected by `9.99`) and excludes `custom_symbols` from `$1–$10`/`30k`/`+4%` rejection while gating full-market scans on those bounds.
- `test_compute_portfolio_metrics_excludes_no_fills_from_win_rate`:
  - Mixed `win`, `loss`, `eod_close`, `no_fill`, `invalid` trades -> asserts exact `ending_equity`, `total_return_pct`, `signals`, `trades`, `no_fills`, `invalid`, `win_rate_pct`, `avg_r`, `profit_factor`, `max_drawdown_pct`.

- [ ] **Step 2: Run tests to verify failure (RED)**

Run: `python3 -m unittest tests/one_hour_trade/test_backtest.py -v`
Expected: FAIL (`FileNotFoundError` / `ModuleNotFoundError`).

- [ ] **Step 3: Implement Task 1 functions in `n8n-1-hour-trade/scripts/backtest.py`**

Create `n8n-1-hour-trade/scripts/backtest.py` with clean sibling loading (`load_sibling_module`), logging helpers (`default_log_path`, `configure_logging`), `simulate_one_hour_trade`, `evaluate_checkpoint`, and `compute_portfolio_metrics`. Keep all output strictly ASCII / zero emojis.

- [ ] **Step 4: Run tests to verify passing (GREEN)**

Run: `python3 -m unittest tests/one_hour_trade/test_backtest.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add n8n-1-hour-trade/scripts/backtest.py tests/one_hour_trade/test_backtest.py
git commit -m "feat(1hr-trade): add backtest simulation core, checkpoint evaluator, and metrics"
```

---

### Task 2: Orchestrator, Superset Pre-Filter, AI/News, Exports & CLI (`backtest.py`)

**Files:**
- Modify: `n8n-1-hour-trade/scripts/backtest.py`
- Modify: `tests/one_hour_trade/test_backtest.py`

**Interfaces:**
- Consumes: Task 1 functions (`simulate_one_hour_trade`, `evaluate_checkpoint`, `compute_portfolio_metrics`, `load_sibling_module`); `scan_runners.get_runner_universe`, `log_run.handle_event`, `log_run.parse_ai_decisions`.
- Produces (in `n8n-1-hour-trade/scripts/backtest.py`):
  - `daily_superset_filter(day_bar: pd.Series, prev_close: float) -> bool`
  - `get_trading_days(data_client, start_date: date, end_date: date, feed: DataFeed) -> list[date]`
  - `fetch_bars_batched(data_client, symbols: list[str], timeframe: TimeFrame, start_dt: datetime, end_dt: datetime, feed: DataFeed) -> pd.DataFrame`
  - `run_backtest(...) -> dict`
  - `build_arg_parser() -> argparse.ArgumentParser` and `main() -> None`

- [ ] **Step 1: Write failing tests for daily superset pre-filter, interleaved multi-slot orchestration, exports, and CLI**

Add tests to `tests/one_hour_trade/test_backtest.py`:
- `test_daily_superset_filter_captures_sub_dollar_gap_up_and_drops_flat_days`:
  - `prev_close=0.80`, `day_low=1.05`, `day_high=2.20`, `volume=50_000` -> `True`.
  - `prev_close=5.00`, `day_low=4.90`, `day_high=5.15`, `volume=50_000` (`+3% < +4%`) -> `False`.
  - `prev_close=12.00`, `day_low=10.50`, `day_high=14.00`, `volume=100_000` -> `False`.
- `test_run_backtest_single_trade_default_and_interleaved_two_slots_and_exports`:
  - Runs a 2-day mocked `run_backtest`: Day 1 tests default `max_open_positions=1` (takes only #1 ranked candidate, verifies compounding on Day 2) and writes `--csv`, `--db` (isolated temp SQLite verified via `runs`/`stock_picks`/`trades` tables without touching live DB), and `--log-file`.
  - Tests `max_open_positions=2` across `09:45` + `09:47` checkpoints: verifies slot 1's `committed_notional` reduces slot 2's `buying_power`, and slot 1's symbol is never re-entered at `09:47`/`09:50`.
- `test_cli_aliases_start_date_end_date_defaults_and_bounds`:
  - Verifies `--start-date 2026-12-01 --end 2026-12-18 --equity 50000 --json --no-log-file` works and defaults `feed="sip"`, `max_open_positions=1`.
  - Verifies `--start 2026-12-10 --end 2026-12-01` and `--risk-pct 4.0` exit non-zero cleanly.

- [ ] **Step 2: Run tests to verify failure (RED)**

Run: `python3 -m unittest tests/one_hour_trade/test_backtest.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `daily_superset_filter`, `get_trading_days`, `fetch_bars_batched`, `run_backtest`, `build_arg_parser`, and `main()` in `n8n-1-hour-trade/scripts/backtest.py`**

Include `fetch_historical_news` + `evaluate_with_deepseek` for optional `--use-ai`, `_write_trades_csv`, SQLite logging via `log_run.handle_event` (`log-scan`, `log-ai`, `log-order`, `register-trade`, `log-manage`), strict `json.dumps(..., allow_nan=False)` for `--json`, and summary table output (`tabulate` fallback to plain text).

- [ ] **Step 4: Run tests to verify passing (GREEN)**

Run: `python3 -m unittest tests/one_hour_trade/test_backtest.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add n8n-1-hour-trade/scripts/backtest.py tests/one_hour_trade/test_backtest.py
git commit -m "feat(1hr-trade): add backtest orchestrator, cli flags, and exports"
```

---

### Task 3: Documentation (`README.md`) & Full Verification

**Files:**
- Modify: `n8n-1-hour-trade/README.md`
- Modify: `tests/one_hour_trade/test_backtest.py`

**Interfaces:**
- Consumes: CLI flags of `n8n-1-hour-trade/scripts/backtest.py` from Task 2.
- Produces: Section 7 "Historical Backtesting" in `n8n-1-hour-trade/README.md` + ASCII/no-emoji + CLI doc parity test.

- [ ] **Step 1: Write failing test checking `README.md` backtest docs and zero emojis across `backtest.py` / `README.md`**

Add `test_readme_documents_backtest_cli_and_no_emojis` to `tests/one_hour_trade/test_backtest.py` verifying `--start-date`, `--end`, `--equity`, `--feed sip`, `--max-open-positions`, and zero emoji characters across `n8n-1-hour-trade/scripts/backtest.py`, `tests/one_hour_trade/test_backtest.py`, and `n8n-1-hour-trade/README.md`.

- [ ] **Step 2: Run test to verify failure (RED)**

Run: `python3 -m unittest tests.one_hour_trade.test_backtest.TestBacktestDocs -v`
Expected: FAIL.

- [ ] **Step 3: Add Historical Backtesting section to `n8n-1-hour-trade/README.md`**

Document host and Docker example commands (`--start-date`, `--start`, `--end`, `--equity`, `--risk-pct`, `--feed sip|iex`, `--max-open-positions`, `--no-compound`, `--csv`, `--db`, `--json`, `--log-file`, `-v`/`-q`), strictly without emojis.

- [ ] **Step 4: Run full repository test suite**

Run: `python3 -m unittest discover -s tests -v`
Expected: PASS (all tests OK).

- [ ] **Step 5: Commit**

```bash
git add n8n-1-hour-trade/README.md tests/one_hour_trade/test_backtest.py
git commit -m "docs(1hr-trade): document historical backtester CLI and examples"
```
