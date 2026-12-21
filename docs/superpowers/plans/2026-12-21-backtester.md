# Pipeline Historical Backtester Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `scripts/backtest.py` (synced to `n8n/scripts/backtest.py`) to backtest the two-pass Andrew Aziz pipeline (`08:45 ET`, optional DeepSeek catalyst filter, `09:35 ET`, and `2:1` bracket trade simulation) with toggleable `--use-ai`, `--spus`, and `--allow-short` flags, plus unit tests and live container verification.

**Architecture:** `scripts/backtest.py` reuses pure calculation and universe helpers from `scripts/scan_gappers.py` and SQLite/AI-parsing helpers from `scripts/log_run.py`. It pre-fetches daily bars once across `[start - 35d, end]`, replays each NYSE trading day (`SPY` calendar) strictly point-in-time with no look-ahead bias, simulates `09:36-16:00 ET` 1-minute fills/exits conservatively, and reports portfolio statistics with optional `--json`, `--csv`, and `--db` exports.

**Tech Stack:** Python 3.12 (`alpaca-py`, `pandas`, `tabulate`, stdlib `urllib.request`, `argparse.BooleanOptionalAction`, `csv`, `json`, `sqlite3`, `zoneinfo`, `unittest`).

**Spec:** [docs/superpowers/specs/2026-12-21-backtester-design.md](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/docs/superpowers/specs/2026-12-21-backtester-design.md)

## Global Constraints

- Toggleable `argparse.BooleanOptionalAction` flags (`default=False`): `--use-ai`/`--no-use-ai`, `--spus`/`--no-spus`, `--allow-short`/`--no-allow-short`.
- `--feed` supports `sip` and `iex`, defaulting to `sip`; `--no-price-filter` overrides the default `$10-$100` check.
- Strict point-in-time isolation: `08:45 ET` uses completed daily bars `< D`, 1-min bars `04:00-08:45 ET`, and `NewsRequest(..., end=D 08:45 ET)`; `09:35 ET` uses 1-min bars `04:00-09:35 ET` and re-qualifies/re-sorts `watchlist` by `max(|Gap %|, |3D Move %|)`.
- Conservative fill rule: if both stop-loss and take-profit touch in the same 1-minute bar, stop-loss triggers first (`loss`).
- Filled-trade metrics: `Trades`, `Win Rate %`, `Avg R`, and `Profit Factor` cover filled trades only; `Signals` and `No-Fills` are reported separately.
- Keep `scripts/backtest.py` and `n8n/scripts/backtest.py` byte-identical; never write to live `n8n/logs/screener_logs.db` unless `--db` explicitly specifies it.
- Strictly no emojis in any code or documentation.

## Review Focus

- Same-bar stop and target touch in `09:36-16:00 ET` 1-minute bars (including the entry fill bar itself) -> `simulate_bracket_trade` must conservatively exit at `stop_price` (`loss`), never take-profit.
- Limit entry never touched during `09:36-16:00 ET` -> `simulate_bracket_trade` returns `status="no_fill"`, `pnl=0.0`, excluded from `Trades`/`Win Rate %`/`Avg R`/`Profit Factor`, counted in `Signals` and `No-Fills`.
- Pre-market `08:45 ET` bar vs `09:35 ET` look-ahead contamination -> bars after `08:45 ET` on day `D` are invisible to `08:45 ET`, and daily bars on or after `D` are excluded from `calculate_daily_metrics`.
- `--use-ai` when `"No 72h Alpaca headline"` appears or DeepSeek API returns HTTP error / unformatted prose -> technical gappers without headlines stay eligible under the AI prompt, and API/parse errors fall back safely to the unpruned watchlist.
- `--spus`, `--allow-short`, and `--no-price-filter` combinations -> default off (`long` only, `$10-$100` enforced even for explicit tickers, full US universe) and toggling `--no-spus`/`--no-allow-short`/`--no-use-ai` explicitly disables each.

---

### Task 1: Core Simulation Engine (`evaluate_candidates_at_time`, `simulate_bracket_trade`, `compute_portfolio_metrics`)

**Files:**
- Create: `scripts/backtest.py`
- Test: `tests/test_backtest.py`

**Interfaces:**
- Consumes: `scripts/scan_gappers.py` (`MIN_PRICE`, `MAX_PRICE`, `MIN_GAP_PCT`, `MIN_PREMARKET_VOL`, `MIN_AVG_DAILY_VOL`, `MIN_ATR`, `MIN_3D_MOVE_PCT`, `MIN_RECENT_RVOL`, `STOP_BUFFER`, `calculate_daily_metrics`, `calculate_trade_plan`, `resolve_scan_symbols`), `scripts/place_order.py` (`MIN_STOP_DISTANCE`)
- Produces:
  - `fetch_bars_batched(data_client, symbols: list[str], timeframe, start, end, feed, batch_size: int = 200) -> pd.DataFrame`
  - `get_trading_days(data_client, start_date: date, end_date: date, feed) -> list[date]`
  - `evaluate_candidates_at_time(trade_date: date, as_of_time: time, daily_metrics_map: dict, prev_close_map: dict, minute_bars_df, max_dollar_risk: float, buying_power: float, allow_short: bool = False, enforce_price_filter: bool = True) -> list[dict]`
  - `simulate_bracket_trade(intraday_bars_df, ticker: str, side: str, ref_entry: float, vwap: float, equity: float, risk_pct: float, rr: float, buying_power: float) -> dict`
  - `compute_portfolio_metrics(trades: list[dict], starting_equity: float) -> dict`

- [ ] **Step 1: Write failing unit tests in `tests/test_backtest.py` for Task 1 functions**

Cover:
1. `test_evaluate_0845_ignores_post_0845_bars_and_enforces_price_filter`: synthetic 1-min bars with a spike at `09:31` prove `08:45 ET` only sees `<= 08:45`, and a `$150` stock is `FILTERED OUT` when `enforce_price_filter=True` and eligible when `False`.
2. `test_evaluate_0935_requalifies_faded_gap_and_resorts`: a gapper that fades below `2%` at `09:30` open becomes `FILTERED OUT` at `09:35 ET`, and remaining candidates sort by `max(|Gap %|, |3D Move %|)`.
3. `test_simulate_bracket_trade_same_bar_stop_priority_and_no_fill`: when fill bar touches both `stop_price` and `target_price`, outcome is `loss` at `stop_price`; when `LIMIT @ ref_entry` is never touched, outcome is `no_fill` (`pnl == 0.0`); tests EOD close exit and short stop/target directions.
4. `test_compute_portfolio_metrics_excludes_no_fills_from_win_rate`: 2 wins (`+2R`), 1 loss (`-1R`), 2 `no_fill` -> `signals=5`, `trades=3`, `no_fills=2`, `win_rate_pct=66.67`, `avg_r=1.0`, `profit_factor=4.0`, accurate `max_drawdown_pct`.

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests/test_backtest.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.backtest'`

- [ ] **Step 3: Implement core helpers in `scripts/backtest.py`**

Implement `fetch_bars_batched`, `get_trading_days`, `evaluate_candidates_at_time`, `simulate_bracket_trade`, and `compute_portfolio_metrics` in `scripts/backtest.py`:
- Reuse `calculate_daily_metrics`, `calculate_trade_plan`, and threshold constants from `scripts/scan_gappers.py`, and `MIN_STOP_DISTANCE` (`0.05`) from `scripts/place_order.py`.
- `evaluate_candidates_at_time`: filters `sym_min` strictly to `ts <= datetime.combine(trade_date, as_of_time, tzinfo=ET_TZ)`. At `08:45 ET`, `gap_ref` is last `<= 08:45` close (`prev_close` fallback); at `09:35 ET`, `use_today_open` uses `09:30` bar open (if present) and computes `5m OR` from `09:30-09:34` and `today_move_used` from `09:30-09:35`. Sorts qualifying rows by `max(|Gap %|, |3D Move %|)` descending.
- `simulate_bracket_trade`: validates stop side (`long` requires `stop < ref_entry`; `short` requires `stop > ref_entry`) and `stop_dist = round(abs(ref_entry - stop_price), 2) >= MIN_STOP_DISTANCE` (`0.05`). Walks `09:36-16:00 ET` bars: checks limit fill (`low <= ref_entry` for long / `high >= ref_entry` for short); once filled, checks stop before target on each bar from the fill bar through `16:00 ET`, falling back to last regular bar close (`eod_close`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m unittest tests/test_backtest.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add scripts/backtest.py tests/test_backtest.py
git commit -m "Add core historical backtest simulation engine and tests"
```

---

### Task 2: Orchestrator, Optional DeepSeek Replay, CLI & Exporters (`scripts/backtest.py` & `n8n/scripts/backtest.py`)

**Files:**
- Modify: `scripts/backtest.py`
- Create: `n8n/scripts/backtest.py`
- Modify: `tests/test_backtest.py`

**Interfaces:**
- Consumes: Task 1 functions, `scripts/scan_gappers.py` (`get_clients`, `resolve_scan_symbols`, `calculate_daily_metrics`, `DataFeed`), `scripts/log_run.py` (`parse_ai_decisions`, `handle_event`)
- Produces:
  - `fetch_historical_news(news_client, symbols: list[str], as_of_et: datetime, max_per_ticker: int = 2) -> dict[str, str]`
  - `evaluate_with_deepseek(candidates: list[dict], api_key: str, model: str = "deepseek-chat") -> dict[str, tuple[str, str]]`
  - `run_backtest(...) -> dict`
  - CLI entrypoint `main()` with `--start`, `--end`, `--spus`/`--no-spus`, `--allow-short`/`--no-allow-short`, `--use-ai`/`--no-use-ai`, `--no-price-filter`, `--feed`, `--equity`, `--risk-pct`, `--rr`, `--no-compound`, `--deepseek-model`, `--json`, `--csv`, `--db`

- [ ] **Step 1: Write failing tests in `tests/test_backtest.py` for orchestrator, AI replay, CLI flags, CSV/JSON/DB exports, and script parity**

Cover:
1. `test_fetch_historical_news_sets_explicit_end_timestamp`: verifies `NewsRequest` receives `end=as_of_et` and `start=as_of_et - 72h`.
2. `test_evaluate_with_deepseek_keeps_no_headline_and_falls_back_on_error`: verifies prompt states not to auto-discard `"No 72h Alpaca headline"` and returns `not_run` fallback when HTTP fails.
3. `test_run_backtest_end_to_end_with_toggles_and_exports`: mocked clients over 2 trading days exercising `--spus`, `--allow-short`, `--use-ai`, `--csv`, `--db`, and `--json`, confirming `scripts/backtest.py` and `n8n/scripts/backtest.py` are byte-identical and `BooleanOptionalAction` toggles `--no-spus`, `--no-allow-short`, `--no-use-ai` all parse cleanly.

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests/test_backtest.py -v`
Expected: FAIL with `ImportError` / `AttributeError` (`run_backtest` not defined)

- [ ] **Step 3: Implement `fetch_historical_news`, `evaluate_with_deepseek`, `run_backtest`, `main()` in `scripts/backtest.py` and copy to `n8n/scripts/backtest.py`**

- `fetch_historical_news`: mirrors `scan_gappers.fetch_72h_news` with explicit `end=as_of_et` (`start=as_of_et - timedelta(hours=72)`).
- `evaluate_with_deepseek`: posts to `https://api.deepseek.com/chat/completions` (`temperature=0`) using `DEEPSEEK_API_KEY`; system prompt instructs model to evaluate *only* the supplied JSON/headlines (no outside memory), keep strong technical gappers when `"No 72h Alpaca headline"` is shown, and list kept picks plus `Discarded:` lines; parses via `parse_ai_decisions`.
- `run_backtest`: pre-fetches daily bars across `[start - 35d, end]`; iterates trading days `D`; applies liquid pre-filter (`avg_vol >= 500k`, `atr >= 0.50`, `5 <= prev_close <= 150`) on full-market runs before fetching `04:00-16:00 ET` 1-min bars; executes `08:45` -> top 5 -> optional `--use-ai` -> `09:35` refresh -> `actionable[0]` -> `simulate_bracket_trade`; optionally exports CSV / SQLite (`handle_event`) / JSON.
- Copy `scripts/backtest.py` to `n8n/scripts/backtest.py`.

- [ ] **Step 4: Run full test suite and parity check**

Run: `python3 -m unittest discover -s tests -v && diff -u scripts/backtest.py n8n/scripts/backtest.py`
Expected: PASS (all tests green, empty diff)

- [ ] **Step 5: Commit**

```bash
git add scripts/backtest.py n8n/scripts/backtest.py tests/test_backtest.py
git commit -m "Add backtest orchestrator, optional DeepSeek replay, CLI, and exports"
```

---

### Task 3: Documentation & Live Container Smoke Verification on `user-HP-PC`

**Files:**
- Modify: `README.md:68-86`
- Modify: `n8n/README.md:66-76`
- Remote host `user-HP-PC` (`100.123.182.63`): `~/Desktop/n8n/scripts/backtest.py`

**Interfaces:**
- Consumes: `scripts/backtest.py` CLI from Task 2

- [ ] **Step 1: Document `scripts/backtest.py` usage and toggles in `README.md` and `n8n/README.md`**

Add CLI examples showing `--start`, `--end`, `--spus`/`--no-spus`, `--allow-short`/`--no-allow-short`, `--use-ai`/`--no-use-ai`, `--feed sip`, `--csv`, and `--db`.

- [ ] **Step 2: Sync `n8n/scripts/backtest.py` to `user-HP-PC` and run live smoke backtest inside `n8n` container**

Run:
- `scp n8n/scripts/backtest.py user@100.123.182.63:~/Desktop/n8n/scripts/backtest.py`
- `ssh user@100.123.182.63 "docker exec n8n python3 /workspace/aziz-stock-screener/scripts/backtest.py --spus --start 2026-12-16 --end 2026-12-18 --json"`
Expected: exits 0, outputs valid JSON with `summary` metrics (`signals`, `trades`, `no_fills`, `win_rate_pct`, `avg_r`, `profit_factor`, `max_drawdown_pct`, `ending_equity`) and `trades` list.

- [ ] **Step 3: Run full local test suite and commit**

Run: `python3 -m unittest discover -s tests -v`
Expected: PASS

```bash
git add README.md n8n/README.md docs/superpowers/specs/2026-12-21-backtester-design.md docs/superpowers/plans/2026-12-21-backtester.md
git commit -m "Document backtester CLI and add backtester design and plan docs"
```
