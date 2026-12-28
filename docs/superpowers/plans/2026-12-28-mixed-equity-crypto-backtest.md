# Mixed 24/7 Equity + Crypto Backtest Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add 24/7 daily-bar crypto support (`universe_preset="crypto"`, `"spus_and_crypto"`, and mixed `"custom_tickers"`) to the FBPA Swing backtester and Colab notebook while comparing strictly to `SPY` and leaving live n8n untouched.

**Architecture:** Detect crypto pairs (`BASE/QUOTE`) cleanly alongside share-class equities (`BF/B -> BF.B`) in `universe.py`, handle UTC vs ET timestamps and weekend backward-filled `SPY` alignment in `fbpa_engine.py`, fetch crypto bars via `CryptoHistoricalDataClient` and map `BTC/USD <-> BTCUSD` news in `backtest.py` with fractional crypto sizing + weekend deferred equity slots + active holding-bar tracking, and expose the presets in `build_colab_notebook.py`.

**Tech Stack:** Python 3, `alpaca-py` (`StockHistoricalDataClient`, `CryptoHistoricalDataClient`, `NewsClient`), `pandas`, `unittest`.

**Spec:** `docs/superpowers/specs/2026-12-28-mixed-equity-crypto-backtest-design.md`

## Global Constraints

- Zero emojis and ASCII <= 127 in all builder/notebook files.
- Keep `evaluate_daily.py`, `execute_orders.py`, `log_run.py`, and `FBPA_Swing.json` US-equity behavior 100% intact.
- Preserve `normalize_symbol("BF/B") == "BF.B"` and all existing equity backtest math.
- Compare only against `SPY` benchmarks (`SPY Buy-and-Hold` and `SPY 1/20-Day MA`), with no extra benchmark columns.
- Deferred Friday equity `Buy` orders reserve slots over Sat/Sun (`projected_open`); deferred Friday equity `Sell` orders do NOT free slots until Monday open; `days_held` and closed `holding_days` count only active trading bars for each asset.

## Review Focus

- `normalize_symbol("BF/B")` -> `"BF.B"` vs `normalize_symbol("btc/usd")` -> `"BTC/USD"`; `is_crypto_symbol("BF/B")` -> `False`.
- Weekend crypto bars (`Sat/Sun`, `00:00Z`) parsed in UTC (never shifted back to `Fri ET` by `.astimezone(ET_TZ)`) with backward `SPY` carry-forward in `_compute_return_metrics` and `rank_daily_candidates`.
- Weekend equity `Sell` / `Buy` orders queued Friday stay deferred in `pending_orders` on Sat/Sun without incrementing `skipped_slot_or_cash_cap`, reserve `Buy` slots / withhold `Sell` slot freeing in Sat/Sun `projected_open`, and execute cleanly at Monday open.
- `active_bars_held` matches equity `holding_days` (`Fri open -> Mon open == 1`, `D1 -> D5 == 4`, `window_end == +1`) on both equity-only and mixed calendars.
- Fractional crypto quantities (`BTC/USD` ~ `$90k`) round to 8 decimals (`>= $1.00` notional) without ever exceeding available cash, while equities stay integer shares.

---

### Task 1: Crypto Symbology & Universe Resolution (`universe.py`)

**Files:**
- Modify: `n8n/fbpa-swing/scripts/universe.py`
- Test: `tests/fbpa_swing/test_universe.py`

**Interfaces:**
- Produces `is_crypto_symbol(symbol: str) -> bool`, `crypto_news_symbol(symbol: str) -> str`, `resolve_universe(check=..., tickers=..., universe_file=..., trading_client=..., cache_dir=..., cache_ttl_seconds=...)`

- [ ] **Step 1: Write failing tests in `tests/fbpa_swing/test_universe.py`** (crypto normalization keeping `BTC/USD` vs `BF/B -> BF.B`, `crypto_news_symbol`, stablecoin exclusion in `check="crypto"`, mixed `spus_and_crypto` & `tickers=["AAPL", "BTC/USD"]` filtering).
- [ ] **Step 2: Run `test_universe` to verify RED**.
- [ ] **Step 3: Implement helpers and universe presets in `n8n/fbpa-swing/scripts/universe.py`**.
- [ ] **Step 4: Run `test_universe` to verify GREEN**.
- [ ] **Step 5: Commit Task 1**.

### Task 2: UTC News Cutoffs & Backward `SPY` Carry-Forward (`fbpa_engine.py`)

**Files:**
- Modify: `n8n/fbpa-swing/scripts/fbpa_engine.py`
- Test: `tests/fbpa_swing/test_fbpa_engine.py`

**Interfaces:**
- Produces `build_causal_snapshot(..., asset_class: str | None = None)` (auto-detecting via `is_crypto_symbol(symbol)` when `asset_class is None` so callers keep identical signature), UTC `23:59:59Z` news cutoff for crypto vs `16:00 ET` for equity, and `merge_asof(..., direction="backward")` `SPY` alignment in `_compute_return_metrics`.

- [ ] **Step 1: Write failing tests in `tests/fbpa_swing/test_fbpa_engine.py`** (weekend `Sat/Sun` crypto `r_exc_5d` / `ar_t` carried forward vs Friday `SPY` close; crypto `23:59:59Z` news cutoff accepts `19:00 ET` = `00:00Z`-bounded day-D news while equity `16:00 ET` drops post-16:00 ET news).
- [ ] **Step 2: Run `test_fbpa_engine` to verify RED**.
- [ ] **Step 3: Implement UTC cutoff & `SPY` backward carry-forward in `fbpa_engine.py`**.
- [ ] **Step 4: Run `test_fbpa_engine` to verify GREEN**.
- [ ] **Step 5: Commit Task 2**.

### Task 3: Crypto Bars, Calendar, News Mapping, Ranking & 7-Day `SPY` Benchmark (`backtest.py`)

**Files:**
- Modify: `n8n/fbpa-swing/scripts/backtest.py`
- Test: `tests/fbpa_swing/test_backtest.py`

**Interfaces:**
- Produces `fetch_daily_bars_batched(data_client, symbols, start_date, end_date, feed, crypto_data_client=None)`, `get_trading_days(data_client, start_date, end_date, feed, symbols=None, crypto_data_client=None)`, `fetch_bounded_news` mapping `BTC/USD <-> BTCUSD`, weekend `SPY` carry-forward in `rank_daily_candidates` and `_simulate_single_spy_rule`, and `periods_per_year=365.0` vs `252.0`.

- [ ] **Step 1: Write failing tests in `tests/fbpa_swing/test_backtest.py`** (`CryptoBarsRequest` UTC dates without 1-day shift, `BTC/USD <-> BTCUSD` news mapping, weekend `rank_daily_candidates` scoring active crypto while skipping missing equities, `simulate_spy_benchmarks` carrying `SPY` over weekend `eval_days` with `365.0` annualization).
- [ ] **Step 2: Run `test_backtest` to verify RED**.
- [ ] **Step 3: Implement data, news, ranking, and benchmark updates in `backtest.py`**.
- [ ] **Step 4: Run `test_backtest` and `test_evaluate_daily` to verify GREEN**.
- [ ] **Step 5: Commit Task 3**.

### Task 4: Mixed Portfolio Fractional Sizing, Weekend Slot Deferral, Active Holding Bars & CLI (`backtest.py`)

**Files:**
- Modify: `n8n/fbpa-swing/scripts/backtest.py`
- Test: `tests/fbpa_swing/test_backtest.py`

- [ ] **Step 1: Write failing tests in `tests/fbpa_swing/test_backtest.py`** (mixed `AAPL + BTC/USD` weekend run verifying fractional `BTC/USD` sizing, Saturday/Sunday carry-forward of `AAPL` at Friday close without `days_held` bump or stop check, Friday `AAPL Sell`/`Buy` deferred slot reservation in Sat/Sun `projected_open`, Monday open execution of Friday equity orders, active `holding_days`, Sunday settlement at Friday `AAPL` close + Sunday `BTC/USD` close, and `--check crypto` / `--check spus_and_crypto` CLI flags).
- [ ] **Step 2: Run `test_backtest` to verify RED**.
- [ ] **Step 3: Implement mixed loop, fractional sizing, deferred orders, `active_bars_held`, and CLI flags in `backtest.py`**.
- [ ] **Step 4: Run full `test_backtest` & `test_evaluate_daily` to verify GREEN**.
- [ ] **Step 5: Commit Task 4**.

### Task 5: Colab Presets, Crypto Client Wiring & Full Verification (`build_colab_notebook.py`, `fbpa_swing_backtest_colab.ipynb`)

**Files:**
- Modify: `n8n/fbpa-swing/scripts/build_colab_notebook.py`
- Regenerate: `n8n/fbpa-swing/fbpa_swing_backtest_colab.ipynb`
- Test: `tests/fbpa_swing/test_build_colab_notebook.py`

- [ ] **Step 1: Write failing tests in `tests/fbpa_swing/test_build_colab_notebook.py`** (`universe_preset` allows `"crypto"` and `"spus_and_crypto"`, `parse_tickers_input("btc/usd, AAPL")` -> `["BTC/USD", "AAPL"]`, Cell 4 instantiates `CryptoHistoricalDataClient` and forwards `crypto_data_client` into `get_trading_days`, `fetch_daily_bars_batched`, and `run_backtest`).
- [ ] **Step 2: Run `test_build_colab_notebook` to verify RED**.
- [ ] **Step 3: Update `build_colab_notebook.py` and regenerate `fbpa_swing_backtest_colab.ipynb`**.
- [ ] **Step 4: Run full regression suite** (`tests/fbpa_swing`, `--check`, `tests.test_workflows`).
- [ ] **Step 5: Commit Task 5**.
