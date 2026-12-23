# 1-Hour Trade High Volume Runner n8n Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a self-contained n8n automation pipeline in `n8n-1-hour-trade/` implementing The 1-Hour Trade High Volume Runner strategy (`$1–$10` scanning, strict Green/Red flag qualification, 15m ORB stop-limit OTO execution on Alpaca Paper, `09:46–10:30 ET` stop advancement, SQLite logging, and HTML dashboard).

**Architecture:** Python `alpaca-py` + `pandas` CLI scripts handle Phase 1 scanning, Phase 2 multi-timeframe qualification, Phase 3 `OrderClass.OTO` stop-limit placement, Phase 4 `ReplaceOrderRequest` stop trailing, and SQLite WAL logging. An importable n8n workflow (`One_Hour_Trade.json`) orchestrates the `09:35–09:40 ET` preview, `09:45–09:50 ET` entry (with optional SearXNG + LLM sanity check), `09:46–10:30 ET` management loop, Telegram alerts, and Error Trigger, paired with a stdlib HTTP dashboard on port `5681`.

**Tech Stack:** Python 3.12, `alpaca-py`, `pandas`, `tabulate`, `sqlite3` (WAL), `http.server`, `unittest`, Node.js (for JS Code node tests), n8n, Docker Compose, SearXNG.

**Spec:** [docs/superpowers/specs/2026-12-23-one-hour-trade-pipeline-design.md](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/docs/superpowers/specs/2026-12-23-one-hour-trade-pipeline-design.md)

## Global Constraints
- Strictly no emojis anywhere in code, UI HTML, Telegram templates, workflow JSON, or documentation.
- Strictly Alpaca Paper Trading (`TradingClient(..., paper=True)`); never place market orders to chase entries.
- Default market data feed is `--feed iex` (matching `n8n/scripts/scan_gappers.py`), with `--feed sip` supported via CLI flag.
- Risk per trade must validate `1.0 <= risk_pct <= 3.0` (default `2.0%`), `reward_to_risk >= 3.0`, `>= 1` Green Flag, `0` Red Flags (hard-disqualifying), and `current_price < entry_stop`.
- At `10:15 ET`, cancel stale unfilled `1hr_` entry orders; at `10:30 ET`, leave open `TimeInForce.DAY` trailing stop-loss orders active on Alpaca.
- Use `python3 -m unittest` (standard library `unittest`, not `pytest`) and `/usr/local/bin/node` for verification.
- Workflow `Execute Command` nodes invoke `/workspace/aziz-stock-screener/n8n-1-hour-trade/scripts/...`; standalone `docker-compose.yml` uses ports `5679` (n8n), `5681` (UI), and `127.0.0.1:8081` (SearXNG).

## Review Focus
- Sparse or zero 20-day `iex` time-of-day baseline volume (`avg_tod_volume <= 0`): `compute_tod_rvol` must return `None` without `ZeroDivisionError` or `NaN`/`Infinity` in JSON, falling back to `SECONDARY (+6%)` when `pct_change >= 6.0`. (Pinned in Task 1)
- Already-extended breakout (`current_price >= entry_stop`), tight stop (`risk_per_share < $0.05`), or maxed open slots (`>= 2` open positions + pending `1hr_` orders): must hard-reject before `submit_order`. (Pinned in Task 2 and Task 3)
- Unfilled parent `1hr_` entry order vs. filled position with child `STOP` order: `manage_position.py` must never call `replace_order_by_id` on an unfilled parent order, must cancel stale unfilled entries only at/after `10:15 ET`, and must never lower an existing stop price. (Pinned in Task 4)
- Corrupt/missing `--rows-file` or unparseable/errored AI output: `log_run.py` must still log cleanly without crashing the pipeline, and `Parse AI Selection` JS node must deterministically fall back to the top `QUALIFIED` setup. (Pinned in Task 5 and Task 7)
- Zero emojis across all generated files in `n8n-1-hour-trade/` and non-conflicting Docker ports (`5679`, `5681`, `8081`). (Pinned in Task 6 and Task 7)

---

### Task 1: Phase 1 Scanner (`scan_runners.py` — Universe, Price/Volume/Gap & 30x Time-of-Day RVOL)

**Files:**
- Create: `n8n-1-hour-trade/__init__.py`
- Create: `n8n-1-hour-trade/scripts/__init__.py`
- Create: `n8n-1-hour-trade/scripts/scan_runners.py`
- Create: `tests/one_hour_trade/__init__.py`
- Create: `tests/one_hour_trade/test_scan_runners.py`

**Interfaces:**
- Produces (in `n8n-1-hour-trade/scripts/scan_runners.py`):
  - Constants: `MIN_PRICE = 1.0`, `MAX_PRICE = 10.0`, `MIN_TODAY_VOL = 30_000`, `PRIMARY_GAIN_PCT = 4.0`, `PRIMARY_RVOL = 30.0`, `SECONDARY_GAIN_PCT = 6.0`, `ALLOWED_EXCHANGES = ("NYSE", "AMEX", "NASDAQ")`, `DEFAULT_RVOL_DAYS = 20`, `ET_TZ = ZoneInfo("America/New_York")`
  - `get_runner_universe(trading_client) -> list[str]`
  - `prefilter_snapshots(snapshots: dict, now_et: datetime | None = None) -> list[dict]`
  - `compute_tod_rvol(today_vol: int, hist_bars_df: pd.DataFrame, now_et: datetime, lookback_days: int = 20) -> float | None`
  - `classify_scan_match(pct_change: float, tod_rvol: float | None) -> str | None`

- [ ] **Step 1: Write the failing unit tests for Phase 1 scanning and RVOL**

In `tests/one_hour_trade/test_scan_runners.py`, test:
- `test_get_runner_universe_filters_exchanges_and_alpha`: mocks `trading_client.get_all_assets` with NYSE, AMEX, NASDAQ, ARCA, OTC, and warrants/preferred symbols; asserts only active US equity alpha symbols on `NYSE`, `AMEX`, `NASDAQ` are returned.
- `test_prefilter_snapshots_price_volume_and_gain_bounds`: tests `$0.99` (drop), `$10.01` (drop), `$5.00` with `29_999` vol (drop), `$5.00` with `30_000` vol and `+3.9%` (drop), and `$1.00`/`$10.00` with `30_000` vol and `+4.0%` (keep).
- `test_compute_tod_rvol_time_of_day_window_and_sparse_baseline`: builds a DataFrame of 1m bars across 3 prior trading days with timestamps before and after `09:42 ET`; asserts `compute_tod_rvol(..., now_et=09:42 ET)` only sums bars `09:30 <= t <= 09:42 ET` and divides correctly; asserts empty/zero baseline returns `None` (no `ZeroDivisionError`).
- `test_classify_scan_match_primary_secondary_and_sparse`: asserts `(4.5, 30.0) -> "PRIMARY (30x RVOL)"`, `(6.5, 30.0) -> "PRIMARY+SECONDARY"`, `(6.0, None) -> "SECONDARY (+6%)"`, `(6.0, 5.0) -> "SECONDARY (+6%)"`, `(4.5, 29.9) -> None`, `(4.5, None) -> None`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m unittest tests/one_hour_trade/test_scan_runners.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'n8n-1-hour-trade'` or `ImportError`.

- [ ] **Step 3: Implement Phase 1 functions in `n8n-1-hour-trade/scripts/scan_runners.py`**

Create package `__init__.py` files and implement `get_runner_universe`, `prefilter_snapshots`, `compute_tod_rvol`, and `classify_scan_match` in `n8n-1-hour-trade/scripts/scan_runners.py`. Use `importlib` or `sys.path`-safe helper loading when package name has hyphens (`n8n-1-hour-trade` requires loading via `sys.path` to `n8n-1-hour-trade/scripts` in tests, matching how `tests/test_scan_gappers.py` imports from `scripts` — verify and match `tests/test_scan_gappers.py`!). Note: Check `tests/test_scan_gappers.py` import style before writing test imports.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m unittest tests/one_hour_trade/test_scan_runners.py -v`
Expected: PASS (all 4 Phase 1 tests OK).

- [ ] **Step 5: Commit**

```bash
git add n8n-1-hour-trade/__init__.py n8n-1-hour-trade/scripts/__init__.py n8n-1-hour-trade/scripts/scan_runners.py tests/one_hour_trade/__init__.py tests/one_hour_trade/test_scan_runners.py
git commit -m "feat(1hr-trade): add phase 1 high-volume runner scanner and time-of-day rvol"
```

---

### Task 2: Phase 2 Qualification, Flags, Candlesticks, 15m ORB & CLI (`scan_runners.py`)

**Files:**
- Modify: `n8n-1-hour-trade/scripts/scan_runners.py`
- Modify: `tests/one_hour_trade/test_scan_runners.py`

**Interfaces:**
- Consumes: Task 1 Phase 1 functions (`get_runner_universe`, `prefilter_snapshots`, `compute_tod_rvol`, `classify_scan_match`, `ET_TZ`)
- Produces (in `n8n-1-hour-trade/scripts/scan_runners.py`):
  - Constants: `MIN_RISK_PCT = 1.0`, `MAX_RISK_PCT = 3.0`, `DEFAULT_RISK_PCT = 2.0`, `MIN_RR = 3.0`, `MIN_STOP_DISTANCE = 0.05`, `LARGE_GAP_UP_PCT = 25.0`
  - `detect_candlestick_signals(bars_df: pd.DataFrame) -> list[str]`
  - `extract_opening_range(bars_1m_today: pd.DataFrame, now_et: datetime) -> dict` returning `{"or_ready": bool, "hod_15m": float, "pullback_low": float, "entry_stop": float, "entry_limit": float, "stop_loss": float, "risk_per_share": float}`
  - `evaluate_flags_and_levels(weekly_df: pd.DataFrame, daily_df: pd.DataFrame, intraday_5m_df: pd.DataFrame, current_price: float, gap_pct: float, or_levels: dict) -> dict` returning `{"green_flags": list[str], "red_flags": list[str], "smas": dict, "supports": list[float], "resistances": list[float], "next_resistance": float | None, "rr_ratio": float | None, "candles": list[str], "status": str, "rejection_reasons": list[str]}`
  - `scan_market(...) -> pd.DataFrame` and `main()` CLI supporting `[TICKERS ...]`, `--feed`, `--risk-pct`, `--equity`, `--max-rvol-days`, `--all`, `--json`

- [ ] **Step 1: Write failing tests for Phase 2 qualification, ORB levels, and CLI JSON output**

Add tests to `tests/one_hour_trade/test_scan_runners.py`:
- `test_detect_candlestick_signals`: synthetic OHLC bars for Doji, Hammer, Hanging Man, Inverted Hammer, Shooting Star; verifies exact names returned.
- `test_extract_opening_range_before_and_after_0945`: tests `09:40 ET` (`or_ready=False`) and `09:46 ET` (`or_ready=True`) with a morning peak at `09:36` (`$5.15`), pullback low at `09:41` (`$4.85`), verifying `hod_15m=5.15`, `pullback_low=4.85`, `entry_stop=5.16`, `entry_limit=5.16`, `stop_loss=4.84`, `risk_per_share=0.32`.
- `test_evaluate_flags_hard_disqualifies_red_flags_and_already_extended`:
  - Clean breakout above 50-SMA with tight consolidation, `>= 1` Green Flag, `0` Red Flags, `next_resistance` giving `>= 3.0` R:R, and `current_price < entry_stop` -> `status == "QUALIFIED"`.
  - Overhead 200-SMA within 1R -> `red_flags` non-empty -> `status == "FILTERED OUT"`.
  - Recent abrupt selloff (>25% drop over recent days) -> `red_flags` non-empty -> `status == "FILTERED OUT"`.
  - Large gap up (`>= 25%`) -> `red_flags` non-empty -> `status == "FILTERED OUT"`.
  - Overhead resistance closer than `3 * risk_per_share` -> `status == "FILTERED OUT"`.
  - `current_price >= entry_stop` -> `status == "FILTERED OUT"` with `"Already Extended"` in `rejection_reasons`.
  - `0` Green Flags -> `status == "FILTERED OUT"`.
- `test_cli_json_validates_risk_pct_bounds`: verifies `--risk-pct 0.5` or `--risk-pct 3.5` exits non-zero, and mocked `scan_market` `--json` outputs valid JSON array with required keys (`Ticker`, `Scan Match`, `TOD RVOL`, `OR Ready`, `15m HOD`, `Pullback Low`, `Entry Stop`, `Stop Loss`, `Next Resistance`, `R:R`, `Green Flags`, `Red Flags`, `Candles`, `Size`, `Status`, `Rejection Reasons`).

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m unittest tests/one_hour_trade/test_scan_runners.py -v`
Expected: FAIL on missing Phase 2 symbols.

- [ ] **Step 3: Implement Phase 2 qualification, ORB extraction, ranking, and CLI in `n8n-1-hour-trade/scripts/scan_runners.py`**

Implement `detect_candlestick_signals`, `extract_opening_range`, `evaluate_flags_and_levels`, `scan_market`, and `main()`. Ensure `next_resistance` uses clustered daily/weekly swing highs strictly above `entry_stop` (returning `rr_ratio = 99.0` / open-sky pass if at a new 2-year high with no overhead swing resistance), and clamp/validate `1.0 <= risk_pct <= 3.0`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m unittest tests/one_hour_trade/test_scan_runners.py -v`
Expected: PASS (all Phase 1 + Phase 2 tests OK).

- [ ] **Step 5: Commit**

```bash
git add n8n-1-hour-trade/scripts/scan_runners.py tests/one_hour_trade/test_scan_runners.py
git commit -m "feat(1hr-trade): add phase 2 multi-timeframe flags, 15m orb, and 3:1 rr qualification"
```

---

### Task 3: Phase 3 Stop-Limit OTO Order Placer (`place_oto_order.py`)

**Files:**
- Create: `n8n-1-hour-trade/scripts/place_oto_order.py`
- Create: `tests/one_hour_trade/test_place_oto_order.py`

**Interfaces:**
- Produces (in `n8n-1-hour-trade/scripts/place_oto_order.py`):
  - Constants: `CLIENT_ORDER_PREFIX = "1hr_"`, `MIN_STOP_DISTANCE = 0.05`
  - `build_oto_plan(symbol: str, hod_15m: float, pullback_low: float, live_price: float, equity: float, buying_power: float, risk_pct: float = 2.0, limit_offset: float = 0.0, next_resistance: float | None = None, open_1hr_symbols: set[str] | None = None, active_1hr_count: int = 0, max_open_positions: int = 2) -> dict`
  - `count_active_1hr_exposure(trading_client) -> tuple[int, set[str]]` (counts union of open positions and pending open orders matching `1hr_` or SQLite active symbols)
  - `main()` CLI accepting `SYMBOL --hod-15m FLOAT --pullback-low FLOAT [--limit-offset 0.00] [--risk-pct 2.0] [--next-resistance FLOAT] [--max-open-positions 2] [--feed iex|sip] [--execute] [--json]`

- [ ] **Step 1: Write failing tests for OTO order sizing, chasing guard, concurrency cap, and Alpaca submission**

In `tests/one_hour_trade/test_place_oto_order.py`, test:
- `test_build_oto_plan_calculates_stop_limit_and_size`: `hod_15m=5.15`, `pullback_low=4.90`, `live_price=5.08`, `equity=50_000`, `buying_power=100_000`, `risk_pct=2.0` -> `entry_stop=5.16`, `entry_limit=5.16`, `stop_loss=4.89`, `risk_per_share=0.27`, `qty=math.floor(1000 / 0.27)=3703`, `pdt_warning=""`.
- `test_build_oto_plan_pdt_warning_under_25k`: `equity=15_000` -> emits PDT / 3-day cash-settlement warning string.
- `test_build_oto_plan_rejects_already_extended_or_tight_stop_or_invalid_risk`:
  - `live_price >= 5.16` -> raises `ValueError` ("Already extended").
  - `risk_per_share < 0.05` -> raises `ValueError`.
  - `risk_pct < 1.0` or `risk_pct > 3.0` -> raises `ValueError`.
- `test_build_oto_plan_enforces_max_open_positions_and_duplicate_symbol`:
  - `active_1hr_count=2, max_open_positions=2` -> raises `ValueError`.
  - `symbol="DGLY"` already in `open_1hr_symbols` -> raises `ValueError`.
- `test_execute_submits_paper_oto_stop_limit_and_dry_run_skips`: mocks `TradingClient` and `StockHistoricalDataClient`; verifies dry-run never calls `submit_order`, while `--execute` submits `StopLimitOrderRequest` with `order_class=OrderClass.OTO`, `stop_price=5.16`, `limit_price=5.16`, `stop_loss.stop_price=4.89`, `time_in_force=TimeInForce.DAY`, and `client_order_id` starting with `"1hr_DGLY_"`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m unittest tests/one_hour_trade/test_place_oto_order.py -v`
Expected: FAIL with missing module/symbols.

- [ ] **Step 3: Implement `n8n-1-hour-trade/scripts/place_oto_order.py`**

Reuse `get_effective_buying_power` logic cleanly (supporting non-marginable `$1–$10` equities!) and strictly instantiate `TradingClient(..., paper=True)`. Ensure `--json` prints machine-readable JSON cleanly on both dry-run and `--execute`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m unittest tests/one_hour_trade/test_place_oto_order.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add n8n-1-hour-trade/scripts/place_oto_order.py tests/one_hour_trade/test_place_oto_order.py
git commit -m "feat(1hr-trade): add phase 3 paper stop-limit oto order placer"
```

---

### Task 4: Phase 4 Active Position Manager (`manage_position.py`)

**Files:**
- Create: `n8n-1-hour-trade/scripts/manage_position.py`
- Create: `tests/one_hour_trade/test_manage_position.py`

**Interfaces:**
- Consumes: `1hr_` `client_order_id` convention from Task 3; SQLite `trades` table schema (initialized cleanly if absent via `CREATE TABLE IF NOT EXISTS` or shared helper)
- Produces (in `n8n-1-hour-trade/scripts/manage_position.py`):
  - `evaluate_stop_action(trade: dict, bars_1m: pd.DataFrame, current_price: float, next_resistance: float | None, resistance_action: str = "tighten") -> dict` returning `{"action": "none" | "move_breakeven" | "trail_hod" | "tighten_resistance" | "exit_resistance", "new_stop": float | None, "new_highest_hod": float, "be_moved": bool, "reason": str}`
  - `run_management_cycle(trading_client, data_client, db_path: str, now_et: datetime, feed: DataFeed, cancel_stale_after: str = "10:15", resistance_action: str = "tighten", execute: bool = False) -> dict`
  - `main()` CLI supporting `--db`, `--feed`, `--cancel-stale-after`, `--resistance-action`, `--execute`, `--json`

- [ ] **Step 1: Write failing tests for break-even advance, HOD trailing, resistance action, stale cancellation, and safety guards**

In `tests/one_hour_trade/test_manage_position.py`, test:
- `test_advance_to_breakeven_after_pullback_resumption`: trade at `entry_price=5.16`, `current_stop=4.89`, `be_moved=False`; 1m bars push to `5.30`, pull back to `5.18` (low > stop), then resume above `5.30` (`current_price=5.32`) -> returns `action="move_breakeven"`, `new_stop=5.16`, `be_moved=True`.
- `test_no_breakeven_before_pullback_or_when_price_too_close`: monotonic climb with no pullback bar keeps `action="none"`; if `current_price <= 5.16`, never proposes `new_stop >= current_price`.
- `test_trail_hod_after_breakeven_monotonic`: `be_moved=True`, `current_stop=5.16`, `highest_hod=5.40`; new bar prints `5.65` after higher pullback low `5.36` -> `action="trail_hod"`, `new_stop=5.35`, `new_highest_hod=5.65`; verifies monotonic guard (`new_stop > current_stop`).
- `test_resistance_tighten_vs_exit`: when `high >= next_resistance * 0.995`, `"tighten"` proposes higher stop without market sell; `"exit"` proposes `action="exit_resistance"`.
- `test_run_management_cycle_skips_unfilled_parent_and_cancels_stale_after_1015`:
  - At `09:55 ET`: unfilled `1hr_` parent `StopLimit` order is NOT touched (`replace_order_by_id` and `cancel_order_by_id` not called).
  - At `10:16 ET`: unfilled `1hr_` parent `StopLimit` order IS cancelled when `--execute` is set.
  - Filled position with open child `STOP` order calls `replace_order_by_id(stop_order_id, ReplaceOrderRequest(stop_price=new_stop))` when `--execute` is set.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m unittest tests/one_hour_trade/test_manage_position.py -v`
Expected: FAIL with missing module/symbols.

- [ ] **Step 3: Implement `n8n-1-hour-trade/scripts/manage_position.py`**

Ensure `manage_position.py` discovers child open `STOP` orders cleanly (filtering `OrderType.STOP` / `OrderSide.SELL` on active `1hr_` positions), updates SQLite `trades` state after `--execute`, and never lowers an existing stop.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m unittest tests/one_hour_trade/test_manage_position.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add n8n-1-hour-trade/scripts/manage_position.py tests/one_hour_trade/test_manage_position.py
git commit -m "feat(1hr-trade): add phase 4 active stop-advancing position manager"
```

---

### Task 5: SQLite Run & Trade Logger (`log_run.py`)

**Files:**
- Create: `n8n-1-hour-trade/scripts/log_run.py`
- Create: `tests/one_hour_trade/test_log_run.py`

**Interfaces:**
- Produces (in `n8n-1-hour-trade/scripts/log_run.py`):
  - `DEFAULT_DB_PATH = "/workspace/logs/one_hour_logs.db"`
  - `init_db(db_path: str) -> sqlite3.Connection` (creates WAL-mode tables `runs`, `node_events`, `stock_picks`, `trades`)
  - `parse_ai_decisions(ai_text: str, tickers: list[str]) -> dict[str, tuple[str, str]]`
  - Subcommands via `main()`: `log-scan`, `log-ai`, `log-order`, `register-trade`, `log-manage`, `log-error` (all accepting `--db`, `--payload-b64`, `--rows-file` where applicable)

- [ ] **Step 1: Write failing tests for SQLite logging, trade registration, and corrupt-input safety**

In `tests/one_hour_trade/test_log_run.py`, test:
- `test_init_db_creates_wal_tables`: creates `runs`, `node_events`, `stock_picks`, `trades`.
- `test_log_scan_and_log_ai_and_log_order`: inserts scan picks (including `FILTERED OUT` rows), updates AI kept/discarded decisions, logs OTO order execution, and verifies exact DB rows.
- `test_register_trade_and_log_manage`: registers an active `1hr_` trade and logs a `move_breakeven` tick updating `trades.current_stop` and `trades.be_moved`.
- `test_log_scan_handles_corrupt_rows_file_gracefully`: passes invalid JSON `--rows-file` and `parse_error=True`; asserts `log-scan` exits `0` and writes an error `node_event` instead of crashing.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m unittest tests/one_hour_trade/test_log_run.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `n8n-1-hour-trade/scripts/log_run.py`**

Model directly after `n8n/scripts/log_run.py`, adapting `stock_picks` columns to 1-Hour Trade metrics (`scan_match`, `tod_rvol`, `or_ready`, `hod_15m`, `pullback_low`, `entry_stop`, `stop_loss`, `rr_ratio`, `next_resistance`, `green_flags`, `red_flags`, `candles`, `status`, `rejection_reasons`) and adding the `trades` table + `register-trade` / `log-manage` handlers.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m unittest tests/one_hour_trade/test_log_run.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add n8n-1-hour-trade/scripts/log_run.py tests/one_hour_trade/test_log_run.py
git commit -m "feat(1hr-trade): add sqlite wal run and trade logger"
```

---

### Task 6: Filterable HTML Log & Trades Dashboard (`ui/server.py`)

**Files:**
- Create: `n8n-1-hour-trade/ui/__init__.py`
- Create: `n8n-1-hour-trade/ui/server.py`
- Create: `tests/one_hour_trade/test_ui_server.py`

**Interfaces:**
- Consumes: SQLite schema from Task 5 (`init_db` / `runs`, `node_events`, `stock_picks`, `trades`)
- Produces (in `n8n-1-hour-trade/ui/server.py`):
  - `DEFAULT_DB_PATH = "/workspace/logs/one_hour_logs.db"`, `DEFAULT_PORT = 5681`
  - `open_db(db_path: str) -> sqlite3.Connection`
  - `query_dashboard_data(conn: sqlite3.Connection, filters: dict) -> dict`
  - `render_dashboard_html(data: dict, filters: dict) -> str`
  - `create_server(db_path: str, port: int) -> ThreadingHTTPServer` + `/health` endpoint

- [ ] **Step 1: Write failing tests for UI queries, HTML rendering, HTTP `/health` & `/`, and no-emoji check**

In `tests/one_hour_trade/test_ui_server.py`, test:
- `test_query_filters_by_pass_type_status_and_ticker`: seeds temp SQLite DB with `pre_or_scan`, `orb_entry`, `manage_loop`, `error` runs, picks, and trades; verifies filters return matching rows.
- `test_render_html_escapes_values_and_has_no_emojis`: inserts XSS-like `<script>` ticker/note and verifies HTML escaping + zero emoji characters in rendered output.
- `test_http_server_health_and_root`: starts server on port `0` (`server_address[1]`), requests `/health` (`200 OK`) and `/?pass=orb_entry` (`200 OK`), and shuts down cleanly.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m unittest tests/one_hour_trade/test_ui_server.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `n8n-1-hour-trade/ui/__init__.py` and `n8n-1-hour-trade/ui/server.py`**

Follow `n8n/ui/server.py` stdlib-only architecture: clean HTML/CSS dashboard with date range, pass (`pre_or_scan`, `orb_entry`, `manage_loop`, `error`), node status, qualification status (`QUALIFIED`, `FILTERED OUT`), scan match, ticker checkboxes, and Active Trades & Stop-Advance table. Zero emojis.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m unittest tests/one_hour_trade/test_ui_server.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add n8n-1-hour-trade/ui/__init__.py n8n-1-hour-trade/ui/server.py tests/one_hour_trade/test_ui_server.py
git commit -m "feat(1hr-trade): add filterable html log and active trade dashboard"
```

---

### Task 7: n8n Workflow JSON, Docker Compose, SearXNG Config, README & End-to-End Verification

**Files:**
- Create: `n8n-1-hour-trade/One_Hour_Trade.json`
- Create: `n8n-1-hour-trade/docker-compose.yml`
- Create: `n8n-1-hour-trade/n8n.Dockerfile`
- Create: `n8n-1-hour-trade/.env.example`
- Create: `n8n-1-hour-trade/searxng/Dockerfile`
- Create: `n8n-1-hour-trade/searxng/settings.yml`
- Create: `n8n-1-hour-trade/README.md`
- Create: `tests/one_hour_trade/test_workflow.py`

**Interfaces:**
- Consumes: CLI contracts of `scan_runners.py`, `place_oto_order.py`, `manage_position.py`, `log_run.py`, and `ui/server.py`
- Produces: Complete importable workflow `n8n-1-hour-trade/One_Hour_Trade.json` with 3 scheduled branches (`35,40 9 * * 1-5`, `45,47,50 9 * * 1-5`, `46-59 9 * * 1-5` + `0-30 10 * * 1-5`), optional AI Agent + SearXNG sanity check, `Error Trigger`, Telegram notifications (`={{ $env.TELEGRAM_CHAT_ID }}`), and SQLite logging nodes (`onError: continueRegularOutput`).

- [ ] **Step 1: Write failing tests for workflow structure, JS Code nodes (via Node.js), Docker ports, and strict no-emoji rule**

In `tests/one_hour_trade/test_workflow.py`, test:
- `test_workflow_structure_schedules_and_connections`: checks `timezone == "America/New_York"`, `errorWorkflow`, all 3 schedule trigger expressions (`35,40 9 * * 1-5`, `45,47,50 9 * * 1-5`, `46-59 9 * * 1-5` and `0-30 10 * * 1-5`), `Error Trigger` -> `Log Workflow Error`, every connection source/target exists, all Telegram nodes use `={{ $env.TELEGRAM_CHAT_ID }}`, all log nodes use `log_run.py` + `onError: continueRegularOutput`, and entry execution invokes `place_oto_order.py --execute`.
- `test_code_nodes_runtime_with_node`: runs `Parse Runner Candidates`, `Parse AI Selection`, and `Parse Management Actions` `jsCode` snippets in `/usr/local/bin/node` against realistic cases:
  - `OR Ready === false` prevents order branch.
  - `AI` node error / empty output / unparseable output falls back deterministically to the top #1 `QUALIFIED` candidate (`usedFallback === true`).
  - `AI` discarding all picks yields `hasSelection === false` and skips `place_oto_order.py`.
  - `Manage Positions` output with zero updates sets `hasUpdates === false` (no Telegram spam), while `move_breakeven` / `trail_hod` sets `hasUpdates === true`.
- `test_docker_compose_ports_and_no_emojis_across_project`: verifies `5679:5678`, `5681:5681`, `127.0.0.1:8081:8080` in `n8n-1-hour-trade/docker-compose.yml` and scans all text files in `n8n-1-hour-trade/` for zero emoji codepoints.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m unittest tests/one_hour_trade/test_workflow.py -v`
Expected: FAIL (`FileNotFoundError` for `One_Hour_Trade.json`).

- [ ] **Step 3: Create `One_Hour_Trade.json`, Docker Compose stack, SearXNG config, and `README.md`**

Create `n8n-1-hour-trade/One_Hour_Trade.json` with clean node positions, valid UUIDs, `America/New_York` timezone, all 3 branches, optional `AI Flag & Catalyst Sanity Check (Optional)` (`onError: continueRegularOutput`), `place_oto_order.py --execute --json`, `manage_position.py --execute --json`, `log_run.py` nodes, and `Error Trigger`. Create `docker-compose.yml` (ports `5679`, `5681`, `8081`), `n8n.Dockerfile`, `.env.example`, `searxng/` (mirroring `n8n/searxng/`), and `README.md` (with zero emojis).

- [ ] **Step 4: Run the full test suite (`tests/one_hour_trade/` + existing `tests/test_workflows.py`)**

Run: `python3 -m unittest discover -s tests/one_hour_trade -v && python3 -m unittest tests/test_workflows.py -v`
Expected: PASS (all new and existing workflow tests OK).

- [ ] **Step 5: Commit**

```bash
git add n8n-1-hour-trade/ tests/one_hour_trade/test_workflow.py
git commit -m "feat(1hr-trade): add n8n workflow, docker compose stack, and documentation"
```
