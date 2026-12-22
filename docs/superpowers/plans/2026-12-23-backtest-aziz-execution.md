# Backtester Aziz Execution Rules (Workstream 2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement Andrew Aziz's 5m ORB + VWAP confirmation entry, structural stop-loss with floor and ATR guard, and 50/25/25 scale-out + break-even management in `scripts/backtest.py` (default `--strategy aziz`), preserving `--strategy legacy` for A/B comparison.

**Architecture:** `evaluate_candidates_at_time` attaches internal `_or_high`, `_or_low`, `_atr`, and `_directional_driver` fields. New helpers (`compute_aziz_stop`, `simulate_aziz_scaleout`, `find_and_simulate_aziz_trade`) watch `In Play` watchlist candidates across `09:36-11:30 ET` bars, confirm the first 5m ORB breakout aligned with cumulative intraday VWAP, validate stop floor and `2R <= ATR`, and simulate 3-leg exits (`1R` / `rr` / `rr+1`) with break-even stop adjustment after T1. `run_backtest` and CLI route between `aziz` and `legacy`, and `n8n/scripts/backtest.py` stays byte-identical.

**Tech Stack:** Python 3.12 stdlib (`argparse`, `csv`, `datetime`, `math`), `pandas`, `unittest`.

**Spec:** [docs/superpowers/specs/2026-12-23-backtest-aziz-execution-design.md](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/docs/superpowers/specs/2026-12-23-backtest-aziz-execution-design.md)

## Global Constraints

- Keep `scripts/backtest.py` and `n8n/scripts/backtest.py` byte-identical (`diff -u` empty).
- Zero new pip dependencies; zero emojis in code, logs, or docs.
- Conservative bar ordering on every post-entry bar: stop check against `current_stop` runs before target fills, and moving `current_stop` to `entry_price` after T1 takes effect strictly on subsequent bars (`> T1 bar`).
- No lookahead: `running_vwap` at bar `ts` uses only `04:00..ts` bars; exit simulation runs strictly on `(ts, 15:59]` ET bars (require non-empty post-entry bars).
- `Bias == "SKIP (ATR Exhausted)"` keeps `Notes == "In Play"`, so `aziz` eligibility must check `Bias not in ("FILTERED OUT", "SKIP (ATR Exhausted)")`.
- Leave `scripts/place_order.py`, `scripts/scan_gappers.py`, and `n8n/*.json` untouched.

## Review Focus

- `SKIP (ATR Exhausted)` row at `09:35 ET` (where `Notes == "In Play"`): must NOT be treated as an eligible `aziz` candidate -> test pins exclusion of `SKIP (ATR Exhausted)` even when its price breaks `or_high`.
- Confirmation bar that spikes past `or_high` AND ends at `ts` with no bars after `ts` (e.g., synthetic/shortened day) -> `find_and_simulate_aziz_trade` must skip/not open a zero-bar trade; test verifies no trade is opened when no bars exist in `(ts, 15:59]`.
- Same-bar T1 + stop reversal: on the bar where T1 fills (`high >= t1_price`) and `low <= entry_price` (above original `stop_price`), `current_stop` is still `stop_price` on that bar, moving to `entry_price` only on later bars; on a later bar where both `low <= entry_price` and `high >= t2_price`, break-even stop wins first -> test pins both bar orderings.
- Small share count (`qty == 1`, `2`, `3`) or `qty == 0` under buying-power cap -> `q1 = 1 if qty == 1 else qty // 2`, `q2 = qty // 4`, `q3 = qty - q1 - q2` sums exactly to `qty`, and `qty <= 0` skips the trigger cleanly without dividing by zero -> test verifies `qty == 1`, `qty == 3`, and `qty == 0`.
- Zero-volume pre-market/confirmation bar (`sum(volume) == 0`) -> cumulative `running_vwap` falls back to bar `close` without `ZeroDivisionError`; test verifies zero-volume bar handling (`close > close` is False, so it does not falsely confirm above VWAP).

---

### Task 1: Implement Core Aziz Confirmation, Stop, and 50/25/25 Scale-Out Engine

**Files:**
- Modify: `scripts/backtest.py`
- Modify: `n8n/scripts/backtest.py`
- Test: `tests/test_backtest.py`

**Interfaces:**
- Produces:
  - `evaluate_candidates_at_time(...)` rows include `_or_high: float`, `_or_low: float`, `_atr: float`, `_directional_driver: float`
  - `compute_aziz_stop(entry_price: float, vwap_at_entry: float, or_high: float, or_low: float, atr_14: float, is_long: bool) -> tuple[float, float] | None`
  - `simulate_aziz_scaleout(post_entry_bars: pd.DataFrame, ticker: str, side: str, entry_price: float, entry_time: datetime, stop_price: float, stop_dist: float, qty: int, rr: float) -> dict`
  - `find_and_simulate_aziz_trade(open_rows: list[dict], day_min_bars: pd.DataFrame, trade_date: date, equity: float, risk_pct: float, rr: float, buying_power: float, allow_short: bool) -> dict | None`

- [ ] **Step 1: Write failing unit tests in `tests/test_backtest.py`**

Add a `TestAzizExecutionCore(unittest.TestCase)` test class in `tests/test_backtest.py` covering:
1. `test_compute_aziz_stop_floor_widening_and_atr_rejection`:
   - Long `entry=108.38, vwap=108.27, or_low=108.20, atr=3.0`: `struct_stop=108.15` (`dist=0.23`), `min_stop_floor = max(0.20, 0.325, 0.45) = 0.45` -> widens `stop_price` to `107.93`, `stop_dist=0.45`.
   - Short `entry=50.00, vwap=50.10, or_high=50.15, atr=2.0`: `struct_stop=50.20` (`dist=0.20`), `min_stop_floor=0.30` -> widens `stop_price` to `50.30`, `stop_dist=0.30`.
   - When `2.0 * stop_dist > atr_14` (e.g., `entry=110.0, vwap=107.0, or_low=106.0, atr=4.0` -> `dist=4.05, 2R=8.10 > 4.0`): returns `None`.
2. `test_simulate_aziz_scaleout_50_25_25_and_breakeven_ordering`:
   - `qty=100, entry=100.00, stop=99.00, stop_dist=1.00, rr=2.0`:
     - Bar 1 (`09:40`): `high=101.20, low=99.80` -> `q1=50` fills at `101.00` (`+$50`); `low=99.80` does NOT trigger `current_stop=99.00` on bar 1; after bar 1, `current_stop` becomes `100.00`.
     - Bar 2 (`09:41`): `high=102.50, low=99.90` -> `low <= 100.00` triggers break-even stop first on remaining `50` shares at `100.00` -> total `pnl=50.00`, `r_multiple=0.50`, `status="win"`.
   - Full 3-leg runner win (`T1=101, T2=102, T3=103`): `pnl=50*1 + 25*2 + 25*3 = 175.00`, `r_multiple=1.75`, `status="win"`.
   - EOD close on remaining `q3=25` after `T1` and `T2` fill (`15:59` close `102.40`): `pnl=50*1 + 25*2 + 25*2.40 = 160.00`, `status="eod_close"`.
   - Tiny `qty=1` (`q1=1, q2=0, q3=0`) and `qty=3` (`q1=1, q2=0, q3=2` or `q1=1, q2=0, q3=2` since `3 // 4 == 0`): sum of leg shares equals `qty`.
3. `test_find_and_simulate_aziz_trade_orb_vwap_cutoff_and_filters`:
   - Rank #1 is `WATCH / WAIT` at `09:35` (positive `gap_pct`, dipped slightly below VWAP), reclaims VWAP and closes `>= or_high + 0.01` at `09:42` -> fills at `09:42` close, simulates exits on `>= 09:43`.
   - Candidate with `Bias == "SKIP (ATR Exhausted)"` (`Notes == "In Play"`) is excluded even if bars break `or_high`.
   - Wick-only breakout (`high >= or_high + 0.01` with `close < or_high + 0.01`, or `close <= running_vwap`) does NOT trigger.
   - Breakout only at `11:31 ET` (past `11:30 ET` cutoff) returns `None`.
   - Confirmation on final bar of dataset (no bars in `(ts, 15:59]`) does NOT open a trade (`None`).
   - Zero-volume bars (`volume=0`) do not raise `ZeroDivisionError` and do not confirm (`close == running_vwap`).
   - Extended trigger bar (`2 * stop_dist > atr`) is skipped, allowing a subsequent bar/candidate that meets `2R <= ATR` to confirm.

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests/test_backtest.py -v`
Expected: FAIL with `ImportError` (`cannot import name 'compute_aziz_stop'`).

- [ ] **Step 3: Implement helpers in `scripts/backtest.py` and sync to `n8n/scripts/backtest.py`**

1. In `evaluate_candidates_at_time(...)`:
   - Initialize `or_high = 0.0` and `or_low = 0.0`; populate them inside `if not or_slice.empty:`.
   - Include `"_or_high": round(or_high, 2)`, `"_or_low": round(or_low, 2)`, `"_atr": round(atr_14, 4)`, and `"_directional_driver": round(directional_driver, 4)` in each appended row dict.
2. Implement `compute_aziz_stop(entry_price: float, vwap_at_entry: float, or_high: float, or_low: float, atr_14: float, is_long: bool) -> tuple[float, float] | None`:
   - Compute `struct_stop` using `STOP_BUFFER = 0.05`.
   - Compute `min_stop_floor = round(max(0.20, 0.003 * entry_price, 0.15 * atr_14), 2)`.
   - Widen `stop_price` when `abs(entry_price - struct_stop) < min_stop_floor`.
   - Compute `stop_dist = round(abs(entry_price - stop_price), 2)`; return `None` if `stop_dist <= 0` or (`atr_14 > 0` and `(2.0 * stop_dist) > atr_14`), else `(stop_price, stop_dist)`.
3. Implement `simulate_aziz_scaleout(...) -> dict`:
   - Split `qty` into `q1, q2, q3` (`q1 = 1 if qty == 1 else qty // 2`, `q2 = qty // 4`, `q3 = qty - q1 - q2`).
   - Compute `t1_price` (`1.0R`), `t2_price` (`rr * R`), `t3_price` (`(rr + 1.0) * R`), floored at `0.01` for shorts.
   - Loop bars in `post_entry_bars` (`<= 15:59 ET`): stop-first check against `current_stop`, then open leg fills (`q1`, `q2`, `q3`), then move `current_stop = entry_price` at end of bar if `q1` filled. Close any remaining shares at last `15:59` bar close. Return complete trade dict including `strategy="aziz"`, `target_price=t2_price`, `t1_price`, `t2_price`, `t3_price`.
4. Implement `find_and_simulate_aziz_trade(...) -> dict | None`:
   - Filter `open_rows` to eligible `In Play` setups (`Bias not in ("FILTERED OUT", "SKIP (ATR Exhausted)")`, `or_high >= or_low > 0`, valid allowed `side`).
   - For each eligible candidate, extract `trade_date` bars (`04:00-15:59 ET`), precompute point-in-time cumulative `running_vwap` (`close` fallback when cumulative volume `== 0`).
   - Walk sorted unique timestamps `ts` in `[09:36, 11:30]` ET; check candidates in `open_rows` order; validate ORB close + VWAP alignment, `compute_aziz_stop`, `qty > 0`, and non-empty `(ts, 15:59]` post-entry bars; simulate and return the first valid trade.
5. Copy `scripts/backtest.py` to `n8n/scripts/backtest.py`.

- [ ] **Step 4: Run tests and parity check**

Run: `python3 -m unittest tests/test_backtest.py -v && diff -u scripts/backtest.py n8n/scripts/backtest.py`
Expected: PASS (all new `TestAzizExecutionCore` tests and existing tests green, empty diff).

- [ ] **Step 5: Commit**

```bash
git add scripts/backtest.py n8n/scripts/backtest.py tests/test_backtest.py
git commit -m "feat(backtest): add Aziz 5m ORB, structural stop, and 50/25/25 scale-out engine"
```

---

### Task 2: Wire `--strategy {aziz,legacy}` into `run_backtest`, CLI, Exports, and Docs

**Files:**
- Modify: `scripts/backtest.py`
- Modify: `n8n/scripts/backtest.py`
- Modify: `tests/test_backtest.py`
- Modify: `README.md`
- Modify: `n8n/README.md`

**Interfaces:**
- Consumes: `find_and_simulate_aziz_trade` from Task 1 (`scripts/backtest.py`)
- Produces: `--strategy {aziz,legacy}` CLI option (default `aziz`), `run_backtest(..., strategy: str = "aziz")`

- [ ] **Step 1: Write failing orchestrator, CLI, and CSV tests in `tests/test_backtest.py`**

1. Update the 4 existing legacy-fixture tests (`test_cli_toggles_and_run_backtest_exports`, `test_use_ai_unformatted_prose_all_discarded_and_rank6_not_run_in_db`, `test_daily_lookahead_allow_short_false_no_price_filter_and_no_compound`, `test_live_stderr_and_file_log_capture_progression_and_summary`) to pass `strategy="legacy"` / `--strategy legacy` explicitly so their `09:36`-ending fixtures remain valid regression tests for `--strategy legacy`.
2. Add tests in `TestBacktestOrchestrator`:
   - `build_arg_parser()` defaults `args.strategy == "aziz"` and accepts `--strategy legacy`.
   - End-to-end `run_backtest(..., strategy="aziz")` where `#1` at `09:35` never breaks its 5m OR high and `#2` (`WATCH / WAIT` at `09:35`) breaks `or_high + 0.01` above VWAP at `09:40` and scales out `50/25/25`: verifies `#2` is traded, CSV contains `strategy == "aziz"`, and equity compounds properly.
   - End-to-end `run_backtest(..., strategy="aziz", db_path=...)` on a day with `actionable` candidates at `09:35` that never confirm by `11:30 ET`: verifies `log-order` records `order_action == "skipped"` and `trades == 0`.

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests/test_backtest.py -v`
Expected: FAIL (`AttributeError: 'Namespace' object has no attribute 'strategy'` / `TypeError: unexpected keyword argument 'strategy'`).

- [ ] **Step 3: Wire `strategy` into `run_backtest`, `build_arg_parser`, `_write_trades_csv`, `main`, and READMEs; sync `n8n/scripts/backtest.py`**

1. In `scripts/backtest.py`:
   - Add `strategy` to `_write_trades_csv` fieldnames.
   - Add `strategy: str = "aziz"` to `run_backtest(...)` and log `strategy=%s` in `Backtest start:`.
   - When `strategy == "legacy"`, run the existing `actionable[0]` + `simulate_bracket_trade` branch (setting `sim["strategy"] = "legacy"`).
   - When `strategy == "aziz"`, call `find_and_simulate_aziz_trade(...)`. If `None`: log `"  09:36-11:30 | No confirmed 5m ORB setup"`, and if `db_path` and `actionable`, log `log-order` with `order_action="skipped"`. If a trade is returned: set `sim["ai_decision"]`, append to `trades`, update `equity`, log `Trade | ...`, and if `db_path`, log `log-order` with `order_action="dry_run"`.
   - Add `--strategy` (`choices=["aziz", "legacy"]`, `default="aziz"`) in `build_arg_parser()`, pass `strategy=args.strategy` in `main()`, and include `strategy={args.strategy}` in `summary_lines` `Flags:`.
2. Copy `scripts/backtest.py` to `n8n/scripts/backtest.py`.
3. Document `--strategy aziz|legacy` concisely in `README.md` and `n8n/README.md` (no emojis).

- [ ] **Step 4: Run full test suite and parity check**

Run: `python3 -m unittest discover -s tests -v && diff -u scripts/backtest.py n8n/scripts/backtest.py`
Expected: PASS (`55+` tests green, 0 failures/errors, empty diff).

- [ ] **Step 5: Commit**

```bash
git add scripts/backtest.py n8n/scripts/backtest.py tests/test_backtest.py README.md n8n/README.md docs/superpowers/specs/2026-12-23-backtest-aziz-execution-design.md docs/superpowers/plans/2026-12-23-backtest-aziz-execution.md
git commit -m "feat(backtest): wire --strategy aziz default with legacy A/B mode"
```
