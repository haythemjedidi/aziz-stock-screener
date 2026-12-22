# Backtester Aziz Execution Rules (Workstream 2) Design

## Intent & Why
Align [scripts/backtest.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/scripts/backtest.py) and [n8n/scripts/backtest.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/scripts/backtest.py) with the execution rules in [n8n/day_trading_screener_and_execution_steps.md](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/day_trading_screener_and_execution_steps.md) and [SKILL.md](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/SKILL.md) before modifying live order execution. Historical runs showed that entering immediately at `09:35 ET` with tight `VWAP - $0.05` stops and an all-or-nothing `2:1` bracket gets stopped out repeatedly by normal opening noise.

## Goals, Non-Goals, and Anti-Goals
- **Goals:**
  - Add `--strategy {aziz,legacy}` (default `aziz`) so the new execution engine can be A/B compared directly against the previous engine (`legacy`).
  - Replace blind `09:35 ET` entries with a point-in-time **5-minute Opening Range Breakout (5m ORB) + live VWAP confirmation** over `09:36-11:30 ET` across all `In Play` watchlist candidates.
  - Replace tight `VWAP - $0.05` stops with a **structural stop** (`5m OR` + `VWAP`) with a **minimum stop floor** and an **ATR `2R <= ATR` guard**.
  - Replace all-or-nothing bracket exits with a **50% / 25% / 25% scale-out and break-even stop move after Target 1**.
  - Keep `scripts/backtest.py` and `n8n/scripts/backtest.py` byte-identical.
- **Non-Goals:**
  - Modifying live [scripts/place_order.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/scripts/place_order.py), [scripts/scan_gappers.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/scripts/scan_gappers.py), or [n8n/Aziz_Stock_Screener.json](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/Aziz_Stock_Screener.json) in this phase (deferred until backtest results are reviewed).
  - Adding horizontal multi-day S/R pivot detection or post-`11:30 ET` intraday scans.
- **Anti-Goals:**
  - Do not introduce lookahead bias (every confirmation and VWAP check uses bars `<= ts`, and exit simulation starts strictly at `ts + 1` bar).
  - Do not add new pip dependencies or emojis.

## Constraints
- Conservative intrabar ordering must be preserved: on every post-entry 1-minute bar, stop-loss checks run before take-profit checks, and moving the stop to break-even after T1 takes effect starting on the **next** bar.
- Existing `legacy` behavior must remain intact under `--strategy legacy`.
- `compute_portfolio_metrics`, `--json`, `--csv`, `--db`, and `--log-file` outputs must remain valid and backwards compatible.

## Approaches Considered
1. **Approach 1: Full Aziz 5m ORB + Structural Stop + 50/25/25 Scale-Out with `--strategy aziz|legacy` (Chosen)** — Watches the locked `08:45 ET` watchlist from `09:36` to `11:30 ET`, enters on the first confirmed 5m ORB + VWAP candle close, places a structural stop with floor + `2R <= ATR` guard, scales out 50%/25%/25% with break-even after T1, and keeps `--strategy legacy` for A/B comparison.
2. **Approach 2: Simpler 2-Leg Confirmation + ATR Stop (50/50 Split) (Rejected)** — Watches only `actionable[0]`, uses `0.5 * ATR` stop without 5m OR structure, and splits 50/50 without a 25% runner; omits key parts of the documented strategy.

## Behavior & Design

### 1. CLI & Strategy Selection
- Add `--strategy` (`choices=["aziz", "legacy"]`, `default="aziz"`) to `build_arg_parser()`, and `strategy: str = "aziz"` to `run_backtest(...)`.
- Log `strategy=%s` in the `Backtest start:` header and include `strategy` in trade dicts and CSV output (`_write_trades_csv`).
- When `strategy == "legacy"`, `run_backtest` executes the existing `actionable[0]` + `simulate_bracket_trade` path unchanged.

### 2. Candidate Pool & 5m OR Data (`09:35 ET`)
- Extend `evaluate_candidates_at_time(...)` to include internal metadata (or helper output) on `09:35 ET` rows: numeric `or_high`, `or_low`, `atr`, and `directional_driver` (`gap_pct` for Day 1, `move_3d` for Day 2-3), without altering the existing display columns used by logs/SQLite/tests.
- In `aziz` mode, eligible watchlist candidates at `09:35 ET` are all `open_rows` where:
  - `Bias not in ("FILTERED OUT", "SKIP (ATR Exhausted)")` and `Notes == "In Play"` (note: `SKIP (ATR Exhausted)` still carries `Notes == "In Play"`, so checking `Bias` explicitly is required),
  - `or_high >= or_low > 0` from `09:30-09:34` 1-minute bars, and
  - intended `side` is allowed: `"short"` if `Bias == "EXTREME REVERSAL SHORT"` or `directional_driver < 0` (only when `allow_short=True`), `"long"` if `directional_driver > 0`.

### 3. Entry Confirmation (`09:36-11:30 ET`)
- Scan 1-minute bars `ts` in `[09:36, 11:30]` ET in chronological order across the eligible candidates (preserving `open_rows` rank order for same-minute tie-breaking).
- Maintain each candidate's point-in-time cumulative VWAP from `04:00 ET` through `ts` (`sum(typical_price * volume) / sum(volume)`, falling back to `close` when volume is `0`).
- A candidate confirms on bar `ts` when:
  - **Long:** `close >= round(or_high + 0.01, 2)` and `close > running_vwap`.
  - **Short:** `close <= round(or_low - 0.01, 2)` and `close < running_vwap`.
- On confirmation, `entry_price = round(float(bar["close"]), 2)` and `entry_time = ts`.
- Require at least one subsequent bar in `(ts, 15:59]` ET before opening a trade. Maximum **1** trade per day (stop scanning once a candidate fills). If no candidate confirms by `11:30 ET`, log `No confirmed 5m ORB setup` and record no trade for that day.

### 4. Stop-Loss, Minimum Floor, and ATR Guard
- At a confirmation bar `ts`, compute:
  - **Structural stop:** `round(min(running_vwap, or_low) - STOP_BUFFER, 2)` (long) or `round(max(running_vwap, or_high) + STOP_BUFFER, 2)` (short), where `STOP_BUFFER = 0.05`.
  - **Minimum stop floor:** `min_stop_floor = round(max(0.20, 0.003 * entry_price, 0.15 * atr_14), 2)`.
  - If `abs(entry_price - struct_stop) < min_stop_floor`, widen `stop_price` to `round(entry_price - min_stop_floor, 2)` (long) or `round(entry_price + min_stop_floor, 2)` (short).
  - `stop_dist = round(abs(entry_price - stop_price), 2)`.
- **ATR realism guard:** If `atr_14 > 0` and `(2.0 * stop_dist) > atr_14`, reject this trigger bar (extended / `2R > ATR`) and continue scanning subsequent bars/candidates.
- **Position sizing:** `qty = max(0, min(math.floor(max_dollar_risk / stop_dist), math.floor(buying_power / entry_price)))`. If `qty <= 0`, skip this trigger and continue.

### 5. Scale-Out & Break-Even Exit Simulator (`50% / 25% / 25%`)
- Given `qty` and `stop_dist`, split into three legs:
  - `q1 = 1 if qty == 1 else qty // 2` (`50%` at `t1_price = entry ± 1.0 * stop_dist`),
  - `q2 = qty // 4` (`25%` at `t2_price = entry ± rr * stop_dist`),
  - `q3 = qty - q1 - q2` (`~25%` runner at `t3_price = entry ± (rr + 1.0) * stop_dist`),
  with short targets floored at `0.01`.
- Simulate bars strictly in `(entry_time, 15:59]` ET:
  - Initialize `current_stop = stop_price` and `moved_be = False`.
  - On each bar:
    1. Check `hit_stop` against `current_stop` first (`low <= current_stop` for long; `high >= current_stop` for short). If true, close all remaining open shares at `current_stop` and stop.
    2. Check open legs in order `q1` (`t1_price`), `q2` (`t2_price`), `q3` (`t3_price`). Record each leg fill at its target price (`high >= target` for long; `low <= target` for short).
    3. At the end of the bar, if `q1` has filled and `not moved_be`, set `current_stop = entry_price` and `moved_be = True` for subsequent bars. If all shares are closed, stop.
  - Any shares still open after `15:59` close at the `15:59` bar `close` (`eod_close`).
- Compute `pnl = round(sum(leg_pnls), 2)`, `r_multiple = round(pnl / (qty * stop_dist), 2)`, `exit_price = round(weighted_avg_exit_price, 2)`, `target_price = t2_price`, and `status` (`"eod_close"` if any leg closed at EOD, else `"win"` if `pnl > 0`, else `"loss"`). When `--db` is passed and no eligible candidate triggers by `11:30 ET` (while `open_rows` had `actionable` candidates), log `log-order` with `order_action = "skipped"`; if a trade triggers, log `log-order` with `order_action = "dry_run"` for the filled ticker.

## Left to the Builder
- Clean helper decomposition in `scripts/backtest.py` (e.g., `simulate_aziz_trade` and watchlist confirmation loop), synced identically to `n8n/scripts/backtest.py`.
- Update existing `legacy`-fixture tests in `tests/test_backtest.py` (`test_cli_toggles_and_run_backtest_exports`, `test_use_ai_unformatted_prose_all_discarded_and_rank6_not_run_in_db`, `test_daily_lookahead_allow_short_false_no_price_filter_and_no_compound`, `test_live_stderr_and_file_log_capture_progression_and_summary`) to pass `strategy="legacy"` / `--strategy legacy`, and add unit tests covering `--strategy aziz` (default), 5m ORB + VWAP confirmation (including `WATCH / WAIT` reclaim, `11:30 ET` cutoff, and `2R > ATR` rejection), minimum stop floor widening, `50/25/25` scale-out + break-even stop protection (same-bar stop-first safety before BE takes effect on next bar), and CSV/JSON output.
- Update `README.md` / `n8n/README.md` if needed to mention `--strategy aziz|legacy`.
