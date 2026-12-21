# Pipeline Historical Backtester Design (`scripts/backtest.py`)

## Intent & Why
[n8n/Aziz_Stock_Screener.json](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/Aziz_Stock_Screener.json) currently runs only against live "now" market snapshots and live paper order submission. To evaluate and tune strategy parameters (gap %, 3-day move, ATR, `--spus`, `--allow-short`, and optional DeepSeek catalyst selection) across historical markets without waiting weeks in real time, we need a point-in-time historical backtester (`scripts/backtest.py`).

## Goals, Non-Goals, and Anti-Goals

### Goals
- Replay the two-pass Andrew Aziz pipeline (`08:45 ET` pre-market scan, optional AI catalyst filtering, `09:35 ET` opening-range check, and `09:36-16:00 ET` bracket trade simulation) across any historical `--start` to `--end` date range.
- Expose independent toggleable CLI flags (`argparse.BooleanOptionalAction`, all `False` by default):
  - `--use-ai` / `--no-use-ai` (toggle DeepSeek catalyst selection)
  - `--spus` / `--no-spus` (toggle SPUS ETF universe filter)
  - `--allow-short` / `--no-allow-short` (toggle short setups)
- Support `--feed sip|iex` (defaulting to `sip` because historical `SIP` bars >15 minutes old work on free/paper Alpaca accounts and provide accurate pre-market volume and intraday highs/lows).
- Report portfolio performance metrics (`Starting Equity`, `Ending Equity`, `Total Return %`, `Signals`, `Trades` [filled], `No-Fills`, `Win Rate %`, `Avg R`, `Profit Factor`, `Max Drawdown %` — with win rate, avg R, and profit factor computed over filled trades only) and per-trade details (`--json`, `--csv PATH`), plus optional SQLite export (`--db PATH`) compatible with [n8n/ui/server.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/ui/server.py).

### Non-Goals
- Historical point-in-time constituent archives for delisted stocks or historical SPUS rebalances (current `get_tradable_us_symbols` / `fetch_spus_symbols` are used; survivorship bias is documented in output/docs).
- Historical SearXNG web search (live web search has unavoidable look-ahead bias and is omitted during backtesting).
- Submitting real or paper orders, or modifying [n8n/Aziz_Stock_Screener.json](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/Aziz_Stock_Screener.json).

### Anti-Goals
- **Zero look-ahead bias:** `08:45 ET` evaluation must only inspect bars `<= 08:45 ET` on day `D`, completed daily bars `< D`, and Alpaca news with `end <= D 08:45 ET`; `09:35 ET` evaluation must only inspect bars `<= 09:35 ET` on day `D`; trade fills must conservatively assume stop-loss triggers before take-profit if both touch within the same 1-minute bar.
- Never write into live `n8n/logs/screener_logs.db` unless `--db` explicitly targets it.

## Constraints
- Uses existing dependencies (`alpaca-py`, `pandas`, `tabulate`) plus Python stdlib (`urllib.request` for DeepSeek OpenAI-compatible API, `sqlite3`, `csv`, `argparse`).
- DeepSeek replay (`--use-ai`) requires `DEEPSEEK_API_KEY` in the environment (uses `https://api.deepseek.com/chat/completions`, default model `deepseek-chat`, configurable via `--deepseek-model`).
- Must run both locally (when `alpaca-py`/`pandas` are installed) and inside the `n8n` container on `user-HP-PC`, with `scripts/backtest.py` and `n8n/scripts/backtest.py` kept byte-identical.
- Strictly no emojis in any code or documentation.

## Approaches Considered
1. **Approach 1: Single-Process Python Simulator Reusing `scan_gappers.py` Helpers (Chosen)**
   - Imports pure metrics/universe functions from [scripts/scan_gappers.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/scripts/scan_gappers.py) and `parse_ai_decisions` / `handle_event` from [scripts/log_run.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/scripts/log_run.py), pre-fetches daily bars once across `[start - 30d, end]`, and simulates each trading day cleanly in memory.
   - *Tradeoff:* Fastest execution and zero subprocess overhead while staying isolated from live workflow execution.
2. **Approach 2: `--as-of` Mode in `scan_gappers.py` + Per-Day Subprocess Loop (Rejected)**
   - Re-fetches 30 days of daily bars twice per historical day; 60x slower and hits Alpaca rate limits.
3. **Approach 3: Full n8n Replay Workflow (Rejected)**
   - Slow across multi-week runs and awkward for equity-curve/drawdown aggregation.

## Architecture & Simulation Rules

### 1. Universe & Trading Calendar
- Resolve universe via `resolve_scan_symbols(trading_client, custom_syms, spus_only=args.spus)`.
- Fetch `SPY` daily bars for `[start, end]` to obtain the exact list of historical US market trading days `D` (skips weekends and NYSE holidays).
- Fetch daily bars once across `[start - 35d, end]` for the universe (or pre-filtered batches) to compute daily metrics on strictly completed prior days (`< D`) without re-fetching per day.

### 2. Two-Pass Daily Reconstruction (Per Trading Day `D`)
- **Pre-filter for full-market speed:** When scanning full US equities (`not custom_syms and not args.spus`), skip symbols whose prior-day metrics (`< D`) fail `avg_vol >= 500_000`, `atr_14 >= 0.50`, or rough price band `5.0 <= prev_close <= 150.0` before fetching 1-minute bars (`04:00-16:00 ET` on `D`). Under `--spus` or explicit `tickers`, fetch 1-minute bars for all resolved symbols (filtered only by daily availability).
- **`08:45 ET` Pass (`04:00-08:45 ET` bars):**
  - Price = last 1-min close `<= 08:45 ET` (fallback `prev_close` if no pre-market bar, with `pm_vol = 0`).
  - `gap_pct = ((price - prev_close) / prev_close) * 100`, `pm_vol = sum(volume)`, `vwap = cumulative VWAP(04:00-08:45 ET)`.
  - Apply `scan_gappers.py` rules (`$10-$100` enforced by default even for explicit `TICKERS...`, unless `--no-price-filter` is passed; `avg_vol >= 500k`, `atr >= $0.50`, Day 1 or Day 2-3 qualification, `--allow-short`).
  - Sort qualifying candidates by `max(|Gap %|, |3D Move %|)` descending and take top 5 (`watchlist`).
- **Optional DeepSeek Catalyst Pass (`--use-ai`):**
  - Fetch bounded Alpaca news (`NewsRequest(start=D-72h, end=D 08:45 ET)`).
  - Send top 5 candidate JSON (including historical headlines) to DeepSeek Chat Completions (`temperature=0`) using a point-in-time analyst prompt that evaluates *only* the supplied headlines and numerical metrics (no SearXNG, no outside pretraining knowledge) and keeps technical gappers eligible when `"No 72h Alpaca headline"` appears rather than auto-discarding. Classify kept/discarded tickers via `parse_ai_decisions` (falling back to `watchlist` if output is unparsed).
- **`09:35 ET` Pass (`04:00-09:35 ET` bars):**
  - Refresh `watchlist` using bars `<= 09:35 ET`: `price` = 09:35 close, `vwap` = cumulative VWAP (`04:00-09:35`), `5m OR` = `09:30-09:34` high/low (`or_range = or_high - or_low`), `gap_pct` using `09:30` open (`use_today_open = True`).
  - Re-apply full `scan_gappers.py` qualification (`$10-$100` unless `--no-price-filter`, Day 1/Day 2-3, ATR/volume, `or_range > atr_14` -> `SKIP`, bias rules, `--allow-short`) and re-sort by `max(|Gap %|, |3D Move %|)` descending to match live `09:35 ET` `scan_gappers.py` parity, then select `actionable[0]`.

### 3. Bracket Order & Intraday Exit Simulation (`09:36-16:00 ET`)
- Match [scripts/place_order.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/scripts/place_order.py) sizing and bracket validation:
  - `ref_entry` = 09:35 close, `stop_price` = `round(vwap - 0.05, 2)` (long) or `round(vwap + 0.05, 2)` (short); reject if stop is on wrong side of `ref_entry` or `stop_dist = round(abs(ref_entry - stop_price), 2) < 0.05`.
  - `target_price = round(ref_entry +/- args.rr * stop_dist, 2)` (default `--rr 2.0`), `qty = min(floor(equity * risk_pct / 100 / stop_dist), floor(equity * 4.0 / ref_entry))`.
- Walk `09:36-16:00 ET` 1-minute bars:
  - **Entry fill:** `LIMIT @ ref_entry` fills on the first bar where `bar.low <= ref_entry` (long) or `bar.high >= ref_entry` (short). If never filled before `16:00 ET`, record `no_fill` (`$0` P&L).
  - **Exit:** Starting on the fill bar, check stop vs target. If both touch within the same 1-minute bar, assume **stop hit first** (`loss`). If neither hits by `16:00 ET`, exit at the last regular-session bar's close (`eod_close`).
  - Update simulated `equity += pnl` (or fixed base equity if `--no-compound` is passed).

### 4. Outputs & CLI
- `python3 scripts/backtest.py [TICKERS...] --start YYYY-MM-DD --end YYYY-MM-DD [--spus|--no-spus] [--allow-short|--no-allow-short] [--use-ai|--no-use-ai] [--no-price-filter] [--feed sip|iex] [--equity 100000] [--risk-pct 2.0] [--rr 2.0] [--json] [--csv PATH] [--db PATH]`
- Optional `--db PATH` calls `handle_event` from `scripts/log_run.py` so backtest runs can be browsed in [n8n/ui/server.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/ui/server.py) against a dedicated SQLite DB.

## Left to the Builder
- Bar caching/batching implementation details, empty-day handling, DeepSeek HTTP retry/error fallback, exact drawdown/profit-factor math, and unit tests in `tests/test_backtest.py` (using synthetic 1-minute/daily bar fixtures + mocked clients so tests run deterministically offline).
