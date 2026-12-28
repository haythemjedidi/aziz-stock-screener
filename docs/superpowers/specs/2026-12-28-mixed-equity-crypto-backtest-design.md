# Mixed 24/7 Equity + Crypto Backtest Design (FBPA Swing Colab)

**Date:** 2026-12-28
**Status:** Approved by user

## 1. Intent & Goals

Enable FBPA Swing backtesting across **24/7 crypto pairs** (e.g. `BTC/USD`, `ETH/USD`, `SOL/USD`) both standalone (`universe_preset="crypto"`) and in a **unified mixed Equity + Crypto portfolio** (`universe_preset="spus_and_crypto"` or `custom_tickers="AAPL, BTC/USD"`), compared strictly against the **`SPY`** benchmark (`SPY Buy-and-Hold` and `SPY 1/20-Day MA`), while keeping the live n8n pipeline (`evaluate_daily.py`, `execute_orders.py`, `log_run.py`, `FBPA_Swing.json`) unchanged for now.

## 2. Non-Goals

- No live Alpaca crypto order submission (`execute_orders.py`), SQLite schema migration (`log_run.py` integer `shares` columns), or n8n schedule edits (`FBPA_Swing.json`).
- No `BTC/USD` columns in the Benchmark Comparison table (`compare only to SPY`).
- No intraday (`1H`/`4H`) bar cadences (`TimeFrame.Day` 24/7 daily bars only).

## 3. Architecture & Exact Rules

### 3.1 Universe & Symbology (`n8n/fbpa-swing/scripts/universe.py`)
- **Crypto pair detection (`is_crypto_symbol(symbol: str) -> bool`):**
  - Clean `symbol.strip().upper()`. Treat as crypto iff it matches `<BASE>/<QUOTE>` with `_CRYPTO_QUOTES = frozenset({"USD", "USDC", "USDT", "BTC", "ETH"})` and `len(base) >= 2` (or `base.isalnum()`).
  - Share classes like `"BF/B"` or `"BRK/B"` do NOT match `_CRYPTO_QUOTES`, so `normalize_symbol("BF/B") == "BF.B"` remains preserved (`test_universe.py`).
  - For crypto pairs, `normalize_symbol(" btc/usd ")` returns `"BTC/USD"` (keeping `"/"`).
- **News symbol helper (`crypto_news_symbol(symbol: str) -> str`):**
  - `"BTC/USD"` -> `"BTCUSD"` (removes `"/"`) because Alpaca News API (`GET /v1beta1/news`) indexes crypto under compact `BTCUSD`.
- **Universe presets (`resolve_universe`):**
  - Extend `check` values to `{"spus", "sp500", "crypto", "spus_and_crypto"}`.
  - `_STABLECOIN_BASES = frozenset({"USDC", "USDT", "USDP", "DAI", "TUSD", "BUSD", "GUSD", "PYUSD", "FDUSD"})`.
  - `resolve_crypto_universe(trading_client)`: requires non-`None` `trading_client`; queries `GetAssetsRequest(status=AssetStatus.ACTIVE, asset_class=AssetClass.CRYPTO)`; retains assets where `tradable` is true, status is `ACTIVE`, `asset_class == AssetClass.CRYPTO`, symbol matches `<BASE>/USD`, and `<BASE> not in _STABLECOIN_BASES`; returns sorted deduplicated list.
  - `check="spus_and_crypto"`: resolves SPUS equities (`_read_or_fetch_csv` + equity tradability filter if `trading_client`) concatenated with `resolve_crypto_universe(trading_client)` deduplicated preserving order.
  - Explicit `tickers=[...]` with `trading_client`: filters non-crypto symbols via `AssetClass.US_EQUITY` (`_ALLOWED_EXCHANGES`) and crypto symbols via active tradable `AssetClass.CRYPTO` pairs.
  - `_clean_symbols` in `backtest.py` uses `normalize_symbol` (preserving `"BTC/USD"`) instead of raw `.strip().upper()` only, or keeps uppercase pairs cleanly.

### 3.2 Historical Bars, Timestamps & Calendar (`backtest.py`, `fbpa_engine.py`)
- **Equity vs. Crypto bar fetching (`fetch_daily_bars_batched`):**
  - Keep existing signature `fetch_daily_bars_batched(data_client, symbols, start_date, end_date, feed, crypto_data_client=None)` (default `crypto_data_client=None` preserves existing callers & `evaluate_daily.py`).
  - Split `clean_symbols` into `equity_syms` and `crypto_syms`:
    - `equity_syms`: fetched via `data_client.get_stock_bars(StockBarsRequest(..., feed=feed))`; timestamps converted to `ET_TZ` -> `.date()`.
    - `crypto_syms`: lazy-instantiate `CryptoHistoricalDataClient()` if `crypto_data_client is None`; fetch in batches via `crypto_client.get_crypto_bars(CryptoBarsRequest(symbol_or_symbols=batch, timeframe=TimeFrame.Day, start=datetime.combine(start_date, time(0, 0), tzinfo=timezone.utc), end=datetime.combine(end_date, time(23, 59, 59), tzinfo=timezone.utc)))` (no `feed` argument); bar dates parsed strictly in **UTC** (`dt.astimezone(timezone.utc).date()`) because Alpaca crypto daily candles start at `00:00:00Z` (converting `00:00Z` to `ET_TZ` would shift every bar back 1 day).
- **Eval calendar (`get_trading_days` / `eval_days`):**
  - Equity-only run: `get_trading_days()` returns unique `SPY` bar dates in `[start_date, end_date]` (existing behavior).
  - Run containing >= 1 crypto symbol: `eval_days` is the sorted union of `SPY` dates and crypto bar dates in `[start_date, end_date]` (all 365 calendar days when crypto bars exist; `SPY` is still fetched for warmup + benchmark comparison).
- **News prefetch & causal UTC/ET cutoffs (`backtest.py`, `fbpa_engine.py`):**
  - `fetch_bounded_news()` maps any requested crypto symbol `"BTC/USD"` -> `"BTCUSD"` when building `NewsRequest(symbols=...)` AND maps returned `article.symbols` `"BTCUSD"` back to `"BTC/USD"` in `result` (preserving `max_news_symbols` filtering on raw `art_symbols`).
  - `news_end` in `run_backtest()` covers up to `23:59:59 UTC` of `eval_days[-2]` (or `max(16:00 ET, 23:59:59 UTC)`) when crypto is in `universe_symbols` so weekend/post-16:00-ET crypto news is prefetched.
  - `build_causal_snapshot(..., asset_class: str = "us_equity")` and `_filter_and_dedup_news(..., cutoff_tz=ET_TZ, cutoff_hour=16)`:
    - Equities keep `16:00 ET` causal news boundary.
    - Crypto uses `23:59:59 UTC` (`window_end = datetime(as_of_date.year, as_of_date.month, as_of_date.day, 23, 59, 59, tzinfo=timezone.utc)`, `window_start = window_end - timedelta(days=3)`), eliminating intraday close lookahead.

### 3.3 Excess Returns, Candidate Ranking & SPY Benchmark (`fbpa_engine.py`, `backtest.py`)
- **SPY Weekend / Holiday Carry-Forward:**
  - In `_compute_return_metrics()` (`fbpa_engine.py`): align `spy_df` onto `stock_df["date"]` via `merge_asof(..., direction="backward")` (or reindex + forward-fill `close` strictly `<= date`, falling back cleanly when dates match `Mon–Fri`) so weekend/holiday crypto bars (`Sat/Sun`) compare against Friday's carried-forward `SPY` close (`r_spy_weekend = 0.0`, while 5d `r_exc_5d` includes Sat/Sun crypto moves!). Mon–Fri equity merges stay identical.
  - In `rank_daily_candidates()` (`backtest.py`): accept asset-bar date matching `day_d`; look up the latest `SPY` close `<= day_d` (`spy_prior = spy_df[spy_df["date"] < day_d]`, so if `day_d` has no `SPY` bar—weekend/holiday—`r_spy_d = 0.0`; if `day_d` has a `SPY` bar, `r_spy_d` matches existing equity formula). Crucially: on a weekend/holiday `day_d`, ONLY assets whose bar date `== day_d` (crypto) qualify; equities have no bar on `day_d` so `df["date"].iloc[-1] != day_d` naturally skips them!
- **Benchmark Simulation (`simulate_spy_benchmarks`):**
  - `_simulate_single_spy_rule()` iterates over all `eval_days`: on days when `SPY` has a bar, executes pending `Buy`/`Sell` at `SPY` open and marks to market at `SPY` close (unchanged); on days when `SPY` has no bar (weekends/holidays), carries `SPY` shares and cash forward at `last_spy_close` (marking `exposure` accurately and preventing skipped weekend equity-curve points). Note: `MA20` is computed over actual `SPY` trading bars (`spy_df`), never duplicated weekend closes.
- **Annualization factor:** `periods_per_year = 365.0` when any crypto symbol is in `symbols` (`any(is_crypto_symbol(s) for s in symbols)`), else `252.0` (`_TRADING_DAYS_PER_YEAR`), applied consistently to both Strategy metrics and `SPY` benchmark metrics over the same `eval_days`.

### 3.4 Mixed Positions, Fractional Sizing & Execution Queue (`backtest.py`)
- **Fractional vs. Integer Quantities:**
  - `_Position.shares` and `_PendingOrder.planned_shares` become `float` (`qty: float`).
  - Helper `_round_qty(raw_qty: float, is_crypto: bool) -> float`: for `is_crypto=False`, returns `float(math.floor(raw_qty))` with minimum `1.0` share; for `is_crypto=True`, returns `math.floor(raw_qty * 1e8) / 1e8` (8 decimal places, never exceeding affordable cash) with minimum order notional `>= $1.00` (or `qty > 0.0` matching `$1` minimum).
  - CSV / report `trades["shares"]`: `int(round(qty))` for equities (preserving exact existing int formatting) or rounded `float` (`8` decimals) for crypto.
- **Weekend Equity Pending Orders & Slot Reservation:**
  - `_PendingOrder` does not drop if `bar_pair is None` when the asset is an equity on a weekend/holiday! Specifically:
    - On any `day_d` when an asset has a bar (`bar_pair is not None`), pending `Sell`, `Buy`, or `TopUp` for that symbol executes at `open_px` (`day_d`), checks stops `(open_px, low_px)`, and evaluates post-close if `idx < last_idx`.
    - On any `day_d` when an asset has NO bar (`bar_pair is None`, e.g. `AAPL` on Sat/Sun):
      - Existing equity `_Position` marks to market at its last known `close` (`last_close_by_symbol[sym]`) and checks NO stop loss (`market closed`).
      - Any pending order for that equity stays deferred in `pending_orders` untouched until `day_d` has a bar (`Monday open`), rather than incrementing `skipped_slot_or_cash_cap`.
      - Post-close, symbols without a bar on `day_d` are NOT re-evaluated (`AAPL` keeps its prior state/card and does NOT advance its active holding-bar count).
  - **Weekend `projected_open` bookkeeping:** On `day_d`, `projected_open = len(positions) - same_day_sells_count + deferred_buy_count`, where `same_day_sells_count` counts ONLY `Sell` orders for symbols actually executed/scheduled on the next bar (specifically excluding deferred Friday equity `Sell`s when evaluating Saturday/Sunday crypto, since equities cannot sell until Monday open), and `deferred_buy_count` counts deferred equity `Buy` orders waiting in `pending_orders` (reserving their slots over Sat/Sun so crypto entries do not front-run Monday's queued equity buys).
  - **Active holding-bar counter (`days_held` & `holding_days`):** `_Position` tracks `active_bars_held: int` (incremented only on trading days where that symbol has a bar in `price_lookup`, reset `0` at entry bar `D+1` open; keeping initial entry anchored on `TopUp`). Both post-close `days_held` (for `horizon`) and closed-trade `holding_days` (in `trades` CSV & `episodes` metrics, `+ 1` on `window_end` when settled at final bar close) count only active trading bars for that asset (e.g., Fri open -> Mon open for an equity = `1` active bar).
  - Final settlement (`idx == last_idx`): settles all open positions at their latest bar close on or before `trading_days[-1]` (`last_close_by_symbol[sym]`, e.g., if `end_date` is Sunday, open `AAPL` settles at Friday's close while `BTC/USD` settles at Sunday's close).
  - Note: ATR (`_compute_prior_atr_lookup`) and daily `TopUp` underwater check work cleanly per-symbol on each symbol's own bar dataframe (`bar_df`).

### 3.5 Colab Notebook (`build_colab_notebook.py`, `fbpa_swing_backtest_colab.ipynb`)
- Cell 3 `universe_preset` options: `["spus", "crypto", "spus_and_crypto", "sp500", "custom_tickers"]`.
- `parse_tickers_input(raw)` preserves `"BTC/USD"` (already uppercases `"btc/usd"` -> `"BTC/USD"`).
- `validate_notebook_params`: accepts `"crypto"` and `"spus_and_crypto"` presets, keeps `"crypto"` and `"*/USD"` pairs valid.
- Cell 4: detects `has_crypto = _preset in ("crypto", "spus_and_crypto") or any(fbpa_universe.is_crypto_symbol(s) for s in universe)`; resolves `eval_days` across `SPY` + crypto bars when `has_crypto` is true; instantiates `CryptoHistoricalDataClient` when needed and passes both bars/calendar into `run_backtest`.

## 4. Verification Plan
- Unit tests in `tests/fbpa_swing/` covering `test_universe.py` (crypto normalization preserving `BF/B -> BF.B` and `BTC/USD -> BTC/USD`, stablecoin filtering, mixed preset), `test_fbpa_engine.py` (UTC cutoff vs ET cutoff, `SPY` weekend backward carry-forward in `_compute_return_metrics`), `test_backtest.py` (`CryptoBarsRequest`, `BTC/USD <-> BTCUSD` news mapping, fractional shares, weekend equity carry-forward & Monday open execution, end-of-window Sunday settlement, `SPY` benchmark on 365d calendar), and `test_build_colab_notebook.py`.
- Regression suite: `python3 -W error -m unittest discover -s tests/fbpa_swing -v`, `python3 n8n/fbpa-swing/scripts/build_colab_notebook.py --check`, `python3 -W error -m unittest tests.test_workflows -v`.
