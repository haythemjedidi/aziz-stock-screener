# Zarattini, Barbon, & Aziz (2024) 5-Minute ORB Pipeline Design

**Paper Reference:** Zarattini, Barbon, & Aziz (2024), *"A Profitable Day Trading Strategy For The U.S. Equity Market"*, SSRN 4729284.
**Scope:** Add the systematic 5-minute Opening Range Breakout (ORB) workflow, broker execution, End-of-Day liquidation, SQLite/HTML logging, backtester `--strategy zba2024`, and Google Colab notebook while keeping the original Aziz AI workflow templates (`Aziz_Stock_Screener.json`, `aziz-screener-workflow.json`), legacy `scan_gappers.py` / `place_order.py` CLI entry points, and `aziz` / `legacy` backtest modes intact.

---

## 1. Systematic Strategy Rules & Zero Lookahead

### 1.1 Pass 1 — Pre-Market Baseline (`08:45 ET`, Mon-Fri, `America/New_York`)
Using strictly the prior `14` completed daily trading bars (`bar_date < today_et`, never including today's partial or live bars):
1. **Price filter:** Last completed daily close (`close[-1]`) `> $5.00`.
2. **Liquidity filter:** 14-day mean daily volume `>= 1,000,000` shares.
3. **Volatility filter:** True Range over each of the 14 completed days (with previous close anchored from day `-15`, so 15 daily bars fetched when available, fallback to `high - low` on first bar) has 14-day simple mean `ATR(14) > $0.50`.
4. **Intraday RVOL baseline:** For each eligible ticker, fetch the trailing `14` completed trading days' `09:30-09:35 ET` 5-minute bar (`TimeFrame(5, TimeFrameUnit.Minute)`, exact bar timestamp `09:30:00 America/New_York`, `< today_et`) and compute `avg_5m_vol_14 = mean(volume)`. Skip/mark ineligible if `avg_5m_vol_14 <= 0` or zero 5m history exists.
5. **Persistence:** Save baseline JSON (`/tmp/aziz_orb_baseline.json` by default) containing `run_date`, `eligible` map (`symbol -> {prev_close, avg_daily_vol_14, atr_14, avg_5m_vol_14, sample_days}`), and diagnostic rejected counts. Also emit DB log rows via `log_run.py` (`08:45 ET`).

### 1.2 Pass 2 — "Stocks in Play" & 5-Minute ORB Entry (`09:35 ET`, Mon-Fri)
Immediately after the `09:30-09:35 ET` 5-minute candle closes (`>= 09:35:00 ET`):
1. Fetch today's completed `09:30-09:35 ET` 5-minute bar for every ticker in the `08:45 ET` baseline.
2. **Relative Volume (RVOL):** `rvol = today_5m_vol / avg_5m_vol_14`. Keep only tickers with `rvol >= 1.0`.
3. **Ranking:** Sort descending by `rvol` (tie-break deterministically by `symbol` ascending) and take the **Top 20** tickers.
4. **Direction Filter (5m ORB Candle):**
   - **Bullish (`close > open`):** Signal `LONG`. Breakout stop-entry at `or_high` (`high` of `09:30-09:35 ET` bar). Ignore short breakouts.
   - **Bearish (`close < open`):** Signal `SHORT`. Breakout stop-entry at `or_low` (`low` of `09:30-09:35 ET` bar). Ignore long breakouts.
   - **Doji (`close == open`):** Skip explicitly with bias `SKIP (Doji)` and clear note.
5. **Short Gating (Default OFF):**
   - `--allow-short` defaults to `False`.
   - When a bearish signal triggers and `--allow-short` is `False`, do **not** drop silently: emit a row with `Bias = SKIP (Short Disabled)` and reason `bearish 5m ORB skipped (--allow-short is off)`.
   - When `--allow-short` is `True` and Alpaca asset metadata reports `shortable=False` or `easy_to_borrow=False`, emit `Bias = SKIP (Not Shortable)` with reason `asset not shortable / hard to borrow`.

### 1.3 Risk Management, Sizing, & Execution (`PAPER_MODE=true`)
1. **Hard Stop Distance:** `stop_dist = 0.10 * ATR(14)`.
   - Long: `stop_price = round(entry_price - 0.10 * ATR(14), 2)`.
   - Short: `stop_price = round(entry_price + 0.10 * ATR(14), 2)`.
   - Ensure strictly valid stop gap (`>= $0.01`, else skip).
2. **No Fixed Take-Profit:** Winners run until stopped out or force-closed at `15:59 ET`.
3. **Position Sizing (`risk_pct = 1.0%` default, `max_leverage = 1.0` default — No Leverage):**
   - Risk budget: `risk_dollars = equity * (risk_pct / 100.0)` (default `1.0%` of equity).
   - Risk-based shares: `risk_shares = int(risk_dollars // stop_dist)`.
   - Per-slot no-leverage cap across up to `max_positions = 20`:
     `slot_budget = (equity * max_leverage) / max_positions`.
     `cap_shares = int(slot_budget // entry_price)`.
   - Cash-BP guard across the batch: `qty = min(risk_shares, cap_shares, int(remaining_cash // entry_price))` (`>= 1` or logged as `SKIP (Size 0)`).
   - Guarantees total gross notional across all Top-20 concurrent orders cannot exceed `1.0x` equity (`max_leverage = 1.0`).
4. **Paper Execution & Broker OTO Orders:**
   - Environment gate `PAPER_MODE` defaults to `"true"`. Non-paper (`PAPER_MODE=false`) is blocked unless explicit `--allow-live` opt-in is passed; `get_clients()` enforces `paper=True` in paper mode.
   - CLI defaults to dry-run (`--execute` required to submit to Alpaca Paper; n8n `Aziz_ORB_2024` invokes `--execute` against Paper).
   - Submit broker-side **`OrderClass.OTO`** (`StopOrderRequest` trigger at `or_high` for `BUY` or `or_low` for `SELL`, `TimeInForce.DAY`, `order_class=OrderClass.OTO`, `stop_loss=StopLossRequest(stop_price=...)`, no `take_profit`, `client_order_id="aziz_orb_{YYYYMMDD}_{SYMBOL}"`).
   - Uses `StopOrder` breakout trigger (or immediate `MarketOrder` OTO fallback only when `--market-if-triggered` is requested and live price already crossed `or_high`/`or_low`? Wait: for exact Alpaca stop-entry semantics cleanly, if live quote already crossed trigger before submission, log or submit stop slightly safely vs market — specifically: if `side == BUY` and current ask/last >= `or_high`, a `StopOrder` would reject on Alpaca if trigger <= current market; wait — check `place_order.py`! Using `MarketOrderRequest` with `OrderClass.OTO` + `StopLossRequest` when already broken out, or `StopOrderRequest` when still below `or_high` / above `or_low` avoids Alpaca stop-trigger rejection at `09:35:05`!). Documented and tested cleanly.

### 1.4 Pass 3 — End-of-Day Liquidation & Reconciliation (`15:59 ET`, Mon-Fri)
- `n8n/aziz/scripts/eod_close.py` runs at `15:59 ET`:
  1. Lists open orders and cancels any unfilled `client_order_id` starting with `aziz_orb_` (`DAY` entry triggers that did not fill).
  2. Lists open positions (`get_all_positions()`) and submits close orders (`close_position(symbol)` — or `MarketOrderRequest` opposite side; restricting to `aziz_orb_` tracked positions from today or `--close-all-aziz` safe filter so non-Aziz symbols in a shared paper account are never touched!). Let's match open positions to symbols that have filled `aziz_orb_` orders today (or explicit `--symbols` override), so FBPA/other bots sharing the Paper account are protected.
  3. Collects closed/filled `aziz_orb_` order fills, computes realized day P&L per closed symbol + portfolio total, outputs JSON summary, and logs via `log_run.py log-eod`.

---

## 2. Architecture & Component Split

- **Keep n8n lean:** All 14-day rolling daily/5m Alpaca queries, ATR(14), RVOL ranking, ORB filtering, sizing, OTO submission, and EoD reconciliation live in Python scripts under `n8n/aziz/scripts/`. n8n only triggers on `08:45 ET`, `09:35 ET`, `15:59 ET` schedules (`America/New_York`), invokes Python via `Execute Command`, formats short notifications for Telegram, and calls `log_run.py`.
- **Preserve Legacy Workflow & Scripts:**
  - `n8n/aziz/Aziz_Stock_Screener.json` and `n8n/aziz/aziz-screener-workflow.json` remain untouched so the user can re-enable DeepSeek/SearXNG filtering in the old template later.
  - `scan_gappers.py` and `place_order.py` preserve their existing function signatures and CLI flags used by `aziz` / `legacy` backtest and unit tests.
- **New / Updated Files:**
  - `n8n/aziz/scripts/orb_screener.py`: ZBA 2024 `premarket` and `open` Python engine + CLI.
  - `n8n/aziz/scripts/eod_close.py`: `15:59 ET` EoD order cancellation, position liquidation, and P&L reconciliation.
  - `n8n/aziz/scripts/place_order.py`: Add `PAPER_MODE` enforcement, `submit_orb_oto_order`, and batch `execute-orb` subcommand/mode without breaking single-order CLI tests.
  - `n8n/aziz/scripts/log_run.py`: Add `log-eod` command (`15:59 ET` pass) and `eod_pnl` / `exit_detail` tracking.
  - `n8n/aziz/ui/server.py`: Add `"15:59 ET"` pass filter and ZBA ORB bias options (`"LONG"`, `"SHORT"`, `"SKIP (Doji)"`, `"SKIP (Short Disabled)"`, `"SKIP (Not Shortable)"`).
  - `n8n/aziz/Aziz_ORB_2024.json` & `n8n/aziz/aziz-orb-2024-workflow.json`: New 3-pass lean n8n workflow + importable template.
  - `n8n/aziz/scripts/backtest.py`: Add `--strategy zba2024` end-to-end simulation & metrics (`--risk-pct` default `1.0` for zba2024 / configurable, `--max-leverage 1.0`, `--allow-short` off default).
  - `n8n/aziz/scripts/build_colab_notebook.py` & `n8n/aziz/aziz_orb_backtest_colab.ipynb`: Interactive Colab notebook builder (`--check`) + notebook with matplotlib equity/drawdown charts and strategy/ticker reports.
