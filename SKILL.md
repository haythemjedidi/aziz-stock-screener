---
name: aziz-stock-screener
description: Screens US equities for pre-market "Stocks in Play" and Day 2-3 continuation movers using Alpaca Markets data and 72-hour Benzinga headlines, evaluating Long vs. Short setups, fixed percentage position sizing, and ATR-validated 2:1 / 3:1 profit targets via Andrew Aziz's VWAP, Opening Range Breakout, and Three-Day Rule criteria. Use when scanning pre-market gappers, building a watchlist, or analyzing a stock for day trading.
compatibility: Requires python3, alpaca-py, pandas, tabulate, and ALPACA_API_KEY / ALPACA_SECRET_KEY (or APCA_API_KEY_ID / APCA_API_SECRET_KEY) environment variables.
metadata:
  version: "1.0.0"
  hermes:
    tags:
      - trading
      - stocks
      - screener
      - alpaca
    requires_env:
      - ALPACA_API_KEY
      - ALPACA_SECRET_KEY
---

# Andrew Aziz Stock Selection & Trade Bias Workflow

Follow this exact sequence whenever the user asks to scan the market or evaluate tickers:

## Prerequisites & Script Paths
- Resolve `<skill-dir>` as the directory containing this `SKILL.md` file so the scripts work regardless of the current working directory.
- Ensure `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` (or `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY`) are set in the environment, and Python dependencies (`alpaca-py`, `pandas`, `tabulate`) from `<skill-dir>/requirements.txt` are installed before running.

## 1. Run the Quantitative, News & Trade Plan Scan
Execute `python3 <skill-dir>/n8n/aziz/scripts/scan_gappers.py` (pass `--risk-pct <N>` if the user specifies a risk percentage other than `2.0`, `--equity <USD>` if specified, `--feed sip` if requested, `--spus` to restrict the scan universe to SPUS ETF holdings, or `--allow-short` only if the user explicitly asks to include short setups; both `--spus` and `--allow-short` are disabled by default).
- **Baseline Liquidity & Price:** **$10–$100 price**, **500,000+ avg daily volume**, and **$0.50+ 14-day ATR**.
- **Track A — Day 1 Fresh Gapper:** Today's gap **≥ ±2%** + **50,000+ pre-market volume** (or 2,500+ on free IEX feed).
- **Track B — Day 2–3 Continuation Mover (Three-Day Rule):** Cumulative move over the last **2–3 trading days ≥ ±10%** with **≥ 1.5x Relative Volume** on the prior session, even if today's pre-market gap is flat.
- Reject any ticker flagged `FILTERED OUT` or `SKIP (ATR Exhausted)`.

## 2. Evaluate the 72-Hour Catalyst Column (Web Search Fallback Only)
For every ticker marked **`In Play`**:
- **Primary Source:** Inspect the **`72h Catalyst Headlines`** column returned by `scan_gappers.py` first to identify the driving fundamental catalyst (earnings, guidance, FDA decision, analyst rating, major contract, or sector sympathy).
- **Fallback Rule:** Only run a web search if a ticker's `72h Catalyst Headlines` column shows **`No 72h Alpaca headline`** or needs clarification on float/short interest (>30% short interest warning).
- **Filter Out Noise:** Discard tickers whose move was slow drift without a real fundamental catalyst.
- **Finalist Selection:** Narrow the list down to the **top 2 to 3 cleanest "Stocks in Play"**.

## 3. Apply Opening Range, VWAP, 2% Risk & ATR Sanity Rules
Evaluate each finalist using Andrew Aziz's 9:30 AM ET execution and risk management rules:
- **A+ Long (Day 1 Gapper):** Gapped up ≥ 2% + holding/reclaiming **above VWAP** + breaking above the 1-min or 5-min Opening Range high. Stop-loss: just below VWAP.
- **A+ Short (Day 1 Gapper):** Gapped down ≤ -2% + staying/rejecting **below VWAP** + breaking below the 1-min or 5-min Opening Range low. Stop-loss: just above VWAP.
- **Day 2–3 Continuation Setup:** Look for a clean **VWAP bounce**, **ABCD pattern**, or **Bull/Bear Flag** in the direction of the 3-day catalyst after initial opening volatility settles.
- **Risk, Profit-Taking & ATR Warnings:** Never risk more than **2%** of total account equity on any single trade. Use the script's **`VWAP Stop (Risk/sh)`**, **`Size`**, and **`2:1 / 3:1 Targets`** columns. If **`2:1 / 3:1 Targets`** shows an ATR warning (`[⚠️ 3R > Full ATR]` or `[⚠️ 3R > Rem ATR]`), advise taking the majority of profits at **2:1** or waiting for a tighter pullback closer to VWAP before entering.

## 4. Final Output Format
Present a concise summary table with:
`Ticker | Track | Price | Gap / 3D % | 72h Catalyst | VWAP & 5m OR | Bias | Stop-Loss & Share Size | 2:1 & 3:1 Targets`
## 5. Paper-Trading Bracket Order Execution (`n8n/aziz/scripts/place_order.py`)
If the user asks to place or test a paper trade on one of the scanned tickers:
- **Mandatory Safety Preview:** Always run `python3 <skill-dir>/n8n/aziz/scripts/place_order.py <TICKER> <long|short> --stop <VWAP_STOP>` **without `--execute` first** to display the dry-run order summary (pass `--allow-short` when placing a `short` order).
- **Explicit Confirmation:** Ask the user to confirm the entry, stop-loss, share count, and take-profit target before re-running with `--execute`.
- **Alpaca Bracket Rules:** Note that Alpaca bracket orders require `time_in_force="day"` and only execute during regular market hours (9:30 AM – 4:00 PM ET).
- **Short Position Limitation:** For short positions, Alpaca's `TakeProfitRequest` rejects `limit_price < base_price + 0.01`. The script handles this by:
  1. Placing the SHORT entry as a SIMPLE order
  2. Warning that TP/SL must be placed as separate orders after entry fills
  3. Suggesting alternatives: use `--target` to specify TP >= entry + $0.01, or manually place TP/SL orders

