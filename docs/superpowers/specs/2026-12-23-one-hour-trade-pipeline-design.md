# 1-Hour Trade High Volume Runner n8n Pipeline Design

## Intent & Why
Automate the day-trading methodology defined in [The 1-Hour Trade_ High Volume Runner Strategy Briefing.docx](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n-1-hour-trade/The%201-Hour%20Trade_%20High%20Volume%20Runner%20Strategy%20Briefing.docx) inside [n8n-1-hour-trade](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n-1-hour-trade), following the self-hosted n8n + Python `alpaca-py` + SQLite/HTML UI + Telegram + optional AI Qualifier architecture in [n8n](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n).

The pipeline targets `$1.00–$10.00` high-volume runners in the first 20 minutes after market open (`09:30–09:50 ET`), qualifies setups strictly against multi-timeframe Green/Red flags and the 3:1 reward-to-risk rule, submits conditional One-Triggers-All (OTO) stop-limit + stop-loss orders on Alpaca Paper, and actively advances stop-losses from `09:46–10:30 ET` while leaving protective `DAY` stops active after `10:30 ET`.

## Goals, Non-Goals, and Anti-Goals
- **Goals:**
  - **Phase 1 — Real-Time Scanning (`09:35–09:50 ET`):** Scan `NYSE`, `AMEX`, and `NASDAQ` equities priced `$1.00–$10.00` with `>= 30,000` shares traded today matching either:
    - *Primary Scan:* `>= +4%` from previous close AND `>= 30x` average volume for the exact time of day (computed against a 20-trading-day intraday baseline for `09:30 ET` through current minute).
    - *Secondary (Redundant) Scan:* `>= +6%` for the day and `>= 30,000` shares today (no RVOL ratio gate).
  - **Phase 2 — Strict Multi-Timeframe Qualification (Green vs. Red Flags):** Analyze 2-year Weekly, 1-year Daily, and 5-minute charts (plus 1-minute bars for opening-range precision) to evaluate Green Flags, Red Flags, Candlestick signals, `15m HOD` (`09:30–09:45 ET`), opening-range pullback low, and next daily resistance. A setup is `QUALIFIED` only when it has `>= 1` Green Flag, `>= 3:1` reward-to-risk, `0` Red Flags (strict hard disqualification), and `current_price < entry_stop` (no chasing).
  - **Phase 3 — OTO Stop-Limit Execution (`09:45–09:50 ET`):** Size positions using `1–3%` of account equity (default `2.0%`) divided by `(entry - stop_loss)`, warn if equity `< $25,000` (PDT/settlement notice), and auto-submit an Alpaca Paper (`paper=True`) `OrderClass.OTO` `StopLimitOrderRequest` (`$0.01` above `15m HOD`) paired with a simultaneous `StopLossRequest` (`$0.01` below the opening-range pullback low).
  - **Phase 4 — Active Position Management Loop (`09:46–10:30 ET`):** Run every minute via n8n schedule to inspect open `1hr_`-tagged Alpaca Paper positions/orders and 1m/5m bars, advancing the active stop-loss order in place via `ReplaceOrderRequest` to break-even after a post-breakout pullback resumes, trailing upward on new HOD breaks, and tightening/exiting at major daily resistance. Unfilled stale entry orders are cancelled at `10:15 ET`; at `10:30 ET`, active trailing stops remain open as `TimeInForce.DAY` orders on Alpaca until market close or manual exit.
  - **Observability & Safety:** Mirror [n8n](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n) with SQLite WAL logging (`runs`, `node_events`, `stock_picks`, `trades`), a filterable HTML dashboard, Telegram alerts on scans/entries/stop-moves/exits, an `Error Trigger` logger, and optional SearXNG + LLM qualitative sanity check that degrades gracefully to deterministic ranking.
- **Non-Goals:**
  - Live/real-money order execution (`TradingClient(..., paper=True)` is strictly enforced).
  - Short selling (the 1-Hour Trade strategy is long breakout only).
  - Modifying or coupling with the existing Aziz screener in [n8n](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n).
- **Anti-Goals:**
  - Never place market orders or chase entries when `current_price >= entry_stop` ("no market orders out of fear of missing a move").
  - Never lower an already-advanced stop-loss or cancel a protective stop without atomic replacement (`replace_order_by_id`).
  - Never allow the optional AI node to override hard quantitative gates (`$1–$10`, `>= 1` Green Flag, `0` Red Flags, `3:1 R:R`, `1–3%` risk).

## Constraints
- **Market Data Feed (`--feed iex` default, matching `scan_gappers.py`):** Default `--feed` is `iex` (free real-time tier), with `--feed sip` supported via CLI flag. On `iex`, 20-day `09:30–09:50 ET` intraday baselines for `$1–$10` tickers can occasionally be sparse/zero; when `avg_tod_volume <= 0` and `today_vol >= 30_000` with `>= +4%`, mark `tod_rvol` clearly (`N/A` / sparse baseline) and let the Secondary (`+6%` + `>= 30,000`) scan still capture valid runners.
- **Alpaca Rate Limits:** Pre-filter active `NYSE`/`AMEX`/`NASDAQ` symbols via batch `StockSnapshotRequest` on `$1.00–$10.00`, `>= 30,000` shares today, and `>= +4%` gain before fetching 20-day intraday baseline bars only for shortlisted candidates.
- **Alpaca OTO Entry/Stop Mechanics:** `StopLimitOrderRequest` with `order_class=OrderClass.OTO` requires `stop_price > current_price` for a `BUY` breakout trigger and accepts `stop_loss=StopLossRequest(stop_price=...)`. When the parent stop-limit fills, Alpaca activates the child stop order; `manage_position.py` discovers that open child stop order and updates it in place via `ReplaceOrderRequest(stop_price=...)`.
- **Docker & Host Path Compatibility:** All workflow `Execute Command` nodes invoke scripts under `/workspace/aziz-stock-screener/n8n-1-hour-trade/scripts/` so the workflow works both when mounted into the existing [n8n/docker-compose.yml](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/docker-compose.yml) (with `SCREENER_PATH=..`) and when run from a standalone compose stack in [n8n-1-hour-trade](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n-1-hour-trade) on non-conflicting ports (`5679` for n8n, `5681` for UI, `127.0.0.1:8081` for SearXNG).
- **Strict Project Rule:** No emojis anywhere in code, UI, Telegram templates, or documentation.

## Approaches Considered
1. **Approach 1 (Chosen): Self-Contained Mirror of `n8n/` inside `n8n-1-hour-trade/`** — Dedicated `scripts/`, `ui/`, `logs/`, `One_Hour_Trade.json`, `docker-compose.yml`, and `README.md` inside [n8n-1-hour-trade](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n-1-hour-trade). Keeps both strategies decoupled, matches existing conventions, and enables full `pytest` coverage.
2. **Approach 2: Pure n8n-Native HTTP/JS Nodes (Rejected)** — Implementing 20-day time-of-day RVOL baselines and 2y/1y/5m SMA/resistance/candlestick math in JS Code nodes is slow, fragile, and untestable with `pytest`.
3. **Approach 3: Shared Engine in `n8n/scripts/` (Rejected)** — Mixes two distinct strategies' SQLite schemas and UI filters in one directory.

## Architecture & Component Design

### Directory Layout
```text
n8n-1-hour-trade/
├── One_Hour_Trade.json       # Importable n8n workflow (America/New_York)
├── docker-compose.yml        # Standalone stack (ports 5679, 5681, 8081)
├── n8n.Dockerfile            # n8n image with python3, alpaca-py, pandas, tabulate
├── .env.example
├── README.md
├── logs/                     # SQLite DB (one_hour_logs.db) + runtime state
├── searxng/
│   ├── Dockerfile
│   └── settings.yml
├── scripts/
│   ├── __init__.py
│   ├── scan_runners.py       # Phase 1 + Phase 2 scanner & qualifier
│   ├── place_oto_order.py    # Phase 3 stop-limit OTO order & risk sizing
│   ├── manage_position.py    # Phase 4 09:46-10:30 ET stop-advancing manager
│   └── log_run.py            # SQLite WAL logger for runs, picks, and trade updates
└── ui/
    ├── __init__.py
    └── server.py             # Filterable HTML dashboard on port 5681
```

### 1. `scripts/scan_runners.py` (Phase 1 + Phase 2)
- **CLI Interface:**
  - `python3 scan_runners.py [TICKERS ...] [--feed iex|sip] [--risk-pct 2.0] [--equity USD] [--max-rvol-days 20] [--all] [--json]`
  - Defaults: `--feed iex`, `--risk-pct 2.0` (validated `1.0 <= risk_pct <= 3.0`), `--all` outputs both qualified and filtered-out rows (with `Rejection Reasons`) for SQLite logging.
- **Phase 1 — Real-Time Scanning:**
  1. Fetch active tradable US equities on `NYSE`, `AMEX`, `NASDAQ` (`AssetStatus.ACTIVE`, `AssetClass.US_EQUITY`, alpha symbols).
  2. Batch `StockSnapshotRequest` (`BATCH_SIZE = 500`): keep symbols with latest price in `[$1.00, $10.00]`, today's cumulative volume `>= 30,000`, and `pct_change >= +4.0%` from previous daily close.
  3. For each shortlisted symbol, fetch trailing `20` trading days of 1-minute (or 5-minute fallback) bars for the same `09:30 ET` -> `current_et_time` intraday slice, compute `avg_tod_volume`, and compute `tod_rvol = today_cum_vol / avg_tod_volume` (when `avg_tod_volume > 0`).
  4. Tag `Scan Match`:
     - `"PRIMARY+SECONDARY"` if `pct_change >= 6.0` and `tod_rvol >= 30.0`
     - `"PRIMARY (30x RVOL)"` if `pct_change >= 4.0` and `tod_rvol >= 30.0`
     - `"SECONDARY (+6%)"` if `pct_change >= 6.0` and (`tod_rvol < 30.0` or sparse baseline)
     - Otherwise discard before Phase 2.
- **Phase 2 — Strict Multi-Timeframe Qualification & Setup Calculation:**
  1. Fetch 2-year Weekly bars, 1-year Daily bars, and today's 5-minute + 1-minute bars.
  2. Compute `SMA_30`, `SMA_50`, `SMA_200` on daily closes, major daily/weekly support and resistance zones (clustered swing highs/lows), 3–12 month consolidation range/volume profile, 52-week/2-year high status, recent abrupt selloffs, and gap-up percentage (`(open - prev_close) / prev_close`).
  3. Detect key candlestick signals on the latest completed 5m and daily bars (`Doji / Spinning Top`, `Hammer`, `Hanging Man`, `Inverted Hammer`, `Shooting Star`).
  4. Evaluate **Green Flags** (longer-term support immediately below price; tight low-volume 3–12m range; new long-term high; breaking above 50-day or 200-day SMA).
  5. Evaluate **Red Flags (all hard-disqualifying)**:
     - Significant overhead resistance closer than `3 * risk` (`reward_to_risk < 3.0`)
     - Major SMA lines (`30`, `50`, or `200`-day) immediately above current price (within `1 * risk` or blocking the `3:1` path)
     - Large, abrupt recent selloff ("trapped buyers" overhead)
     - Large fade-prone gap up (`gap_pct >= 25.0%`, tunable constant)
  6. Compute **15m ORB Levels**:
     - `or_ready`: `true` at/after `09:45:00 ET` (or when 15m of bars exist); `false` during `09:35–09:44 ET`.
     - `hod_15m`: max high across bars from `09:30:00` through `09:44:59 ET` (or open-to-now when `or_ready == false`).
     - `pullback_low`: lowest low of the opening-range pullback (minimum low after the initial morning peak, falling back to `15m LOD` if no pullback candle formed yet).
     - `entry_stop = round(hod_15m + 0.01, 2)`, `entry_limit = round(entry_stop, 2)`, `stop_loss = round(pullback_low - 0.01, 2)`.
     - `risk_per_share = round(entry_stop - stop_loss, 2)` (must be `>= $0.05` and `> 0`).
  7. **Qualification Gate:** Set `Status = "QUALIFIED"` only if `len(green_flags) >= 1`, `len(red_flags) == 0`, `reward_to_risk >= 3.0`, and `current_price < entry_stop` (otherwise mark `FILTERED OUT (Already Extended)` or list specific `Red Flags` / `Missing Green Flags` / `< 3:1 R:R`). Rank qualified setups by Green Flag count, `PRIMARY` RVOL match, and R:R ratio.

### 2. `scripts/place_oto_order.py` (Phase 3)
- **CLI Interface:**
  - `python3 place_oto_order.py SYMBOL --hod-15m FLOAT --pullback-low FLOAT [--limit-offset 0.00] [--risk-pct 2.0] [--next-resistance FLOAT] [--max-open-positions 2] [--execute] [--json]`
- **Behavior:**
  - Validates `1.0 <= risk_pct <= 3.0`, checks `equity < $25,000` (emits explicit PDT / 3-day cash-settlement warning), and verifies the live price is `< stop_price` (no chasing already-triggered breakouts).
  - Counts **both** open `1hr_` positions and pending unfilled `1hr_` entry orders toward `--max-open-positions 2`, and rejects duplicate entries for a symbol already held or pending.
  - Computes `stop_price = round(hod_15m + 0.01, 2)`, `limit_price = round(stop_price + limit_offset, 2)`, `stop_loss = round(pullback_low - 0.01, 2)`, `risk_per_share = stop_price - stop_loss`.
  - Computes `qty = min(floor((equity * risk_pct / 100) / risk_per_share), floor(effective_buying_power / limit_price))`.
  - Without `--execute`, prints summary/JSON dry-run and exits `0`.
  - With `--execute`, submits `StopLimitOrderRequest(symbol=SYMBOL, qty=qty, side=OrderSide.BUY, stop_price=stop_price, limit_price=limit_price, time_in_force=TimeInForce.DAY, order_class=OrderClass.OTO, stop_loss=StopLossRequest(stop_price=stop_loss), client_order_id=f"1hr_{SYMBOL}_{date_str}_{ts}")` strictly on `paper=True`.
  - Outputs structured JSON (when `--json`) containing `order_id`, `client_order_id`, `symbol`, `qty`, `entry_stop`, `entry_limit`, `stop_loss`, `risk_dollars`, `pdt_warning`, and `status`.

### 3. `scripts/manage_position.py` (Phase 4)
- **CLI Interface:**
  - `python3 manage_position.py [--db /workspace/logs/one_hour_logs.db] [--feed iex|sip] [--cancel-stale-after 10:15] [--resistance-action tighten|exit] [--execute] [--json]`
- **Behavior:**
  1. Queries Alpaca open positions and open orders (`GetOrdersRequest(status=QueryOrderStatus.OPEN)`), matching active trades registered in SQLite (`trades` table) or carrying the `1hr_` `client_order_id` prefix.
  2. At/after `10:15 ET`, cancels any still-unfilled `1hr_` entry orders so late breakouts outside the prime window do not trigger accidentally.
  3. For filled open positions with an active child `STOP` order:
     - Fetches today's `1m` and `5m` bars from entry timestamp onward.
     - Tracks `entry_price`, `initial_stop`, `current_stop`, `highest_hod_since_entry`, `be_moved`, and `next_resistance` in SQLite.
     - **Rule A — Advance to Break-Even:** If `!be_moved` and bars show a post-entry pullback (at least one lower 1m/5m bar or pullback low above `current_stop`) followed by upward resumption (price rising above the pullback bar's high and `>= entry_price + 0.02`), propose `new_stop = round(entry_price, 2)`.
     - **Rule B — Incremental HOD Trail:** If `be_moved` and latest price/bar prints a new HOD above prior `highest_hod_since_entry`, identify the most recent confirmed higher swing/pullback low `L` below current price (`L - 0.01 > current_stop`) and propose `new_stop = round(L - 0.01, 2)`.
     - **Rule C — Resistance Action:** If `next_resistance` is reached (`high >= next_resistance * 0.995`):
       - `tighten` (default): move stop to `max(current_stop, round(max(prev_1m_low - 0.01, price * 0.985), 2))`.
       - `exit`: cancel open stop order and submit `MarketOrderRequest(side=OrderSide.SELL, qty=pos_qty, time_in_force=TimeInForce.DAY)` to take profit at resistance.
     - Enforces monotonic guard: never lower `stop_price` (`new_stop > current_stop` and `new_stop <= current_price - 0.01`).
     - In `--execute` mode, calls `trading_client.replace_order_by_id(stop_order_id, ReplaceOrderRequest(stop_price=new_stop))` and logs the transition in SQLite + JSON output for Telegram notification.
  4. When the loop ends at `10:30 ET`, open `DAY` trailing stop orders remain active on Alpaca until market close or manual exit.

### 4. `scripts/log_run.py` & `ui/server.py`
- Mirrors [n8n/scripts/log_run.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/scripts/log_run.py) and [n8n/ui/server.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/ui/server.py) using SQLite WAL at `/workspace/logs/one_hour_logs.db`:
  - `runs`, `node_events`, `stock_picks`, plus `trades` (`symbol`, `entry_order_id`, `stop_order_id`, `entry_price`, `initial_stop`, `current_stop`, `be_moved`, `highest_hod`, `next_resistance`, `state`, `last_action`).
  - Subcommands: `log-scan`, `log-ai`, `log-order`, `log-manage`, `log-error`, `register-trade`.
  - HTML UI on port `5681` with filters by date range, pass (`pre_or_scan`, `orb_entry`, `manage_loop`, `error`), node status, scan match / qualification status, and ticker checkboxes, plus an Active Trades & Stop-Advance History panel.

### 5. `One_Hour_Trade.json` (n8n Workflow)
- Timezone: `America/New_York`; `errorWorkflow` wired to `Error Trigger -> Log Workflow Error`.
- **Branch 1 — Early Alert Preview (`35,40 9 * * 1-5`):**
  1. `Schedule: Pre-ORB Alert Scan (09:35–09:40 ET)` -> `Run Runner Scan (Preview)` (`scan_runners.py --all --json`) -> `Parse Runner Candidates` -> `Log Scan`.
  2. Since `OR Ready == false`, sends a concise Telegram preview of active `$1–$10` high-volume runners forming their 15m opening range without placing orders.
- **Branch 2 — 15m ORB Scan, Qualify & OTO Execution (`45,47,50 9 * * 1-5`):**
  1. `Schedule: 15m ORB Entry (09:45–09:50 ET)` -> `Run Runner Scan (Entry)` (`scan_runners.py --all --json`) -> `Parse Runner Candidates` (`Code` node, verifies `orReady === true`) -> `Log Scan`.
  2. `Has Qualified Setups?` (`If` node):
     - False branch -> `Send No Runner Setups (Telegram)` -> `Log AI & Scan Telegram`.
     - True branch -> `AI Flag & Catalyst Sanity Check (Optional)` (`onError: continueRegularOutput`, SearXNG + LLM verifies no obvious news halt/reverse-split trap, outputs ranked picks + `Discarded:` section) -> `Parse AI Selection` (`Code` node, picks top #1 eligible setup not already open/pending, falls back to deterministic #1 on AI error/empty/unparseable output) -> `Place Stop-Limit OTO Order` (`place_oto_order.py --execute --json`, `onError: continueRegularOutput`) -> `Register Trade in SQLite` -> `Send Entry & OTO Summary (Telegram)` -> `Log Order & Telegram`.
- **Branch 3 — Active Position Management Loop (`46-59 9 * * 1-5` and `0-30 10 * * 1-5`):**
  1. `Schedule: Manage Open Trades (09:46–10:30 ET)` -> `Manage Positions` (`manage_position.py --execute --json`).
  2. `Parse Management Actions` (`Code` node) -> `Has Stop Updates or Exits?` (`If` node) -> True: `Send Stop Update (Telegram)` + `Log Manage Tick` (False skips Telegram alerts to avoid per-minute spam).

## What's Left to the Builder
- Exact numeric heuristics for chart patterns (e.g., 3–12m tight-consolidation ATR/range ratio threshold, abrupt-selloff percentage drawdown window, daily swing-point window size for support/resistance clustering, and pullback-completion bar rules) are centralized as named constants in `scan_runners.py` and `manage_position.py` and covered by unit tests.
- Choose whether `manage_position.py` defaults to `--resistance-action tighten` (recommended) when price hits daily resistance; keep `--resistance-action exit` available as a flag.
