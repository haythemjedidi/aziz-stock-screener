# n8n Automation Setup (Self-Hosted + SearXNG + Telegram)

This folder provides a two-pass n8n workflow and a self-hosted SearXNG Docker setup for the Andrew Aziz stock screener.

> Note: `Execute Command` nodes require a **self-hosted** n8n instance (`Execute Command` is disabled on n8n Cloud).

## Contents

```text
n8n/
├── docker-compose.yml            # Shared stack: n8n (5678), SearXNG (8080), aziz UI (5680)
├── searxng/
│   ├── Dockerfile                # SearXNG image with custom settings.yml
│   └── settings.yml              # Enables JSON output (formats: [html, json]) + limiter: false
└── aziz/
    ├── Aziz_Stock_Screener.json  # Importable n8n workflow (08:45 ET + 09:35 ET passes)
    ├── README.md
    ├── scripts/                  # scan_gappers.py, place_order.py, log_run.py, backtest.py
    ├── ui/                       # Lightweight HTTP SQLite dashboard (port 5680)
    └── logs/                     # screener_logs.db + backtest logs
```

## 1. Start SearXNG (Free Web Search Fallback)

1. Generate a random secret key and place it in `n8n/searxng/settings.yml` (`server.secret_key`):
   ```bash
   openssl rand -hex 32
   ```
2. Build and start SearXNG from `n8n/`:
   ```bash
   cd n8n
   docker compose up -d --build
   ```
3. Verify JSON search output works:
   ```bash
   curl "http://localhost:8080/search?q=NVDA+stock+news&format=json"
   ```

## 2. Prepare the Host Environment for n8n

Ensure the machine running n8n has Python dependencies installed and Alpaca credentials exported in n8n's process environment:

```bash
pip install -r ../requirements.txt
export ALPACA_API_KEY="your_key"
export ALPACA_SECRET_KEY="your_secret"
```

## 3. Import and Configure the Workflow

1. Open your self-hosted n8n UI, create a new workflow, and choose **Import from File** -> select `n8n/aziz/Aziz_Stock_Screener.json`.
2. Confirm the script paths in the `Execute Command` nodes resolve to `/workspace/aziz-stock-screener/n8n/aziz/scripts/...` inside the shared `n8n` container.
3. Configure credentials on the nodes:
   - **Telegram** (`Send Pre-Market Watchlist (Telegram)` and `Send 9:35 Setup & Execution (Telegram)`): add your Telegram Bot credential and replace `REPLACE_WITH_TELEGRAM_CHAT_ID`.
   - **SearXNG Web Search**: create a SearXNG credential pointing to `http://localhost:8080/` (or `http://host.docker.internal:8080/` if n8n itself runs in Docker).
   - **Chat Model (`OpenAI Chat Model`)**: attach your OpenAI API credential, or delete it and connect a Gemini / Anthropic / Ollama Chat Model sub-node instead.
4. Confirm workflow **Settings -> Timezone** is set to `America/New_York` so `45 8 * * 1-5` and `35 9 * * 1-5` follow US Eastern Time (including DST).

## 4. Disabling / Bypassing the Optional AI Agent Node

If you want zero LLM usage and pure Python output:
1. Disable or disconnect `AI Catalyst Evaluator (Optional)`, `DeepSeek Chat Model`, and `SearXNG Web Search` (keep the `AI Catalyst Evaluator (Optional)` node on the canvas so `Log AI & Pre-Market Telegram`'s `isExecuted` check stays valid).
2. Connect the true branch of `Has Pre-Market Candidates?` directly to `Parse AI Watchlist` (not `Save Watchlist`, because downstream nodes read from `Parse AI Watchlist`, which automatically falls back to the deterministic top 4 candidates and `deterministicSummary`, writes `/tmp/aziz_watchlist.txt` in `Save Watchlist`, and sends `Send Pre-Market Watchlist (Telegram)`).

When `AI Catalyst Evaluator (Optional)` is enabled, it locks up to 3–4 single-stock Stocks in Play (rejecting ETFs, sector-wide sympathy noise, and non-catalyst drift via a `Discarded:` section) before `Parse AI Watchlist` updates `/tmp/aziz_watchlist.txt`. If the AI node errors or returns unparseable output, `Parse AI Watchlist` automatically falls back to the deterministic top 4 summary.

## Execution & Safety Behavior

- Days with zero qualifying candidates stop at `Has Pre-Market Candidates?` with **0 LLM tokens** spent.
- **Shorting is disabled by default:** `scan_gappers.py` filters out short setups and `place_order.py` blocks short orders unless `--allow-short` is passed. To enable shorting in n8n, add `--allow-short` to `Run Pre-Market Scan`, `Refresh Finalists (5m OR & ATR Check)`, and `Execute Paper Bracket Order`.
- **SPUS ETF filter is disabled by default:** `scan_gappers.py` scans all US equities unless `--spus` is passed. To restrict scans to SPUS ETF holdings in n8n, add `--spus` to `Run Pre-Market Scan` and `Refresh Finalists (5m OR & ATR Check)`.
- `Execute Paper Bracket Order` runs `place_order.py` with `--execute`, automatically submitting a **paper-trading** bracket order (`paper=True` in `n8n/aziz/scripts/place_order.py`) when an actionable 09:35 ET setup is found. Remove `--execute` from that node if you prefer manual dry-run previews first.

## SQLite Run Logs & HTML Filter UI (Port 5680)

- `n8n/docker-compose.yml` mounts `./aziz/logs:/workspace/logs/aziz:rw` into both `n8n` and the `screener-ui` service (`python:3.12-alpine`, running as `1000:1000`).
- Workflow checkpoints and `Error Trigger` events call `n8n/aziz/scripts/log_run.py` (non-fatal `continueRegularOutput`) to record `runs`, `node_events`, and `stock_picks` (including `--all` `FILTERED OUT` rows and rejection notes) into `n8n/aziz/logs/screener_logs.db`.
- Open `http://localhost:5680/` (or `http://user-hp-pc:5680/` over Tailscale) to filter runs by date range, pass (`08:45 ET`, `09:35 ET`, `error`), node status, bias, outcome, and stock ticker checkboxes.

## Systematic ZBA 2024 5m ORB Workflow (`Aziz_ORB_2024.json`)

For the systematic rules from Zarattini, Barbon, & Aziz (2024) (SSRN 4729284) without LLM dependencies (while keeping `Aziz_Stock_Screener.json` intact):
- **Pass 1 (`08:45 ET`):** `orb_screener.py premarket` filters strictly on prior 14 completed trading days (`Close > $5.00`, `AvgVol >= 1,000,000`, `ATR(14) > $0.50`) and stores trailing 14-day `09:30-09:35 ET` average 5m volume in `/tmp/aziz_orb_baseline.json`.
- **Pass 2 (`09:35 ET`):** `orb_screener.py open` ranks top 20 tickers by `RVOL >= 1.0`, applies the 5m direction filter (bullish -> long OR high breakout, bearish -> short OR low breakout, doji -> skip), logs skipped shorts explicitly (`--allow-short` off by default), and submits `OrderClass.OTO` orders (`0.10 * ATR(14)` stop, `1.0%` risk, `1.0x` max leverage, no take-profit) via `place_order.py --orb-file ... --execute` (`PAPER_MODE=true`).
- **Pass 3 (`15:59 ET`):** `eod_close.py --execute` cancels unfilled `aziz_orb_` entry triggers, closes open Aziz ORB positions, and logs realized P&L to SQLite (`log_run.py log-eod`).

## Historical Backtesting

Run point-in-time historical simulations inside the `n8n` container (defaults to `--strategy aziz` and `--feed sip`; pass `--strategy zba2024` for Zarattini, Barbon, & Aziz 2024 ORB or `--strategy legacy` for the older 09:35 bracket model; `--spus`, `--allow-short`, and `--use-ai` are disabled by default and can each be toggled with `--flag` / `--no-flag`):

```bash
docker exec n8n python3 /workspace/aziz-stock-screener/n8n/aziz/scripts/backtest.py --spus --start 2026-12-01 --end 2026-12-18
```

Pass `--csv /workspace/logs/aziz/backtest.csv` or `--db /workspace/logs/aziz/backtest_logs.db` to export results without touching live `screener_logs.db`. Detailed execution logs stream live to `stderr` (`-v`/`--verbose` for per-ticker debug lines, `-q`/`--quiet` for warnings only) and automatically save to `/workspace/logs/aziz/backtest_YYYYMMDD_HHMMSS.log` (override with `--log-file`, disable with `--no-log-file`).
