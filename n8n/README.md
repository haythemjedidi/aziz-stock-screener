# n8n Automation Setup (Self-Hosted + SearXNG + Telegram)

This folder provides a two-pass n8n workflow and a self-hosted SearXNG Docker setup for the Andrew Aziz stock screener.

> Note: `Execute Command` nodes require a **self-hosted** n8n instance (`Execute Command` is disabled on n8n Cloud).

## Contents

```text
n8n/
├── aziz-screener-workflow.json   # Importable n8n workflow (08:45 ET + 09:35 ET passes)
├── docker-compose.yml            # Builds and runs SearXNG locally on port 8080
├── README.md
└── searxng/
    ├── Dockerfile                # SearXNG image with custom settings.yml
    └── settings.yml              # Enables JSON output (formats: [html, json]) + limiter: false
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

1. Open your self-hosted n8n UI, create a new workflow, and choose **Import from File** -> select `n8n/aziz-screener-workflow.json`.
2. Update the script paths in the three `Execute Command` nodes:
   - `Run Pre-Market Scan`
   - `Refresh Finalists (5m OR & ATR Check)`
   - `Execute Paper Bracket Order`
   Replace `/path/to/aziz-stock-screener` with the actual path to this repository on your host.
3. Configure credentials on the nodes:
   - **Telegram** (`Send Pre-Market Watchlist (Telegram)` and `Send 9:35 Setup & Execution (Telegram)`): add your Telegram Bot credential and replace `REPLACE_WITH_TELEGRAM_CHAT_ID`.
   - **SearXNG Web Search**: create a SearXNG credential pointing to `http://localhost:8080/` (or `http://host.docker.internal:8080/` if n8n itself runs in Docker).
   - **Chat Model (`OpenAI Chat Model`)**: attach your OpenAI API credential, or delete it and connect a Gemini / Anthropic / Ollama Chat Model sub-node instead.
4. Confirm workflow **Settings -> Timezone** is set to `America/New_York` so `45 8 * * 1-5` and `35 9 * * 1-5` follow US Eastern Time (including DST).

## 4. Disabling / Bypassing the Optional AI Agent Node

If you want zero LLM usage and pure Python output:
1. Delete (or disconnect) `AI Catalyst Evaluator (Optional)`, `OpenAI Chat Model`, and `SearXNG Web Search`.
2. Connect `Save Watchlist` directly to `Send Pre-Market Watchlist (Telegram)`.
   The Telegram node's expression (`$json.output || $('Parse Pre-Market Candidates').item.json.deterministicSummary`) automatically falls back to the formatted Python summary.

## Execution & Safety Behavior

- Days with zero qualifying candidates stop at `Has Pre-Market Candidates?` with **0 LLM tokens** spent.
- **Shorting is disabled by default:** `scan_gappers.py` filters out short setups and `place_order.py` blocks short orders unless `--allow-short` is passed. To enable shorting in n8n, add `--allow-short` to `Run Pre-Market Scan`, `Refresh Finalists (5m OR & ATR Check)`, and `Execute Paper Bracket Order`.
- `Execute Paper Bracket Order` runs `place_order.py` with `--execute`, automatically submitting a **paper-trading** bracket order (`paper=True` in `scripts/place_order.py`) when an actionable 09:35 ET setup is found. Remove `--execute` from that node if you prefer manual dry-run previews first.
