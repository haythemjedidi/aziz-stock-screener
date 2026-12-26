# n8n Automation & Pipeline Stack

Shared Docker Compose infrastructure (`n8n` + `SearXNG` + per-pipeline HTML dashboards) for all trading pipelines in this repository.

## Directory Layout

```text
n8n/
├── docker-compose.yml       # Shared stack: n8n (5678), SearXNG (8080), aziz UI (5680), 1-Hour UI (5681), FBPA UI (5682)
├── n8n.Dockerfile           # Shared n8n image with python3, alpaca-py, pandas, tabulate
├── .env / .env.example      # Shared environment variables (Alpaca, DeepSeek, Telegram, SCREENER_PATH)
├── searxng/                 # Shared SearXNG JSON search sidecar config
├── aziz/                    # Andrew Aziz Stocks-in-Play screener, workflow, UI, logs
├── one-hour-trade/          # The 1-Hour Trade High Volume Runner workflow, UI, logs, Colab notebook
└── fbpa-swing/              # FBPA Swing workflow (FBPA_Swing.json), UI (5682), SQLite logs, causal backtester & Colab notebook
```

## Quick Start

1. Copy `n8n/.env.example` to `n8n/.env` and fill in your Alpaca Paper API keys, DeepSeek key, and Telegram chat ID.
2. Ensure `n8n/searxng/settings.yml` has a generated `server.secret_key` (`openssl rand -hex 32`).
3. Start the shared stack from `n8n/`:
   ```bash
   cd n8n
   docker compose up -d --build
   ```
   `docker-compose.yml` mounts `${SCREENER_PATH:-..}:/workspace/aziz-stock-screener` and isolates each pipeline's logs under `./<pipeline>/logs:/workspace/logs/<pipeline>:rw`.

## Services & Ports

- **n8n UI:** `http://localhost:5678` (import workflows from `n8n/aziz/Aziz_Stock_Screener.json`, `n8n/one-hour-trade/One_Hour_Trade.json`, and `n8n/fbpa-swing/FBPA_Swing.json`)
- **Aziz Log UI:** `http://localhost:5680` (`/workspace/logs/aziz/screener_logs.db`)
- **1-Hour Trade UI:** `http://localhost:5681` (`/workspace/logs/one-hour-trade/one_hour_logs.db`)
- **FBPA Swing UI:** `http://localhost:5682` (`/workspace/logs/fbpa-swing/fbpa_logs.db`)
- **SearXNG JSON API:** `http://127.0.0.1:8080` (`http://searxng:8080/` inside Docker)

See each pipeline's README for strategy details:
- [Aziz Stocks-in-Play](aziz/README.md)
- [The 1-Hour Trade](one-hour-trade/README.md)
- [FBPA Swing Pipeline & Backtest](fbpa-swing/README.md)
