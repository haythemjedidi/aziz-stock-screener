# aziz-stock-screener

An `agentskills.io`-compatible agent skill and toolkit for screening US equities using Andrew Aziz's "Stocks in Play" criteria (Day 1 pre-market gappers and Day 2-3 Three-Day Rule continuation movers) and previewing/submitting paper-trading bracket orders via Alpaca Markets.

## Structure

```text
aziz-stock-screener/
├── SKILL.md                      # Agent skill instructions and workflow
├── requirements.txt              # Python dependencies (alpaca-py, pandas, tabulate)
├── .claude-plugin/
│   └── plugin.json               # Claude Code / Antigravity plugin manifest
└── n8n/
    ├── docker-compose.yml        # Unified stack: n8n (5678), SearXNG (8080), screener-ui (5680), one-hour-ui (5681)
    ├── n8n.Dockerfile            # Shared n8n image with python3, alpaca-py, pandas, tabulate
    ├── searxng/                  # Shared SearXNG container config
    ├── README.md                 # Shared Compose stack overview
    ├── aziz/                     # Andrew Aziz Stocks-in-Play pipeline (workflow, scripts, ui, logs)
    ├── one-hour-trade/           # The 1-Hour Trade High Volume Runner pipeline (workflow, scripts, ui, logs, Colab)
    └── fbpa-swing/               # FBPA Daily/Multi-Day Swing backtester (scripts, docs)
```

## Prerequisites

1. Python 3.10+ with dependencies installed:
   ```bash
   pip install -r requirements.txt
   ```
2. Alpaca Markets API credentials exported in your environment:
   ```bash
   export ALPACA_API_KEY="your_key"
   export ALPACA_SECRET_KEY="your_secret"
   ```
   (`APCA_API_KEY_ID` and `APCA_API_SECRET_KEY` are also supported.)

## Installation

### Skills CLI (`npx skills`)

```bash
npx skills add haythemjedidi/aziz-stock-screener
```

### Hermes Agent

```bash
hermes skills install haythemjedidi/aziz-stock-screener
```

Or clone/symlink into `~/.hermes/skills/aziz-stock-screener`:

```bash
git clone https://github.com/haythemjedidi/aziz-stock-screener.git ~/.hermes/skills/aziz-stock-screener
```

### Claude Code

Install via `npx skills add haythemjedidi/aziz-stock-screener`, or clone/symlink directly into `~/.claude/skills/aziz-stock-screener`:

```bash
git clone https://github.com/haythemjedidi/aziz-stock-screener.git ~/.claude/skills/aziz-stock-screener
```

### Antigravity

Clone or symlink into `~/.gemini/config/skills/aziz-stock-screener` (global) or `.agents/skills/aziz-stock-screener` (workspace-local).

## CLI Usage

Scan the market (defaults to `--feed iex`, `--risk-pct 2.0`, live Alpaca equity; short setups and SPUS-only filtering are disabled by default unless `--allow-short` or `--spus` are passed):

```bash
python3 n8n/aziz/scripts/scan_gappers.py
python3 n8n/aziz/scripts/scan_gappers.py --spus
python3 n8n/aziz/scripts/scan_gappers.py AAPL NVDA --feed sip --risk-pct 1.0 --equity 25000 --json --allow-short
```

For scheduled 24/7 automation with Telegram alerts and an optional AI Agent + SearXNG web-search fallback, see [n8n/README.md](n8n/README.md) and [n8n/aziz/README.md](n8n/aziz/README.md).

Preview a paper-trading bracket order (dry-run by default; pass `--execute` to submit to Alpaca Paper Trading, and `--allow-short` for short orders):

```bash
python3 n8n/aziz/scripts/place_order.py SOFI long --stop 19.70
python3 n8n/aziz/scripts/place_order.py SOFI long --stop 19.70 --execute
python3 n8n/aziz/scripts/place_order.py SOFI short --stop 20.30 --allow-short
```

Backtest the two-pass pipeline over historical trading days (defaults to `--strategy aziz` with 5m ORB + VWAP confirmation, structural stop floor + `2R <= ATR`, and 50/25/25 break-even scaling, `--feed sip`, `--no-spus`, `--no-allow-short`, `--no-use-ai`; pass `--strategy legacy` for the older 09:35 limit-bracket model; streams live progress to `stderr` and writes a debug `.log` file to `/workspace/logs/aziz` or `n8n/aziz/logs` unless `--no-log-file` is passed; requires `DEEPSEEK_API_KEY` when `--use-ai` is passed):

```bash
python3 n8n/aziz/scripts/backtest.py --start 2026-11-01 --end 2026-12-18
python3 n8n/aziz/scripts/backtest.py --start 2026-11-01 --end 2026-12-18 --strategy legacy
python3 n8n/aziz/scripts/backtest.py --start 2026-11-01 --end 2026-12-18 --spus --allow-short --use-ai --csv backtest.csv --log-file n8n/aziz/logs/spus_run.log
python3 n8n/aziz/scripts/backtest.py --start 2026-12-01 --end 2026-12-18 --no-spus --no-allow-short --no-use-ai --db /tmp/backtest_logs.db --json --quiet
```
