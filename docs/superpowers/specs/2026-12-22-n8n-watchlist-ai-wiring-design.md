# n8n Watchlist and AI Catalyst Wiring Design

## Intent & Why
Fix the `08:45 ET` pre-market branch in [n8n/Aziz_Stock_Screener.json](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/Aziz_Stock_Screener.json) and [n8n/aziz-screener-workflow.json](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/aziz-screener-workflow.json) so that `AI Catalyst Evaluator (Optional)` actually governs `/tmp/aziz_watchlist.txt` for the `09:35 ET` pass, degrades safely on LLM/SearXNG errors, and enforces the catalyst, ETF, sector-noise, and 3-4 stock cap rules from [n8n/day_trading_screener_and_execution_steps.md](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/day_trading_screener_and_execution_steps.md).

## Goals, Non-Goals, and Anti-Goals
- **Goals:**
  - Persist `/tmp/aziz_watchlist.txt` *after* `AI Catalyst Evaluator (Optional)` runs, using only AI-kept tickers (capped at 4).
  - Add `"onError": "continueRegularOutput"` on `AI Catalyst Evaluator (Optional)` and a deterministic fallback (top 4 pre-market candidates) when the AI node errors, returns empty output, or produces unparseable output.
  - Clear `/tmp/aziz_watchlist.txt` (`""`) when the AI node succeeds and explicitly discards all candidates.
  - Update the AI system prompt to lock top 3-4 single-stock Stocks in Play and reject leveraged/inverse/index ETFs, sector-wide sympathy noise, and slow-drift non-catalyst tickers, outputting a `Discarded:` section compatible with [scripts/log_run.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/scripts/log_run.py).
  - Pass post-AI `watchlist_tickers`, `evaluated_tickers`, `ai_output`, and `telegram_message` to `Log AI & Pre-Market Telegram`.
  - Keep `n8n/Aziz_Stock_Screener.json` and `n8n/aziz-screener-workflow.json` structurally synchronized while preserving their respective `id`, `settings.errorWorkflow`, `active`, and credential objects.
- **Non-Goals:**
  - Enabling `--spus` in the n8n workflow commands by default (remains opt-in).
  - Changing `DeepSeek Chat Model`'s configured `"model": "deepseek-v4-pro"`.
  - Changing entry triggers, VWAP stop distance, or partial exit/scale-out logic in `scan_gappers.py`, `place_order.py`, or `backtest.py` (handled separately in Workstream 2).
- **Anti-Goals:**
  - Do not require a second LLM call or change `scripts/log_run.py`'s `parse_ai_decisions` contract.
  - Do not let an AI outage drop Telegram notifications or wipe `/tmp/aziz_watchlist.txt`.

## Approaches Considered
1. **Option A: `Discarded:`-section AI output + `Parse AI Watchlist` Code node + `onError` fallback (Chosen)** — Preserves the single-call Telegram-ready output from `AI Catalyst Evaluator (Optional)`, enforces a `Discarded:` section matching `log_run.py::parse_ai_decisions`, extracts kept tickers in a `Parse AI Watchlist` Code node before `Save Watchlist`, and falls back to the deterministic top 4 on error or unparseable output.
2. **Option B: Force pure-JSON AI output and render Telegram summary in JS (Rejected)** — More brittle against chat-model formatting quirks and unnecessarily changes Telegram message styling.

## Behavior & Design
- **Pre-Market Flow Order (`Has Pre-Market Candidates?` true branch):**
  `Has Pre-Market Candidates?` -> `AI Catalyst Evaluator (Optional)` -> `Parse AI Watchlist` -> `Save Watchlist` -> `Send Pre-Market Watchlist (Telegram)` -> `Log AI & Pre-Market Telegram`.
- **`Parse Pre-Market Candidates`:**
  - Exposes `candidateTickers` (array of all non-filtered candidate ticker strings), `watchlistTickers` capped at 4 (`candidates.slice(0, 4)`), and `deterministicSummary` (top 4).
- **`AI Catalyst Evaluator (Optional)`:**
  - Sets `"onError": "continueRegularOutput"`.
  - Updates `systemMessage` to: (1) confirm a real company-specific fundamental catalyst from `72h Catalyst Headlines` or SearXNG, (2) discard leveraged/inverse/index ETFs, slow-drift stocks without a catalyst, and sector noise (multiple stocks in the same sector moving together without a unique catalyst), and (3) select the top 3-4 single-stock Stocks in Play first, followed by a `Discarded:` section listing rejected tickers.
- **`Parse AI Watchlist` (new `n8n-nodes-base.code` node):**
  - Reads `$input.first().json` and `$('Parse Pre-Market Candidates').item.json`.
  - If `$input.first().json.error` is present or `output` is empty: returns fallback (`watchlistTickers = pm.watchlistTickers`, `evaluatedTickers = pm.candidateTickers`, `aiOutput = ""`, `telegramMessage = pm.deterministicSummary`).
  - Otherwise splits `output` at `/^\s*(?:[*#_>-]+\s*)*discarded\b.*$/im` into `keptText` and `discardedText`, matching `pm.candidateTickers` by whole-word regex `\bTICKER\b`.
  - If zero candidate tickers matched anywhere (`!matchedAny`): treats output as unparseable and falls back as above (`aiOutput = ""`).
  - If `matchedAny`: sets `watchlistTickers = keptTickers.slice(0, 4).join(" ")` (which is `""` if all were discarded), `evaluatedTickers = pm.candidateTickers`, `aiOutput = output`, and `telegramMessage = output`.
- **`Save Watchlist`, `Send Pre-Market Watchlist (Telegram)`, and `Log AI & Pre-Market Telegram`:**
  - `Save Watchlist` writes `$('Parse AI Watchlist').item.json.watchlistTickers` to `/tmp/aziz_watchlist.txt`.
  - `Send Pre-Market Watchlist (Telegram)` sends `={{ $('Parse AI Watchlist').item.json.telegramMessage }}`.
  - `Log AI & Pre-Market Telegram` sends `watchlist_tickers`, `evaluated_tickers`, `ai_output`, and `telegram_message` from `$('Parse AI Watchlist').item.json` on the true branch (keeping `isExecuted` check and false-branch fallback to `Parse Pre-Market Candidates`).

## Left to the Builder
- Update [n8n/Aziz_Stock_Screener.json](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/Aziz_Stock_Screener.json), [n8n/aziz-screener-workflow.json](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/aziz-screener-workflow.json), [n8n/README.md](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/README.md) (bypass instructions), and [tests/test_workflows.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/tests/test_workflows.py).
