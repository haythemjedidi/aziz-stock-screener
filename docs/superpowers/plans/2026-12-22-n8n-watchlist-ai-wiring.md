# n8n Watchlist and AI Catalyst Wiring Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rewire `n8n/Aziz_Stock_Screener.json` and `n8n/aziz-screener-workflow.json` so the optional AI evaluator filters `/tmp/aziz_watchlist.txt` after running, degrades safely on errors, rejects ETFs and sector noise, and logs post-AI decisions accurately.

**Architecture:** Insert a `Parse AI Watchlist` Code node after `AI Catalyst Evaluator (Optional)` (`onError: continueRegularOutput`) and before `Save Watchlist`, using the same `Discarded:` split and word-boundary matching as `scripts/log_run.py::parse_ai_decisions`. On AI error or unparseable output, fall back to the deterministic top 4 candidates; when all candidates are explicitly discarded, clear `/tmp/aziz_watchlist.txt` to `""`.

**Tech Stack:** n8n workflow JSON (`n8n-nodes-base.code`, `n8n-nodes-base.executeCommand`, `n8n-nodes-base.telegram`, `@n8n/n8n-nodes-langchain.agent`), Python 3 `unittest`, `scripts/log_run.py`.

**Spec:** [docs/superpowers/specs/2026-12-22-n8n-watchlist-ai-wiring-design.md](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/docs/superpowers/specs/2026-12-22-n8n-watchlist-ai-wiring-design.md)

## Global Constraints

- Both `n8n/Aziz_Stock_Screener.json` and `n8n/aziz-screener-workflow.json` must stay structurally synchronized while preserving each file's own `id`, `settings.errorWorkflow`, `active` flag, and node `credentials`.
- `Parse AI Watchlist` must match `scripts/log_run.py::parse_ai_decisions` (`re.split(r"(?im)^\s*(?:[*#_>-]+\s*)*discarded\b.*$", ..., maxsplit=1)` and `\bTICKER\b` word-boundary matching) so n8n and SQLite logging agree on kept vs. discarded tickers.
- Deterministic watchlist cap is 4 tickers (`candidates.slice(0, 4)`), aligning with `n8n/day_trading_screener_and_execution_steps.md`.
- `--spus` remains disabled by default in the workflow commands; `deepseek-v4-pro` remains unchanged.
- Strictly no emojis in any code, workflow JSON, prompts, or documentation.

## Review Focus

- AI node errors or times out (`$input.first().json.error` present or empty `output`) -> `AI Catalyst Evaluator (Optional)` has `"onError": "continueRegularOutput"`, and `Parse AI Watchlist` falls back to `Parse Pre-Market Candidates`'s top 4 tickers and `deterministicSummary` with `aiOutput = ""`.
- AI returns prose containing zero candidate tickers (hallucinated symbols or non-watchlist message) -> `Parse AI Watchlist` treats `matchedAny === false` as unparseable and falls back to the deterministic top 4 tickers rather than wiping `/tmp/aziz_watchlist.txt`.
- AI succeeds and explicitly places all candidate tickers under `Discarded:` -> `Parse AI Watchlist` sets `watchlistTickers = ""` (clearing `/tmp/aziz_watchlist.txt` via `Save Watchlist`) and sends the AI explanation to Telegram.
- Short/ambiguous tickers (e.g., `ON`, `AI`, `SO`) in prose -> whole-word regex `\bTICKER\b` prevents partial-word false positives in `Parse AI Watchlist`.
- Bypassing the AI node (`Has Pre-Market Candidates?` connected directly to `Parse AI Watchlist`, with `AI Catalyst Evaluator (Optional)` disconnected/disabled on the canvas) -> `Parse AI Watchlist` only reads `$input.first().json` and `$('Parse Pre-Market Candidates').item.json`, and `Log AI & Pre-Market Telegram` retains `$('AI Catalyst Evaluator (Optional)').isExecuted` safety.

---

### Task 1: Add Regression Tests for Post-AI Watchlist Wiring in `tests/test_workflows.py`

**Files:**
- Modify: `tests/test_workflows.py:1-79`

**Interfaces:**
- Consumes: `n8n/Aziz_Stock_Screener.json`, `n8n/aziz-screener-workflow.json`

- [ ] **Step 1: Add failing workflow wiring and prompt tests to `tests/test_workflows.py`**

Add a test method `test_premarket_ai_filters_saved_watchlist_with_fallback` in `TestWorkflows` asserting across both `(n8n/Aziz_Stock_Screener.json, False)` and `(n8n/aziz-screener-workflow.json, True)`:
1. Connection chain on true branch is:
   `Has Pre-Market Candidates?` (index 0) -> `AI Catalyst Evaluator (Optional)` -> `Parse AI Watchlist` -> `Save Watchlist` -> `Send Pre-Market Watchlist (Telegram)` -> `Log AI & Pre-Market Telegram`.
2. `AI Catalyst Evaluator (Optional)` has `"onError": "continueRegularOutput"`.
3. `AI Catalyst Evaluator (Optional)` `systemMessage` instructs selecting top `3-4` single-stock Stocks in Play, rejecting `sector` noise / ETFs, and outputting a `Discarded:` section.
4. `Parse Pre-Market Candidates` caps deterministic `watchlistTickers` with `slice(0, 4)` and exports `candidateTickers`.
5. `Parse AI Watchlist` (`type == "n8n-nodes-base.code"`) splits on `discarded`, checks `error`, matches `\b` word boundaries, caps kept tickers to `slice(0, 4)`, and provides `watchlistTickers`, `evaluatedTickers`, `aiOutput`, and `telegramMessage`.
6. `Save Watchlist`, `Send Pre-Market Watchlist (Telegram)`, and `Log AI & Pre-Market Telegram` reference `$('Parse AI Watchlist').item.json`.
7. Structural parity between `n8n/Aziz_Stock_Screener.json` and `n8n/aziz-screener-workflow.json`: identical node names, node types, non-credential parameters, and connection graph.

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests/test_workflows.py -v`
Expected: FAIL (`KeyError: 'Parse AI Watchlist'` / assertion failures on connection order and `onError`).

---

### Task 2: Rewire Both n8n Workflows and Update Bypass Docs

**Files:**
- Modify: `n8n/Aziz_Stock_Screener.json`
- Modify: `n8n/aziz-screener-workflow.json`
- Modify: `n8n/README.md:53-62`
- Test: `tests/test_workflows.py`

**Interfaces:**
- Produces:
  - `Parse Pre-Market Candidates` JSON output fields: `hasCandidates`, `count`, `candidateTickers`, `watchlistTickers`, `parseError`, `stderr`, `allRowsJson`, `candidatesJson`, `deterministicSummary`
  - `Parse AI Watchlist` JSON output fields: `watchlistTickers`, `evaluatedTickers`, `aiOutput`, `telegramMessage`, `usedFallback`

- [ ] **Step 1: Update `Parse Pre-Market Candidates`, `AI Catalyst Evaluator (Optional)`, add `Parse AI Watchlist`, and update `Save Watchlist`, `Send Pre-Market Watchlist (Telegram)`, `Log AI & Pre-Market Telegram`, and `connections` in both workflow files**

Apply identical workflow changes to `n8n/Aziz_Stock_Screener.json` (keeping `id: "u0tVN2Yu1Ifjf47F"`, `active: true`, `errorWorkflow: "u0tVN2Yu1Ifjf47F"`, and existing credential IDs) and `n8n/aziz-screener-workflow.json` (keeping `REPLACE_WITH_*` placeholders and `active: false`):
1. In `Parse Pre-Market Candidates`:
   - Set `const candidateTickers = candidates.map((r) => r.Ticker);`
   - Change `slice(0, 5)` to `slice(0, 4)` for `watchlistTickers` and `lines`.
   - Include `candidateTickers` in the returned `json` object.
2. In `AI Catalyst Evaluator (Optional)`:
   - Add `"onError": "continueRegularOutput"`.
   - Update `options.systemMessage` to:
     - Inspect `72h Catalyst Headlines` and use `SearXNG Web Search` only when `'No 72h Alpaca headline'` appears or float / short-interest (>30%) needs checking.
     - Discard: (a) leveraged, inverse, or index ETFs; (b) sector noise where multiple stocks in the same sector move together without a unique company catalyst; and (c) slow-drift stocks with no fundamental catalyst.
     - Select the top 3-4 single-stock Stocks in Play first with Ticker, Track, Price, Gap / 3D %, Catalyst, Bias, VWAP Stop & Share Size, and 2:1 / 3:1 Targets (preserving any ATR warnings), followed by a `Discarded:` section listing all rejected tickers with brief reasons.
3. Add `Parse AI Watchlist` (`n8n-nodes-base.code`, `typeVersion: 2`, id `b1a10001-0000-4000-8000-000000000007`) with `jsCode` that:
   - Reads `const item = ($input.first() && $input.first().json) || {};` and `const pm = $('Parse Pre-Market Candidates').item.json;`
   - Reads `const candidateTickers = Array.isArray(pm.candidateTickers) ? pm.candidateTickers : [];`
   - Checks `const rawOutput = typeof item.output === 'string' ? item.output.trim() : '';`
   - If `item.error` or `!rawOutput`: returns deterministic fallback (`watchlistTickers: pm.watchlistTickers || ''`, `evaluatedTickers: candidateTickers`, `aiOutput: ''`, `telegramMessage: pm.deterministicSummary`, `usedFallback: true`).
   - Otherwise splits `rawOutput` using `/^\s*(?:[*#_>-]+\s*)*discarded\b.*$/im` (matching first occurrence via `.search(...)` so `keptText` is before the line and `discardedText` is from that line onward), checks each ticker in `candidateTickers` with `new RegExp('\\b' + escapeRegExp(t) + '\\b')` (`matchedAny`, `keptTickers`), and if `!matchedAny` returns the same deterministic fallback; otherwise returns `watchlistTickers: keptTickers.slice(0, 4).join(' ')`, `evaluatedTickers: candidateTickers`, `aiOutput: rawOutput`, `telegramMessage: rawOutput`, `usedFallback: false`.
4. Update `Save Watchlist` command to:
   `=printf '%s' '{{ $('Parse AI Watchlist').item.json.watchlistTickers }}' > /tmp/aziz_watchlist.txt`
5. Update `Send Pre-Market Watchlist (Telegram)` text to:
   `={{ $('Parse AI Watchlist').item.json.telegramMessage }}`
6. Update `Log AI & Pre-Market Telegram` command to read `watchlist_tickers`, `evaluated_tickers`, `ai_output`, and `telegram_message` from `$('Parse AI Watchlist').item.json` when `hasCandidates` is true (preserving `$('AI Catalyst Evaluator (Optional)').isExecuted` guard and false-branch fallback to `Parse Pre-Market Candidates`).
7. Update `connections` so:
   - `Has Pre-Market Candidates?` branch `0` -> `AI Catalyst Evaluator (Optional)`
   - `AI Catalyst Evaluator (Optional)` -> `Parse AI Watchlist`
   - `Parse AI Watchlist` -> `Save Watchlist`
   - `Save Watchlist` -> `Send Pre-Market Watchlist (Telegram)`
   - `Send Pre-Market Watchlist (Telegram)` -> `Log AI & Pre-Market Telegram` (already connected)

- [ ] **Step 2: Update Section 4 of `n8n/README.md`**

Update the AI-bypass instructions in `n8n/README.md` so disabling `AI Catalyst Evaluator (Optional)` connects `Has Pre-Market Candidates?` (true branch) directly to `Parse AI Watchlist` (which falls back automatically to `Parse Pre-Market Candidates`'s top 4 and `deterministicSummary`). Also note the `3-4` watchlist cap and `Discarded:` behavior.

- [ ] **Step 3: Run full test suite**

Run: `python3 -m unittest discover -s tests -v`
Expected: PASS (all tests including `tests/test_workflows.py` green, 0 failures/errors).

- [ ] **Step 4: Commit**

```bash
git add n8n/Aziz_Stock_Screener.json n8n/aziz-screener-workflow.json n8n/README.md tests/test_workflows.py docs/superpowers/specs/2026-12-22-n8n-watchlist-ai-wiring-design.md docs/superpowers/plans/2026-12-22-n8n-watchlist-ai-wiring.md
git commit -m "fix(n8n): filter saved watchlist via AI evaluator with error fallback"
```
