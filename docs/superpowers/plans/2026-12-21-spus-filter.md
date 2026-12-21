# Optional SPUS ETF Universe Filter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an opt-in `--spus` universe filter (disabled by default) to `scan_gappers.py` that fetches and caches SPUS ETF holdings from SP Funds' official CSV, sync to `n8n/scripts/` and `user-HP-PC`, and document the flag.

**Architecture:** `scripts/scan_gappers.py` adds `parse_spus_csv`, `fetch_spus_symbols` (24h `/tmp/spus_holdings.csv` cache with stale-cache fallback on HTTP/network failure), `resolve_scan_symbols`, and `--spus` (`default=False`). The identical file is synced to `n8n/scripts/scan_gappers.py` and `user-HP-PC` without enabling `--spus` in `n8n/Aziz_Stock_Screener.json`.

**Tech Stack:** Python 3.12 stdlib (`urllib.request`, `csv`, `time`, `os`), `unittest`, existing `scan_gappers.py` (`alpaca-py`, `pandas`).

**Spec:** [docs/superpowers/specs/2026-12-21-spus-filter-design.md](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/docs/superpowers/specs/2026-12-21-spus-filter-design.md)

## Global Constraints

- `--spus` is `action="store_true"` and disabled (`False`) by default in CLI and in `n8n/Aziz_Stock_Screener.json`.
- Zero new pip dependencies; SPUS CSV parsing/fetching uses Python stdlib only (`urllib.request`, `csv`).
- Cache path defaults to `/tmp/spus_holdings.csv` (overridable via `SPUS_CACHE_PATH` env var or parameter) with a 24-hour (`86400`s) TTL.
- Keep `scripts/scan_gappers.py` and `n8n/scripts/scan_gappers.py` byte-identical.
- Keep existing Andrew Aziz filters (`$10-$100`, Day 1 / Day 2-3, ATR, volume, VWAP, `--allow-short`) intact under `--spus`.
- Strictly no emojis in any new/edited code or documentation.

## Review Focus

- Non-equity / CVR rows in `TidalFG_Holdings_SPUS.csv` (such as `003654100CVR` or `2602335D` with `Price=0.0`) -> `parse_spus_csv` filters to `ticker.isalpha()`, `1 <= len(ticker) <= 5`, and `Price > 0` while preserving 5-letter Nasdaq tickers like `GOOGL`.
- SP Funds HTTP timeout or 4xx/5xx outage when a cached `/tmp/spus_holdings.csv` older than 24h exists -> `fetch_spus_symbols` logs a warning to stderr and falls back to the stale cache; raises `RuntimeError` only when no valid cache exists.
- Empty or corrupt cache / HTTP body (HTML error page instead of CSV) -> `parse_spus_csv` yields `[]`; `fetch_spus_symbols` never overwrites a valid cache file with an empty/HTML response.
- Explicit CLI tickers passed alongside `--spus` where none belong to SPUS (e.g. `scan_gappers.py GME --spus --json`) -> `resolve_scan_symbols` returns `[]` and `scan_market` exits cleanly returning an empty DataFrame (`[]`) without calling `get_stock_snapshot`.
- Missing `alpaca-py` / `pandas` in lightweight local test environments vs live `n8n` container -> `tests/test_scan_gappers.py` stubs missing third-party modules only when absent locally, and live verification runs inside `n8n` on `user-HP-PC`.

---

### Task 1: Add `--spus` Filter and Cache Fallback to `scan_gappers.py`

**Files:**
- Modify: `scripts/scan_gappers.py`
- Modify: `n8n/scripts/scan_gappers.py`
- Test: `tests/test_scan_gappers.py`

**Interfaces:**
- Produces:
  - `SPUS_HOLDINGS_URL = "https://www.sp-funds.com/wp-content/uploads/data/TidalFG_Holdings_SPUS.csv"`
  - `parse_spus_csv(csv_text: str) -> list[str]`
  - `fetch_spus_symbols(cache_path: str = ..., ttl_seconds: int = 86400, url: str = SPUS_HOLDINGS_URL) -> list[str]`
  - `resolve_scan_symbols(trading_client, custom_symbols: list[str] | None, spus_only: bool) -> list[str]`
  - `scan_market(..., spus_only: bool = False)` and `--spus` CLI flag in `main()`

- [ ] **Step 1: Write failing unit tests in `tests/test_scan_gappers.py`**

Cover:
1. `test_parse_spus_csv_filters_cvrs_and_keeps_5_letter_equities`: parses valid CSV rows including `AAPL`, `GOOGL`, `MCHP`, duplicates, `003654100CVR` (`Price=0.0`), `2602335D`, and `Cash&Other`; returns `["AAPL", "GOOGL", "MCHP"]`.
2. `test_parse_spus_csv_rejects_html_error_page`: HTML `<!doctype html>` returns `[]`.
3. `test_fetch_spus_symbols_uses_fresh_cache_without_network`: fresh cache file (`< 24h`) returns tickers without calling `urllib.request.urlopen`.
4. `test_fetch_spus_symbols_falls_back_to_stale_cache_on_network_error`: expired cache (`> 24h`) + `urlopen` raising `URLError` returns stale cached tickers and does not overwrite cache.
5. `test_fetch_spus_symbols_does_not_overwrite_cache_with_html_response`: expired cache + `urlopen` returning HTML falls back to stale cache and preserves cache contents.
6. `test_resolve_scan_symbols_spus_and_custom_intersection`: `spus_only=False` calls `get_tradable_us_symbols`; `spus_only=True` with `custom_symbols=None` uses SPUS symbols; `spus_only=True` with `custom_symbols=["MCHP", "GME"]` returns `["MCHP"]`; non-matching `["GME"]` returns `[]` and `scan_market` returns empty DataFrame without calling `get_stock_snapshot`.

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests/test_scan_gappers.py -v`
Expected: FAIL with `ImportError` (`cannot import name 'parse_spus_csv'`)

- [ ] **Step 3: Implement `parse_spus_csv`, `fetch_spus_symbols`, `resolve_scan_symbols`, and `--spus` in `scripts/scan_gappers.py`, and copy to `n8n/scripts/scan_gappers.py`**

- Add `csv`, `io`, `time`, and `urllib.request` stdlib imports.
- Add `SPUS_HOLDINGS_URL`, `SPUS_CACHE_TTL_SECONDS = 86400`, and `DEFAULT_SPUS_CACHE_PATH = os.environ.get("SPUS_CACHE_PATH", "/tmp/spus_holdings.csv")`.
- `parse_spus_csv(csv_text: str) -> list[str]`: uses `csv.DictReader`; requires `"StockTicker"` header; deduplicates preserving order; keeps uppercase symbols where `sym.isalpha()`, `1 <= len(sym) <= 5`, and `Price > 0`.
- `fetch_spus_symbols(...) -> list[str]`: reads cache if `time.time() - os.path.getmtime(cache_path) < ttl_seconds` and parsed list is non-empty; otherwise fetches URL with `User-Agent: Mozilla/5.0` and `timeout=10`; if parsed list is non-empty, writes cache atomically and returns it; on fetch/parse error, falls back to stale cache with stderr warning, or raises `RuntimeError` if no usable cache exists.
- `resolve_scan_symbols(trading_client, custom_symbols, spus_only)`: when `spus_only=True`, calls `fetch_spus_symbols()` and intersects with `custom_symbols` if provided; otherwise preserves existing `custom_symbols if custom_symbols else get_tradable_us_symbols(trading_client)`.
- Wire `spus_only: bool = False` into `scan_market(...)` (returning `pd.DataFrame()` immediately if `not symbols`) and `--spus` into `main()`.
- Copy `scripts/scan_gappers.py` to `n8n/scripts/scan_gappers.py`.

- [ ] **Step 4: Run tests and parity check**

Run: `python3 -m unittest discover -s tests -v && diff -u scripts/scan_gappers.py n8n/scripts/scan_gappers.py`
Expected: PASS (all tests green, empty diff)

- [ ] **Step 5: Commit**

```bash
git add scripts/scan_gappers.py n8n/scripts/scan_gappers.py tests/test_scan_gappers.py
git commit -m "Add optional --spus ETF universe filter to scan_gappers.py"
```

---

### Task 2: Document `--spus` and Sync to `user-HP-PC`

**Files:**
- Modify: `SKILL.md:26-30`
- Modify: `README.md:68-76`
- Modify: `n8n/README.md:66-71`
- Remote host `user-HP-PC` (`100.123.182.63`): `~/Desktop/n8n/scripts/scan_gappers.py`

**Interfaces:**
- Consumes: `--spus` CLI flag from Task 1 (`scripts/scan_gappers.py`)

- [ ] **Step 1: Update documentation in `SKILL.md`, `README.md`, and `n8n/README.md`**

- `SKILL.md`: mention `--spus` alongside `--allow-short` (disabled by default; restricts scan to SPUS ETF holdings).
- `README.md`: mention `--spus` in CLI usage and example flags.
- `n8n/README.md`: add bullet under `Execution & Safety Behavior` explaining SPUS filtering is disabled by default and how to enable `--spus` on `Run Pre-Market Scan` and `Refresh Finalists (5m OR & ATR Check)`.

- [ ] **Step 2: Sync `n8n/scripts/scan_gappers.py` to `user-HP-PC` and verify live `--spus` scan inside `n8n` container**

Run on `user-HP-PC`:
- `scp n8n/scripts/scan_gappers.py user@100.123.182.63:~/Desktop/n8n/scripts/scan_gappers.py`
- `ssh user@100.123.182.63 "docker exec n8n python3 /workspace/aziz-stock-screener/scripts/scan_gappers.py --spus --json"`
Expected: exits 0, scans `~110` SPUS equities in a few seconds (not `9,841`), emits valid JSON array (`[]` or candidates).

- [ ] **Step 3: Run full local test suite and commit**

Run: `python3 -m unittest discover -s tests -v`
Expected: PASS

```bash
git add SKILL.md README.md n8n/README.md docs/superpowers/specs/2026-12-21-spus-filter-design.md docs/superpowers/plans/2026-12-21-spus-filter.md
git commit -m "Document optional --spus filter and add design/plan docs"
```
