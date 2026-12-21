# Optional SPUS ETF Universe Filter Design

## Intent & Why
Add an optional `--spus` filter (disabled by default) to [scripts/scan_gappers.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/scripts/scan_gappers.py) and [n8n/scripts/scan_gappers.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/scripts/scan_gappers.py) so scans can be restricted to stocks held in the Sharia-compliant SPUS ETF instead of all `~9,841` US equities.

## Goals, Non-Goals, and Anti-Goals
- **Goals:** Keep default behavior unchanged (`--spus` off); when `--spus` is passed, scan only active equity constituents of SPUS using the official SP Funds CSV (`TidalFG_Holdings_SPUS.csv`) with a local cache fallback, while preserving all Andrew Aziz screener rules (`$10-$100` price, Day 1 gapper / Day 2-3 mover, ATR, volume, VWAP, `--allow-short`).
- **Non-Goals:** Changing the `$10-$100` price range under `--spus`, adding Sharia screening logic beyond SPUS membership, or enabling `--spus` by default in [n8n/Aziz_Stock_Screener.json](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/Aziz_Stock_Screener.json).
- **Anti-Goals:** Do not add new pip dependencies (use Python stdlib `urllib.request` and `csv`), and do not let `scripts/scan_gappers.py` and `n8n/scripts/scan_gappers.py` diverge.

## Constraints
- SP Funds hosts daily holdings at `https://www.sp-funds.com/wp-content/uploads/data/TidalFG_Holdings_SPUS.csv` (columns include `StockTicker` and `Price`), which includes occasional non-equity/CVR rows (`003654100CVR`, `2602335D` with `Price` `0.0`).
- Must run cleanly inside the `n8n` Docker container (`python3`, no new dependencies) and allow explicit `--spus` opt-in in n8n commands via docs just like `--allow-short`.

## Approaches Considered
1. **Approach 1: Live SP Funds CSV fetch + 24h local cache fallback + upfront universe filter (Chosen)** — Fetch `TidalFG_Holdings_SPUS.csv` when `--spus` is set, cache to `/tmp/spus_holdings.csv` (24h TTL, falling back to existing cache on network failure), and scan only those tickers. Fast (~2s vs ~3m) and automatically reflects SPUS rebalances.
2. **Approach 2: Static committed ticker list (Rejected)** — Goes stale when SPUS rebalances.
3. **Approach 3: Post-filter after full 9,841-ticker scan (Rejected)** — Wastes ~3 minutes querying non-SPUS stocks only to discard them.

## Behavior & Design
- **CLI Flag:** Add `--spus` (`action="store_true"`, default `False`) to `scan_gappers.py`.
- **SPUS Loader (`fetch_spus_symbols`):**
  - Cache path: `/tmp/spus_holdings.csv` (configurable via `SPUS_CACHE_PATH` or function parameter for testing); TTL: 24 hours.
  - On cache miss or expiry, fetch `https://www.sp-funds.com/wp-content/uploads/data/TidalFG_Holdings_SPUS.csv` with a `User-Agent` header and 10s timeout; on HTTP/network failure, fall back to any existing cache file with a stderr warning, or fail clearly if no cache exists.
  - Parse `StockTicker` rows keeping deduplicated uppercase symbols where `ticker.isalpha()`, `1 <= len(ticker) <= 5` (retains `GOOGL`, drops CVR/ID rows like `003654100CVR` and `2602335D`), and `Price > 0`.
- **Universe Selection (`scan_market`):**
  - If `--spus` is false: unchanged (`custom_symbols` if provided, else `get_tradable_us_symbols()`).
  - If `--spus` is true and no `custom_symbols`: use `fetch_spus_symbols()`.
  - If `--spus` is true and `custom_symbols` are given: filter `custom_symbols` to those present in `fetch_spus_symbols()` (empty result prints `[]` / no matches).
- **Docs & Deployment:** Document `--spus` in `SKILL.md`, `README.md`, and `n8n/README.md` (matching `--allow-short` opt-in docs), keep `n8n/Aziz_Stock_Screener.json` default unchanged (`--spus` off), and sync `n8n/scripts/scan_gappers.py` to `user-HP-PC` if desired.

## Left to the Builder
- Unit tests in `tests/test_scan_gappers.py` covering CSV parsing (filtering CVRs/zero-price rows), 24h cache hit, network-error stale cache fallback, `--spus` intersection with `custom_symbols`, and parity between `scripts/scan_gappers.py` and `n8n/scripts/scan_gappers.py`.
