# FBPA Daily/Multi-Day Swing Backtest Prototype Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone Python point-in-time backtest prototype in `n8n-fbpa-swing/scripts/` to evaluate an adapted FBPA (Fact-Belief-Price-Action) daily/multi-day swing strategy on `--check spus` and `--check sp500` universes against Buy-and-Hold, 1/20-Day MA, and `--mode no-news` ablations.

**Architecture:** Three focused modules under `n8n-fbpa-swing/scripts/`: `universe.py` (SPUS/S&P 500/custom constituent resolution with 24h caching), `fbpa_engine.py` (causal snapshot construction, optional entity de-identification, decoupled DeepSeek Fact/Price/Action evaluations, and strict hysteretic entry/exit policy), and `backtest.py` (batched Alpaca historical bar & bounded news fetching, daily event ranking, next-open portfolio & episode state machine, SPY benchmarks, CLI, and CSV/JSON/log export).

**Tech Stack:** Python 3.12 stdlib (`argparse`, `csv`, `datetime`, `json`, `logging`, `math`, `re`, `urllib.request`, `unittest`), `alpaca-py`, `pandas`, optional `tabulate` (with plain-text fallback).

**Spec:** [2026-12-25-fbpa-swing-backtest-design.md](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/docs/superpowers/specs/2026-12-25-fbpa-swing-backtest-design.md)

## Global Constraints

- **No Emojis:** Zero emojis in any Python file, test, log, CLI output, or documentation.
- **No Extra Dependencies:** Rely only on Python stdlib, `alpaca-py`, `pandas`, and optional `tabulate` (must fall back cleanly to plain-text formatting when `tabulate` is not installed).
- **Strict Point-in-Time Causality:** Daily snapshots on day `D` see only bars `<= D` and Alpaca news in `[D-3d 16:00 ET, D 16:00 ET]`; all decisions execute at day `D+1` bar `open` (never `D` close), and open positions settle at `--end` close.
- **Default Policy & Backtest Constants:** `horizon = 5`, `equity = 100000.0`, `max_positions = 5`, `fee_bps = 10.0`, `max_candidates_per_day = 10`, `max_news_symbols = 3`, `K = 3`, `temperature = 0.3`, `delta_0 = 0.005`, `lambda_mom = 0.12`, `entry_u_min = 0.52`, `entry_e_min = 0.15`, `entry_worst_min = 0.18`, `high_u_min = 0.57`, `exit_u_max = 0.45`, `exit_e_max = -0.10`.
- **Test Runner:** Verify every task and final integration with `python3 -m unittest` (system `python3` uses `unittest`, not `pytest`).

## Review Focus

- **Invalid CLI combinations or parameter bounds:** Passing both `--check` and positional `TICKERS`, passing neither, `start > end`, `horizon < 1`, `max_positions < 1`, `fee_bps < 0`, or running `--mode fbpa`/`no-news` without `DEEPSEEK_API_KEY` must fail fast with a clear `ValueError`/`SystemExit` before making Alpaca or DeepSeek network calls. (Pinned in Task 4)
- **Look-ahead leakage in snapshots or `--mode no-news`:** News with `created_at > D 16:00 ET` and bars with date `> D` must be excluded from `S_t`, and `--mode no-news` must omit all headlines and skip the `News Analyst` LLM call (`q_t = None`, `delta_misprice = None`). (Pinned in Task 2 & Task 3)
- **Zero-candidate / zero-trade backtest windows:** A date range with zero qualifying news or zero entries must complete cleanly with `0.0%` portfolio return, `0` trades, valid `allow_nan=False` JSON, and valid CSV headers. (Pinned in Task 4)
- **Overnight gap-up cash shortfall on `D+1` open:** When multiple `Buy` signals execute at `D+1` open and gapped-up prices exceed `available_cash`, share counts must clamp down or skip cleanly in candidate rank order without driving cash negative. (Pinned in Task 4)
- **Malformed DeepSeek JSON or missing `tabulate`:** Invalid JSON or HTTP errors from DeepSeek must fall back safely to `Wait`/`Hold` (`executed_fallback = True`) without crashing a run, and summary formatting must work when `tabulate` is unavailable. (Pinned in Task 2 & Task 4)

---

### Task 1: Package Scaffolding & Universe Resolution (`universe.py`)

**Files:**
- Create: `n8n-fbpa-swing/__init__.py`
- Create: `n8n-fbpa-swing/scripts/__init__.py`
- Create: `n8n-fbpa-swing/scripts/universe.py`
- Create: `tests/fbpa_swing/__init__.py`
- Test: `tests/fbpa_swing/test_universe.py`

**Interfaces:**
- Consumes: `alpaca.trading.client.TradingClient` (optional), `urllib.request`
- Produces:
  - `SPUS_HOLDINGS_URL: str`
  - `SP500_CONSTITUENTS_URL: str`
  - `normalize_symbol(symbol: str) -> str`
  - `load_tickers_from_csv(csv_text: str) -> list[str]`
  - `resolve_universe(check: str | None = None, tickers: list[str] | None = None, universe_file: str | None = None, trading_client=None, cache_dir: str = "/tmp", cache_ttl_seconds: int = 86_400) -> list[str]`

- [ ] **Step 1: Write failing tests for CSV parsing, symbol normalization, caching, SPUS/SP500 fetching, and mutual-exclusion validation**

```python
# tests/fbpa_swing/test_universe.py
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "n8n-fbpa-swing"))

from scripts.universe import load_tickers_from_csv, normalize_symbol, resolve_universe


class TestUniverse(unittest.TestCase):
    def test_normalize_symbol_handles_share_classes_and_whitespace(self):
        self.assertEqual(normalize_symbol(" brk-b "), "BRK.B")
        self.assertEqual(normalize_symbol("BF/B"), "BF.B")
        self.assertEqual(normalize_symbol("aapl"), "AAPL")
        self.assertEqual(normalize_symbol("Cash&Other"), "")

    def test_load_tickers_from_csv_supports_spus_and_sp500_headers(self):
        spus_csv = "Account,StockTicker,Weight\nSPUS,AAPL,5.1\nSPUS,MSFT,4.8\nSPUS,Cash&Other,0.1\n"
        sp500_csv = "Symbol,Security,GICS Sector\nAAPL,Apple Inc.,IT\nBRK-B,Berkshire,Financials\n"
        self.assertEqual(load_tickers_from_csv(spus_csv), ["AAPL", "MSFT"])
        self.assertEqual(load_tickers_from_csv(sp500_csv), ["AAPL", "BRK.B"])

    def test_resolve_universe_validates_check_and_tickers_exclusivity(self):
        with self.assertRaises(ValueError):
            resolve_universe(check=None, tickers=None)
        with self.assertRaises(ValueError):
            resolve_universe(check="spus", tickers=["AAPL"])
        with self.assertRaises(ValueError):
            resolve_universe(check="nasdaq100", tickers=None)

    def test_resolve_universe_uses_local_universe_file_and_tradable_filter(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "custom.csv")
            with open(csv_path, "w", encoding="utf-8") as fh:
                fh.write("Symbol\nAAPL\nMSFT\nDELISTED\n")
            mock_tc = MagicMock()
            mock_tc.get_all_assets.return_value = [
                SimpleNamespace(symbol="AAPL", tradable=True, exchange="NASDAQ"),
                SimpleNamespace(symbol="MSFT", tradable=True, exchange="NASDAQ"),
                SimpleNamespace(symbol="DELISTED", tradable=False, exchange="NYSE"),
            ]
            result = resolve_universe(check="sp500", universe_file=csv_path, trading_client=mock_tc)
            self.assertEqual(result, ["AAPL", "MSFT"])

    def test_resolve_universe_caches_downloaded_csv_for_ttl(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_resp = MagicMock()
            fake_resp.read.return_value = b"Symbol,Security\nNVDA,NVIDIA\nAVGO,Broadcom\n"
            fake_resp.__enter__.return_value = fake_resp
            with patch("scripts.universe.urllib.request.urlopen", return_value=fake_resp) as mock_open:
                first = resolve_universe(check="sp500", cache_dir=tmpdir, cache_ttl_seconds=86400)
                second = resolve_universe(check="sp500", cache_dir=tmpdir, cache_ttl_seconds=86400)
            self.assertEqual(first, ["NVDA", "AVGO"])
            self.assertEqual(second, ["NVDA", "AVGO"])
            self.assertEqual(mock_open.call_count, 1)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests.fbpa_swing.test_universe -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.universe'` (or missing package directories).

- [ ] **Step 3: Create package `__init__.py` files and implement `universe.py`**

Implement `n8n-fbpa-swing/__init__.py`, `n8n-fbpa-swing/scripts/__init__.py`, `tests/fbpa_swing/__init__.py`, and `n8n-fbpa-swing/scripts/universe.py`:
- `SPUS_HOLDINGS_URL = "https://www.sp-funds.com/wp-content/uploads/data/TidalFG_Holdings_SPUS.csv"`
- `SP500_CONSTITUENTS_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"`
- `normalize_symbol(symbol: str) -> str`: strips whitespace, uppercases, replaces `"-"` or `"/"` with `"."` for share classes (`BRK-B`/`BF/B` -> `BRK.B`/`BF.B`), and returns `""` for non-ticker rows (e.g. containing `"&"`, spaces, or `"CASH"`/`"OTHER"`/`"FGXXX"`/`"USD"`).
- `load_tickers_from_csv(csv_text: str) -> list[str]`: uses `csv.DictReader`, probes column names in priority order `("StockTicker", "Symbol", "Ticker", "symbol", "ticker")` (deduplicating while preserving order).
- `resolve_universe(...) -> list[str]`: validates `check in ("spus", "sp500")` vs. explicit `tickers`, reads `--universe-file` or fresh cache (`spus_holdings.csv` / `sp500_constituents.csv`) or downloads via `urllib.request.urlopen(..., timeout=30)` and writes cache, then intersects with `trading_client.get_all_assets(...)` active tradable `NASDAQ`/`NYSE`/`ARCA` symbols when `trading_client` is passed.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m unittest tests.fbpa_swing.test_universe -v`
Expected: PASS (5 tests OK).

- [ ] **Step 5: Commit**

```bash
git add n8n-fbpa-swing/__init__.py n8n-fbpa-swing/scripts/__init__.py n8n-fbpa-swing/scripts/universe.py tests/fbpa_swing/__init__.py tests/fbpa_swing/test_universe.py
git commit -m "feat: add SPUS and S&P 500 universe resolver for FBPA swing backtester"
```

---

### Task 2: Causal Snapshots, FBPA Engine & Strict Hysteretic Policy (`fbpa_engine.py`)

**Files:**
- Create: `n8n-fbpa-swing/scripts/fbpa_engine.py`
- Test: `tests/fbpa_swing/test_fbpa_engine.py`

**Interfaces:**
- Consumes: `pandas.DataFrame` daily bars (`date`, `open`, `high`, `low`, `close`, `volume`), list of news dicts (`headline`, `summary`, `created_at`, `source`, `symbols`), optional `DecisionCard`
- Produces:
  - `PolicyConfig` dataclass (defaults: `horizon=5`, `max_positions=5`, `fee_bps=10.0`, `k_samples=3`, `temperature=0.3`, `delta_0=0.005`, `lambda_mom=0.12`, `entry_u_min=0.52`, `entry_e_min=0.15`, `entry_worst_min=0.18`, `high_u_min=0.57`, `exit_u_max=0.45`, `exit_e_max=-0.10`)
  - `DecisionCard` dataclass (`symbol`, `as_of_date`, `entry_date`, `days_held`, `q_t`, `p_mkt_t`, `delta_misprice`, `u_tilde`, `e_hat`, `target_weight`, `action`, `rationale`)
  - `CausalSnapshot` dataclass (`symbol`, `as_of_date`, `price_rows`, `ar_t`, `r_exc_5d`, `news_items`, `attention_repeats`, `prior_card`, `current_weight`, `days_held`)
  - `build_causal_snapshot(symbol: str, as_of_date: date, stock_bars: pd.DataFrame, spy_bars: pd.DataFrame, raw_news: list[dict], prior_card: DecisionCard | None = None, current_weight: float = 0.0, deidentify: bool = False, include_news: bool = True) -> CausalSnapshot`
  - `decide_action(u_hat: float, e_hat: float, e_min: float, r_exc_5d: float, current_weight: float, days_held: int, open_positions: int, config: PolicyConfig) -> tuple[str, float, float]` returning `(action, target_weight, u_tilde)` where `action in {"Buy", "TopUp", "Sell", "Hold", "Wait"}`
  - `evaluate_snapshot(snapshot: CausalSnapshot, api_key: str, model: str, mode: str, config: PolicyConfig, open_positions: int, llm_caller=None) -> tuple[str, float, DecisionCard, bool]` returning `(action, target_weight, updated_card, used_fallback)`

- [ ] **Step 1: Write failing tests for causal snapshot isolation, reprint deduplication, de-identification, strict entry/hysteretic exit gates, `no-news` mode, and malformed LLM fallback**

```python
# tests/fbpa_swing/test_fbpa_engine.py
import json
import os
import sys
import unittest
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "n8n-fbpa-swing"))

from scripts.fbpa_engine import (
    DecisionCard,
    PolicyConfig,
    build_causal_snapshot,
    decide_action,
    evaluate_snapshot,
)

ET_TZ = ZoneInfo("America/New_York")


def _make_bars(n: int = 25, base: float = 100.0) -> pd.DataFrame:
    dates = pd.bdate_range("2026-05-01", periods=n).date
    return pd.DataFrame(
        {
            "date": list(dates),
            "open": [base + i * 0.5 for i in range(n)],
            "high": [base + i * 0.5 + 1.0 for i in range(n)],
            "low": [base + i * 0.5 - 1.0 for i in range(n)],
            "close": [base + i * 0.5 + 0.2 for i in range(n)],
            "volume": [1_000_000 + i * 10_000 for i in range(n)],
        }
    )


class TestFbpaEngine(unittest.TestCase):
    def test_build_causal_snapshot_blocks_future_bars_and_post_close_news(self):
        stock_bars = _make_bars(25, 100.0)
        spy_bars = _make_bars(25, 500.0)
        as_of = stock_bars["date"].iloc[20]  # leave 4 future bars in DataFrame
        news = [
            {
                "headline": "ACME wins $500M government contract",
                "summary": "Official award.",
                "created_at": datetime(as_of.year, as_of.month, as_of.day, 15, 30, tzinfo=ET_TZ),
                "source": "benzinga",
            },
            {
                "headline": "ACME wins $500M government contract!",
                "summary": "Syndicated repeat.",
                "created_at": datetime(as_of.year, as_of.month, as_of.day, 15, 45, tzinfo=ET_TZ),
                "source": "yahoo",
            },
            {
                "headline": "FUTURE LEAK after 16:00 ET",
                "summary": "Should be masked.",
                "created_at": datetime(as_of.year, as_of.month, as_of.day, 16, 1, tzinfo=ET_TZ),
                "source": "benzinga",
            },
        ]
        snap = build_causal_snapshot("ACME", as_of, stock_bars, spy_bars, news)
        self.assertEqual(snap.price_rows[-1]["date"], as_of.isoformat())
        self.assertLessEqual(len(snap.price_rows), 20)
        self.assertEqual(len(snap.news_items), 1)
        self.assertEqual(snap.attention_repeats, 1)
        self.assertNotIn("FUTURE LEAK", json.dumps(snap.news_items))

    def test_build_causal_snapshot_deidentify_and_no_news(self):
        stock_bars = _make_bars(22, 100.0)
        spy_bars = _make_bars(22, 500.0)
        as_of = stock_bars["date"].iloc[-1]
        news = [{
            "headline": "NVDA announces new chip",
            "summary": "NVDA stock rises",
            "created_at": datetime(as_of.year, as_of.month, as_of.day, 10, 0, tzinfo=ET_TZ),
            "source": "benzinga",
        }]
        deid = build_causal_snapshot("NVDA", as_of, stock_bars, spy_bars, news, deidentify=True)
        self.assertNotIn("NVDA", deid.news_items[0]["headline"])
        no_news = build_causal_snapshot("NVDA", as_of, stock_bars, spy_bars, news, include_news=False)
        self.assertEqual(no_news.news_items, [])

    def test_decide_action_enforces_strict_entry_tiering_and_hysteretic_exit(self):
        cfg = PolicyConfig()  # max_positions=5 -> slot_cap=0.20
        # Fails worst-case floor E_min > 0.18 -> Wait
        act, w, _ = decide_action(0.60, 0.50, 0.18, 0.0, 0.0, 0, 0, cfg)
        self.assertEqual((act, w), ("Wait", 0.0))

        # Passes all gates, u_tilde in [0.52, 0.57) -> base tier 0.8 * 0.20 = 0.16
        act, w, _ = decide_action(0.55, 0.30, 0.20, 0.0, 0.0, 0, 0, cfg)
        self.assertEqual(act, "Buy")
        self.assertAlmostEqual(w, 0.16, places=4)

        # Passes high tier u_tilde >= 0.57 -> 1.0 * 0.20 = 0.20
        act, w, _ = decide_action(0.60, 0.40, 0.25, 0.0, 0.0, 0, 0, cfg)
        self.assertEqual(act, "Buy")
        self.assertAlmostEqual(w, 0.20, places=4)

        # At max_positions=5, new entry blocked -> Wait
        act, w, _ = decide_action(0.65, 0.60, 0.40, 0.0, 0.0, 0, 5, cfg)
        self.assertEqual((act, w), ("Wait", 0.0))

        # Hysteretic hold band: u_tilde=0.48 (between 0.45 and 0.52) while holding -> Hold
        act, w, _ = decide_action(0.485, 0.05, -0.05, 0.0, 0.16, 2, 1, cfg)
        self.assertEqual(act, "Hold")
        self.assertAlmostEqual(w, 0.16, places=4)

        # Full exit when u_tilde < 0.45 or days_held >= horizon
        act, w, _ = decide_action(0.40, 0.05, -0.10, 0.0, 0.16, 2, 1, cfg)
        self.assertEqual((act, w), ("Sell", 0.0))
        act, w, _ = decide_action(0.60, 0.40, 0.25, 0.0, 0.16, 5, 1, cfg)
        self.assertEqual((act, w), ("Sell", 0.0))

    def test_evaluate_snapshot_no_news_skips_fact_layer_and_malformed_llm_falls_back(self):
        stock_bars = _make_bars(22, 100.0)
        spy_bars = _make_bars(22, 500.0)
        as_of = stock_bars["date"].iloc[-1]
        snap = build_causal_snapshot("AAPL", as_of, stock_bars, spy_bars, [], include_news=False)
        calls = []

        def fake_llm(system_prompt, user_payload, model, temperature, api_key):
            calls.append(system_prompt)
            if "Market Strategist" in system_prompt:
                return json.dumps({"p_mkt": 0.40, "rationale": "Neutral trend"})
            return json.dumps({"u": 0.62, "e_pct": 0.80, "needs_audit": False, "rationale": "Strong"})

        act, w, card, fallback = evaluate_snapshot(
            snap, "fake-key", "deepseek-chat", "no-news", PolicyConfig(), 0, llm_caller=fake_llm
        )
        self.assertFalse(fallback)
        self.assertIsNone(card.q_t)
        self.assertIsNone(card.delta_misprice)
        self.assertEqual(act, "Buy")
        self.assertEqual(len(calls), 4)  # 1 Strategist + 3 Manager (no News Analyst)

        def broken_llm(*args, **kwargs):
            return "not valid json"

        act2, w2, _, fallback2 = evaluate_snapshot(
            snap, "fake-key", "deepseek-chat", "fbpa", PolicyConfig(), 0, llm_caller=broken_llm
        )
        self.assertTrue(fallback2)
        self.assertEqual((act2, w2), ("Wait", 0.0))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests.fbpa_swing.test_fbpa_engine -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.fbpa_engine'`.

- [ ] **Step 3: Implement `n8n-fbpa-swing/scripts/fbpa_engine.py`**

Implement:
- `PolicyConfig`, `DecisionCard`, `CausalSnapshot`, `NewsAssessment`, `ManagerEvaluation`.
- `build_causal_snapshot(...)`:
  - Filters `stock_bars` and `spy_bars` strictly `date <= as_of_date`, takes trailing 20 rows.
  - Computes `AR_t` (sum of `r_stock - r_spy` from `prior_card.entry_date` if holding else `0.0` on `D_0`) and `r_exc_5d` (5-trading-day cumulative return of stock minus `SPY`).
  - Filters `raw_news` strictly `created_at <= datetime(as_of_date, 16:00, ET_TZ)` and `>= D - 3 days 16:00 ET`, deduplicates headlines via normalized alphanumeric token overlap (Jaccard >= 0.75 or identical normalized prefix) keeping the earliest item and incrementing `attention_repeats`.
  - When `deidentify=True`, replaces `symbol` (case-insensitive word boundary) with `[ENTITY_0]` across headlines/summaries. When `include_news=False`, sets `news_items = []`, `attention_repeats = 0`.
- `estimate_corroboration(...)`: clean isolated helper taking News Analyst structured output (`q_t` + `source_role` + `specificity`) so a trained MLP can replace it in future without touching callers.
- `evaluate_fact_layer(...)`, `evaluate_price_layer(...)`, `evaluate_action_layer(...)` using `call_deepseek_json(...)` (with JSON fence stripping and `urllib.request` POST to `https://api.deepseek.com/chat/completions`, `timeout=60`), running at most 1 targeted audit if `needs_audit=True` or cross-layer conflict (`q_t >= 0.65 and delta_misprice <= -0.15`), then `K=3` evaluations (`temperature=0.3`) taking medians `u_hat`, `e_hat` and `e_min = min(e_k)`.
- `decide_action(...)`: exact spec rules (`u_tilde = max(0.0, min(1.0, u_hat - delta_0 + lambda_mom * r_exc_5d))`; Sell if holding and (`u_tilde < exit_u_max` or `e_hat < exit_e_max` or `days_held >= horizon`); Buy/TopUp if (`u_tilde >= entry_u_min` and `e_hat > entry_e_min` and `e_min > entry_worst_min`) and (`current_weight > 0` or `open_positions < max_positions`); else Hold/Wait).
- On any LLM error / JSON parse failure, fall back safely to `Hold` (preserving `current_weight`) if holding, else `Wait` (`0.0`), with `used_fallback=True`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m unittest tests.fbpa_swing.test_fbpa_engine -v`
Expected: PASS (4 tests OK).

- [ ] **Step 5: Commit**

```bash
git add n8n-fbpa-swing/scripts/fbpa_engine.py tests/fbpa_swing/test_fbpa_engine.py
git commit -m "feat: add FBPA causal snapshot engine and strict hysteretic policy"
```

---

### Task 3: Point-in-Time Alpaca Data Loader, Daily Event Screener & SPY Benchmarks (`backtest.py` Part 1)

**Files:**
- Create: `n8n-fbpa-swing/scripts/backtest.py`
- Test: `tests/fbpa_swing/test_backtest.py`

**Interfaces:**
- Consumes: `alpaca.data.historical.{StockHistoricalDataClient, NewsClient}`, `scripts.universe.resolve_universe`, `scripts.fbpa_engine`
- Produces:
  - `get_trading_days(data_client, start_date: date, end_date: date, feed: DataFeed) -> list[date]`
  - `fetch_daily_bars_batched(data_client, symbols: list[str], start_date: date, end_date: date, feed: DataFeed) -> dict[str, pd.DataFrame]`
  - `fetch_bounded_news(news_client, symbols: list[str], start_dt_et: datetime, end_dt_et: datetime, max_news_symbols: int = 3) -> dict[str, list[dict]]`
  - `rank_daily_candidates(day_d: date, bars_by_symbol: dict[str, pd.DataFrame], spy_bars: pd.DataFrame, news_by_symbol: dict[str, list[dict]], held_symbols: set[str], max_candidates_per_day: int = 10) -> list[str]`
  - `simulate_spy_benchmarks(spy_bars: pd.DataFrame, trading_days: list[date], starting_equity: float = 100_000.0, fee_bps: float = 10.0) -> dict[str, dict]`

- [ ] **Step 1: Write failing tests for bounded news filtering, deterministic candidate ranking, and SPY Buy-and-Hold / 1-20d MA benchmarks**

```python
# tests/fbpa_swing/test_backtest.py
import os
import sys
import unittest
from datetime import date, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "n8n-fbpa-swing"))

from scripts.backtest import (
    fetch_bounded_news,
    rank_daily_candidates,
    simulate_spy_benchmarks,
)

ET_TZ = ZoneInfo("America/New_York")


def _make_daily_df(days: list[date], closes: list[float], vols: list[float] | None = None) -> pd.DataFrame:
    vols = vols or [1_000_000.0] * len(days)
    return pd.DataFrame({
        "date": days,
        "open": [c * 0.99 for c in closes],
        "high": [c * 1.01 for c in closes],
        "low": [c * 0.98 for c in closes],
        "close": closes,
        "volume": vols,
    })


class TestScreenerAndBenchmarks(unittest.TestCase):
    def test_fetch_bounded_news_excludes_broad_roundups_and_future_timestamps(self):
        day_d = date(2026, 6, 10)
        start_dt = datetime(2026, 6, 9, 16, 0, tzinfo=ET_TZ)
        end_dt = datetime(2026, 6, 10, 16, 0, tzinfo=ET_TZ)
        mock_nc = MagicMock()
        mock_nc.get_news.return_value = SimpleNamespace(
            data={
                "news": [
                    SimpleNamespace(
                        symbols=["AAPL"],
                        headline="Apple beats estimates",
                        summary="Strong quarter.",
                        created_at=datetime(2026, 6, 10, 12, 0, tzinfo=ET_TZ),
                        source="benzinga",
                    ),
                    SimpleNamespace(
                        symbols=["AAPL", "MSFT", "NVDA", "META"],
                        headline="Big Tech Roundup",
                        summary="Broad move.",
                        created_at=datetime(2026, 6, 10, 13, 0, tzinfo=ET_TZ),
                        source="benzinga",
                    ),
                    SimpleNamespace(
                        symbols=["MSFT"],
                        headline="After close leak",
                        summary="Too late.",
                        created_at=datetime(2026, 6, 10, 16, 5, tzinfo=ET_TZ),
                        source="benzinga",
                    ),
                ]
            }
        )
        res = fetch_bounded_news(mock_nc, ["AAPL", "MSFT"], start_dt, end_dt, max_news_symbols=3)
        self.assertEqual(len(res["AAPL"]), 1)
        self.assertEqual(res["AAPL"][0]["headline"], "Apple beats estimates")
        self.assertEqual(res["MSFT"], [])

    def test_rank_daily_candidates_orders_by_abn_return_times_rvol_and_excludes_held(self):
        days = [d.date() for d in pd.bdate_range("2026-05-01", periods=22)]
        day_d = days[-1]
        spy_df = _make_daily_df(days, [100.0] * 22)
        # AAA: +5% on day_d, 2x vol -> score 0.05 * 2 = 0.10
        aaa_closes = [100.0] * 21 + [105.0]
        aaa_vols = [1_000_000.0] * 21 + [2_000_000.0]
        # BBB: +2% on day_d, 1x vol -> score 0.02 * 1 = 0.02
        bbb_closes = [100.0] * 21 + [102.0]
        bbb_vols = [1_000_000.0] * 22
        # CCC: +10% on day_d, 3x vol -> excluded because already held
        ccc_closes = [100.0] * 21 + [110.0]
        ccc_vols = [1_000_000.0] * 21 + [3_000_000.0]

        bars = {
            "AAA": _make_daily_df(days, aaa_closes, aaa_vols),
            "BBB": _make_daily_df(days, bbb_closes, bbb_vols),
            "CCC": _make_daily_df(days, ccc_closes, ccc_vols),
        }
        news = {"AAA": [{"headline": "h1"}], "BBB": [{"headline": "h2"}], "CCC": [{"headline": "h3"}]}
        ranked = rank_daily_candidates(day_d, bars, spy_df, news, held_symbols={"CCC"}, max_candidates_per_day=1)
        self.assertEqual(ranked, ["AAA"])

    def test_simulate_spy_benchmarks_computes_buy_hold_and_ma20_with_fees(self):
        days = [d.date() for d in pd.bdate_range("2026-05-01", periods=25)]
        closes = [100.0] * 21 + [105.0, 110.0, 108.0, 112.0]
        spy_df = _make_daily_df(days, closes)
        # Ensure clean open prices = previous close for deterministic check
        spy_df["open"] = [100.0] * 22 + [105.0, 110.0, 108.0]
        eval_days = days[20:]  # 5 days: D0..D4
        res = simulate_spy_benchmarks(spy_df, eval_days, starting_equity=100_000.0, fee_bps=10.0)
        self.assertIn("buy_and_hold", res)
        self.assertIn("ma20", res)
        self.assertGreater(res["buy_and_hold"]["total_return_pct"], 0.0)
        self.assertGreater(res["buy_and_hold"]["total_fees"], 0.0)
        self.assertGreaterEqual(res["ma20"]["total_trades"], 1)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests.fbpa_swing.test_backtest -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.backtest'`.

- [ ] **Step 3: Implement `get_trading_days`, `fetch_daily_bars_batched`, `fetch_bounded_news`, `rank_daily_candidates`, and `simulate_spy_benchmarks` in `n8n-fbpa-swing/scripts/backtest.py`**

Implement cleanly:
- `get_trading_days(data_client, start_date, end_date, feed) -> list[date]`: fetches daily `SPY` bars and returns sorted unique trading dates in `[start_date, end_date]`.
- `fetch_daily_bars_batched(data_client, symbols, start_date, end_date, feed) -> dict[str, pd.DataFrame]`: chunks symbols (`BARS_BATCH_SIZE = 200`), converts Alpaca timestamps to `America/New_York` `date`, normalizes columns `date, open, high, low, close, volume`.
- `fetch_bounded_news(news_client, symbols, start_dt_et, end_dt_et, max_news_symbols=3) -> dict[str, list[dict]]`: queries `NewsRequest` in symbol batches of 50 (with pagination via `next_page_token` if returned), filters strictly `start_dt_et <= created_at_et <= end_dt_et` and `1 <= len(art_symbols) <= max_news_symbols`.
- `rank_daily_candidates(...) -> list[str]`: skips `held_symbols` and tickers without fresh news, computes `r_D = (close_D / close_{D-1}) - 1`, `r_spy_D`, `avg_vol_20d` over strictly prior 20 bars (`< D`), and ranks descending by `(score, symbol)` where `score = abs(r_D - r_spy_D) * min(max(vol_D / avg_vol_20d, 0.1), 20.0)` (breaking ties alphabetically ascending).
- `simulate_spy_benchmarks(...) -> dict[str, dict]`: runs `buy_and_hold` (enters `SPY` at day `eval_days[1]` open, settles at `eval_days[-1]` close) and `ma20` (`close_D > SMA_20_D` -> enter/hold 100% `SPY` at `D+1` open; `close_D <= SMA_20_D` -> exit to cash at `D+1` open; settles at `eval_days[-1]` close) with proportional `fee_bps / 10_000.0` fees.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m unittest tests.fbpa_swing.test_backtest -v`
Expected: PASS (3 tests OK).

- [ ] **Step 5: Commit**

```bash
git add n8n-fbpa-swing/scripts/backtest.py tests/fbpa_swing/test_backtest.py
git commit -m "feat: add point-in-time Alpaca data loader, event screener, and SPY benchmarks"
```

---

### Task 4: Portfolio State Machine, CLI, Metrics, Reporting & Docs (`backtest.py` Part 2 + `README.md`)

**Files:**
- Modify: `n8n-fbpa-swing/scripts/backtest.py`
- Modify: `tests/fbpa_swing/test_backtest.py`
- Create: `n8n-fbpa-swing/README.md`

**Interfaces:**
- Consumes: `scripts.universe.resolve_universe`, `scripts.fbpa_engine.{PolicyConfig, build_causal_snapshot, evaluate_snapshot}`, Task 3 functions in `scripts.backtest`
- Produces:
  - `build_arg_parser() -> argparse.ArgumentParser`
  - `validate_args(args: argparse.Namespace) -> None`
  - `run_backtest(...) -> dict` (returns `{"portfolio": ..., "episodes": ..., "benchmarks": ..., "trades": ..., "equity_curve": ...}`)
  - `format_summary(report: dict) -> str` (uses `tabulate` if installed, else plain-text fallback)
  - `main(argv: list[str] | None = None) -> int`

- [ ] **Step 1: Write failing tests covering all remaining Review Focus cases and portfolio mechanics**

Extend `tests/fbpa_swing/test_backtest.py` with tests for:
1. `test_validate_args_rejects_invalid_bounds_and_missing_deepseek_key`: tests `start > end`, `horizon < 1`, `max_positions < 1`, `fee_bps < 0`, missing `DEEPSEEK_API_KEY` in `fbpa`/`no-news` mode (allowed in `rules-only`), and `--check` + `TICKERS` conflict.
2. `test_run_backtest_sells_execute_before_buys_and_anchor_days_held_on_topup`: verifies sell decided on `D` frees slot & cash on `D+1` open for a new buy decided on `D`, top-up keeps `days_held` anchored to `D_0` and triggers `horizon` exit cleanly, and open positions settle at `--end` close.
3. `test_run_backtest_gap_up_clamps_shares_without_negative_cash`: verifies two `Buy` signals where `D+1` open gaps up +30% clamp share counts in rank order so cash never goes negative.
4. `test_run_backtest_zero_trades_produces_valid_json_and_csv`: verifies zero-news / all-`Wait` window returns `0.0%` return, `0` trades, valid `json.dumps(..., allow_nan=False)`, valid CSV headers, and `format_summary` succeeds even when `tabulate` import is patched out.

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests.fbpa_swing.test_backtest -v`
Expected: FAIL with `ImportError` for `build_arg_parser`, `validate_args`, `run_backtest`, `format_summary`, `main`.

- [ ] **Step 3: Implement `run_backtest`, `build_arg_parser`, `validate_args`, `format_summary`, `main` in `n8n-fbpa-swing/scripts/backtest.py` and write `n8n-fbpa-swing/README.md`**

Implement in `n8n-fbpa-swing/scripts/backtest.py`:
- `run_backtest(...)`:
  - Loops `idx` over `trading_days` (`0 .. len-1`):
    - **Morning `D` open (if pending orders from `D-1`):**
      1. Execute pending `Sell` orders at `D` open: `proceeds = shares * open - fee`; record closed trade (`entry_date`, `exit_date`, `symbol`, `shares`, `entry_avg_price`, `exit_price`, `net_pnl`, `net_return_pct`, `max_drawdown_pct`, `exit_reason`); remove holding & card.
      2. Execute pending `Buy`/`TopUp` orders in descending candidate rank order at `D` open: clamp `shares = min(planned_shares, math.floor(cash / (open * (1.0 + fee_rate))))`; if `shares >= 1`, deduct `shares * open + fee`, update weighted average entry cost, preserve `entry_date` (`D` on fresh entry, unchanged on top-up), update `current_shares`.
    - **Close `D` mark-to-market:** compute `equity_d = cash + sum(pos.shares * close_d)` and record `equity_curve`.
    - **Post-close `D` decisions (skip on final day `D == trading_days[-1]`):**
      - If `mode == "rules-only"`, skip LLM calls; otherwise evaluate all currently held symbols first (passing `days_held = trading_day_index - pos.entry_day_idx`, `current_weight = pos.shares * close_d / equity_d`, `prior_card`), then fetch bounded news `[D-3d 16:00 ET, D 16:00 ET]` and `rank_daily_candidates` for `[D-1 16:00 ET, D 16:00 ET]` fresh news, evaluating up to `max_candidates_per_day` new candidates. Track `projected_open = len(held) - pending_sells_count` so `evaluate_snapshot` enforces `max_positions`. Queue `Sell` / `Buy` / `TopUp` for `D+1` open.
  - **Final Settlement:** Mark-to-market / close any open positions at `trading_days[-1]` close (charging exit `fee_bps` so realized net return includes round-trip exit friction) and compute Portfolio Metrics, Episode/Trade Metrics (`coverage_pct`, `win_rate_pct`, `mean_trade_return_pct`, `trade_sharpe`, `avg_trade_mdd_pct`), and `simulate_spy_benchmarks(...)`.
- `build_arg_parser()`, `validate_args()`, `format_summary()` (`try: from tabulate import tabulate` with clean plain-text table fallback), `main()` (handles `--csv`, `--json` with `allow_nan=False`, `--log-file`/`--no-log-file`, `-v`/`-q`).
- Create `n8n-fbpa-swing/README.md` with Phase 1 CLI examples (`--check spus`, `--check sp500`, `--mode fbpa`, `--mode no-news`, `--mode rules-only`), zero emojis.

- [ ] **Step 4: Run the full FBPA test suite and verify all tests pass**

Run: `python3 -m unittest discover -s tests/fbpa_swing -v`
Expected: PASS (all tests in `test_universe.py`, `test_fbpa_engine.py`, and `test_backtest.py` OK).

- [ ] **Step 5: Run a zero-API `rules-only` CLI smoke check & check no-emoji rule**

Run: `python3 n8n-fbpa-swing/scripts/backtest.py --help`
Expected: Prints clean CLI help including `--check {spus,sp500}`, `--mode {fbpa,no-news,rules-only}`, `--fee-bps`, and threshold flags with exit code 0.

- [ ] **Step 6: Commit**

```bash
git add n8n-fbpa-swing/scripts/backtest.py n8n-fbpa-swing/README.md tests/fbpa_swing/test_backtest.py
git commit -m "feat: complete FBPA swing backtest simulator, CLI, and documentation"
```

---

## Self-Review Check
1. **Spec coverage:**
   - `--check spus` / `--check sp500` + `--universe-file` + `[TICKERS ...]` -> Task 1 (`universe.py`).
   - Strict zero-look-ahead snapshots (`<= D 16:00 ET`), title-similarity reprint dedup, `AR_t`, `R_exc`, `--deidentify` -> Task 2 (`fbpa_engine.py`).
   - Adapted Fact/Price/Action DeepSeek loop (`K=3`, `temp=0.3`, 1 targeted audit, strict entry & hysteretic exit thresholds, `no-news` ablation) -> Task 2 (`fbpa_engine.py`).
   - Daily bounded `NewsClient` screening (exclude `len(symbols) > 3`, `abs(r_D - r_SPY_D) * rvol` ranking, `max_candidates_per_day`) + `SPY Buy-and-Hold` & `1/20-Day MA (SPY)` benchmarks -> Task 3 (`backtest.py`).
   - Next-open portfolio state machine (sells before buys, gap-up cash clamp, anchored `days_held`/`D_0`, `--end` settlement), metrics, CSV/JSON/log export, CLI validation -> Task 4 (`backtest.py`).
2. **Type consistency:** `PolicyConfig`, `DecisionCard`, `CausalSnapshot`, `build_causal_snapshot`, `decide_action`, `evaluate_snapshot`, `resolve_universe`, `fetch_bounded_news`, `rank_daily_candidates`, `simulate_spy_benchmarks`, and `run_backtest` signatures match across Tasks 1-4.
3. **Review Focus coverage:** Every single item in Review Focus has a dedicated test in Task 2, Task 3, or Task 4.
