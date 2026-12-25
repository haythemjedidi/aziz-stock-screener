# FBPA Daily/Multi-Day Swing Trading Backtest Prototype Design

## Intent & Why
Validate whether a **daily/multi-day FBPA-style (Fact-Belief-Price-Action)** news-driven swing trading strategy generates statistically positive net alpha after transaction fees on `--check spus` and `--check sp500` universes **before** building the full Phase 2 `n8n` + SearXNG + live Alpaca paper-trading stack.

Recent 2026 empirical benchmarks (`2611.19530v1`, `2611.22177v1`, `2611.10414v1`) show that naive LLM news-trading agents lose to simple baselines once look-ahead bias, training memorization, and trading friction are controlled. Meanwhile, FBPA (`2612.19943v1`) reports net gains by decoupling claim corroboration (`Fact`), crowd consensus (`Belief`), priced-in expectations (`Price`), and cost-aware hysteretic execution (`Action`) across post-close causal snapshots and next-open execution. This Phase 1 prototype tests that architecture under strict zero-look-ahead rules on Alpaca historical data.

## Goals, Non-Goals, and Anti-Goals
- **Goals:**
  - Provide a standalone Python backtest prototype in `n8n-fbpa-swing/scripts/` supporting `--check spus` and `--check sp500` (plus optional positional `[TICKERS ...]` for fast smoke tests).
  - Enforce strict **point-in-time causality**: daily snapshots are constructed after market close (`16:00 ET` on day `D`), Alpaca news is bounded strictly to `end=D 16:00 ET`, and all orders execute at day `D+1` **open** with configurable one-sided transaction fees (default `10 bps` / `0.1%`).
  - Implement FBPA's decoupled multi-stage decision loop (`News Analyst` -> `Market Strategist` -> `Portfolio Manager` with `K=3` horizon evaluations and versioned decision cards `C_t`) guarded by strict entry thresholds and hysteretic exits.
  - Run mandatory comparative baselines and ablations under identical capital, fee, and calendar rules: `Buy-and-Hold (SPY)`, `1/20-Day MA`, and `--mode no-news` (same LLM/price pipeline with headlines stripped) to verify whether news actually adds alpha over price/beta exposure.
  - Output detailed portfolio-level metrics (returns, annualized Sharpe/Sortino/Calmar ratios, max drawdown and duration, exposed days, time-in-market %, capital exposure %, turnover, total fees) and trade/episode-level metrics (coverage %, win rate %, profit factor, payoff ratio, expectancy, event Sharpe, holding-day stats, exit reasons, avg trade MDD) alongside side-by-side benchmark comparisons, with optional CSV, strict JSON, and `.log` export.
- **Non-Goals (Phase 1):**
  - Building the Phase 2 `n8n` workflow JSON, Docker Compose stack, Telegram notifications, SQLite dashboard UI, or live `TradingClient` order submission.
  - Using live SearXNG / Reddit / Twitter search during historical backtests (because web search returns current index state and would leak future information).
  - Intraday minute-bar execution or short selling (long-only daily/multi-day swing).
- **Anti-Goals:**
  - Never allow look-ahead leakage (bars `> D`, news `> D 16:00 ET`, or post-cutoff web search).
  - Never allow unconstrained LLM over-trading without the entry floor and hysteresis exit band.
  - Never use emojis in any code, logs, output, or documentation.

## Approaches Considered
1. **Approach 1 (Chosen): Backtest Prototype First, Then Full `n8n` Stack** — Build only the standalone Python universe loaders, FBPA engine, and point-in-time backtester first in `n8n-fbpa-swing/scripts/`, benchmarking against Buy-and-Hold and `--mode no-news`. If net alpha after fees clears the validation bar, Phase 2 promotes `universe.py` and `fbpa_engine.py` directly into an `n8n` + SearXNG Reddit + Alpaca paper stack.
   - *Trade-off:* Delays live paper-trading and live Reddit sentiment until backtest validation passes, but avoids building Docker/n8n/DB/UI scaffolding for an unproven edge.
2. **Approach 2: Full Standalone `n8n-fbpa-swing/` Pipeline + Backtester Up Front (Rejected for now)** — Builds Docker, n8n workflow, SearXNG Reddit scraper, SQLite UI, and Alpaca paper order scripts immediately alongside `backtest.py`.
   - *Trade-off:* Faster to live paper runs, but high upfront cost if historical backtests fail to beat fees or `--mode no-news`.
3. **Approach 3: Lightweight Single-Prompt FBPA Gate Inside Existing `n8n/` (Rejected)** — Adds a single-call daily prompt inside the existing Aziz stack without multi-day decision cards or hysteretic holds/exits.
   - *Trade-off:* Quicker to wire, but FBPA ablations (`2612.19943v1` Table 2-3) show single-agent and non-hysteretic variants suffer heavy over-trading and fee erosion.

## Architecture & Design Details

### 1. Module Layout
- `n8n-fbpa-swing/scripts/__init__.py`
- `n8n-fbpa-swing/scripts/universe.py` — Resolves `--check spus`, `--check sp500`, or explicit `[TICKERS ...]`.
- `n8n-fbpa-swing/scripts/fbpa_engine.py` — Causal snapshot builder, News Analyst / Market Strategist / Portfolio Manager DeepSeek calls, calibration math, and strict entry/hysteretic exit policy.
- `n8n-fbpa-swing/scripts/backtest.py` — CLI entrypoint, batched Alpaca historical bar & news fetching, daily event scanner, portfolio & episode simulator, baselines (`buy_and_hold`, `ma20`, `no_news`), and reporting.
- `tests/fbpa_swing/test_universe.py`, `tests/fbpa_swing/test_fbpa_engine.py`, `tests/fbpa_swing/test_backtest.py` — Deterministic unit tests using mocked Alpaca and DeepSeek responses.

### 2. Universe Resolution (`--check spus` / `--check sp500`)
- `--check` accepts `spus` or `sp500` (required unless positional `[TICKERS ...]` are passed; mutually exclusive with positional tickers).
- **SPUS (`--check spus`):** Reuses the Tidal/SP Funds holdings CSV (`https://www.sp-funds.com/wp-content/uploads/data/TidalFG_Holdings_SPUS.csv`) with a 24-hour `/tmp/spus_holdings.csv` cache (matching `n8n/scripts/scan_gappers.py`) and optional `--universe-file` override for offline/pinned constituent CSVs.
- **S&P 500 (`--check sp500`) `[Our Call]`:** Fetches `https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv` (pure CSV, zero extra HTML-parsing dependencies beyond stdlib `csv`) with a 24-hour `/tmp/sp500_constituents.csv` cache and `--universe-file` override, normalizing share-class symbols (e.g., `BRK.B`, `BF.B` to Alpaca's dot convention). Uses current constituents for Phase 1 simplicity (noting mild survivorship bias if run over multi-year historical windows).
- **Tradable filter:** Intersects with active Alpaca `US_EQUITY` tradable symbols when `trading_client` is provided.

### 3. Daily Event Screening & Zero-Look-Ahead Data Loading
- **Historical Data Fetch:** Fetch batched daily bars (`[start_date - 45 calendar days, end_date]` for `--check` universe + `SPY` benchmark) once upfront (`BARS_BATCH_SIZE = 200`).
- **Daily Candidate Filter (post-close on trading day `D`):**
  - First keep all currently open positions in the active evaluation set so their decision cards `C_t` are re-evaluated every day through exit or horizon settlement.
  - For new entries, fetch bounded Alpaca `NewsClient.get_news` for `[D-1 16:00 ET, D 16:00 ET]` across the universe (batched in chunks).
  - Filter out broad multi-stock market roundups (`len(article.symbols) > 3`, configurable via `--max-news-symbols`) so only company-specific catalysts qualify.
  - **Candidate Ranking `[Our Call]`:** Rank tickers with fresh qualifying news (excluding tickers already held unless `--allow-add-before-exit` is implicit in daily re-evaluation) in descending order by `score = abs(r_D - r_SPY_D) * min(max(vol_D / avg_vol_20d, 0.1), 20.0)` (scale-invariant abnormal price move multiplied by capped relative volume, breaking ties alphabetically), keeping the top `--max-candidates-per-day` (default `10`) new event candidates per day.

### 4. Adapted FBPA Engine (`fbpa_engine.py`)
Adapts `2612.19943v1` to Alpaca's data surface while preserving every strict guardrail:
- **Causal Snapshot `S_t` (strictly `<= D 16:00 ET`):**
  - `news_items`: Timestamped headlines & summaries from `[D-3d 16:00 ET, D 16:00 ET]`, deduplicated by normalized title similarity so syndicated reprints do not inflate conviction; track `reprint_count` separately.
  - `price_history`: Trailing 20 trading days of OHLCV (`<= D`), cumulative benchmark-adjusted abnormal return `AR_t = sum(r_k - r_SPY_k)` since entry `D_0` (or since `D` for a new candidate), and trailing 5-day excess return `R_exc = R_stock_5d - R_SPY_5d`.
  - `prior_card`: `C_{t-1}` (prior probabilities, thesis, current mark-to-market weight `w_mtm`, `days_held`).
  - Optional `--deidentify` mode strips ticker symbols and company names before LLM prompts to test against pretraining memorization (`2612.19943v1` Appendix A.3).
- **Layer 1 — Fact Layer (`q_t`):**
  - Because the paper's 3-month corroboration MLP weights are not public, the News Analyst LLM parses atomic claims, assigns `source_role` (`official_release`, `original_reporting`, `syndicated_repeat`, `rumor_or_speculation`), `specificity` (`hard_numbers_or_filing`, `named_parties`, `vague_rumor`), and outputs a structured `q_t` in `[0, 1]`. (The interface isolates `estimate_corroboration(...)` so a local scikit-learn MLP trained on labeled outcomes can plug in later without changing callers.)
- **Layer 2 — Belief & Price Layer (`b_soc_t`, `p_mkt_t`):**
  - In historical backtest mode, external live social feeds are **disabled** (`b_soc_t = None`) to prevent look-ahead leakage; `reprint_count` acts only as a syndicated-attention flag (`attention_repeats`) passed to the Manager, never multiplied into `q_t`. (Phase 2 live mode populates `b_soc_t` via SearXNG/Reddit JSON.)
  - Market Strategist LLM reads the 20-day price/volume table and `AR_t` (without news text, preserving cognitive decoupling) to estimate market-implied pricing `p_mkt_t` in `[0, 1]`, yielding `delta_misprice = q_t - p_mkt_t` (or `None` when `q_t is None`).
- **Layer 3 — Action Layer (Targeted Audit + `K=3` Synthesis + Strict Hysteresis):**
  - Portfolio Manager LLM audits `(q_t, attention_repeats, p_mkt_t, delta_misprice, C_{t-1})`. If a cross-layer conflict exists (e.g., high `q_t` with negative `delta_misprice` or vague rumor), it runs at most 1 focused self-check audit grounded in `S_t`.
  - Runs `K=3` independent evaluations (`temperature=0.3`, configurable) of remaining-horizon upside probability `u_k` and expected net return `E_k` (`%`).
  - Computes medians `u_hat`, `E_hat`, worst-case `E_min = min(E_k)`, and momentum-calibrated upside:
    `u_tilde = clip(u_hat - delta_0 + lambda * R_exc, 0.0, 1.0)` with defaults `delta_0 = 0.005`, `lambda = 0.12`.
  - **Strict Entry & Hysteretic Exit Policy (defaults calibrated to `c = 0.1%` one-sided fee):**
    - **Buy / Top-up** (only if projected open positions after same-day exits `< max_positions` for new entries): requires **all three** strict gates:
      1. `u_tilde >= tau_u_pos` (default `0.52`, stricter than paper's `0.50` to compensate for uncalibrated `q_t`, configurable via CLI)
      2. `E_hat > tau_E_pos` (default `+0.15%`)
      3. `E_min > tau_min` (default `+0.18%`)
      - Target slot weight: `slot_cap = 1.0 / max_positions`; assigns `0.8 * slot_cap` if `u_tilde < 0.57` else `1.0 * slot_cap`. Top up only positive shortfalls floored to whole shares.
    - **Full Exit (Sell):** if already holding and (`u_tilde < tau_u_neg` [default `0.45`] OR `E_hat < -tau_E_neg` [default `-0.10%`] OR `days_held >= horizon` [default `5`]).
    - **Hold / Wait:** retain existing shares (or remain in cash) at zero fee.

### 5. Execution, Accounting & Verification Baselines (`backtest.py`)
- **Portfolio State Machine `[Our Call]`:**
  - **Next-Open Execution & Order Ordering:** Orders decided at day `D` post-close execute at day `D+1` bar `open` price. On `D+1` open, **all Full Exit (`Sell`) orders execute first**, immediately freeing their position slots and adding net sale proceeds (`qty * open - fee`) to available cash before `Buy` / `Top-up` orders execute in descending candidate rank order.
  - **Position Sizing & Cash Guard:** `target_dollars = target_weight * current_mtm_equity` (at `D` close, or `starting_equity` when `--no-compound` is passed), floored to whole shares (`floor(target_dollars / D_close)`). At `D+1` open, if `shares * open + fee > available_cash` (e.g., due to an overnight gap-up), `shares` is clamped down to `floor(available_cash / (open * (1 + fee_rate)))` (or skipped if `0`).
  - **Holding Clock & Re-Entry:** `days_held` and episode `D_0` (for `AR_t`) remain anchored to the initial entry date across top-ups so a position cannot bypass `horizon` via repeated top-ups. After a full exit, the ticker is eligible to re-enter on any future day `D` if it qualifies again as a fresh candidate.
  - **Window Settlement:** Any position still open at `--end` close is marked-to-market / settled at `--end` close (no bars past `--end` are traded).
- **Transaction Cost:** Proportional one-sided fee `fee = notional * (fee_bps / 10_000.0)` charged on every buy and sell (default `10.0 bps = 0.10%`; supports sensitivity sweeps e.g. `10, 15, 20, 30 bps`).
- **Metrics Reported `[Our Call]`:**
  - **Portfolio Metrics (Daily Equity Curve):**
    - *Returns & Fees:* `starting_equity`, `ending_equity`, `total_net_return_pct`, `annualized_return_pct`, `excess_return_vs_spy_pct`, `total_fees_paid`, `fee_drag_pct` (`total_fees / starting_equity * 100`).
    - *Risk & Ratios:* `sharpe_ratio` (annualized daily returns, `sqrt(252)`, `Rf = 0`), `sortino_ratio` (annualized downside deviation, `Rf = 0`), `calmar_ratio` (`annualized_return_pct / max_drawdown_pct`, `None` when `max_drawdown_pct == 0`), `max_drawdown_pct` (close-to-close), `max_drawdown_duration_days` (longest underwater stretch in trading days).
    - *Exposure & Activity:* `total_trading_days`, `exposed_days` (trading days with >= 1 open position), `time_in_market_pct` (`exposed_days / total_trading_days * 100`), `avg_capital_exposure_pct` (mean daily `invested_value / total_equity * 100`), `exposure_adjusted_return_pct` (`total_net_return_pct / (avg_capital_exposure_pct / 100)`), `avg_concurrent_positions`, `max_concurrent_positions`, `turnover_pct` (`total_traded_notional / avg_equity * 100`).
  - **Trade / Episode Metrics:**
    - *Selection Funnel:* `total_new_candidates`, `evaluated_candidates`, `entered_trades`, `coverage_pct` (`entered_trades / total_new_candidates * 100`), `top_ups_count`, `skipped_slot_or_cash_cap`. (Skipped `Wait` candidates are tracked in `coverage_pct` rather than diluting closed-trade win rate.)
    - *Payoff & Ratios:* `win_rate_pct`, `profit_factor` (`gross_profit / gross_loss`), `payoff_ratio` (`avg_win_pct / abs(avg_loss_pct)`), `expectancy_pct`, `mean_net_return_pct`, `median_net_return_pct`, `best_trade_pct`, `worst_trade_pct`, `event_sharpe` (`mean_net_return / std_net_return`).
    - *Exposure Days & Exits:* `avg_holding_days`, `median_holding_days`, `min_holding_days`, `max_holding_days`, `total_position_days`, `exit_reasons` breakdown (`hysteresis_u`, `hysteresis_e`, `horizon_limit`, `window_end`), `avg_trade_mdd_pct` (mean intra-trade peak-to-trough close drawdown).
  - **Benchmark Comparison Table:** Prints `fbpa` (and `no-news` when run) side-by-side against `SPY Buy-and-Hold` and `SPY 1/20-Day MA` on `total_net_return_pct`, `exposure_adjusted_return_pct`, `exposed_days`, `avg_capital_exposure_pct`, `sharpe_ratio`, `sortino_ratio`, `calmar_ratio`, `profit_factor`, and `max_drawdown_pct`.
- **Required Ablations & Baselines `[Our Call]`:**
  - `--mode fbpa`: Full Fact-Price-Action pipeline.
  - `--mode no-news`: Uses the **exact same daily news-filtered candidate list** as `fbpa` (to isolate the informational value of reading the news text rather than changing the universe), omits all headlines/news summaries, skips the `News Analyst` LLM call (`q_t = None`, `delta_misprice = None`), and feeds only price/volume/`AR_t` + `C_{t-1}` to the Strategist and Manager under identical thresholds.
  - `--mode rules-only` (and **always computed alongside `fbpa` / `no-news`**): Deterministic zero-LLM benchmarks over the exact same `[start, end]` calendar and `fee_bps`: (1) `Buy-and-Hold (SPY)` (100% `SPY` entered at first `D+1` open) and (2) `1/20-Day MA (SPY)` (`close_D > SMA_20_D` -> 100% `SPY` at `D+1` open, else 100% cash, paying `fee_bps` on transitions).
- **Success Criteria for Advancing to Phase 2 (`n8n` Stack):**
  - `--mode fbpa` achieves positive net return and higher Sharpe/lower drawdown than both `Buy-and-Hold (SPY)` (on a risk-adjusted basis) and `--mode no-news` across at least 3–6 months of historical Alpaca data under `>= 10 bps` one-sided fees.

### 6. CLI Interface
```bash
python3 n8n-fbpa-swing/scripts/backtest.py \
  --check spus \
  --start 2026-06-01 --end 2026-12-01 \
  --horizon 5 --equity 100000 --max-positions 5 \
  --fee-bps 10 --mode fbpa --feed sip \
  --csv n8n-fbpa-swing/logs/backtest.csv --json
```
Key flags: `--check {spus,sp500}`, `[TICKERS ...]`, `--universe-file`, `--start`/`--start-date`, `--end`/`--end-date`, `--horizon` (`5`), `--equity` (`100000.0`), `--no-compound`, `--max-positions` (`5`), `--fee-bps` (`10.0`), `--max-candidates-per-day` (`10`), `--max-news-symbols` (`3`), `--entry-u-min` (`0.52`), `--entry-e-min` (`0.15`), `--entry-worst-min` (`0.18`), `--exit-u-max` (`0.45`), `--exit-e-max` (`-0.10`), `--mode {fbpa,no-news,rules-only}`, `--deidentify`, `--feed {sip,iex}`, `--deepseek-model` (`deepseek-chat`), `--csv`, `--json`, `--log-file`, `--no-log-file`, `-v`, `-q`.

## What's Left to the Builder
- Exact DeepSeek JSON response schema & retry/timeout handling (reusing `urllib.request` with `temperature=0.3` and strict JSON fallback to `Wait`/`Hold` on malformed responses).
- Caching of Alpaca daily bars & historical news responses in memory during a run so multi-mode comparisons (`fbpa` vs. `no-news`) do not double-fetch API data.
- Exact tabular summary formatting (`tabulate` with plain-text fallback, strict `allow_nan=False` JSON).
