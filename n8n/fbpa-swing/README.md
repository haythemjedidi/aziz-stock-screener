# FBPA Daily/Multi-Day Swing Backtest Prototype (Phase 1)

Standalone Python backtester for evaluating an adapted Fact-Belief-Price-Action (FBPA) news-driven swing trading strategy under strict point-in-time causality and transaction fees before building any Phase 2 n8n or live paper-trading stack.

## Architecture

- `scripts/universe.py` - Resolves `--check spus`, `--check sp500`, `--universe-file`, or explicit `[TICKERS ...]` with 24-hour CSV caching and optional Alpaca tradability filtering.
- `scripts/fbpa_engine.py` - Builds causal snapshots strictly bounded to `<= D 16:00 ET` (with headline deduplication and optional ticker de-identification), runs either decoupled DeepSeek Fact / Price / Action layers (`K=3`, `temperature=0.3`, at most one targeted audit) or a local HuggingFace FinBERT Fact layer (`ProsusAI/finbert`) with deterministic Price / Action layers (`--mode finbert`), and applies strict entry and hysteretic exit rules.
- `scripts/backtest.py` - Batches historical Alpaca daily bars and bounded news, ranks daily event candidates, executes a next-open portfolio state machine (sells before buys, gap-up cash clamping, anchored `days_held` and `entry_date` across top-ups, settlement at `--end` close), supports `fbpa`, `no-news`, `finbert`, and `rules-only` modes, computes `SPY Buy-and-Hold` and `SPY 1/20-Day MA` baselines, and exports summary tables, CSV trades, strict JSON (`allow_nan=False`), and execution logs.
- `scripts/build_colab_notebook.py` & `fbpa_swing_backtest_colab.ipynb` - Bundles `universe.py`, `fbpa_engine.py`, and `backtest.py` into a standalone 5-cell Google Colab backtest notebook with `--check` freshness verification.

## Requirements

- Python 3.12+
- `alpaca-py` and `pandas` (already listed in root `requirements.txt`)
- Optional `tabulate` (falls back cleanly to plain-text tables if not installed)
- Optional `transformers` and `torch` (only required for `--mode finbert`; `fbpa`, `no-news`, and `rules-only` modes do not import them)

Export credentials before running:

```bash
export ALPACA_API_KEY="your_alpaca_key"
export ALPACA_SECRET_KEY="your_alpaca_secret"
export DEEPSEEK_API_KEY="your_deepseek_key"   # required for --mode fbpa and --mode no-news only
```

## Phase 1 CLI Examples

Full FBPA run on the SPUS universe with CSV export and strict JSON output:

```bash
python3 n8n/fbpa-swing/scripts/backtest.py \
  --check spus \
  --start 2026-06-01 --end 2026-12-01 \
  --horizon 5 --equity 100000 --max-positions 5 \
  --fee-bps 10 --mode fbpa --feed sip \
  --csv n8n/fbpa-swing/logs/spus_fbpa.csv --json
```

Full FBPA run on the S&P 500 universe with ticker de-identification and free IEX feed:

```bash
python3 n8n/fbpa-swing/scripts/backtest.py \
  --check sp500 \
  --start 2026-06-01 --end 2026-12-01 \
  --mode fbpa --deidentify --feed iex \
  --csv n8n/fbpa-swing/logs/sp500_fbpa.csv
```

Local HuggingFace FinBERT run on the SPUS universe (`DEEPSEEK_API_KEY` not required; requires `transformers` and `torch`):

```bash
python3 n8n/fbpa-swing/scripts/backtest.py \
  --check spus \
  --start 2026-06-01 --end 2026-12-01 \
  --mode finbert --finbert-model ProsusAI/finbert --finbert-device auto \
  --fee-bps 10 --feed sip \
  --csv n8n/fbpa-swing/logs/spus_finbert.csv
```

No-news ablation (same daily news-filtered candidates, headlines stripped, News Analyst call skipped):

```bash
python3 n8n/fbpa-swing/scripts/backtest.py \
  --check spus \
  --start 2026-06-01 --end 2026-12-01 \
  --mode no-news --fee-bps 10 --feed sip
```

Zero-LLM deterministic baseline (`SPY Buy-and-Hold` and `SPY 1/20-Day MA`; `DEEPSEEK_API_KEY` not required):

```bash
python3 n8n/fbpa-swing/scripts/backtest.py \
  --check spus \
  --start 2026-06-01 --end 2026-12-01 \
  --mode rules-only --fee-bps 10 --no-log-file
```

Fast smoke test on explicit tickers (mutually exclusive with `--check` and `--universe-file`):

```bash
python3 n8n/fbpa-swing/scripts/backtest.py AAPL MSFT NVDA \
  --start 2026-11-01 --end 2026-11-30 \
  --mode fbpa --feed iex -v
```

Use `--universe-file path/to/constituents.csv` to override remote SPUS / S&P 500 CSV downloads.

## Key Flags & Defaults

| Flag | Default | Purpose |
| --- | --- | --- |
| `--check {spus,sp500}` | none | Constituent universe preset (or pass `--universe-file` or positional `TICKERS`) |
| `--start` / `--end` | required | Backtest evaluation window (`YYYY-MM-DD`); bars load with a 45-day warmup |
| `--mode {fbpa,no-news,finbert,rules-only}` | `fbpa` | Decision pipeline mode (`finbert` and `rules-only` do not require `DEEPSEEK_API_KEY`) |
| `--horizon` | `5` | Maximum holding period in trading days |
| `--equity` | `100000.0` | Starting account equity |
| `--no-compound` | off | Size positions from starting equity instead of MTM equity |
| `--max-positions` | `5` | Maximum concurrent open positions |
| `--fee-bps` | `10.0` | One-sided proportional transaction fee in basis points |
| `--stop-loss-pct` | `0.0` | Optional protective stop-loss % in `(0, 100)` (`0` disables); checks daily bar open (gap) and low |
| `--stop-atr-mult` | `0.0` | Optional entry-locked 14-day ATR stop multiplier (`> 0`, mutually exclusive with `--stop-loss-pct`) |
| `--trailing-stop` | off | Trail stop from highest prior close since entry instead of average entry price |
| `--max-candidates-per-day` | `10` | Maximum fresh-news candidates evaluated per day |
| `--max-news-symbols` | `3` | Exclude broad multi-symbol articles exceeding this count |
| `--k-samples` / `--temperature` | `3` / `0.3` | Portfolio Manager sampling count and temperature |
| `--delta-0` / `--lambda-mom` | `0.005` / `0.12` | Upside calibration offset and 5-day excess return coefficient |
| `--entry-u-min` / `--entry-e-min` / `--entry-worst-min` | `0.52` / `0.15` / `0.18` | Strict entry gates on calibrated upside, median return %, and worst-case return % |
| `--high-u-min` | `0.57` | Threshold for full `1.0x` slot weight (otherwise `0.8x`) |
| `--exit-u-max` / `--exit-e-max` | `0.45` / `-0.10` | Hysteretic exit floors |
| `--deidentify` | off | Replace ticker symbol mentions in news text with `[ENTITY_0]` |
| `--feed {sip,iex}` | `sip` | Alpaca historical bar feed |
| `--deepseek-model` | `deepseek-chat` | DeepSeek chat completion model |
| `--finbert-model` | `ProsusAI/finbert` | HuggingFace FinBERT model identifier for `--mode finbert` |
| `--finbert-device {auto,cpu,cuda,mps}` | `auto` | Inference device for `--mode finbert` |
| `--csv` | none | Export closed trades CSV (includes header row even with zero trades) |
| `--json` | off | Emit strict JSON report to stdout (`allow_nan=False`) |
| `--log-file` / `--no-log-file` | auto `.log` | Override or disable DEBUG file log in `n8n/fbpa-swing/logs/` |
| `-v` / `-q` | INFO | Set stderr log verbosity to DEBUG or WARNING |

## Causality & Accounting Rules

- Snapshots on trading day `D` include only bars `<= D` and Alpaca news in `[D-3d 16:00 ET, D 16:00 ET]`.
- Fresh candidate screening uses `[D-1d 16:00 ET, D 16:00 ET]` and ranks unheld symbols by `abs(r_D - r_SPY_D) * clamp(RVOL, 0.1, 20.0)`.
- Orders decided after close on `D` execute at `D+1` bar open: all `Sell` orders execute first, then `Buy` and `TopUp` orders execute in rank order with share counts clamped to available cash including fees.
- `TopUp` orders keep `entry_date` and `days_held` anchored to the initial entry date so positions cannot bypass `--horizon`.
- Positions still open at `--end` close settle at `--end` close with exit fees applied.
- On `--mode fbpa`, `--mode no-news`, and `--mode finbert`, per-snapshot malformed model outputs or runtime inference/API errors fall back safely to `Hold` (if holding) or `Wait` (if flat); on `--mode finbert`, missing `transformers`/`torch` or an unavailable explicit `--finbert-device` (`cuda`/`mps`) raises `RuntimeError` up front (fail-fast).

## Google Colab Notebook

Upload `n8n/fbpa-swing/fbpa_swing_backtest_colab.ipynb` to Google Colab to run the backtester standalone without cloning the repository:

1. For `finbert` mode (the notebook default), optionally select a GPU runtime (`Runtime -> Change runtime type -> T4 GPU`) for faster headline scoring.
2. Run **Cell 1** to install any missing dependencies (`alpaca-py`, `pandas`, `tabulate`, `matplotlib`, `transformers`, `torch`) and unpack the bundled `universe.py`, `fbpa_engine.py`, and `backtest.py` modules.
3. Add `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` (plus optional `DEEPSEEK_API_KEY` if switching `mode` to `fbpa` or `no-news`) in Colab Secrets or paste them into **Cell 2**.
4. Configure universe (`spus`, `sp500`, or `custom_tickers`), date range, `mode`, `feed` (`sip`/`iex`), equity, horizon, max positions, fees, and `finbert_model` / `finbert_device` / `deepseek_model` in **Cell 3**.
5. Run **Cell 4** to execute the backtest and print the summary/trades, then **Cell 5** for the equity curve, drawdown, closed-trade net P&L charts, and `fbpa_trades.csv` download.

After modifying `n8n/fbpa-swing/scripts/universe.py`, `fbpa_engine.py`, or `backtest.py`, rebuild and verify the notebook:

```bash
python3 n8n/fbpa-swing/scripts/build_colab_notebook.py
python3 n8n/fbpa-swing/scripts/build_colab_notebook.py --check
```

## Tests

Run the full unit test suite from the repository root:

```bash
python3 -W error -m unittest discover -s tests/fbpa_swing -v
```
