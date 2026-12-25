# 1-Hour Trade Google Colab Backtest Notebook Design

## Intent & Why
Provide a self-contained Google Colab notebook (`n8n-1-hour-trade/one_hour_trade_backtest_colab.ipynb`) so the user can run historical backtests of *The 1-Hour Trade* strategy directly in Colab with interactive form inputs, without cloning the repository or manually copying files.

## Goals, Non-Goals, and Anti-Goals
- **Goals:**
  - Bundle the exact five scripts (`scan_runners.py`, `place_oto_order.py`, `manage_position.py`, `log_run.py`, `backtest.py`) inside the `.ipynb` so it runs standalone in Google Colab.
  - Expose Colab `#@param` form inputs for credentials (preferring Colab Secrets `userdata` with fallback inputs) and all `run_backtest(...)` options (`tickers`, `start_date`, `end_date`, `feed`, `starting_equity`, `risk_pct`, `max_open_positions`, `compound`, `limit_offset`, `resistance_action`, `use_ai`, `deepseek_model`, `max_rvol_days`).
  - Stream live backtest progress, display the summary metrics and per-trade table, render equity curve / drawdown / R-multiple charts (`matplotlib`), and export a downloadable CSV.
  - Provide a deterministic generator script (`n8n-1-hour-trade/scripts/build_colab_notebook.py`) so the `.ipynb` can be rebuilt cleanly whenever the strategy scripts change.
- **Non-Goals:**
  - Modifying strategy, scanning, sizing, or execution simulation rules in `backtest.py` or its sibling scripts.
  - Live paper order placement or n8n workflow changes.
- **Anti-Goals:**
  - No hardcoded API keys or emojis anywhere in the generator, notebook, tests, or docs.
  - No duplicated/divergent copy of strategy logic that drifts from `n8n-1-hour-trade/scripts/`.

## Approaches
1. **Approach 1 (Chosen): Compressed bundle + generator script** — A Python build script (`n8n-1-hour-trade/scripts/build_colab_notebook.py`) reads the five scripts from `n8n-1-hour-trade/scripts/`, `zlib`+`base64`-encodes them into one collapsed setup cell in `n8n-1-hour-trade/one_hour_trade_backtest_colab.ipynb`, and extracts them to `/content/one_hour_trade/` (or a fallback temp dir locally) at runtime. Chosen because it guarantees exact parity with the live scripts, keeps the `.ipynb` compact, and works standalone even if the repo is private.
2. **Approach 2: Plain `%%writefile` cells in the `.ipynb` (Rejected)** — Directly editable inside Colab, but embeds ~4,300 lines of raw source across five cells and requires manual synchronization on every script change.

## Notebook Layout & Inputs
1. **Markdown Header:** Strategy summary and quick instructions (Colab Secrets setup for `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, and optional `DEEPSEEK_API_KEY`).
2. **Cell 1 (`#@title 1. Install Dependencies & Unpack Bundled Modules`):** Quietly installs `alpaca-py`, `pandas`, `tabulate`, `matplotlib`; decodes and writes the 5 bundled `.py` files into `/content/one_hour_trade/`; adds that folder to `sys.path` and imports `backtest` and `scan_runners`.
3. **Cell 2 (`#@title 2. API Credentials`):** Reads `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, and `DEEPSEEK_API_KEY` from `google.colab.userdata` when available, with optional `#@param` / `getpass` fallback for manual entry, and exports them to `os.environ`.
4. **Cell 3 (`#@title 3. Backtest Parameters`):** Colab form inputs (`#@param`) mapping directly to `run_backtest(...)`:
   - `tickers` (`string`, comma/space-separated, empty = full US runner universe)
   - `start_date`, `end_date` (`date`, YYYY-MM-DD)
   - `feed` (`["sip", "iex"]`, default `"sip"`)
   - `starting_equity` (`number`, default `100000.0`)
   - `risk_pct` (`number`, default `2.0`, validated `1.0-3.0`)
   - `max_open_positions` (`integer`, default `1`)
   - `compound` (`boolean`, default `True`)
   - `limit_offset` (`number`, default `0.0`)
   - `resistance_action` (`["tighten", "exit"]`, default `"tighten"`)
   - `max_rvol_days` (`integer`, default `20`)
   - `use_ai` (`boolean`, default `False`), `deepseek_model` (`string`, default `"deepseek-chat"`)
   - `verbose_logs` (`boolean`, default `False`)
5. **Cell 4 (`#@title 4. Run Backtest`):** Configures logging, creates `trading_client`, `data_client`, and optional `NewsClient`, executes `backtest.run_backtest(...)`, writes `backtest_trades.csv`, and prints the summary block and formatted trades DataFrame.
6. **Cell 5 (`#@title 5. Charts & CSV Download`):** Plots cumulative equity curve, drawdown %, and R-multiple distribution for filled trades (handling 0-trade runs gracefully), and triggers `google.colab.files.download` when running in Colab if `download_csv` is checked.

## Deliverables
- `n8n-1-hour-trade/scripts/build_colab_notebook.py`
- `n8n-1-hour-trade/one_hour_trade_backtest_colab.ipynb`
- `tests/one_hour_trade/test_build_colab_notebook.py`
- `n8n-1-hour-trade/README.md` (short Colab usage and rebuild instructions)
