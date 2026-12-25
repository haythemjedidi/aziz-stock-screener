# FBPA Local FinBERT Mode & Google Colab Notebook Design

## Summary

Extend [n8n/fbpa-swing/](../../../n8n/fbpa-swing) with:
1. **Local FinBERT inference mode (`--mode finbert`)** so the FBPA swing backtester can run without `DEEPSEEK_API_KEY` using a local HuggingFace FinBERT model (`ProsusAI/finbert` by default) on CPU, CUDA, or Apple Silicon MPS.
2. **A standalone Google Colab notebook generator** ([build_colab_notebook.py](../../../n8n/fbpa-swing/scripts/build_colab_notebook.py)) that bundles the `n8n/fbpa-swing/scripts/` modules into `n8n/fbpa-swing/fbpa_swing_backtest_colab.ipynb` and enforces freshness with `--check`, matching the existing pattern in [n8n/one-hour-trade/scripts/build_colab_notebook.py](../../../n8n/one-hour-trade/scripts/build_colab_notebook.py).

## Goals & Non-Goals

- **Goals:**
  - Provide `--mode finbert` with configurable `--finbert-model` (default `ProsusAI/finbert`) and `--finbert-device` (`auto`, `cpu`, `cuda`, `mps`).
  - Keep strict point-in-time causality (`<= D 16:00 ET` bars and `[D-3d 16:00 ET, D 16:00 ET]` bounded Alpaca news) and reuse the existing `decide_action()` hysteretic entry/exit gates, next-open execution state machine, and SPY benchmarks.
  - Load `transformers` and `torch` lazily only when `--mode finbert` runs so existing `--mode fbpa`, `--mode no-news`, and `--mode rules-only` workflows have zero new import requirements.
  - Generate a self-contained Colab notebook supporting both local FinBERT (including T4 GPU) and DeepSeek/rules-only modes without cloning the repo.
- **Non-Goals:**
  - Do not modify `n8n/aziz/` or `n8n/one-hour-trade/`.
  - Do not build an n8n workflow or live trading order script (FBPA remains Phase 1 backtesting).
  - Do not alter existing scoring or policy thresholds for `fbpa`, `no-news`, or `rules-only`.

## Approaches Considered

- **Approach A (Selected): Local FinBERT `Fact` layer + deterministic `Price` and `Action` layers.**
  FinBERT scores each ticker's point-in-time headlines locally into a corroborated news strength score `q_t`; deterministic formulas compute `p_mkt_t` (strictly from `ar_t` and `r_exc_5d`, zero news text) and `(u_hat, e_hat, e_min)` before passing into `decide_action()`. Runs completely offline from LLM APIs with no `DEEPSEEK_API_KEY`.
- **Approach B (Rejected): Hybrid FinBERT `Fact` + DeepSeek `Price`/`Action`.**
  Saves only one API call per candidate/day while still requiring `DEEPSEEK_API_KEY` and LLM API billing, failing the requirement to run locally instead of DeepSeek.

## Architecture & Component Design

### 1. Local FinBERT Mode (`n8n/fbpa-swing/scripts/fbpa_engine.py` & `backtest.py`)

#### CLI & Validation
- Extend `DEFAULT_FINBERT_MODEL = "ProsusAI/finbert"` and valid modes to `{"fbpa", "no-news", "rules-only", "finbert"}`.
- Add CLI flags to `build_arg_parser()` in `backtest.py`:
  - `--finbert-model` (default `ProsusAI/finbert`)
  - `--finbert-device` (`choices=("auto", "cpu", "cuda", "mps")`, default `"auto"`)
- Update `validate_args()`:
  - Only `"fbpa"` and `"no-news"` require `DEEPSEEK_API_KEY`. `"finbert"` and `"rules-only"` require no `DEEPSEEK_API_KEY`.
  - When `mode == "finbert"`, require `--finbert-model` to be a non-empty string.

#### Lazy Model Loader & Scorer
- Define `FinbertScorer = Callable[[list[str]], list[dict[str, float]]]` returning per-text probability dictionaries `{"positive": float, "negative": float, "neutral": float}` for testing injection and model reuse.
- Implement `resolve_finbert_device(requested_device: str = "auto") -> str` and `load_finbert_scorer(model_name: str, device: str = "auto") -> FinbertScorer` in `fbpa_engine.py`:
  - Lazily import `torch` and `transformers` (`AutoTokenizer`, `AutoModelForSequenceClassification`). If missing, raise `RuntimeError` with clear install instructions (`pip install transformers torch`).
  - Device selection: `"auto"` picks `"cuda"` if `torch.cuda.is_available()`, else `"mps"` if available, else `"cpu"`. Explicit `"cuda"` or `"mps"` unavailable on the host raises `RuntimeError` immediately.
  - Initialize tokenizer/model once per `run_backtest()` call (when `mode == "finbert"` and `finbert_scorer is None`) so the model is never reloaded inside daily/ticker loops and missing-dependency errors fail fast before bar/day iteration rather than silently falling back on every snapshot.
  - Inference normalizes `model.config.id2label` keys (case-insensitive matching for `positive`, `negative`, `neutral`), runs with `truncation=True, max_length=512, padding=True` under `torch.no_grad()` + `softmax`, and evaluates batches safely without mutating global state.

#### Fact, Price & Action Layer Integration
- **News text input:** For each item in `snapshot.news_items`, format `f"{headline} {summary}".strip()` (already bounded and optional-deidentified by `build_causal_snapshot`).
- **`evaluate_fact_layer_finbert(snapshot, scorer) -> NewsAssessment`:**
  - If `snapshot.news_items` is empty (for example, a held position on a day with no 72h headlines), return neutral-leaning `NewsAssessment(q_t=0.52, source_role="no_news", specificity="none", claims=[], rationale="FinBERT: no 72h headlines")`.
  - Otherwise score all item texts with `scorer(texts)`, compute average net sentiment `mean_polarity = mean(pos - neg)` in `[-1.0, 1.0]`, map to `[0.0, 1.0]` via `raw_q = _clip01(0.5 + 0.5 * mean_polarity)`, infer `specificity` heuristically (`"hard_numbers_or_filing"` if headlines contain digits/`%`/`$`, else `"named_parties"`), classify `source_role` (`"syndicated_repeat"` if `snapshot.attention_repeats >= 3` else `"original_reporting"`), and pass through `estimate_corroboration(raw_q, source_role, specificity)`.
- **`evaluate_price_layer_deterministic(snapshot) -> tuple[float, str]`:**
  - Strictly price-only (zero news input): `p_mkt_t = _clip01(0.50 + 1.5 * snapshot.ar_t + 0.8 * snapshot.r_exc_5d)` with concise numeric rationale.
- **`evaluate_action_layer_deterministic(snapshot, news_assessment, p_mkt_t, delta_misprice, config) -> tuple[float, float, float, str]`:**
  - `q_val = news_assessment.q_t if news_assessment is not None else 0.52`
  - `delta = delta_misprice if delta_misprice is not None else (q_val - p_mkt_t)`
  - `one_side_fee_pct = (float(config.fee_bps) / 10_000.0) * 100.0`; use `fee_drag_pct = one_side_fee_pct` when already holding (`snapshot.current_weight > 0.0`, only exit cost remains) vs `2.0 * one_side_fee_pct` for flat entries (e.g., `0.10`% vs `0.20`% at `10` bps)
  - `u_hat = _clip01(0.50 + 0.35 * (q_val - 0.5) + 0.25 * delta)`
  - `e_hat = 1.5 * (q_val - 0.5) + 1.0 * delta - fee_drag_pct`
  - Uncertainty spread: `spread = 0.08 + 0.10 * (1.0 - q_val)` -> `e_min = e_hat - spread`.
  - Pass `(u_hat, e_hat, e_min, snapshot.r_exc_5d, snapshot.current_weight, snapshot.days_held, open_positions, config)` into existing `decide_action()` unchanged so all `PolicyConfig` thresholds and hysteretic exit rules apply uniformly.
- Error handling in `evaluate_snapshot(..., mode="finbert", finbert_scorer=...)`: if scoring raises on an individual snapshot, return safe fallback (`Hold` if holding, `Wait` if flat) with `used_fallback=True`, matching `fbpa`/`no-news`.

### 2. Google Colab Notebook Generator (`n8n/fbpa-swing/scripts/build_colab_notebook.py`)

Mirror `n8n/one-hour-trade/scripts/build_colab_notebook.py` with FBPA-specific parameters and package layout:
- **Bundling:** Bundle `("universe.py", "fbpa_engine.py", "backtest.py")` from `n8n/fbpa-swing/scripts/` using `zlib` level 9 + `base64` with deterministic JSON (`indent=1, ensure_ascii=True`).
- **Package compatibility in Colab:** Unpack bundled modules into `os.path.join(WORK_DIR, "scripts")` along with an empty `scripts/__init__.py` (using `FBPA_DIR_OVERRIDE` or `/content/fbpa_swing` or `./fbpa_swing`) and prepend `WORK_DIR` to `sys.path`. Because `backtest.py` imports `from scripts.fbpa_engine import ...` and `from scripts.universe import ...`, unpacking under `WORK_DIR/scripts/` works verbatim without altering production imports.
- **Notebook cells (`nbformat 4.5`):**
  1. **Intro Markdown:** Overview of FBPA modes (`finbert`, `fbpa`, `no-news`, `rules-only`), GPU runtime note for FinBERT, and SIP vs IEX note.
  2. **Cell 1 (`setup_bundle`):** Installs missing dependencies (`alpaca-py`, `pandas`, `tabulate`, `matplotlib`, plus `transformers` and `torch` when running FinBERT, skipped if `SKIP_PIP_INSTALL` is set) and unpacks `WORK_DIR/scripts/*.py`.
  3. **Cell 2 (`credentials`):** Reads `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, and optional `DEEPSEEK_API_KEY` from `#@param` -> Colab `userdata` -> `os.environ` -> `getpass`.
  4. **Cell 3 (`parameters`):** `#@param` inputs for `universe_preset` (`"spus"`, `"sp500"`, `"custom_tickers"`), `tickers`, `start_date`, `end_date`, `mode` (`["finbert", "fbpa", "no-news", "rules-only"]`, default `"finbert"`), `feed` (`["sip", "iex"]`), `starting_equity`, `horizon`, `max_positions`, `fee_bps`, `compound`, `deidentify`, `finbert_model` (`"ProsusAI/finbert"`), `finbert_device` (`["auto", "cuda", "cpu", "mps"]`), `deepseek_model`, `verbose_logs`; plus `parse_tickers_input()` and `validate_notebook_params()` failing fast before API calls.
  5. **Cell 4 (`run_backtest`):** Validates credentials (`DEEPSEEK_API_KEY` checked only for `fbpa`/`no-news`), resolves universe and `SPY` + stock daily bars (`45`-day warmup), runs `backtest.run_backtest(...)`, exports `fbpa_trades.csv`, and prints `backtest.format_summary(report)`.
  6. **Cell 5 (`charts_export`):** Plots portfolio equity curve vs `SPY Buy-and-Hold`, portfolio drawdown %, and closed-trade net P&L distribution (respecting `HEADLESS_PLOT`), and triggers Colab download for `fbpa_trades.csv`.
- **CLI:** Support `--output` (default `n8n/fbpa-swing/fbpa_swing_backtest_colab.ipynb`), `--scripts-dir`, `--default-start`, `--default-end`, and `--check` (exit non-zero on missing or stale notebook).

## Testing & Documentation Strategy

- **Unit tests (`tests/fbpa_swing/`):**
  - Extend `test_fbpa_engine.py`: FinBERT polarity-to-`q_t` scoring, no-news hold behavior (`q_t=0.45`), negative-news exit (`Sell`), deterministic `Price`/`Action` threshold integration with `decide_action()`, missing `transformers`/`torch` error handling, and `id2label` normalization.
  - Extend `test_backtest.py`: `--mode finbert` CLI validation (passes without `DEEPSEEK_API_KEY`), end-to-end `run_backtest(..., mode="finbert", finbert_scorer=...)` with mocked scorer called once per candidate/day (no `DEEPSEEK_API_KEY`, zero network calls), and scorer initialization fail-fast outside snapshot fallback.
  - Add `test_build_colab_notebook.py`: `--check` staleness guard on checked-in `n8n/fbpa-swing/fbpa_swing_backtest_colab.ipynb`, Cell 1 unpack importing `scripts.fbpa_engine` & `scripts.backtest`, Cell 2 credential resolution, Cell 3/4 param validation (including `finbert` vs `fbpa` key gating), Cell 5 charting with `HEADLESS_PLOT`, and strict no-emoji check.
- **Documentation:** Update [n8n/fbpa-swing/README.md](../../../n8n/fbpa-swing/README.md) with `--mode finbert`, `--finbert-model`, `--finbert-device`, and Colab notebook usage/rebuild instructions.
