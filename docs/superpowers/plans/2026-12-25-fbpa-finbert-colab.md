# FBPA Local FinBERT Mode & Google Colab Notebook Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an offline `--mode finbert` option (local HuggingFace FinBERT news scoring + deterministic Price/Action calibration) to `n8n/fbpa-swing` and add `n8n/fbpa-swing/scripts/build_colab_notebook.py` generating `n8n/fbpa-swing/fbpa_swing_backtest_colab.ipynb` with `--check` verification.

**Architecture:** Extend `n8n/fbpa-swing/scripts/fbpa_engine.py` with a lazy `transformers`/`torch` FinBERT loader and deterministic Price/Action layers feeding the existing `decide_action()` gates. Wire `--mode finbert`, `--finbert-model`, and `--finbert-device` cleanly into `n8n/fbpa-swing/scripts/backtest.py`, then mirror `n8n/one-hour-trade/scripts/build_colab_notebook.py` to bundle `universe.py`, `fbpa_engine.py`, and `backtest.py` into `WORK_DIR/scripts/` inside a 5-cell Colab notebook.

**Tech Stack:** Python 3.12, `unittest`, `pandas`, `alpaca-py`, lazy-loaded `transformers` + `torch` (FinBERT inference), `zlib`/`base64`, `matplotlib` (Colab charts).

**Spec:** [docs/superpowers/specs/2026-12-25-fbpa-finbert-colab-design.md](../specs/2026-12-25-fbpa-finbert-colab-design.md)

## Global Constraints

- Scope limited strictly to `n8n/fbpa-swing/`, `tests/fbpa_swing/`, and FBPA docs; do not modify `n8n/aziz/` or `n8n/one-hour-trade/`.
- Strict zero emojis in any code, tests, generated notebook, or documentation (`AGENTS.md`).
- Keep `transformers` and `torch` out of required top-level imports so `fbpa`, `no-news`, and `rules-only` modes run without them installed.
- Preserve existing behavior and thresholds for `fbpa`, `no-news`, and `rules-only` modes.
- Keep `n8n/fbpa-swing/fbpa_swing_backtest_colab.ipynb` synchronized with `n8n/fbpa-swing/scripts/*.py` and verified via `--check`.

## Review Focus

1. FinBERT `id2label` casing/variants (`POSITIVE`/`Negative`/`neutral`) or non-finite logits must normalize cleanly or reject NaN/inf inputs cleanly.
2. Missing `transformers`/`torch` or unavailable explicit device (`cuda`/`mps`) must fail fast before `run_backtest()` iterates days, whereas empty `snapshot.news_items` must score `q_t = 0.52` cleanly (keeping flat `Wait` and held `Hold`) without failing.
3. Transient per-snapshot FinBERT scoring errors inside `evaluate_snapshot(..., mode="finbert")` must safely fall back to `Hold` (if holding) or `Wait` (if flat) with `used_fallback=True`.
4. `attention_repeats >= 3` and vague headlines without numeric facts must invoke `estimate_corroboration` caps identically to `fbpa`, and transaction fee drag must block marginal FinBERT setups via `decide_action()`.
5. Colab validation (`validate_notebook_params`) must require `DEEPSEEK_API_KEY` only for `fbpa`/`no-news` (never `finbert`/`rules-only`), reject empty custom tickers when `universe_preset == "custom_tickers"`, and handle both empty and non-empty trades in Cell 5 under `HEADLESS_PLOT`.

---

### Task 1: FinBERT Loader, Deterministic Layers & Engine Mode

**Files:**
- Modify: `n8n/fbpa-swing/scripts/fbpa_engine.py`
- Test: `tests/fbpa_swing/test_fbpa_engine.py`

**Interfaces:**
- Consumes: `CausalSnapshot`, `PolicyConfig`, `DecisionCard`, `NewsAssessment`, `estimate_corroboration`, `decide_action` from `n8n/fbpa-swing/scripts/fbpa_engine.py`.
- Produces:
  - `DEFAULT_FINBERT_MODEL = "ProsusAI/finbert"`
  - `FinbertScorer = Callable[[list[str]], list[dict[str, float]]]`
  - `resolve_finbert_device(requested_device: str = "auto") -> str`
  - `load_finbert_scorer(model_name: str = DEFAULT_FINBERT_MODEL, device: str = "auto") -> FinbertScorer`
  - `evaluate_fact_layer_finbert(snapshot: CausalSnapshot, finbert_scorer: FinbertScorer) -> NewsAssessment`
  - `evaluate_price_layer_deterministic(snapshot: CausalSnapshot) -> tuple[float, str]`
  - `evaluate_action_layer_deterministic(snapshot: CausalSnapshot, news_assessment: NewsAssessment | None, p_mkt_t: float, delta_misprice: float | None, config: PolicyConfig) -> tuple[float, float, float, str]`
  - Extended `evaluate_snapshot(..., finbert_scorer: FinbertScorer | None = None)` supporting `mode="finbert"`.

- [ ] **Step 1: Write failing tests in `tests/fbpa_swing/test_fbpa_engine.py`**

Add tests pinning:
- `test_evaluate_snapshot_finbert_positive_catalyst_triggers_buy`: positive FinBERT probabilities (`pos=0.92, neg=0.03, neu=0.05`) on headline with hard numbers (`"Corp beats Q3 EPS by $0.25"`), modest prior runup (`ar_t=0.01, r_exc_5d=0.01`) -> `action == "Buy"`, `used_fallback is False`, `card.q_t > 0.8`.
- `test_evaluate_snapshot_finbert_negative_news_exits_held_position`: negative FinBERT probabilities (`pos=0.05, neg=0.90, neu=0.05`) on a held position -> `action == "Sell"`, `target_weight == 0.0`.
- `test_evaluate_snapshot_finbert_empty_news_uses_neutral_qt_and_holds`: empty `news_items` with flat-to-positive price action -> `finbert_scorer` not called, `q_t == 0.52`, flat returns `"Wait"` and held returns `"Hold"` cleanly.
- `test_evaluate_snapshot_finbert_repeats_and_error_fallback`: `attention_repeats=3` caps `q_t <= 0.65`, and raising inside `finbert_scorer` triggers safe `Hold`/`Wait` fallback (`used_fallback is True`).
- `test_load_finbert_scorer_normalizes_labels_detects_device_and_errors_when_missing`: mocked missing `transformers`/`torch` raises `RuntimeError` with `pip install transformers torch`; mocked HuggingFace tokenizer/model with mixed-case `POSITIVE`/`NEGATIVE`/`NEUTRAL` `id2label` returns normalized float probabilities and selects `"cuda"`/`"cpu"` cleanly.

- [ ] **Step 2: Run targeted tests to verify they fail**

Run: `python3 -W error -m unittest discover -s tests/fbpa_swing -v`
Expected: FAIL (`ImportError` for new FinBERT symbols / `Unsupported mode 'finbert'`).

- [ ] **Step 3: Implement FinBERT support in `n8n/fbpa-swing/scripts/fbpa_engine.py`**

- Add `DEFAULT_FINBERT_MODEL = "ProsusAI/finbert"`, `FinbertScorer`, and include `"finbert"` in `_VALID_MODES` (or keep `evaluate_snapshot` supporting `{"fbpa", "no-news", "finbert"}`).
- Implement `resolve_finbert_device(requested_device: str = "auto") -> str` and `load_finbert_scorer(model_name: str = DEFAULT_FINBERT_MODEL, device: str = "auto") -> FinbertScorer` using lazy `import torch` and `from transformers import AutoModelForSequenceClassification, AutoTokenizer`. Fail fast on invalid/unavailable explicit device or missing packages; normalize `id2label` keys case-insensitively and batch-score with `truncation=True, padding=True, max_length=512` under `torch.no_grad()`.
- Implement `evaluate_fact_layer_finbert`, `evaluate_price_layer_deterministic` (`_clip01(0.50 + 1.5 * snapshot.ar_t + 0.8 * snapshot.r_exc_5d)`), and `evaluate_action_layer_deterministic` (`u_hat`, `e_hat`, `e_min` per spec formulas), and wire `mode_key == "finbert"` into `evaluate_snapshot(..., finbert_scorer=...)`.

- [ ] **Step 4: Run FBPA engine tests to verify they pass**

Run: `python3 -W error -m unittest tests/fbpa_swing/test_fbpa_engine.py -v`
Expected: All tests in `test_fbpa_engine.py` PASS.

---

### Task 2: Backtester CLI Flags, Validation & Runner Integration

**Files:**
- Modify: `n8n/fbpa-swing/scripts/backtest.py`
- Test: `tests/fbpa_swing/test_backtest.py`

**Interfaces:**
- Consumes: `DEFAULT_FINBERT_MODEL`, `FinbertScorer`, `load_finbert_scorer`, `evaluate_snapshot` from `scripts.fbpa_engine`.
- Produces:
  - Updated `build_arg_parser()` supporting `--mode finbert`, `--finbert-model`, `--finbert-device`.
  - Updated `validate_args()` allowing `--mode finbert` without `DEEPSEEK_API_KEY` and validating `--finbert-model`.
  - Updated `run_backtest(..., finbert_model: str = DEFAULT_FINBERT_MODEL, finbert_device: str = "auto", finbert_scorer: FinbertScorer | None = None)`.

- [ ] **Step 1: Write failing tests in `tests/fbpa_swing/test_backtest.py`**

Add tests pinning:
- `test_validate_args_allows_finbert_without_deepseek_key_and_rejects_empty_model`: `--mode finbert` passes `validate_args` with no `DEEPSEEK_API_KEY`, and `--finbert-model ""` raises `ValueError`.
- `test_run_backtest_finbert_end_to_end_and_fail_fast_scorer_init`:
  - End-to-end `run_backtest(..., mode="finbert", finbert_scorer=fake_scorer)` enters `Buy` on Day 1 positive news -> next-day open fill -> settles or exits cleanly with `DEEPSEEK_API_KEY=""` and zero network calls.
  - When `finbert_scorer=None` and `load_finbert_scorer` raises `RuntimeError`, `run_backtest(..., mode="finbert")` propagates `RuntimeError` immediately before iterating trading days (`fallback_count` not incremented silently).

- [ ] **Step 2: Run backtest tests to verify they fail**

Run: `python3 -W error -m unittest tests/fbpa_swing/test_backtest.py -v`
Expected: FAIL (`invalid choice: 'finbert'` / `unexpected keyword argument 'finbert_scorer'`).

- [ ] **Step 3: Update `n8n/fbpa-swing/scripts/backtest.py`**

- Import `DEFAULT_FINBERT_MODEL`, `FinbertScorer`, `load_finbert_scorer` from `scripts.fbpa_engine`.
- Extend `_VALID_MODES` to include `"finbert"`, add `--finbert-model` and `--finbert-device` (`auto`, `cpu`, `cuda`, `mps`) to `build_arg_parser()`, and update `validate_args()`.
- Update `run_backtest()` to initialize `active_finbert_scorer = finbert_scorer or (load_finbert_scorer(finbert_model, finbert_device) if mode_key == "finbert" else None)` once up front before the simulation loop, set `include_news = mode_key in ("fbpa", "finbert")`, and forward `finbert_scorer=active_finbert_scorer` into `evaluate_snapshot(...)`. Forward `args.finbert_model` and `args.finbert_device` in `main()`.

- [ ] **Step 4: Run all FBPA tests to verify they pass**

Run: `python3 -W error -m unittest discover -s tests/fbpa_swing -v`
Expected: All existing + new FBPA engine, universe, and backtest tests PASS.

---

### Task 3: Google Colab Notebook Generator & Freshness Tests

**Files:**
- Create: `n8n/fbpa-swing/scripts/build_colab_notebook.py`
- Create: `n8n/fbpa-swing/fbpa_swing_backtest_colab.ipynb`
- Create: `tests/fbpa_swing/test_build_colab_notebook.py`

**Interfaces:**
- Consumes: `n8n/fbpa-swing/scripts/universe.py`, `fbpa_engine.py`, `backtest.py` bundled verbatim via `zlib` + `base64`.
- Produces: CLI entrypoint `build_colab_notebook.py` (`--output`, `--scripts-dir`, `--default-start`, `--default-end`, `--check`) and generated notebook `n8n/fbpa-swing/fbpa_swing_backtest_colab.ipynb`.

- [ ] **Step 1: Write failing tests in `tests/fbpa_swing/test_build_colab_notebook.py`**

Mirror `tests/one_hour_trade/test_build_colab_notebook.py` and pin FBPA-specific behavior:
- `test_notebook_structure_syntax_and_no_emojis`: `nbformat == 4`, `nbformat_minor == 5`, valid `ast.parse` on all code cells, zero emoji codepoints, zero `n8n-fbpa-swing` stale paths.
- `test_bundle_roundtrip_and_unpack_into_scripts_package`: unpack Cell 1 into `FBPA_DIR_OVERRIDE` with `SKIP_PIP_INSTALL=1`, verify bundled `universe.py`, `fbpa_engine.py`, `backtest.py` match repo files verbatim and `import scripts.backtest` + `import scripts.fbpa_engine` succeed cleanly.
- `test_credentials_cell_prefers_colab_secrets_env_and_optional_deepseek`: verify Cell 2 sets Alpaca credentials and treats `DEEPSEEK_API_KEY` as optional.
- `test_param_validation_finbert_vs_fbpa_and_custom_tickers`: verify Cell 3 `validate_notebook_params` allows `mode="finbert"` and `mode="rules-only"` without `DEEPSEEK_API_KEY`, rejects `mode="fbpa"`/`"no-news"` without `DEEPSEEK_API_KEY`, rejects `universe_preset="custom_tickers"` with empty `tickers`, and rejects invalid date/numeric bounds.
- `test_cell5_charts_zero_and_nonempty_trades_headless`: verify Cell 5 handles empty `report["trades"]` and non-empty `report["trades"]` + `benchmarks` under `HEADLESS_PLOT=1`.
- `test_checked_in_notebook_is_up_to_date_and_detects_drift`: verify `main(["--check"]) == 0` against checked-in `fbpa_swing_backtest_colab.ipynb` and non-zero on stale/modified script dir.

- [ ] **Step 2: Run new notebook test file to verify it fails**

Run: `python3 -W error -m unittest tests/fbpa_swing/test_build_colab_notebook.py -v`
Expected: FAIL (`FileNotFoundError` for `build_colab_notebook.py`).

- [ ] **Step 3: Implement `n8n/fbpa-swing/scripts/build_colab_notebook.py` and generate `.ipynb`**

Implement verbatim bundling (`universe.py`, `fbpa_engine.py`, `backtest.py`), 5 Colab cells per spec (`setup_bundle` unpacking into `WORK_DIR/scripts/`, `credentials`, `parameters` defaulting `mode = "finbert"`, `run_backtest`, `charts_export`), and CLI (`--output`, `--scripts-dir`, `--default-start`, `--default-end`, `--check`).
Run `python3 n8n/fbpa-swing/scripts/build_colab_notebook.py` to generate `n8n/fbpa-swing/fbpa_swing_backtest_colab.ipynb`.

- [ ] **Step 4: Run notebook tests and `--check`**

Run: `python3 n8n/fbpa-swing/scripts/build_colab_notebook.py --check && python3 -W error -m unittest tests/fbpa_swing/test_build_colab_notebook.py -v`
Expected: `--check` exits 0 and all notebook tests PASS.

---

### Task 4: Documentation & Full Regression Verification

**Files:**
- Modify: `n8n/fbpa-swing/README.md`
- Modify: `n8n/README.md`

- [ ] **Step 1: Update `n8n/fbpa-swing/README.md` and `n8n/README.md`**

- Document `--mode finbert`, `--finbert-model`, `--finbert-device` (including note that `transformers` + `torch` are only needed for FinBERT mode), CLI examples, and Google Colab notebook usage/rebuild (`build_colab_notebook.py` + `--check`).
- Mention `fbpa_swing_backtest_colab.ipynb` in `n8n/README.md`.

- [ ] **Step 2: Verify full test suite, notebook freshness, and CLI help**

Run:
```bash
python3 n8n/fbpa-swing/scripts/build_colab_notebook.py --check && \
python3 n8n/fbpa-swing/scripts/backtest.py --help >/dev/null && \
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost python3 -m unittest discover -s tests -v && \
python3 -W error -m unittest discover -s tests/fbpa_swing -v
```
Expected: All unit tests pass, zero warnings/errors in `tests/fbpa_swing`, `--check` exits `0`.
