# FBPA Hybrid Multi-Model Transformers Mode Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `--mode hybrid` (local FinBERT Fact encoder(s) + local HuggingFace `AutoModelForCausalLM` instruct LLM for Market Strategist, Targeted Audit, and `K=3` Portfolio Manager) across `fbpa_engine.py`, `backtest.py`, `evaluate_daily.py`, and the Colab notebook (`build_colab_notebook.py` + `fbpa_swing_backtest_colab.ipynb`) with zero `DEEPSEEK_API_KEY` required.

**Architecture:** Extend `fbpa_engine.py` with comma-separated multi-model FinBERT probability averaging, `load_hf_llm_caller()` implementing the existing `LLMCaller` signature, resilient `{...}` JSON extraction in `_parse_json_object()`, and `hybrid` dispatch inside `evaluate_snapshot()`. Wire `--mode hybrid`, `--hf-llm-model`, and `--hf-llm-device` into `backtest.py`, `evaluate_daily.py`, and Colab Cells 3/4 while keeping `"finbert"` as the Colab default and Cell 5's `matplotlib` charts intact.

**Tech Stack:** Python 3.12 stdlib, `transformers`, `torch` (lazy-imported only in `finbert`/`hybrid`), `unittest`.

**Spec:** [2026-12-27-fbpa-hybrid-transformers-mode-design.md](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/docs/superpowers/specs/2026-12-27-fbpa-hybrid-transformers-mode-design.md)

## Global Constraints

- **No Emojis:** Zero emojis anywhere in Python code, notebook JSON, tests, or documentation.
- **Lazy ML Imports:** Never import `torch` or `transformers` at module top-level; `fbpa`, `no-news`, and `rules-only` must run without them installed.
- **Zero DeepSeek Key for Hybrid:** `--mode hybrid` must never require or read `DEEPSEEK_API_KEY`.
- **Fail-Fast Init, Safe Per-Snapshot Fallback:** Missing `torch`/`transformers`, invalid model strings, or unavailable explicit `--finbert-device`/`--hf-llm-device` (`cuda`/`mps`) raise `RuntimeError`/`ValueError` up front; malformed model output or runtime generation errors inside `evaluate_snapshot()` fall back safely to `Hold` or `Wait` with `"Hybrid fallback"` prefix.
- **Preserve Existing Uncommitted User Edits:** Keep `DEFAULT_DEEPSEEK_MODEL = "deepseek-v4-pro"` in `backtest.py` and `deepseek_model = "deepseek-v4-pro"` in `build_colab_notebook.py` intact.
- **Colab Default & Freshness:** Colab Cell 3 keeps `mode = "finbert"` as the default (dropdown `["finbert", "hybrid", "fbpa", "no-news", "rules-only"]`), and `python3 n8n/fbpa-swing/scripts/build_colab_notebook.py --check` must exit `0`.

## Review Focus

1. **Multi-model FinBERT comma-list validation & probability averaging (Task 1):** Empty comma segments (e.g. `"ProsusAI/finbert,"`) must raise `ValueError` up front, and multiple models must average `positive`, `negative`, and `neutral` probabilities per headline cleanly.
2. **Causal LM prompt formatting, token slicing, and greedy vs sampling temperature (Task 1):** `load_hf_llm_caller()` must slice only newly generated tokens (`outputs[0][input_len:]`), avoid passing `temperature`/`top_p` when `do_sample=False` (`temperature <= 0.0`, which raises or warns in `transformers`), and handle tokenizers without `chat_template`.
3. **JSON extraction with surrounding prose (Task 1):** Local 3B instruct models often wrap JSON in short preamble/postscript text outside fences; `_parse_json_object()` must extract the balanced top-level `{...}` JSON object without breaking strict rejection of non-dict JSON (`[]` or malformed text).
4. **Decoupled news masking in `hybrid` mode (Task 1 & Task 2):** `evaluate_price_layer()` in `hybrid` mode must receive only price/volume/AR data (never news headlines), while `evaluate_fact_layer_finbert()` uses `fact_cache` under `"hybrid"` mode key.
5. **Colab validation without `DEEPSEEK_API_KEY` (Task 3):** Selecting `mode = "hybrid"` in Colab Cell 3/4 with empty `deepseek_api_key` must pass `validate_notebook_params()` and forward `hf_llm_model` and `hf_llm_device` to `run_backtest()`.

---

### Task 1: Hybrid Multi-Model Engine (`scripts/fbpa_engine.py`)

**Files:**
- Modify: `n8n/fbpa-swing/scripts/fbpa_engine.py`
- Test: `tests/fbpa_swing/test_fbpa_engine.py`

**Interfaces:**
- Consumes: Python stdlib + lazy `torch` / `transformers` (`AutoTokenizer`, `AutoModelForSequenceClassification`, `AutoModelForCausalLM`).
- Produces:
  - `DEFAULT_HF_LLM_MODEL = "Qwen/Qwen2.5-3B-Instruct"`
  - `_VALID_MODES = frozenset({"fbpa", "no-news", "finbert", "hybrid"})`
  - `resolve_hf_device(requested_device: str = "auto") -> str` (with `resolve_finbert_device` preserved as alias/wrapper)
  - `load_finbert_scorer(model_name: str = DEFAULT_FINBERT_MODEL, device: str = "auto") -> FinbertScorer` (supports single or comma-separated 3-class models)
  - `load_hf_llm_caller(model_name: str = DEFAULT_HF_LLM_MODEL, device: str = "auto", max_new_tokens: int = 320) -> LLMCaller`
  - `evaluate_snapshot(..., hf_llm_caller: LLMCaller | None = None, hf_llm_model: str = DEFAULT_HF_LLM_MODEL)`

- [ ] **Step 1: Write failing tests in `tests/fbpa_swing/test_fbpa_engine.py`**

Add tests covering:
- `load_finbert_scorer` comma-separated multi-model probability averaging and empty-segment `ValueError` rejection (Review Focus #1).
- `load_hf_llm_caller` missing-package `RuntimeError`, unavailable device `RuntimeError`, `chat_template` vs fallback formatting, `temperature=0.0` (`do_sample=False`) vs `temperature=0.3` (`do_sample=True`), and slicing `outputs[0][input_len:]` (Review Focus #2).
- `_parse_json_object` extracting `{...}` from surrounding prose while rejecting non-dict JSON (Review Focus #3).
- `evaluate_snapshot(..., mode="hybrid")` running `evaluate_fact_layer_finbert` (with `fact_cache`), then `evaluate_price_layer` (news-free) and `evaluate_action_layer` (`K=3` + Targeted Audit) via `hf_llm_caller`, and falling back with `"Hybrid fallback"` on error (Review Focus #4).

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -W error -m unittest tests.fbpa_swing.test_fbpa_engine -v`
Expected: FAIL (`ImportError` / `ValueError: Unsupported mode 'hybrid'`)

- [ ] **Step 3: Implement hybrid support in `n8n/fbpa-swing/scripts/fbpa_engine.py`**

Implement `DEFAULT_HF_LLM_MODEL`, `_VALID_MODES` update, `resolve_hf_device`, comma-separated model loading/averaging in `load_finbert_scorer`, `load_hf_llm_caller`, resilient `{...}` extraction in `_parse_json_object`, and `mode == "hybrid"` branch in `evaluate_snapshot()`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -W error -m unittest tests.fbpa_swing.test_fbpa_engine -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add n8n/fbpa-swing/scripts/fbpa_engine.py tests/fbpa_swing/test_fbpa_engine.py
git commit -m "feat(fbpa): add hybrid multi-model transformers mode to fbpa_engine"
```

---

### Task 2: Backtester & Daily Evaluator Wiring (`scripts/backtest.py`, `scripts/evaluate_daily.py`)

**Files:**
- Modify: `n8n/fbpa-swing/scripts/backtest.py`
- Modify: `n8n/fbpa-swing/scripts/evaluate_daily.py`
- Test: `tests/fbpa_swing/test_backtest.py`, `tests/fbpa_swing/test_evaluate_daily.py`

**Interfaces:**
- Consumes: `scripts.fbpa_engine` (`DEFAULT_HF_LLM_MODEL`, `load_finbert_scorer`, `load_hf_llm_caller`, `evaluate_snapshot`).
- Produces:
  - `backtest.py`: `--mode hybrid`, `--hf-llm-model`, `--hf-llm-device`, `run_backtest(..., hf_llm_model=..., hf_llm_device=..., hf_llm_caller=...)`.
  - `evaluate_daily.py`: `--mode hybrid`, `--hf-llm-model`, `--hf-llm-device`, `run_daily_evaluation(..., hf_llm_model=..., hf_llm_device=..., hf_llm_caller=...)`.

- [ ] **Step 1: Write failing tests in `tests/fbpa_swing/test_backtest.py` and `tests/fbpa_swing/test_evaluate_daily.py`**

Add tests verifying:
- `backtest.py`: `--mode hybrid` does not require `DEEPSEEK_API_KEY`, rejects empty `--hf-llm-model`, initializes `finbert_scorer` + `hf_llm_caller` up front (fail-fast), and runs end-to-end without calling `call_deepseek_json`.
- `evaluate_daily.py`: `--mode hybrid` does not require `DEEPSEEK_API_KEY`, forwards `--hf-llm-model` / `--hf-llm-device`, and evaluates candidates cleanly without calling `call_deepseek_json`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -W error -m unittest tests.fbpa_swing.test_backtest tests.fbpa_swing.test_evaluate_daily -v`
Expected: FAIL

- [ ] **Step 3: Implement `--mode hybrid`, `--hf-llm-model`, and `--hf-llm-device` in `backtest.py` and `evaluate_daily.py`**

Wire CLI args, `validate_args` / `_validate_policy_params`, fail-fast initialization of `active_finbert_scorer` and `active_hf_llm_caller` when `mode_key == "hybrid"`, and `evaluate_snapshot` forwarding. Preserve `DEFAULT_DEEPSEEK_MODEL = "deepseek-v4-pro"`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -W error -m unittest tests.fbpa_swing.test_backtest tests.fbpa_swing.test_evaluate_daily -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add n8n/fbpa-swing/scripts/backtest.py n8n/fbpa-swing/scripts/evaluate_daily.py tests/fbpa_swing/test_backtest.py tests/fbpa_swing/test_evaluate_daily.py
git commit -m "feat(fbpa): wire hybrid transformers mode into backtest and evaluate_daily"
```

---

### Task 3: Colab Notebook Generator, Notebook Regeneration & Docs (`scripts/build_colab_notebook.py`, `fbpa_swing_backtest_colab.ipynb`, `README.md`)

**Files:**
- Modify: `n8n/fbpa-swing/scripts/build_colab_notebook.py`
- Regenerate: `n8n/fbpa-swing/fbpa_swing_backtest_colab.ipynb`
- Modify: `n8n/fbpa-swing/README.md`
- Test: `tests/fbpa_swing/test_build_colab_notebook.py`

**Interfaces:**
- Consumes: `universe.py`, `fbpa_engine.py`, `backtest.py` bundled into Cell 1; `DEFAULT_HF_LLM_MODEL`.
- Produces:
  - Updated Cell 3 (`mode = "finbert"  #@param ["finbert", "hybrid", "fbpa", "no-news", "rules-only"]`, `hf_llm_model = "Qwen/Qwen2.5-3B-Instruct"`, `hf_llm_device = "auto"`), Cell 4 `run_backtest(...)` forwarding, regenerated `fbpa_swing_backtest_colab.ipynb` (`--check` exits `0`), and updated `README.md` docs (including `deepseek-v4-pro` accuracy and `--mode hybrid` examples).

- [ ] **Step 1: Write failing tests in `tests/fbpa_swing/test_build_colab_notebook.py`**

Add tests verifying:
- Cell 3 keeps `mode == "finbert"` default, includes `"hybrid"` in `_VALID_MODES` and dropdown, defines `hf_llm_model` and `hf_llm_device`, and `validate_notebook_params` accepts `"hybrid"` without `DEEPSEEK_API_KEY` while validating `finbert_model`/`hf_llm_model`/`hf_llm_device` (Review Focus #5).
- Cell 4 forwards `hf_llm_model` and `hf_llm_device` to `fbpa_backtest.run_backtest`.

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -W error -m unittest tests.fbpa_swing.test_build_colab_notebook -v`
Expected: FAIL

- [ ] **Step 3: Update `build_colab_notebook.py`, regenerate `fbpa_swing_backtest_colab.ipynb`, and update `n8n/fbpa-swing/README.md`**

Update Cell 0 markdown, Cell 3 params & validator, and Cell 4 `run_backtest` call (preserving `deepseek_model = "deepseek-v4-pro"` and Cell 5 `matplotlib` charts), run `python3 n8n/fbpa-swing/scripts/build_colab_notebook.py`, and document `--mode hybrid`, multi-model `--finbert-model`, `--hf-llm-model`, and `--hf-llm-device` in `n8n/fbpa-swing/README.md`.

- [ ] **Step 4: Run full verification**

Run:
- `python3 -W error -m unittest discover -s tests/fbpa_swing -v`
- `python3 n8n/fbpa-swing/scripts/build_colab_notebook.py --check`
- `python3 -W error -m unittest tests.test_workflows -v`
Expected: All tests PASS and `--check` exits `0`.

- [ ] **Step 5: Commit**

```bash
git add n8n/fbpa-swing/scripts/build_colab_notebook.py n8n/fbpa-swing/fbpa_swing_backtest_colab.ipynb n8n/fbpa-swing/README.md tests/fbpa_swing/test_build_colab_notebook.py
git commit -m "feat(fbpa): add hybrid transformers mode to Colab notebook and docs"
```
