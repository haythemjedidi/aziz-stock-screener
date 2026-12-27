# Hybrid Reliability & Strategy Loss Fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate `torch_dtype` warnings and JSON fallback errors in `--mode hybrid`, expose Colab speed knobs (`k_samples`, `1.5B` option, safer `5.0%` default stop), and stop the strategy from picking sharp selloffs or averaging down into losers.

**Architecture:** Harden local HuggingFace causal LLM JSON parsing and partial-sample tolerance in `fbpa_engine.py`, switch shared candidate ranking and `TopUp` gating to positive-excess / profitable-position rules across `fbpa_engine.py`, `backtest.py`, and `evaluate_daily.py`, and regenerate the Colab notebook via `build_colab_notebook.py`.

**Tech Stack:** Python 3, `transformers`, `torch`, `pandas`, `unittest`, `nbformat` JSON generator (`build_colab_notebook.py`).

**Spec:** `docs/superpowers/specs/2026-12-27-hybrid-reliability-and-strategy-fixes-design.md`

## Global Constraints

- Zero emojis in any code, tests, docs, or notebook cells (`test_build_colab_notebook.py` enforces ASCII <= 127 in builder/notebook).
- No new third-party dependencies.
- Keep `DEFAULT_DEEPSEEK_MODEL = "deepseek-v4-pro"` and `evaluate_daily.py` `DEFAULT_STOP_LOSS_PCT = 15.0` unchanged.
- Keep `PolicyConfig.k_samples = 3` and `backtest.py --stop-loss-pct 0.0` defaults unchanged in Python/CLI.

## Review Focus

- `load_hf_llm_caller` called with `torch`-compatible `dtype=dtype` (never `torch_dtype`) and `max_new_tokens=512` default.
- Partial `K=3` Portfolio Manager failure: 1 malformed JSON out of 3 must NOT discard the 2 valid evaluations; 3 of 3 failures must still trigger `Hybrid fallback` without crashing.
- `_call_json_object` performs at most ONE retry at `temperature=0.0` so failed DeepSeek/HF calls never loop infinitely.
- `rank_daily_candidates` with all negative excess returns returns `[]` cleanly; `TopUp` on an underwater position downgrades to `Hold` with zero queued pending orders.
- Colab notebook `validate_notebook_params` stays backwards-compatible when called without `k_samples_val` and validates `k_samples >= 1` when supplied.

---

### Task 1: Harden Hybrid LLM JSON Reliability, Token Cap, `dtype` Parameter & Partial-Sample Tolerance

**Files:**
- Modify: `n8n/fbpa-swing/scripts/fbpa_engine.py:48-75,307-388,735-840`
- Test: `tests/fbpa_swing/test_fbpa_engine.py`

**Interfaces:**
- `_call_json_object(caller: LLMCaller, system_prompt: str, payload: str, model: str, temperature: float, api_key: str) -> dict[str, Any]`
- `load_hf_llm_caller(model_name: str = DEFAULT_HF_LLM_MODEL, device: str = "auto", max_new_tokens: int = 512) -> LLMCaller`

- [ ] **Step 1: Write the failing tests in `tests/fbpa_swing/test_fbpa_engine.py`**
  - Assert `load_hf_llm_caller` passes `dtype="float16"` (and NOT `torch_dtype`) and uses `max_new_tokens=512` by default.
  - Assert `evaluate_price_layer` / `_call_json_object` retries once at `temperature=0.0` when first reply is malformed JSON, and raises after second failure.
  - Assert `evaluate_action_layer` / `evaluate_snapshot` keeps valid `ManagerEvaluation` samples if 1 of `K=3` manager calls produces invalid JSON (no fallback), and returns fallback only if all `K` fail.
- [ ] **Step 2: Run targeted tests to verify RED**
  - Run: `python3 -W error -m unittest tests.fbpa_swing.test_fbpa_engine -v`
- [ ] **Step 3: Implement changes in `n8n/fbpa-swing/scripts/fbpa_engine.py`**
  - Tighten `_MARKET_STRATEGIST_SYSTEM`, `_TARGETED_AUDIT_SYSTEM`, `_PORTFOLIO_MANAGER_SYSTEM` (`<= 20 words`, single raw JSON object, no markdown fences or commentary).
  - Change `load_hf_llm_caller` default `max_new_tokens: int = 512` and `dtype=dtype`.
  - Add `_call_json_object` and use it in `evaluate_price_layer`, `evaluate_action_layer`, and `_run_manager_samples`, plus partial-sample tolerance in `_run_manager_samples`.
- [ ] **Step 4: Run tests to verify GREEN**
  - Run: `python3 -W error -m unittest tests.fbpa_swing.test_fbpa_engine -v`
- [ ] **Step 5: Commit Task 1**

### Task 2: Block `TopUp` When Negative Momentum (`r_exc_5d < 0`) or Underwater (`close < entry_avg_price`)

**Files:**
- Modify: `n8n/fbpa-swing/scripts/fbpa_engine.py:943-983`
- Modify: `n8n/fbpa-swing/scripts/backtest.py:1215-1250`
- Modify: `n8n/fbpa-swing/scripts/evaluate_daily.py:1430-1500`
- Test: `tests/fbpa_swing/test_fbpa_engine.py`, `tests/fbpa_swing/test_backtest.py`, `tests/fbpa_swing/test_evaluate_daily.py`

- [ ] **Step 1: Write the failing tests**
  - `test_fbpa_engine.py`: `decide_action` returns `"Hold"` when `r_exc_5d < 0.0` even if `passes_entry` and `target_weight > current_weight`.
  - `test_backtest.py`: underwater held position (`close_px < entry_avg_price`) holds instead of emitting a `TopUp`.
  - `test_evaluate_daily.py`: underwater held position (`close_d < entry_avg_price`) downgrades `TopUp` to `Hold` and queues no pending buy order.
- [ ] **Step 2: Run targeted tests to verify RED**
- [ ] **Step 3: Implement minimal guards in `fbpa_engine.py`, `backtest.py`, `evaluate_daily.py`**
- [ ] **Step 4: Run targeted tests to verify GREEN**
- [ ] **Step 5: Commit Task 2**

### Task 3: Score Positive Excess Return Movers Only in `rank_daily_candidates`

**Files:**
- Modify: `n8n/fbpa-swing/scripts/backtest.py:346-408`
- Test: `tests/fbpa_swing/test_backtest.py`

- [ ] **Step 1: Write the failing test in `tests/fbpa_swing/test_backtest.py`**
  - Verify sharp selloffs (`-15%` with `5x` RVOL) are excluded by `rank_daily_candidates`, while positive excess return candidates (`+3%` vs `SPY +0%`) rank ahead and an all-negative day yields `[]`.
- [ ] **Step 2: Run test to verify RED**
- [ ] **Step 3: Update `rank_daily_candidates` in `n8n/fbpa-swing/scripts/backtest.py`**
  - Skip symbols with `r_d <= r_spy_d`; score `(r_d - r_spy_d) * rvol`.
- [ ] **Step 4: Run test to verify GREEN**
- [ ] **Step 5: Commit Task 3**

### Task 4: Colab Speed Knobs (`k_samples`, `1.5B` Option, `stop_loss_pct=5.0` Default) & Full Verification

**Files:**
- Modify: `n8n/fbpa-swing/scripts/build_colab_notebook.py:240-440`
- Regenerate: `n8n/fbpa-swing/fbpa_swing_backtest_colab.ipynb`
- Test: `tests/fbpa_swing/test_build_colab_notebook.py`

- [ ] **Step 1: Update/add failing tests in `tests/fbpa_swing/test_build_colab_notebook.py`**
  - Expect `stop_loss_pct == 5.0` and `k_samples == 1` defaults in Cell 3, `k_samples` validation (`>= 1`), `Qwen/Qwen2.5-1.5B-Instruct` option present, and `PolicyConfig` receiving `k_samples=int(k_samples)`.
- [ ] **Step 2: Run test to verify RED**
- [ ] **Step 3: Update `build_colab_notebook.py` and regenerate `fbpa_swing_backtest_colab.ipynb`**
- [ ] **Step 4: Run full verification suite**
  - `python3 -W error -m unittest discover -s tests/fbpa_swing -v`
  - `python3 n8n/fbpa-swing/scripts/build_colab_notebook.py --check`
  - `python3 -W error -m unittest tests.test_workflows -v`
- [ ] **Step 5: Commit Task 4**
