# FBPA Hybrid Multi-Model Transformers Mode Design

## Intent & Why
Enable the full decoupled Fact-Belief-Price-Action (FBPA) experience — including Market Strategist pricing, Targeted Audit conflict resolution, and `K=3` Portfolio Manager sampling — inside [fbpa_swing_backtest_colab.ipynb](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/fbpa-swing/fbpa_swing_backtest_colab.ipynb) and [backtest.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/fbpa-swing/scripts/backtest.py) using only local HuggingFace `transformers` + `torch` and existing `matplotlib` charts, with **no `DEEPSEEK_API_KEY`** required.

## Goals, Non-Goals, and Anti-Goals
- **Goals:**
  - Add `--mode hybrid` to [fbpa_engine.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/fbpa-swing/scripts/fbpa_engine.py), [backtest.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/fbpa-swing/scripts/backtest.py), [evaluate_daily.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/fbpa-swing/scripts/evaluate_daily.py), and [build_colab_notebook.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/fbpa-swing/scripts/build_colab_notebook.py) (+ regenerate [fbpa_swing_backtest_colab.ipynb](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/fbpa-swing/fbpa_swing_backtest_colab.ipynb)).
  - **Hybrid Multi-Model Architecture:**
    - **Fact Layer:** Uses local FinBERT encoder(s) via `evaluate_fact_layer_finbert()` with `fact_cache` (fast batch scoring across 72h headlines). Also allow `--finbert-model` to accept either a single HuggingFace model ID (default `ProsusAI/finbert`) or a comma-separated list of 3-class sentiment models (averaging `pos - neg` polarities across models for an optional multi-model Fact ensemble).
    - **Price, Targeted Audit, and `K=3` Action Layers:** Uses a local HuggingFace `AutoModelForCausalLM` instruct model (`--hf-llm-model`, default `Qwen/Qwen2.5-3B-Instruct`, ungated on HuggingFace and ~6 GB VRAM in FP16/BF16, fitting alongside FinBERT on a free 15 GB Colab T4 GPU) via a new `load_hf_llm_caller()` returning an `LLMCaller`-compatible callable.
  - **Zero `DEEPSEEK_API_KEY` Requirement:** `--mode hybrid` never checks or requires `DEEPSEEK_API_KEY`.
  - **Fail-Fast Up Front:** Missing `torch`/`transformers`, invalid model names, or unavailable explicit `--finbert-device`/`--hf-llm-device` (`cuda`/`mps`) raise `RuntimeError`/`ValueError` at startup before running the backtest loop (matching `--mode finbert`).
  - **Per-Snapshot Fallback:** Malformed JSON or runtime generation errors inside `evaluate_snapshot()` fall back safely to `Hold` (if holding) or `Wait` (if flat).
  - **Colab + Matplotlib:** Update Cell 3 parameters (`mode` dropdown includes `"hybrid"`, plus `hf_llm_model` and `hf_llm_device`) and Cell 4 wiring while keeping Cell 5's `matplotlib` equity curve, drawdown, and P&L charts intact.
- **Non-Goals:**
  - Changing `--mode finbert` (stays fast FinBERT Fact + deterministic Price/Action), `--mode fbpa` (DeepSeek), `--mode no-news`, or `--mode rules-only`.
  - Adding `torch`/`transformers` to [n8n.Dockerfile](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/n8n.Dockerfile) or changing [FBPA_Swing.json](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/fbpa-swing/FBPA_Swing.json).
  - Changing the quantitative `decide_action()` gates, `PolicyConfig` defaults, or candidate ranking formula.
- **Anti-Goals:**
  - Never import `torch` or `transformers` at module top-level (keep `fbpa`, `no-news`, and `rules-only` modes free of ML dependencies).
  - Never leak news text into `evaluate_price_layer()` in `hybrid` mode (preserves strict FBPA layer decoupling).
  - No emojis anywhere in code, notebook cells, logs, or docs.

## Constraints
- **VRAM Budget on Free Colab T4 (15 GB):** `ProsusAI/finbert` (~0.4 GB) + `Qwen/Qwen2.5-3B-Instruct` (~6 GB in float16/bfloat16) fits comfortably within 15 GB VRAM when `device="auto"` resolves to `cuda` with `torch_dtype="auto"` (or `float16` fallback).
- **Generation & Prompt Decoding:** Local 3B–7B instruct models vary in how cleanly they emit JSON and honor `temperature=0.0`. `load_hf_llm_caller()` must slice only newly generated tokens (`outputs[0][input_len:]`), use `do_sample=False` when `temperature <= 0.0` and `do_sample=True, temperature=temperature, top_p=0.9` when `temperature > 0.0`, apply `tokenizer.apply_chat_template(..., tokenize=False, add_generation_prompt=True)` when available (with a plain `System / User` fallback), and allow `_parse_json_object()` to recover a top-level `{...}` JSON object if surrounded by minor preamble/markdown.
- **Notebook Freshness:** Regenerating `fbpa_swing_backtest_colab.ipynb` must keep `build_colab_notebook.py --check` passing (`exit 0`) and preserve the user's current `DEFAULT_DEEPSEEK_MODEL = "deepseek-v4-pro"` in [backtest.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/fbpa-swing/scripts/backtest.py) and `deepseek_model = "deepseek-v4-pro"` in [build_colab_notebook.py](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/fbpa-swing/scripts/build_colab_notebook.py).

## Approaches Considered
1. **Option 1 (Chosen): Hybrid Multi-Model (`--mode hybrid`: FinBERT Fact + `AutoModelForCausalLM` Price/Audit/Action)**
   Uses fast encoder(s) for raw 72h headlines and a local instruction-tuned causal LM (`Qwen/Qwen2.5-3B-Instruct` default) for Market Strategist, Targeted Audit, and `K=3` Portfolio Manager via the existing `LLMCaller` interface.
2. **Option 2: Full Generative `transformers` for Fact too (Rejected)**
   Too slow on Colab T4 across thousands of headlines and less consistent than FinBERT for headline polarity scoring.
3. **Option 3: Multi-Encoder Sentiment Ensemble Only (Rejected)**
   Still uses deterministic Price/Action formulas and omits Targeted Audit and `K=3` Portfolio Manager reasoning.

## Architecture & Component Design

### 1. `n8n/fbpa-swing/scripts/fbpa_engine.py`
- **Constants:**
  - `DEFAULT_HF_LLM_MODEL = "Qwen/Qwen2.5-3B-Instruct"`
  - `_VALID_MODES = frozenset({"fbpa", "no-news", "finbert", "hybrid"})`
  - `_VALID_HF_DEVICES = frozenset({"auto", "cpu", "cuda", "mps"})` (replaces/aliases `_VALID_FINBERT_DEVICES` via shared `resolve_hf_device()` keeping `resolve_finbert_device()` exported for backward compatibility).
- **Multi-Model Fact Support in `load_finbert_scorer(model_name, device)`:**
  - Split `model_name` on `,` (stripping whitespace; error if empty or any token empty).
  - If 1 model ID: behaves identically to today.
  - If multiple model IDs: loads each 3-class classifier (`positive`, `negative`, `neutral`), runs each on `texts`, and averages their per-headline probabilities (`positive`, `negative`, `neutral`) so `evaluate_fact_layer_finbert()` averages across the ensemble seamlessly without changing its signature.
- **Local Causal LLM Loader `load_hf_llm_caller(model_name=DEFAULT_HF_LLM_MODEL, device="auto", max_new_tokens=320) -> LLMCaller`:**
  - Validates non-empty `model_name`, imports `torch` and `transformers` (`AutoTokenizer`, `AutoModelForCausalLM`), raises `RuntimeError` if missing, resolves device via `resolve_hf_device(device)`.
  - Loads tokenizer + model (`torch_dtype=torch.float16` on `cuda`/`mps`, `torch.float32` on `cpu` — or `dtype`/`torch_dtype` cleanly), sets `model.eval()`.
  - Returns `caller(system_prompt: str, user_payload: str, model_arg: str, temperature: float, api_key: str) -> str`:
    - Formats chat messages using `tokenizer.apply_chat_template` if `getattr(tokenizer, "chat_template", None)` is truthy, else `f"System: {system_prompt}\n\nUser: {user_payload}\n\nAssistant:"`.
    - Sets `pad_token_id` to `tokenizer.eos_token_id` if unset; runs `model.generate(..., max_new_tokens=max_new_tokens, do_sample=temp > 0.0, temperature=temp if temp > 0.0 else None, top_p=0.9 if temp > 0.0 else None)` inside `torch.no_grad()`.
    - Decodes only generated tokens `outputs[0][input_len:]` with `skip_special_tokens=True`.
- **JSON Extraction Resilience in `_parse_json_object(raw_text)`:**
  - Strip markdown code fences as today; if `json.loads` fails, locate the first `{` and matching/last `}` substring and parse it as a `dict` before raising `ValueError`.
- **Hybrid Execution in `evaluate_snapshot(...)`:**
  - Add optional `hf_llm_caller: LLMCaller | None = None` and `hf_llm_model: str = DEFAULT_HF_LLM_MODEL` parameters (defaulting cleanly so existing callers don't change).
  - When `mode_key == "hybrid"`:
    - Fact layer: runs `evaluate_fact_layer_finbert(snapshot, scorer)` with `_fact_cache_key("hybrid", finbert_model_key, snapshot)` caching.
    - Price & Action layers: pass `llm_caller=active_hf_caller` and `model=hf_llm_model` into `evaluate_price_layer()` and `evaluate_action_layer()` (including Targeted Audit + `K=3` Portfolio Manager sampling).
    - Fallback prefix on exception: `"Hybrid fallback"`.

### 2. `n8n/fbpa-swing/scripts/backtest.py` & `evaluate_daily.py`
- **`backtest.py`:**
  - `_VALID_MODES = frozenset({"fbpa", "no-news", "finbert", "hybrid", "rules-only"})`
  - Add `hf_llm_model: str = DEFAULT_HF_LLM_MODEL`, `hf_llm_device: str = "auto"`, `hf_llm_caller: LLMCaller | None = None` to `run_backtest()`.
  - When `mode_key == "hybrid"`: initialize `active_finbert_scorer` and `active_hf_llm_caller` up front (fail-fast before bar/news loop), and pass both to `evaluate_snapshot()`.
  - CLI flags: `--mode` adds `"hybrid"`; add `--hf-llm-model` (default `DEFAULT_HF_LLM_MODEL`) and `--hf-llm-device` (`auto|cpu|cuda|mps`, default `"auto"`). `validate_args()` does NOT require `DEEPSEEK_API_KEY` for `hybrid` and validates non-empty `hf_llm_model`.
- **`evaluate_daily.py`:**
  - Add `"hybrid"` to `--mode` choices, add `--hf-llm-model` / `--hf-llm-device`, initialize `active_finbert_scorer` + `active_hf_llm_caller` up front when `mode == "hybrid"`, skip `DEEPSEEK_API_KEY` check for `hybrid`, and forward to `evaluate_snapshot()`.

### 3. `n8n/fbpa-swing/scripts/build_colab_notebook.py` & `fbpa_swing_backtest_colab.ipynb`
- Update Cell 3:
  - `mode = "finbert"  #@param ["finbert", "hybrid", "fbpa", "no-news", "rules-only"]` (keeps `"finbert"` as the default for fast CPU/T4 compatibility, with `"hybrid"` selectable in the dropdown and documented in Cell 0 & README).
  - Add `hf_llm_model = "Qwen/Qwen2.5-3B-Instruct"  #@param {{type:"string"}}` and `hf_llm_device = "auto"  #@param ["auto", "cuda", "cpu", "mps"]`.
- Update `validate_notebook_params()` to accept `"hybrid"`, validate `finbert_model`/`finbert_device` and `hf_llm_model`/`hf_llm_device` when `mode == "hybrid"`, and NOT require `DEEPSEEK_API_KEY`.
- Update Cell 4 to pass `hf_llm_model` and `hf_llm_device` to `fbpa_backtest.run_backtest(...)`, leaving Cell 5's `matplotlib` charts intact.
- Regenerate `fbpa_swing_backtest_colab.ipynb` and update [n8n/fbpa-swing/README.md](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/n8n/fbpa-swing/README.md).

## What Is Left to the Builder
- Exact unit test mocks for `AutoModelForCausalLM` / `AutoTokenizer` in `tests/fbpa_swing/test_fbpa_engine.py`, `test_backtest.py`, `test_evaluate_daily.py`, and `test_build_colab_notebook.py`.
- Exact `max_new_tokens` default (`320` or `256`) and `transformers` `dtype` keyword compatibility check (`dtype=` vs `torch_dtype=` depending on `transformers` version).
