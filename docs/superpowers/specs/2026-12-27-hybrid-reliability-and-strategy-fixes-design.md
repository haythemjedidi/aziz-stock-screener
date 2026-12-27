# Hybrid Mode Reliability & Strategy Loss Fixes Design (Approach B)

**Date:** 2026-12-27
**Status:** Approved by user

## 1. Context & Problem Statement

In the Nov 2026 `SPUS` Colab backtest (`2026-11-01` to `2026-11-30`, `Horizon: 5d`, `Max Pos: 5`), `--mode hybrid` outperformed the earlier `finbert` baseline (`-9.35%` vs `-11.10%`; `15.64%` max drawdown vs `20.28%`), but suffered three concrete issues:
1. **73 `Hybrid fallback: Expected JSON object from LLM response.` warnings** across 19 trading days caused by `Qwen/Qwen2.5-3B-Instruct` hitting `max_new_tokens=320` on unconstrained rationales or emitting malformed JSON, plus `[transformers] torch_dtype is deprecated! Use dtype instead!`.
2. **~65-minute Colab T4 runtime**, driven by `1` Price + `K=3` Portfolio Manager (+ up to `4` audit/re-sample) sequential `generate()` calls per symbol with no Colab control over `k_samples`.
3. **Strategy loss concentration (`-$12,258.06` across 4 `-15.17%` stop-outs)** driven by `rank_daily_candidates()` picking sharp selloffs via `abs(r_d - r_spy_d) * rvol` and `TopUp` averaging down into losing positions (`EXPE`, `FCX`).

## 2. Approved Design (Approach B)

### Part 1: Hybrid JSON Reliability & Speed
- **`fbpa_engine.py` (`load_hf_llm_caller`):** Replace `torch_dtype=dtype` with `dtype=dtype` and increase default `max_new_tokens` from `320` to `512`.
- **`fbpa_engine.py` Prompts:** Constrain `_MARKET_STRATEGIST_SYSTEM`, `_TARGETED_AUDIT_SYSTEM`, and `_PORTFOLIO_MANAGER_SYSTEM` to require a single raw JSON object with short `"rationale"` / `"audit_note"` strings (`<= 20 words`) and no markdown fences or extra prose.
- **`fbpa_engine.py` Retry & Partial Tolerance:** Add `_call_json_object()` with one deterministic (`temperature=0.0`) JSON-repair retry on `_parse_json_object` failure, and update `_run_manager_samples()` so valid Portfolio Manager samples are preserved if at least `1` of `K` samples parses cleanly (triggering `Hybrid fallback` only when all `K` samples fail).
- **Colab Speed Controls (`build_colab_notebook.py`):** Expose `k_samples` (default `1` in Colab Cell 3 while preserving `PolicyConfig.k_samples = 3` in Python/CLI) and allow `Qwen/Qwen2.5-1.5B-Instruct` alongside `Qwen/Qwen2.5-3B-Instruct`.

### Part 2: Core Strategy Loss Fixes
- **`backtest.py` (`rank_daily_candidates`):** Score only positive excess return candidates (`r_d > r_spy_d`) using `(r_d - r_spy_d) * rvol`, excluding selloffs (`r_d <= r_spy_d`).
- **`fbpa_engine.py` (`decide_action`):** Block `TopUp` when `r_exc_5d < 0.0` (return `"Hold"` at `current_weight`).
- **`backtest.py` & `evaluate_daily.py`:** Convert `TopUp` to `Hold` whenever an open position is underwater (`close < entry_avg_price`).
- **Stop-Loss Defaults:** Keep `evaluate_daily.py` `DEFAULT_STOP_LOSS_PCT = 15.0` and `backtest.py` CLI default `0.0` unchanged; update Colab Cell 3 default `stop_loss_pct` from `0.0` to `5.0`.

## 3. Verification
- `python3 -W error -m unittest discover -s tests/fbpa_swing -v`
- `python3 n8n/fbpa-swing/scripts/build_colab_notebook.py --check`
- `python3 -W error -m unittest tests.test_workflows -v`
