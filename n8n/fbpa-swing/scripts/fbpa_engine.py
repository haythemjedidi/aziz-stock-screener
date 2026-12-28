"""Causal snapshots, FBPA multi-layer engine (DeepSeek or local FinBERT), and hysteretic policy."""

from __future__ import annotations

import json
import math
import re
import statistics
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable
from zoneinfo import ZoneInfo

import pandas as pd

try:
    from scripts.universe import is_crypto_symbol
except ImportError:
    from universe import is_crypto_symbol

DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"
DEFAULT_FINBERT_MODEL = "ProsusAI/finbert"
DEFAULT_HF_LLM_MODEL = "Qwen/Qwen2.5-3B-Instruct"
ET_TZ = ZoneInfo("America/New_York")

_TRAILING_BARS = 20
_NEWS_LOOKBACK_DAYS = 3
_DEDUP_JACCARD_THRESHOLD = 0.75
_DEDUP_PREFIX_TOKENS = 6
_CONFLICT_Q_MIN = 0.65
_CONFLICT_DELTA_MAX = -0.15
_WEIGHT_EPS = 1e-6
_ENTITY_PLACEHOLDER = "[ENTITY_0]"
_VALID_MODES = frozenset({"fbpa", "no-news", "finbert", "hybrid"})
_VALID_HF_DEVICES = frozenset({"auto", "cpu", "cuda", "mps"})
_VALID_FINBERT_DEVICES = _VALID_HF_DEVICES
_FINBERT_LABELS = frozenset({"positive", "negative", "neutral"})
_FINBERT_PROB_EPS = 1e-6

LLMCaller = Callable[[str, str, str, float, str], str]
FinbertScorer = Callable[[list[str]], list[dict[str, float]]]

_NEWS_ANALYST_SYSTEM = (
    "You are the News Analyst in a decoupled Fact-Belief-Price-Action (FBPA) trading pipeline. "
    "Assess only the provided timestamped news claims without assuming price moves. "
    "Return strictly a JSON object with keys: "
    '"q_t" (number in [0, 1] estimating corroborated factual strength), '
    '"source_role" (one of "official_release", "original_reporting", "syndicated_repeat", "rumor_or_speculation"), '
    '"specificity" (one of "hard_numbers_or_filing", "named_parties", "vague_rumor"), '
    '"claims" (list of short atomic claim strings), and '
    '"rationale" (concise string).'
)

_MARKET_STRATEGIST_SYSTEM = (
    "You are the Market Strategist in a decoupled Fact-Belief-Price-Action (FBPA) trading pipeline. "
    "Estimate how strongly bullish expectations already appear priced in using only price, volume, "
    "and abnormal return data (no news text is supplied). "
    "Output ONLY a single-line raw JSON object (no markdown fences or commentary) with keys: "
    '"p_mkt" (number in [0, 1] estimating market-implied pricing of upside) and '
    '"rationale" (string, max 20 words).'
)

_TARGETED_AUDIT_SYSTEM = (
    "You are the Targeted Audit step in a Fact-Belief-Price-Action (FBPA) trading pipeline. "
    "Perform one focused consistency check on the supplied cross-layer evidence, identifying "
    "whether news strength conflicts with market pricing, rumored claims, or prior thesis. "
    "Output ONLY a single-line raw JSON object (no markdown fences or commentary) with key "
    '"audit_note" (string, max 20 words).'
)

_PORTFOLIO_MANAGER_SYSTEM = (
    "You are the Portfolio Manager in a decoupled Fact-Belief-Price-Action (FBPA) trading pipeline. "
    "Evaluate remaining-horizon upside probability and expected net return percentage after fees "
    "from the structured layer outputs and prior decision card. "
    "Output ONLY a single-line raw JSON object (no markdown fences or commentary) with keys: "
    '"u" (number in [0, 1] for remaining-horizon upside probability), '
    '"e_pct" (number for expected net return in percent, e.g. 0.45 means +0.45%), '
    '"needs_audit" (boolean indicating whether a targeted conflict check is needed), and '
    '"rationale" (string, max 20 words).'
)


@dataclass
class PolicyConfig:
    """Thresholds and sampling parameters for the FBPA swing trading policy."""

    horizon: int = 5
    max_positions: int = 5
    fee_bps: float = 10.0
    k_samples: int = 3
    temperature: float = 0.3
    delta_0: float = 0.005
    lambda_mom: float = 0.12
    entry_u_min: float = 0.52
    entry_e_min: float = 0.15
    entry_worst_min: float = 0.18
    high_u_min: float = 0.57
    exit_u_max: float = 0.45
    exit_e_max: float = -0.10


@dataclass
class DecisionCard:
    """Versioned daily decision state carried across a position's holding period."""

    symbol: str
    as_of_date: date
    entry_date: date | None
    days_held: int
    q_t: float | None
    p_mkt_t: float | None
    delta_misprice: float | None
    u_tilde: float | None
    e_hat: float | None
    target_weight: float
    action: str
    rationale: str


@dataclass
class CausalSnapshot:
    """Point-in-time snapshot strictly bounded to day D 16:00 ET."""

    symbol: str
    as_of_date: date
    price_rows: list[dict[str, Any]]
    ar_t: float
    r_exc_5d: float
    news_items: list[dict[str, Any]]
    attention_repeats: int
    prior_card: DecisionCard | None
    current_weight: float
    days_held: int


@dataclass
class NewsAssessment:
    """Structured output of the decoupled Fact layer."""

    q_t: float
    source_role: str
    specificity: str
    claims: list[str]
    rationale: str


@dataclass
class ManagerEvaluation:
    """Single sampled evaluation from the Portfolio Manager."""

    u: float
    e_pct: float
    needs_audit: bool
    rationale: str


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _require_finite(value: Any, name: str) -> float:
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"Field '{name}' must be a finite number.")
    return num


def _validate_finbert_prob(value: Any, name: str) -> float:
    num = _require_finite(value, name)
    if num < -_FINBERT_PROB_EPS or num > 1.0 + _FINBERT_PROB_EPS:
        raise ValueError(f"Field '{name}' must be in [0, 1], got {num}.")
    return _clip01(num)


def _mps_available(torch_mod: Any) -> bool:
    backends = getattr(torch_mod, "backends", None)
    mps = getattr(backends, "mps", None) if backends is not None else None
    is_available = getattr(mps, "is_available", None) if mps is not None else None
    return bool(is_available()) if callable(is_available) else False


def resolve_hf_device(requested_device: str = "auto") -> str:
    """Resolve 'auto', 'cpu', 'cuda', or 'mps' to an available torch device."""
    requested = requested_device.strip().lower() if isinstance(requested_device, str) else ""
    if requested not in _VALID_HF_DEVICES:
        raise ValueError(
            f"Unsupported HuggingFace device '{requested_device}'. "
            "Expected one of 'auto', 'cpu', 'cuda', or 'mps'."
        )
    if requested == "cpu":
        return "cpu"

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Local HuggingFace mode requires 'transformers' and 'torch'. "
            "Install them with: pip install transformers torch"
        ) from exc

    cuda_ok = bool(torch.cuda.is_available())
    mps_ok = _mps_available(torch)
    if requested == "auto":
        if cuda_ok:
            return "cuda"
        if mps_ok:
            return "mps"
        return "cpu"
    if requested == "cuda" and not cuda_ok:
        raise RuntimeError("Requested HuggingFace device 'cuda' is not available.")
    if requested == "mps" and not mps_ok:
        raise RuntimeError("Requested HuggingFace device 'mps' is not available.")
    return requested


def resolve_finbert_device(requested_device: str = "auto") -> str:
    """Resolve 'auto', 'cpu', 'cuda', or 'mps' for local FinBERT inference."""
    return resolve_hf_device(requested_device)


def _parse_finbert_model_names(model_name: str) -> list[str]:
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("FinBERT model_name must be a non-empty string.")
    parts = [part.strip() for part in model_name.split(",")]
    if any(not part for part in parts):
        raise ValueError(
            "FinBERT model_name cannot contain empty comma-separated entries."
        )
    return parts


def load_finbert_scorer(
    model_name: str = DEFAULT_FINBERT_MODEL,
    device: str = "auto",
) -> FinbertScorer:
    """Lazily load one or more HuggingFace 3-class sentiment models into a batched scorer."""
    model_names = _parse_finbert_model_names(model_name)

    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Local FinBERT mode requires 'transformers' and 'torch'. "
            "Install them with: pip install transformers torch"
        ) from exc

    resolved_device = resolve_hf_device(device)
    loaded_models: list[tuple[Any, Any, int, int, int]] = []
    for clean_name in model_names:
        tokenizer = AutoTokenizer.from_pretrained(clean_name)
        model = AutoModelForSequenceClassification.from_pretrained(clean_name)
        model.to(resolved_device)
        model.eval()

        raw_id2label = getattr(getattr(model, "config", None), "id2label", None)
        if not isinstance(raw_id2label, dict) or not raw_id2label:
            raise RuntimeError(f"FinBERT model '{clean_name}' does not define config.id2label.")

        label_to_idx: dict[str, int] = {}
        for raw_idx, raw_label in raw_id2label.items():
            label_key = str(raw_label).strip().lower()
            if label_key in _FINBERT_LABELS:
                label_to_idx[label_key] = int(raw_idx)

        missing = _FINBERT_LABELS - set(label_to_idx)
        if missing:
            raise RuntimeError(
                f"FinBERT model '{clean_name}' is missing required labels: {sorted(missing)}."
            )

        loaded_models.append(
            (
                tokenizer,
                model,
                label_to_idx["positive"],
                label_to_idx["negative"],
                label_to_idx["neutral"],
            )
        )

    def _score(texts: list[str]) -> list[dict[str, float]]:
        if not texts:
            return []
        totals = [
            {"positive": 0.0, "negative": 0.0, "neutral": 0.0}
            for _ in texts
        ]
        n_models = float(len(loaded_models))
        for tokenizer, model, pos_idx, neg_idx, neu_idx in loaded_models:
            encoded = tokenizer(
                texts,
                truncation=True,
                padding=True,
                max_length=512,
                return_tensors="pt",
            )
            inputs = {key: value.to(resolved_device) for key, value in encoded.items()}
            with torch.no_grad():
                outputs = model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)
                rows = probs.detach().cpu().tolist()
            for idx, row in enumerate(rows):
                totals[idx]["positive"] += float(row[pos_idx]) / n_models
                totals[idx]["negative"] += float(row[neg_idx]) / n_models
                totals[idx]["neutral"] += float(row[neu_idx]) / n_models
        return totals

    return _score


def load_hf_llm_caller(
    model_name: str = DEFAULT_HF_LLM_MODEL,
    device: str = "auto",
    max_new_tokens: int = 512,
) -> LLMCaller:
    """Lazily load a HuggingFace causal instruct LM and return an LLMCaller."""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("HuggingFace LLM model_name must be a non-empty string.")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1.")
    clean_name = model_name.strip()

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Local HuggingFace LLM mode requires 'transformers' and 'torch'. "
            "Install them with: pip install transformers torch"
        ) from exc

    resolved_device = resolve_hf_device(device)
    dtype = torch.float16 if resolved_device in ("cuda", "mps") else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(clean_name)
    model = AutoModelForCausalLM.from_pretrained(clean_name, dtype=dtype)
    model.to(resolved_device)
    model.eval()

    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)

    def _caller(
        system_prompt: str,
        user_payload: str,
        model_arg: str,
        temperature: float,
        api_key: str,
    ) -> str:
        del model_arg, api_key
        if getattr(tokenizer, "chat_template", None):
            prompt = tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_payload},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt = f"System: {system_prompt}\n\nUser: {user_payload}\n\nAssistant:"

        encoded = tokenizer(prompt, return_tensors="pt")
        inputs = {key: value.to(resolved_device) for key, value in encoded.items()}
        input_len = int(encoded["input_ids"].shape[-1])
        temp = float(temperature)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": temp > 0.0,
        }
        if pad_id is not None:
            gen_kwargs["pad_token_id"] = pad_id
        if temp > 0.0:
            gen_kwargs["temperature"] = temp
            gen_kwargs["top_p"] = 0.9

        with torch.no_grad():
            outputs = model.generate(**inputs, **gen_kwargs)
        generated_tokens = outputs[0][input_len:]
        return str(tokenizer.decode(generated_tokens, skip_special_tokens=True))

    return _caller


def _to_date(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def _to_et_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    elif isinstance(value, datetime):
        dt = value
    else:
        return None

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(ET_TZ)


def _normalize_bars(bars: pd.DataFrame, as_of_date: date) -> pd.DataFrame:
    if bars is None or bars.empty:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
    df = bars.copy()
    df["date"] = df["date"].map(_to_date)
    df = df[df["date"] <= as_of_date]
    if df.empty:
        return df
    return df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)


def _compute_return_metrics(
    stock_df: pd.DataFrame,
    spy_df: pd.DataFrame,
    as_of_date: date,
    prior_card: DecisionCard | None,
    current_weight: float,
) -> tuple[float, float]:
    if stock_df.empty or spy_df.empty:
        return 0.0, 0.0

    left = stock_df[["date", "close"]].rename(columns={"close": "close_stock"}).copy()
    right = spy_df[["date", "close"]].rename(columns={"close": "close_spy"}).copy()
    left["_dt"] = pd.to_datetime(left["date"])
    right["_dt"] = pd.to_datetime(right["date"])
    left = left.sort_values("_dt").reset_index(drop=True)
    right = right[["_dt", "close_spy"]].sort_values("_dt").reset_index(drop=True)

    merged = (
        pd.merge_asof(left, right, on="_dt", direction="backward")
        .dropna(subset=["close_spy"])
        .drop(columns=["_dt"])
        .reset_index(drop=True)
    )

    if len(merged) < 2:
        return 0.0, 0.0

    lookback = min(5, len(merged) - 1)
    s_base = float(merged["close_stock"].iloc[-1 - lookback])
    b_base = float(merged["close_spy"].iloc[-1 - lookback])
    s_last = float(merged["close_stock"].iloc[-1])
    b_last = float(merged["close_spy"].iloc[-1])
    r_exc_5d = 0.0
    if s_base > 0.0 and b_base > 0.0:
        r_exc_5d = (s_last / s_base - 1.0) - (b_last / b_base - 1.0)

    ar_t = 0.0
    if current_weight > 0.0 and prior_card is not None and prior_card.entry_date is not None:
        entry_date = prior_card.entry_date
        r_stock = merged["close_stock"].astype(float).pct_change()
        r_spy = merged["close_spy"].astype(float).pct_change()
        mask = (merged["date"] > entry_date) & (merged["date"] <= as_of_date)
        exc = (r_stock - r_spy)[mask].dropna()
        if not exc.empty:
            ar_t = float(exc.sum())

    return ar_t, r_exc_5d


def _headline_tokens(headline: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", headline.lower())


def _is_duplicate_headline(tokens: list[str], seen_tokens: list[list[str]]) -> bool:
    if not tokens:
        return False
    token_set = set(tokens)
    for prev in seen_tokens:
        if tokens == prev:
            return True
        if (
            len(tokens) >= _DEDUP_PREFIX_TOKENS
            and len(prev) >= _DEDUP_PREFIX_TOKENS
            and tokens[:_DEDUP_PREFIX_TOKENS] == prev[:_DEDUP_PREFIX_TOKENS]
        ):
            return True
        prev_set = set(prev)
        union = token_set | prev_set
        if union and (len(token_set & prev_set) / len(union)) >= _DEDUP_JACCARD_THRESHOLD:
            return True
    return False


def _mask_symbol(text: str, symbol: str) -> str:
    if not text or not symbol:
        return text
    if is_crypto_symbol(symbol):
        compact = symbol.strip().upper().replace("/", "")
        base = symbol.strip().upper().split("/")[0]
        tokens = sorted({symbol.strip(), compact, base}, key=len, reverse=True)
        for tok in tokens:
            pattern = re.compile(rf"(?<!\w){re.escape(tok)}(?!\w)", flags=re.IGNORECASE)
            text = pattern.sub(_ENTITY_PLACEHOLDER, text)
        return text
    pattern = re.compile(rf"\b{re.escape(symbol)}\b", flags=re.IGNORECASE)
    return pattern.sub(_ENTITY_PLACEHOLDER, text)


def _filter_and_dedup_news(
    raw_news: list[dict[str, Any]],
    symbol: str,
    as_of_date: date,
    deidentify: bool,
    is_crypto: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    if is_crypto:
        window_end = datetime(as_of_date.year, as_of_date.month, as_of_date.day, 23, 59, 59, tzinfo=timezone.utc)
    else:
        window_end = datetime(as_of_date.year, as_of_date.month, as_of_date.day, 16, 0, tzinfo=ET_TZ)
    window_start = window_end - timedelta(days=_NEWS_LOOKBACK_DAYS)

    dated_items: list[tuple[datetime, dict[str, Any]]] = []
    for item in raw_news:
        if not isinstance(item, dict):
            continue
        created_et = _to_et_datetime(item.get("created_at"))
        if created_et is None or created_et < window_start or created_et > window_end:
            continue
        dated_items.append((created_et, item))

    dated_items.sort(key=lambda pair: pair[0])

    kept: list[dict[str, Any]] = []
    seen_tokens: list[list[str]] = []
    attention_repeats = 0

    for created_et, item in dated_items:
        headline = str(item.get("headline") or "")
        summary = str(item.get("summary") or "")
        source = str(item.get("source") or "")
        tokens = _headline_tokens(headline)
        if _is_duplicate_headline(tokens, seen_tokens):
            attention_repeats += 1
            continue
        if tokens:
            seen_tokens.append(tokens)
        if deidentify:
            headline = _mask_symbol(headline, symbol)
            summary = _mask_symbol(summary, symbol)
        kept.append(
            {
                "headline": headline,
                "summary": summary,
                "created_at": created_et.isoformat(),
                "source": source,
            }
        )

    return kept, attention_repeats


def build_causal_snapshot(
    symbol: str,
    as_of_date: date,
    stock_bars: pd.DataFrame,
    spy_bars: pd.DataFrame,
    raw_news: list[dict],
    prior_card: DecisionCard | None = None,
    current_weight: float = 0.0,
    deidentify: bool = False,
    include_news: bool = True,
    days_held: int = 0,
    asset_class: str | None = None,
) -> CausalSnapshot:
    """Build a strict point-in-time snapshot bounded to 16:00 ET (equity) or 23:59:59 UTC (crypto)."""
    cutoff_date = _to_date(as_of_date)
    crypto_mode = (
        asset_class.strip().lower() == "crypto" if asset_class is not None else is_crypto_symbol(symbol)
    )
    stock_df = _normalize_bars(stock_bars, cutoff_date)
    spy_df = _normalize_bars(spy_bars, cutoff_date)

    trailing = stock_df.tail(_TRAILING_BARS)
    price_rows = [
        {
            "date": row["date"].isoformat(),
            "open": round(float(row["open"]), 4),
            "high": round(float(row["high"]), 4),
            "low": round(float(row["low"]), 4),
            "close": round(float(row["close"]), 4),
            "volume": round(float(row["volume"]), 6) if crypto_mode else int(row["volume"]),
        }
        for _, row in trailing.iterrows()
    ]

    ar_t, r_exc_5d = _compute_return_metrics(stock_df, spy_df, cutoff_date, prior_card, current_weight)

    if include_news:
        news_items, attention_repeats = _filter_and_dedup_news(
            raw_news, symbol=symbol, as_of_date=cutoff_date, deidentify=deidentify, is_crypto=crypto_mode
        )
    else:
        news_items, attention_repeats = [], 0

    return CausalSnapshot(
        symbol=symbol,
        as_of_date=cutoff_date,
        price_rows=price_rows,
        ar_t=ar_t,
        r_exc_5d=r_exc_5d,
        news_items=news_items,
        attention_repeats=attention_repeats,
        prior_card=prior_card,
        current_weight=float(current_weight),
        days_held=int(days_held),
    )


def estimate_corroboration(q_raw: float, source_role: str, specificity: str) -> float:
    """Return corroborated fact score in [0, 1] from structured News Analyst output.

    Isolated helper so a trained local MLP can replace this heuristic without changing callers.
    """
    q_val = _clip01(_require_finite(q_raw, "q_t"))
    role = source_role.strip().lower() if isinstance(source_role, str) else ""
    spec = specificity.strip().lower() if isinstance(specificity, str) else ""
    if role == "rumor_or_speculation" or spec == "vague_rumor":
        return min(q_val, 0.45)
    if role == "syndicated_repeat":
        return min(q_val, 0.65)
    return q_val


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    if not isinstance(raw_text, str):
        raise ValueError("LLM response must be a string.")
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    cleaned = cleaned.strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        parsed = None
        pos = 0
        while True:
            idx = cleaned.find("{", pos)
            if idx == -1:
                break
            try:
                candidate, _ = decoder.raw_decode(cleaned, idx)
            except json.JSONDecodeError:
                pos = idx + 1
                continue
            if isinstance(candidate, dict):
                parsed = candidate
                break
            pos = idx + 1
        if parsed is None:
            raise ValueError("Expected JSON object from LLM response.")
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object from LLM response.")
    return parsed


def call_deepseek_json(
    system_prompt: str,
    user_payload: str,
    model: str,
    temperature: float,
    api_key: str,
) -> str:
    """Call DeepSeek chat completions API and return the assistant message text."""
    body = {
        "model": model,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_payload},
        ],
    }
    req = urllib.request.Request(
        DEEPSEEK_API_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["choices"][0]["message"]["content"])


def _serialize_prior_card(card: DecisionCard | None) -> dict[str, Any] | None:
    if card is None:
        return None
    return {
        "as_of_date": card.as_of_date.isoformat(),
        "entry_date": card.entry_date.isoformat() if card.entry_date else None,
        "days_held": card.days_held,
        "q_t": card.q_t,
        "p_mkt_t": card.p_mkt_t,
        "delta_misprice": card.delta_misprice,
        "u_tilde": card.u_tilde,
        "e_hat": card.e_hat,
        "target_weight": card.target_weight,
        "action": card.action,
        "rationale": card.rationale,
    }


def evaluate_fact_layer(
    snapshot: CausalSnapshot,
    api_key: str,
    model: str,
    config: PolicyConfig,
    llm_caller: LLMCaller | None = None,
) -> NewsAssessment:
    """Run the decoupled News Analyst call (news text only, no price rows)."""
    caller = llm_caller or call_deepseek_json
    payload = json.dumps(
        {
            "entity": _ENTITY_PLACEHOLDER,
            "as_of_date": snapshot.as_of_date.isoformat(),
            "news_items": snapshot.news_items,
            "attention_repeats": snapshot.attention_repeats,
        }
    )
    raw = caller(_NEWS_ANALYST_SYSTEM, payload, model, 0.0, api_key)
    data = _parse_json_object(raw)
    source_role = str(data.get("source_role") or "")
    specificity = str(data.get("specificity") or "")
    q_t = estimate_corroboration(data["q_t"], source_role, specificity)
    claims_raw = data.get("claims")
    claims = [str(c) for c in claims_raw] if isinstance(claims_raw, list) else []
    rationale = str(data.get("rationale") or "")
    return NewsAssessment(
        q_t=q_t,
        source_role=source_role,
        specificity=specificity,
        claims=claims,
        rationale=rationale,
    )


def _call_json_object(
    caller: LLMCaller,
    system_prompt: str,
    payload: str,
    model: str,
    temperature: float,
    api_key: str,
) -> dict[str, Any]:
    raw = caller(system_prompt, payload, model, temperature, api_key)
    try:
        return _parse_json_object(raw)
    except ValueError:
        retry_system = (
            f"{system_prompt} "
            "Your previous reply was invalid JSON. Output ONLY one valid single-line JSON object."
        )
        raw_retry = caller(retry_system, payload, model, 0.0, api_key)
        return _parse_json_object(raw_retry)


def evaluate_price_layer(
    snapshot: CausalSnapshot,
    api_key: str,
    model: str,
    config: PolicyConfig,
    llm_caller: LLMCaller | None = None,
) -> tuple[float, str]:
    """Run the decoupled Market Strategist call (price/volume/AR only, no news)."""
    caller = llm_caller or call_deepseek_json
    payload = json.dumps(
        {
            "entity": _ENTITY_PLACEHOLDER,
            "as_of_date": snapshot.as_of_date.isoformat(),
            "price_rows": snapshot.price_rows,
            "ar_t": round(snapshot.ar_t, 6),
            "r_exc_5d": round(snapshot.r_exc_5d, 6),
            "current_weight": round(snapshot.current_weight, 6),
            "days_held": snapshot.days_held,
        }
    )
    data = _call_json_object(caller, _MARKET_STRATEGIST_SYSTEM, payload, model, 0.0, api_key)
    p_mkt = _clip01(_require_finite(data["p_mkt"], "p_mkt"))
    rationale = str(data.get("rationale") or "")
    return p_mkt, rationale


def _run_manager_samples(
    caller: LLMCaller,
    payload: str,
    model: str,
    config: PolicyConfig,
    api_key: str,
) -> list[ManagerEvaluation]:
    k_samples = max(1, int(config.k_samples))
    evals: list[ManagerEvaluation] = []
    first_error: Exception | None = None
    for _ in range(k_samples):
        try:
            data = _call_json_object(
                caller, _PORTFOLIO_MANAGER_SYSTEM, payload, model, config.temperature, api_key
            )
            evals.append(
                ManagerEvaluation(
                    u=_clip01(_require_finite(data["u"], "u")),
                    e_pct=_require_finite(data["e_pct"], "e_pct"),
                    needs_audit=bool(data.get("needs_audit", False)),
                    rationale=str(data.get("rationale") or ""),
                )
            )
        except (ValueError, KeyError, TypeError) as exc:
            if first_error is None:
                first_error = exc
    if not evals:
        assert first_error is not None
        raise first_error
    return evals


def evaluate_action_layer(
    snapshot: CausalSnapshot,
    news_assessment: NewsAssessment | None,
    p_mkt_t: float,
    delta_misprice: float | None,
    api_key: str,
    model: str,
    config: PolicyConfig,
    llm_caller: LLMCaller | None = None,
) -> tuple[float, float, float, str]:
    """Run targeted audit (at most once) and K=3 Portfolio Manager evaluations."""
    caller = llm_caller or call_deepseek_json
    base_context: dict[str, Any] = {
        "entity": _ENTITY_PLACEHOLDER,
        "as_of_date": snapshot.as_of_date.isoformat(),
        "horizon": config.horizon,
        "fee_bps": config.fee_bps,
        "ar_t": round(snapshot.ar_t, 6),
        "r_exc_5d": round(snapshot.r_exc_5d, 6),
        "current_weight": round(snapshot.current_weight, 6),
        "days_held": snapshot.days_held,
        "attention_repeats": snapshot.attention_repeats,
        "q_t": news_assessment.q_t if news_assessment is not None else None,
        "source_role": news_assessment.source_role if news_assessment is not None else None,
        "specificity": news_assessment.specificity if news_assessment is not None else None,
        "claims": news_assessment.claims if news_assessment is not None else None,
        "p_mkt_t": p_mkt_t,
        "delta_misprice": delta_misprice,
        "prior_card": _serialize_prior_card(snapshot.prior_card),
    }

    has_conflict = (
        news_assessment is not None
        and delta_misprice is not None
        and news_assessment.q_t >= _CONFLICT_Q_MIN
        and delta_misprice <= _CONFLICT_DELTA_MAX
    )

    audit_note = ""
    audit_ran = False
    if has_conflict:
        audit_data = _call_json_object(
            caller, _TARGETED_AUDIT_SYSTEM, json.dumps(base_context), model, 0.0, api_key
        )
        audit_note = str(audit_data.get("audit_note") or audit_data.get("rationale") or "")
        base_context["audit_note"] = audit_note
        audit_ran = True

    evals = _run_manager_samples(caller, json.dumps(base_context), model, config, api_key)

    if not audit_ran and any(ev.needs_audit for ev in evals):
        audit_data = _call_json_object(
            caller, _TARGETED_AUDIT_SYSTEM, json.dumps(base_context), model, 0.0, api_key
        )
        audit_note = str(audit_data.get("audit_note") or audit_data.get("rationale") or "")
        base_context["audit_note"] = audit_note
        evals = _run_manager_samples(caller, json.dumps(base_context), model, config, api_key)

    u_hat = float(statistics.median(ev.u for ev in evals))
    e_hat = float(statistics.median(ev.e_pct for ev in evals))
    e_min = float(min(ev.e_pct for ev in evals))
    mgr_rationale = next((ev.rationale for ev in evals if ev.rationale), "")
    rationale = f"[Audit: {audit_note}] {mgr_rationale}".strip() if audit_note else mgr_rationale
    return u_hat, e_hat, e_min, rationale


def evaluate_fact_layer_finbert(
    snapshot: CausalSnapshot,
    finbert_scorer: FinbertScorer,
) -> NewsAssessment:
    """Score bounded 72h headlines locally with FinBERT and calibrate q_t."""
    if not snapshot.news_items:
        return NewsAssessment(
            q_t=0.52,
            source_role="no_news",
            specificity="none",
            claims=[],
            rationale="FinBERT: no 72h headlines",
        )

    texts: list[str] = []
    headlines: list[str] = []
    for item in snapshot.news_items:
        headline = str(item.get("headline") or "").strip()
        summary = str(item.get("summary") or "").strip()
        combined = f"{headline} {summary}".strip()
        if combined:
            texts.append(combined)
        if headline:
            headlines.append(headline)

    if not texts:
        return NewsAssessment(
            q_t=0.52,
            source_role="no_news",
            specificity="none",
            claims=[],
            rationale="FinBERT: no 72h headlines",
        )

    scores = finbert_scorer(texts)
    if not isinstance(scores, list) or len(scores) != len(texts):
        got = len(scores) if isinstance(scores, list) else type(scores).__name__
        raise ValueError(f"FinBERT scorer returned {got}; expected list of length {len(texts)}.")

    polarities: list[float] = []
    for idx, row in enumerate(scores):
        if not isinstance(row, dict):
            raise ValueError(f"FinBERT score entry {idx} must be a dict.")
        pos = _validate_finbert_prob(row["positive"], "positive")
        neg = _validate_finbert_prob(row["negative"], "negative")
        if "neutral" in row:
            _validate_finbert_prob(row["neutral"], "neutral")
        polarities.append(pos - neg)

    mean_polarity = float(statistics.fmean(polarities))
    raw_q = _clip01(0.5 + 0.5 * mean_polarity)
    specificity = (
        "hard_numbers_or_filing"
        if any(re.search(r"[\d%$]", headline) for headline in headlines)
        else "named_parties"
    )
    source_role = "syndicated_repeat" if snapshot.attention_repeats >= 3 else "original_reporting"
    q_t = estimate_corroboration(raw_q, source_role, specificity)
    return NewsAssessment(
        q_t=q_t,
        source_role=source_role,
        specificity=specificity,
        claims=headlines,
        rationale=f"FinBERT: n={len(texts)}, mean_polarity={mean_polarity:+.3f}, raw_q={raw_q:.3f}",
    )


def evaluate_price_layer_deterministic(snapshot: CausalSnapshot) -> tuple[float, str]:
    """Estimate market-implied upside pricing strictly from price-derived return metrics."""
    p_mkt_t = _clip01(0.50 + 1.5 * snapshot.ar_t + 0.8 * snapshot.r_exc_5d)
    rationale = (
        f"Deterministic price: ar_t={snapshot.ar_t:+.4f}, "
        f"r_exc_5d={snapshot.r_exc_5d:+.4f}, p_mkt={p_mkt_t:.3f}"
    )
    return p_mkt_t, rationale


def evaluate_action_layer_deterministic(
    snapshot: CausalSnapshot,
    news_assessment: NewsAssessment | None,
    p_mkt_t: float,
    delta_misprice: float | None,
    config: PolicyConfig,
) -> tuple[float, float, float, str]:
    """Compute deterministic (u_hat, e_hat, e_min, rationale) for local FinBERT mode."""
    q_val = news_assessment.q_t if news_assessment is not None else 0.52
    delta = delta_misprice if delta_misprice is not None else (q_val - p_mkt_t)
    one_side_fee_pct = (float(config.fee_bps) / 10_000.0) * 100.0
    fee_drag_pct = one_side_fee_pct if snapshot.current_weight > 0.0 else 2.0 * one_side_fee_pct
    u_hat = _clip01(0.50 + 0.35 * (q_val - 0.5) + 0.25 * delta)
    e_hat = 1.5 * (q_val - 0.5) + 1.0 * delta - fee_drag_pct
    spread = 0.08 + 0.10 * (1.0 - q_val)
    e_min = e_hat - spread
    rationale = (
        f"Deterministic action: q={q_val:.3f}, p_mkt={p_mkt_t:.3f}, "
        f"delta={delta:+.3f}, fee_drag={fee_drag_pct:.2f}%"
    )
    return u_hat, e_hat, e_min, rationale


def decide_action(
    u_hat: float,
    e_hat: float,
    e_min: float,
    r_exc_5d: float,
    current_weight: float,
    days_held: int,
    open_positions: int,
    config: PolicyConfig,
) -> tuple[str, float, float]:
    """Apply momentum calibration, strict entry gates, and hysteretic exit rules."""
    if config.max_positions <= 0:
        raise ValueError("max_positions must be >= 1.")

    u_tilde = _clip01(u_hat - config.delta_0 + config.lambda_mom * r_exc_5d)
    is_holding = current_weight > 0.0

    if is_holding and (
        u_tilde < config.exit_u_max
        or e_hat < config.exit_e_max
        or days_held >= config.horizon
    ):
        return "Sell", 0.0, u_tilde

    passes_entry = (
        u_tilde >= config.entry_u_min
        and e_hat > config.entry_e_min
        and e_min > config.entry_worst_min
    )
    slot_cap = 1.0 / config.max_positions
    tier_mult = 0.8 if u_tilde < config.high_u_min else 1.0
    target_weight = tier_mult * slot_cap

    if is_holding:
        if passes_entry and r_exc_5d >= 0.0 and target_weight > current_weight + _WEIGHT_EPS:
            return "TopUp", target_weight, u_tilde
        return "Hold", current_weight, u_tilde

    if passes_entry and open_positions < config.max_positions:
        return "Buy", target_weight, u_tilde
    return "Wait", 0.0, u_tilde


def _fact_cache_key(mode_key: str, model_key: str, snapshot: CausalSnapshot) -> tuple[Any, ...]:
    items_key = tuple(
        (
            str(item.get("headline") or "").strip(),
            str(item.get("summary") or "").strip(),
            str(item.get("source") or "").strip(),
        )
        for item in snapshot.news_items
    )
    return (mode_key, model_key, items_key, int(snapshot.attention_repeats))


def evaluate_snapshot(
    snapshot: CausalSnapshot,
    api_key: str,
    model: str,
    mode: str,
    config: PolicyConfig,
    open_positions: int,
    llm_caller: LLMCaller | None = None,
    finbert_scorer: FinbertScorer | None = None,
    fact_cache: dict[tuple[Any, ...], NewsAssessment] | None = None,
    hf_llm_caller: LLMCaller | None = None,
    hf_llm_model: str = DEFAULT_HF_LLM_MODEL,
) -> tuple[str, float, DecisionCard, bool]:
    """Run the FBPA, no-news, FinBERT, or hybrid local-LLM pipeline with safe fallback."""
    mode_key = mode.strip().lower()
    if mode_key not in _VALID_MODES:
        raise ValueError(
            f"Unsupported mode '{mode}'. Expected one of 'fbpa', 'no-news', 'finbert', or 'hybrid'."
        )
    if config.max_positions <= 0:
        raise ValueError("max_positions must be >= 1.")

    scorer: FinbertScorer | None = None
    if mode_key in ("finbert", "hybrid"):
        scorer = (
            finbert_scorer
            if finbert_scorer is not None
            else load_finbert_scorer(model or DEFAULT_FINBERT_MODEL)
        )

    active_hf_caller: LLMCaller | None = None
    hf_model_key = (hf_llm_model or DEFAULT_HF_LLM_MODEL).strip() or DEFAULT_HF_LLM_MODEL
    if mode_key == "hybrid":
        active_hf_caller = (
            hf_llm_caller
            if hf_llm_caller is not None
            else load_hf_llm_caller(hf_model_key)
        )

    entry_date = (
        snapshot.prior_card.entry_date
        if snapshot.current_weight > 0.0 and snapshot.prior_card is not None
        else None
    )

    try:
        if mode_key == "finbert":
            assert scorer is not None
            model_key = (model or DEFAULT_FINBERT_MODEL).strip() or DEFAULT_FINBERT_MODEL
            cache_key = _fact_cache_key("finbert", model_key, snapshot) if fact_cache is not None else None
            if cache_key is not None and cache_key in fact_cache:
                news_assessment: NewsAssessment | None = fact_cache[cache_key]
            else:
                news_assessment = evaluate_fact_layer_finbert(snapshot, scorer)
                if cache_key is not None:
                    fact_cache[cache_key] = news_assessment
            p_mkt_t, _ = evaluate_price_layer_deterministic(snapshot)
            q_t: float | None = news_assessment.q_t
            delta_misprice: float | None = q_t - p_mkt_t
            u_hat, e_hat, e_min, rationale = evaluate_action_layer_deterministic(
                snapshot=snapshot,
                news_assessment=news_assessment,
                p_mkt_t=p_mkt_t,
                delta_misprice=delta_misprice,
                config=config,
            )
        elif mode_key == "hybrid":
            assert scorer is not None
            assert active_hf_caller is not None
            model_key = (model or DEFAULT_FINBERT_MODEL).strip() or DEFAULT_FINBERT_MODEL
            cache_key = _fact_cache_key("hybrid", model_key, snapshot) if fact_cache is not None else None
            if cache_key is not None and cache_key in fact_cache:
                news_assessment = fact_cache[cache_key]
            else:
                news_assessment = evaluate_fact_layer_finbert(snapshot, scorer)
                if cache_key is not None:
                    fact_cache[cache_key] = news_assessment

            p_mkt_t, _ = evaluate_price_layer(
                snapshot,
                "",
                hf_model_key,
                config,
                llm_caller=active_hf_caller,
            )
            q_t = news_assessment.q_t
            delta_misprice = q_t - p_mkt_t
            u_hat, e_hat, e_min, rationale = evaluate_action_layer(
                snapshot=snapshot,
                news_assessment=news_assessment,
                p_mkt_t=p_mkt_t,
                delta_misprice=delta_misprice,
                api_key="",
                model=hf_model_key,
                config=config,
                llm_caller=active_hf_caller,
            )
        else:
            if mode_key == "no-news":
                news_assessment = None
            else:
                cache_key = _fact_cache_key("fbpa", model.strip(), snapshot) if fact_cache is not None else None
                if cache_key is not None and cache_key in fact_cache:
                    news_assessment = fact_cache[cache_key]
                else:
                    news_assessment = evaluate_fact_layer(snapshot, api_key, model, config, llm_caller=llm_caller)
                    if cache_key is not None:
                        fact_cache[cache_key] = news_assessment

            p_mkt_t, _ = evaluate_price_layer(snapshot, api_key, model, config, llm_caller=llm_caller)
            q_t = news_assessment.q_t if news_assessment is not None else None
            delta_misprice = (q_t - p_mkt_t) if q_t is not None else None

            u_hat, e_hat, e_min, rationale = evaluate_action_layer(
                snapshot=snapshot,
                news_assessment=news_assessment,
                p_mkt_t=p_mkt_t,
                delta_misprice=delta_misprice,
                api_key=api_key,
                model=model,
                config=config,
                llm_caller=llm_caller,
            )
    except Exception as exc:
        if snapshot.current_weight > 0.0:
            action = "Hold"
            target_weight = snapshot.current_weight
        else:
            action = "Wait"
            target_weight = 0.0
        if mode_key == "finbert":
            fallback_prefix = "FinBERT fallback"
        elif mode_key == "hybrid":
            fallback_prefix = "Hybrid fallback"
        else:
            fallback_prefix = "LLM fallback"
        fallback_card = DecisionCard(
            symbol=snapshot.symbol,
            as_of_date=snapshot.as_of_date,
            entry_date=entry_date,
            days_held=snapshot.days_held,
            q_t=None,
            p_mkt_t=None,
            delta_misprice=None,
            u_tilde=None,
            e_hat=None,
            target_weight=target_weight,
            action=action,
            rationale=f"{fallback_prefix}: {exc}",
        )
        return action, target_weight, fallback_card, True

    action, target_weight, u_tilde = decide_action(
        u_hat=u_hat,
        e_hat=e_hat,
        e_min=e_min,
        r_exc_5d=snapshot.r_exc_5d,
        current_weight=snapshot.current_weight,
        days_held=snapshot.days_held,
        open_positions=open_positions,
        config=config,
    )
    card = DecisionCard(
        symbol=snapshot.symbol,
        as_of_date=snapshot.as_of_date,
        entry_date=entry_date,
        days_held=snapshot.days_held,
        q_t=q_t,
        p_mkt_t=p_mkt_t,
        delta_misprice=delta_misprice,
        u_tilde=u_tilde,
        e_hat=e_hat,
        target_weight=target_weight,
        action=action,
        rationale=rationale,
    )
    return action, target_weight, card, False
