"""Point-in-time Alpaca data loader, event screener, portfolio simulator, and CLI."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import statistics
import sys
import time as time_mod
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta, timezone
from typing import Any

import pandas as pd
from alpaca.data.enums import DataFeed
from alpaca.data.historical import CryptoHistoricalDataClient, NewsClient, StockHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest, NewsRequest, StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.fbpa_engine import (
    DEFAULT_FINBERT_MODEL,
    DEFAULT_HF_LLM_MODEL,
    ET_TZ,
    DecisionCard,
    FinbertScorer,
    LLMCaller,
    PolicyConfig,
    _parse_finbert_model_names,
    build_causal_snapshot,
    evaluate_snapshot,
    load_finbert_scorer,
    load_hf_llm_caller,
)
from scripts.universe import crypto_news_symbol, is_crypto_symbol, normalize_symbol, resolve_universe

BARS_BATCH_SIZE = 200
NEWS_BATCH_SIZE = 50
DEFAULT_STARTING_EQUITY = 100_000.0
DEFAULT_FEE_BPS = 10.0
DEFAULT_MAX_CANDIDATES_PER_DAY = 10
DEFAULT_MAX_NEWS_SYMBOLS = 3
DEFAULT_DEEPSEEK_MODEL = "deepseek-v4-pro"
DEFAULT_WARMUP_DAYS = 45
_BAR_COLUMNS = ["date", "open", "high", "low", "close", "volume"]
_MIN_RVOL = 0.1
_MAX_RVOL = 20.0
_PRIOR_VOL_WINDOW = 20
_ATR_PERIOD = 14
_MA20_WINDOW = 20
_TRADING_DAYS_PER_YEAR = 252.0
_CRYPTO_TRADING_DAYS_PER_YEAR = 365.0
_CRYPTO_QTY_DECIMALS = 8
_CRYPTO_MIN_NOTIONAL = 1.0
_VALID_MODES = frozenset({"fbpa", "no-news", "finbert", "hybrid", "rules-only"})
_EXIT_REASON_KEYS = ("stop_loss", "hysteresis_u", "hysteresis_e", "horizon_limit", "window_end")
TRADE_CSV_COLUMNS = [
    "entry_date",
    "exit_date",
    "symbol",
    "shares",
    "entry_avg_price",
    "exit_price",
    "entry_cost",
    "exit_proceeds",
    "fees",
    "net_pnl",
    "net_return_pct",
    "holding_days",
    "max_drawdown_pct",
    "exit_reason",
]
logger = logging.getLogger("fbpa_swing_backtest")


def _to_date(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def _parse_datetime(value: Any, target_tz: Any, assume_tz: Any = timezone.utc) -> datetime | None:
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
        dt = dt.replace(tzinfo=assume_tz)
    return dt.astimezone(target_tz)


def _to_et_datetime(value: Any, assume_tz: timezone | Any = timezone.utc) -> datetime | None:
    return _parse_datetime(value, ET_TZ, assume_tz=assume_tz)


def _to_utc_datetime(value: Any, assume_tz: timezone | Any = timezone.utc) -> datetime | None:
    return _parse_datetime(value, timezone.utc, assume_tz=assume_tz)


def _clean_symbols(symbols: list[str]) -> list[str]:
    cleaned: list[str] = []
    for raw in symbols:
        if not isinstance(raw, str) or not raw.strip():
            continue
        norm = normalize_symbol(raw) or raw.strip().upper()
        if norm not in cleaned:
            cleaned.append(norm)
    return cleaned


def _normalize_bar_frame(bars: pd.DataFrame, max_date: date | None = None) -> pd.DataFrame:
    if bars is None or bars.empty:
        return pd.DataFrame(columns=_BAR_COLUMNS)
    df = bars[_BAR_COLUMNS].copy()
    df["date"] = df["date"].map(_to_date)
    if max_date is not None:
        df = df[df["date"] <= max_date]
    if df.empty:
        return pd.DataFrame(columns=_BAR_COLUMNS)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)
    return df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)


def _bars_to_dataframe(raw_bars: list[Any], start_date: date, end_date: date, use_utc: bool = False) -> pd.DataFrame:
    rows: list[tuple[datetime, dict[str, Any]]] = []
    for bar in raw_bars:
        ts = (
            _to_utc_datetime(getattr(bar, "timestamp", None))
            if use_utc
            else _to_et_datetime(getattr(bar, "timestamp", None))
        )
        if ts is None:
            continue
        bar_date = ts.date()
        if bar_date < start_date or bar_date > end_date:
            continue
        rows.append(
            (
                ts,
                {
                    "date": bar_date,
                    "open": float(getattr(bar, "open")),
                    "high": float(getattr(bar, "high")),
                    "low": float(getattr(bar, "low")),
                    "close": float(getattr(bar, "close")),
                    "volume": float(getattr(bar, "volume")),
                },
            )
        )
    if not rows:
        return pd.DataFrame(columns=_BAR_COLUMNS)
    rows.sort(key=lambda pair: pair[0])
    df = pd.DataFrame([pair[1] for pair in rows], columns=_BAR_COLUMNS)
    return df.drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)


def fetch_daily_bars_batched(
    data_client,
    symbols: list[str],
    start_date: date,
    end_date: date,
    feed: DataFeed,
    crypto_data_client=None,
) -> dict[str, pd.DataFrame]:
    """Fetch daily Alpaca equity and/or crypto bars in batches of 200 (ET stocks, UTC crypto)."""
    clean_symbols = _clean_symbols(symbols)
    if not clean_symbols or end_date < start_date:
        return {}

    eq_symbols = [sym for sym in clean_symbols if not is_crypto_symbol(sym)]
    cr_symbols = [sym for sym in clean_symbols if is_crypto_symbol(sym)]
    result: dict[str, pd.DataFrame] = {}

    if eq_symbols and data_client is not None:
        start_dt = datetime.combine(start_date, time(0, 0), tzinfo=ET_TZ)
        end_dt = datetime.combine(end_date, time(23, 59, 59), tzinfo=ET_TZ)
        for i in range(0, len(eq_symbols), BARS_BATCH_SIZE):
            batch = eq_symbols[i : i + BARS_BATCH_SIZE]
            req = StockBarsRequest(
                symbol_or_symbols=batch,
                timeframe=TimeFrame.Day,
                start=start_dt,
                end=end_dt,
                feed=feed,
            )
            resp = data_client.get_stock_bars(req)
            if resp is None:
                continue
            raw_data = resp.data if hasattr(resp, "data") and isinstance(resp.data, dict) else resp
            if not isinstance(raw_data, dict):
                continue
            for sym, sym_bars in raw_data.items():
                if not sym_bars:
                    continue
                df = _bars_to_dataframe(sym_bars, start_date, end_date, use_utc=False)
                if not df.empty:
                    result[sym.strip().upper()] = df

    if cr_symbols:
        cr_client = crypto_data_client if crypto_data_client is not None else CryptoHistoricalDataClient()
        start_utc = datetime.combine(start_date, time(0, 0), tzinfo=timezone.utc)
        end_utc = datetime.combine(end_date, time(23, 59, 59), tzinfo=timezone.utc)
        for i in range(0, len(cr_symbols), BARS_BATCH_SIZE):
            batch = cr_symbols[i : i + BARS_BATCH_SIZE]
            req = CryptoBarsRequest(
                symbol_or_symbols=batch,
                timeframe=TimeFrame.Day,
                start=start_utc,
                end=end_utc,
            )
            resp = cr_client.get_crypto_bars(req)
            if resp is None:
                continue
            raw_data = resp.data if hasattr(resp, "data") and isinstance(resp.data, dict) else resp
            if not isinstance(raw_data, dict):
                continue
            for sym, sym_bars in raw_data.items():
                if not sym_bars:
                    continue
                df = _bars_to_dataframe(sym_bars, start_date, end_date, use_utc=True)
                if not df.empty:
                    result[sym.strip().upper()] = df

    return result


def get_trading_days(
    data_client,
    start_date: date,
    end_date: date,
    feed: DataFeed,
    symbols: list[str] | None = None,
    crypto_data_client=None,
) -> list[date]:
    """Return sorted unique evaluation dates across SPY bars (and crypto 24/7 bars if present)."""
    if end_date < start_date:
        return []
    cr_symbols = [sym for sym in _clean_symbols(symbols or []) if is_crypto_symbol(sym)]
    fetch_list = ["SPY"] + cr_symbols
    bars_map = fetch_daily_bars_batched(
        data_client,
        fetch_list,
        start_date,
        end_date,
        feed,
        crypto_data_client=crypto_data_client,
    )
    all_dates: set[date] = set()
    spy_df = bars_map.get("SPY")
    if spy_df is not None and not spy_df.empty:
        all_dates.update(d for d in spy_df["date"].tolist() if start_date <= d <= end_date)
    for sym in cr_symbols:
        cdf = bars_map.get(sym)
        if cdf is not None and not cdf.empty:
            all_dates.update(d for d in cdf["date"].tolist() if start_date <= d <= end_date)
    return sorted(all_dates)


def _extract_news_page(news_set: Any) -> tuple[list[Any], str | None]:
    if news_set is None:
        return [], None
    if hasattr(news_set, "data") and isinstance(news_set.data, dict):
        articles = news_set.data.get("news", []) or []
        next_token = getattr(news_set, "next_page_token", None)
    elif isinstance(news_set, dict):
        articles = news_set.get("news", []) or []
        next_token = news_set.get("next_page_token")
    else:
        articles = getattr(news_set, "news", []) or []
        next_token = getattr(news_set, "next_page_token", None)
    return list(articles), (str(next_token) if next_token else None)


_RETRY_MAX_ATTEMPTS = 3
_RETRY_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_TRANSIENT_ERR_MARKERS = ("429", "too many requests", "rate limit", "timed out", "timeout", "502", "503", "504", "connection reset")


def _is_transient_news_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if getattr(exc, "status_code", None) in _RETRY_STATUS_CODES:
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in _TRANSIENT_ERR_MARKERS)


def _fetch_news_page_with_retry(news_client, req: NewsRequest) -> Any:
    for attempt in range(_RETRY_MAX_ATTEMPTS):
        try:
            return news_client.get_news(req)
        except Exception as exc:
            if attempt >= _RETRY_MAX_ATTEMPTS - 1 or not _is_transient_news_error(exc):
                raise
            delay_s = float(2**attempt)
            logger.warning("Transient Alpaca news error (%s); retrying in %.1fs...", exc, delay_s)
            time_mod.sleep(delay_s)


def _slice_news_window(
    prefetched_news: dict[str, list[dict]],
    window_start_et: datetime,
    window_end_et: datetime,
) -> dict[str, list[dict]]:
    sliced: dict[str, list[dict]] = {}
    for sym, items in prefetched_news.items():
        if not items:
            continue
        window_items = []
        for item in items:
            created_et = _to_et_datetime(item.get("created_at"))
            if created_et is not None and window_start_et <= created_et <= window_end_et:
                window_items.append(item)
        if window_items:
            sliced[sym] = window_items
    return sliced


def fetch_bounded_news(
    news_client,
    symbols: list[str],
    start_dt_et: datetime,
    end_dt_et: datetime,
    max_news_symbols: int = DEFAULT_MAX_NEWS_SYMBOLS,
) -> dict[str, list[dict]]:
    """Fetch Alpaca news strictly bounded to [start_dt_et, end_dt_et] and narrow symbol scope."""
    if max_news_symbols < 1:
        raise ValueError("max_news_symbols must be >= 1.")
    start_et = _to_et_datetime(start_dt_et, assume_tz=ET_TZ)
    end_et = _to_et_datetime(end_dt_et, assume_tz=ET_TZ)
    if start_et is None or end_et is None or start_et > end_et:
        raise ValueError("start_dt_et must be <= end_dt_et.")

    clean_symbols = _clean_symbols(symbols)
    result: dict[str, list[dict]] = {sym: [] for sym in clean_symbols}
    if news_client is None or not clean_symbols:
        return result

    news_to_universe: dict[str, list[str]] = {}
    for sym in clean_symbols:
        news_key = crypto_news_symbol(sym)
        news_to_universe.setdefault(news_key, [])
        if sym not in news_to_universe[news_key]:
            news_to_universe[news_key].append(sym)
        news_to_universe.setdefault(sym, [])
        if sym not in news_to_universe[sym]:
            news_to_universe[sym].append(sym)

    seen_per_symbol: dict[str, set[tuple[str, str, str]]] = {sym: set() for sym in clean_symbols}

    for i in range(0, len(clean_symbols), NEWS_BATCH_SIZE):
        batch = clean_symbols[i : i + NEWS_BATCH_SIZE]
        api_batch = list(dict.fromkeys(crypto_news_symbol(sym) for sym in batch))
        page_token: str | None = None
        seen_tokens: set[str] = set()

        while True:
            req = NewsRequest(
                symbols=",".join(api_batch),
                start=start_et,
                end=end_et,
                sort="desc",
                page_token=page_token,
            )
            articles, next_token = _extract_news_page(_fetch_news_page_with_retry(news_client, req))

            for article in articles:
                art_symbols = list(
                    dict.fromkeys(
                        s.strip().upper()
                        for s in (getattr(article, "symbols", None) or [])
                        if isinstance(s, str) and s.strip()
                    )
                )
                if not (1 <= len(art_symbols) <= max_news_symbols):
                    continue
                created_et = _to_et_datetime(getattr(article, "created_at", None))
                if created_et is None or created_et < start_et or created_et > end_et:
                    continue

                created_iso = created_et.isoformat()
                headline = str(getattr(article, "headline", "") or "").strip()
                summary = str(getattr(article, "summary", "") or "").strip()
                source = str(getattr(article, "source", "") or "").strip()
                dedup_key = (created_iso, headline, source)

                for raw_sym in art_symbols:
                    for sym in news_to_universe.get(raw_sym, []):
                        if sym not in result or dedup_key in seen_per_symbol[sym]:
                            continue
                        seen_per_symbol[sym].add(dedup_key)
                        result[sym].append(
                            {
                                "headline": headline,
                                "summary": summary,
                                "created_at": created_iso,
                                "source": source,
                                "symbols": list(art_symbols),
                            }
                        )

            if not next_token or next_token in seen_tokens:
                break
            seen_tokens.add(next_token)
            page_token = next_token

    return result


def rank_daily_candidates(
    day_d: date,
    bars_by_symbol: dict[str, pd.DataFrame],
    spy_bars: pd.DataFrame,
    news_by_symbol: dict[str, list[dict]],
    held_symbols: set[str],
    max_candidates_per_day: int = DEFAULT_MAX_CANDIDATES_PER_DAY,
) -> list[str]:
    """Rank unheld fresh-news candidates with non-negative excess return by (r_D - r_SPY_D) * clamped(RVOL) descending."""
    if max_candidates_per_day <= 0:
        return []

    cutoff = _to_date(day_d)
    held_norm = {s.strip().upper() for s in held_symbols}

    spy_df = _normalize_bar_frame(spy_bars, max_date=cutoff)
    if spy_df.empty:
        return []
    if spy_df["date"].iloc[-1] == cutoff:
        spy_prior = spy_df[spy_df["date"] < cutoff]
        if spy_prior.empty:
            return []
        spy_prev_close = float(spy_prior["close"].iloc[-1])
        spy_close_d = float(spy_df["close"].iloc[-1])
        if spy_prev_close <= 0.0 or not math.isfinite(spy_prev_close) or not math.isfinite(spy_close_d):
            return []
        r_spy_d = (spy_close_d / spy_prev_close) - 1.0
    else:
        # Weekend or US holiday: SPY is closed (carried forward -> 0% benchmark change).
        r_spy_d = 0.0

    scored: list[tuple[float, str]] = []
    for raw_sym, news_items in news_by_symbol.items():
        sym = raw_sym.strip().upper()
        if sym in held_norm or not news_items:
            continue
        raw_df = bars_by_symbol.get(sym)
        if raw_df is None or raw_df.empty:
            raw_df = bars_by_symbol.get(raw_sym)
        if raw_df is None or raw_df.empty:
            continue

        df = _normalize_bar_frame(raw_df, max_date=cutoff)
        if df.empty or df["date"].iloc[-1] != cutoff:
            continue
        prior = df[df["date"] < cutoff]
        if prior.empty:
            continue

        close_d = float(df["close"].iloc[-1])
        vol_d = float(df["volume"].iloc[-1])
        close_prev = float(prior["close"].iloc[-1])
        avg_vol_20d = float(prior.tail(_PRIOR_VOL_WINDOW)["volume"].mean())
        if (
            close_prev <= 0.0
            or avg_vol_20d <= 0.0
            or not all(math.isfinite(v) for v in (close_d, vol_d, close_prev, avg_vol_20d))
        ):
            continue

        r_d = (close_d / close_prev) - 1.0
        r_exc = r_d - r_spy_d
        if r_exc < 0.0:
            continue
        rvol = min(max(vol_d / avg_vol_20d, _MIN_RVOL), _MAX_RVOL)
        score = r_exc * rvol
        scored.append((score, sym))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [sym for _, sym in scored[:max_candidates_per_day]]


def _compute_equity_metrics(
    equity_curve: list[dict[str, Any]],
    starting_equity: float,
    total_fees: float,
    trade_pnls: list[float],
    exposed_days: int,
    exposure_pcts: list[float],
    periods_per_year: float = _TRADING_DAYS_PER_YEAR,
) -> dict[str, Any]:
    ending_equity = float(equity_curve[-1]["equity"]) if equity_curve else float(starting_equity)
    total_return_pct = ((ending_equity / starting_equity) - 1.0) * 100.0
    n_days = len(equity_curve)
    ann_factor = float(periods_per_year)
    if n_days > 0 and ending_equity > 0.0:
        annualized_return_pct = (((ending_equity / starting_equity) ** (ann_factor / n_days)) - 1.0) * 100.0
    else:
        annualized_return_pct = 0.0

    daily_returns: list[float] = []
    prev_eq = float(starting_equity)
    peak = float(starting_equity)
    max_dd_pct = 0.0
    cur_underwater = 0
    max_underwater = 0

    for row in equity_curve:
        eq = float(row["equity"])
        daily_returns.append((eq / prev_eq - 1.0) if prev_eq > 0.0 else 0.0)
        prev_eq = eq

        if eq >= peak:
            peak = eq
            cur_underwater = 0
        else:
            dd_pct = ((peak - eq) / peak) * 100.0 if peak > 0.0 else 0.0
            max_dd_pct = max(max_dd_pct, dd_pct)
            cur_underwater += 1
            max_underwater = max(max_underwater, cur_underwater)

    if len(daily_returns) >= 2:
        mean_r = statistics.fmean(daily_returns)
        std_r = statistics.stdev(daily_returns)
        sharpe_ratio = (mean_r / std_r) * math.sqrt(ann_factor) if std_r > 0.0 else 0.0
        downside = [min(r, 0.0) for r in daily_returns]
        downside_dev = math.sqrt(sum(d * d for d in downside) / len(downside))
        sortino_ratio: float | None = (
            (mean_r / downside_dev) * math.sqrt(ann_factor) if downside_dev > 0.0 else None
        )
    else:
        sharpe_ratio = 0.0
        sortino_ratio = None

    calmar_ratio: float | None = (annualized_return_pct / max_dd_pct) if max_dd_pct > 0.0 else None
    time_in_market_pct = (exposed_days / n_days * 100.0) if n_days > 0 else 0.0
    avg_capital_exposure_pct = statistics.fmean(exposure_pcts) if exposure_pcts else 0.0
    exposure_adjusted_return_pct = (
        total_return_pct / (avg_capital_exposure_pct / 100.0) if avg_capital_exposure_pct > 0.0 else 0.0
    )

    gross_profit = sum(p for p in trade_pnls if p > 0.0)
    gross_loss = abs(sum(p for p in trade_pnls if p < 0.0))
    profit_factor: float | None = (gross_profit / gross_loss) if gross_loss > 0.0 else None

    return {
        "starting_equity": float(starting_equity),
        "ending_equity": ending_equity,
        "total_return_pct": total_return_pct,
        "total_net_return_pct": total_return_pct,
        "annualized_return_pct": annualized_return_pct,
        "sharpe_ratio": sharpe_ratio,
        "sortino_ratio": sortino_ratio,
        "calmar_ratio": calmar_ratio,
        "max_drawdown_pct": max_dd_pct,
        "max_drawdown_duration_days": max_underwater,
        "total_trading_days": n_days,
        "exposed_days": exposed_days,
        "time_in_market_pct": time_in_market_pct,
        "avg_capital_exposure_pct": avg_capital_exposure_pct,
        "exposure_adjusted_return_pct": exposure_adjusted_return_pct,
        "profit_factor": profit_factor,
        "total_fees": float(total_fees),
        "total_trades": len(trade_pnls),
        "equity_curve": equity_curve,
    }


def _simulate_single_spy_rule(
    spy_df: pd.DataFrame,
    eval_days: list[date],
    starting_equity: float,
    fee_rate: float,
    use_ma20: bool,
    periods_per_year: float = _TRADING_DAYS_PER_YEAR,
) -> dict[str, Any]:
    bar_map = {
        row["date"]: (float(row["open"]), float(row["close"]))
        for _, row in spy_df.iterrows()
    }
    cash = float(starting_equity)
    shares = 0
    entry_cost = 0.0
    total_fees = 0.0
    trade_pnls: list[float] = []
    equity_curve: list[dict[str, Any]] = []
    session_exposed_days = 0
    session_exposure_pcts: list[float] = []
    pending_action: str | None = None

    if not eval_days or not bar_map:
        return _compute_equity_metrics(
            equity_curve,
            starting_equity,
            total_fees,
            trade_pnls,
            session_exposed_days,
            session_exposure_pcts,
            periods_per_year=periods_per_year,
        )

    prior_spy = spy_df[spy_df["date"] <= eval_days[0]]
    last_close: float | None = float(prior_spy["close"].iloc[-1]) if not prior_spy.empty else None
    last_idx = len(eval_days) - 1

    for idx, day_d in enumerate(eval_days):
        has_bar = day_d in bar_map
        if has_bar:
            open_px, close_px = bar_map[day_d]
            if pending_action == "buy" and shares == 0 and open_px > 0.0:
                qty = math.floor(cash / (open_px * (1.0 + fee_rate)))
                if qty >= 1:
                    notional = qty * open_px
                    fee = notional * fee_rate
                    cash -= notional + fee
                    shares = qty
                    entry_cost = notional + fee
                    total_fees += fee
            elif pending_action == "sell" and shares > 0:
                notional = shares * open_px
                fee = notional * fee_rate
                proceeds = notional - fee
                cash += proceeds
                total_fees += fee
                trade_pnls.append(proceeds - entry_cost)
                shares = 0
                entry_cost = 0.0
            pending_action = None
            last_close = close_px
        else:
            close_px = last_close if last_close is not None else 0.0

        invested = shares * close_px if (shares > 0 and close_px > 0.0) else 0.0
        equity = cash + invested
        if shares > 0 and has_bar:
            session_exposed_days += 1
        session_exposure_pcts.append((invested / equity * 100.0) if equity > 0.0 else 0.0)
        equity_curve.append(
            {
                "date": day_d.isoformat(),
                "equity": equity,
                "cash": cash,
                "invested": invested,
                "positions": 1 if shares > 0 else 0,
            }
        )

        if idx == last_idx:
            if shares > 0 and close_px > 0.0:
                notional = shares * close_px
                fee = notional * fee_rate
                proceeds = notional - fee
                cash += proceeds
                total_fees += fee
                trade_pnls.append(proceeds - entry_cost)
                shares = 0
                entry_cost = 0.0
                equity_curve[-1]["equity"] = cash
                equity_curve[-1]["cash"] = cash
                equity_curve[-1]["invested"] = 0.0
                equity_curve[-1]["positions"] = 0
            continue

        if has_bar:
            if not use_ma20:
                if shares == 0:
                    pending_action = "buy"
            else:
                hist = spy_df[spy_df["date"] <= day_d]
                if len(hist) >= _MA20_WINDOW:
                    sma_20 = float(hist.tail(_MA20_WINDOW)["close"].mean())
                    if close_px > sma_20 and shares == 0:
                        pending_action = "buy"
                    elif close_px <= sma_20 and shares > 0:
                        pending_action = "sell"

    return _compute_equity_metrics(
        equity_curve,
        starting_equity,
        total_fees,
        trade_pnls,
        session_exposed_days,
        session_exposure_pcts,
        periods_per_year=periods_per_year,
    )


def simulate_spy_benchmarks(
    spy_bars: pd.DataFrame,
    trading_days: list[date],
    starting_equity: float = 100_000.0,
    fee_bps: float = DEFAULT_FEE_BPS,
    periods_per_year: float = _TRADING_DAYS_PER_YEAR,
) -> dict[str, dict]:
    """Simulate deterministic SPY Buy-and-Hold and 1/20-Day MA benchmarks with fees."""
    if starting_equity <= 0.0 or not math.isfinite(starting_equity):
        raise ValueError("starting_equity must be a positive finite number.")
    if fee_bps < 0.0 or not math.isfinite(fee_bps):
        raise ValueError("fee_bps must be a non-negative finite number.")

    fee_rate = float(fee_bps) / 10_000.0
    spy_df = _normalize_bar_frame(spy_bars)
    eval_days = sorted({_to_date(d) for d in trading_days})
    return {
        "buy_and_hold": _simulate_single_spy_rule(
            spy_df, eval_days, starting_equity, fee_rate, use_ma20=False, periods_per_year=periods_per_year
        ),
        "ma20": _simulate_single_spy_rule(
            spy_df, eval_days, starting_equity, fee_rate, use_ma20=True, periods_per_year=periods_per_year
        ),
    }


@dataclass
class _Position:
    symbol: str
    shares: float
    entry_date: date
    entry_day_idx: int
    entry_notional_total: float
    entry_cost_total: float
    fees_paid: float
    peak_close: float
    max_drawdown_pct: float
    card: DecisionCard
    entry_atr: float = 0.0
    active_bars_held: int = 0
    last_close: float = 0.0


@dataclass
class _PendingOrder:
    symbol: str
    action: str
    planned_shares: float
    rank: int
    card: DecisionCard
    exit_reason: str = ""


def _round_qty(raw_qty: float, price: float, is_crypto: bool) -> float:
    if not math.isfinite(raw_qty) or raw_qty <= 0.0 or not math.isfinite(price) or price <= 0.0:
        return 0.0
    if is_crypto:
        scale = 10**_CRYPTO_QTY_DECIMALS
        qty = math.floor(raw_qty * scale) / scale
        return qty if (qty * price) >= _CRYPTO_MIN_NOTIONAL else 0.0
    floored = math.floor(raw_qty)
    return float(floored) if floored >= 1 else 0.0


def _format_trade_shares(shares: float, is_crypto: bool) -> int | float:
    return round(float(shares), _CRYPTO_QTY_DECIMALS) if is_crypto else int(round(shares))


def _format_log_qty(qty: float, is_crypto: bool) -> str:
    if not is_crypto:
        return str(int(round(qty)))
    return f"{qty:.{_CRYPTO_QTY_DECIMALS}f}".rstrip("0").rstrip(".") or "0"


def _build_price_lookup(df: pd.DataFrame) -> dict[date, tuple[float, float, float, float]]:
    return {
        row["date"]: (
            float(row["open"]),
            float(row["high"]),
            float(row["low"]),
            float(row["close"]),
        )
        for _, row in df.iterrows()
    }


def _compute_prior_atr_lookup(df: pd.DataFrame, period: int = _ATR_PERIOD) -> dict[date, float]:
    """Map each date D to the simple ATR(period) computed strictly from prior bars (< D)."""
    if df.empty or len(df) < period + 2:
        return {}
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr_series = tr.rolling(period).mean()
    dates = df["date"].tolist()
    result: dict[date, float] = {}
    for idx in range(period + 1, len(dates)):
        val = float(atr_series.iloc[idx - 1])
        if math.isfinite(val) and val > 0.0:
            result[dates[idx]] = val
    return result


def _compute_stop_price(
    ref_px: float,
    entry_atr: float,
    stop_loss_pct: float,
    stop_atr_mult: float,
) -> float | None:
    if stop_loss_pct > 0.0:
        return ref_px * (1.0 - (float(stop_loss_pct) / 100.0))
    if stop_atr_mult > 0.0 and entry_atr > 0.0:
        return max(0.0, ref_px - (float(stop_atr_mult) * entry_atr))
    return None


def _classify_exit_reason(card: DecisionCard, days_held: int, config: PolicyConfig) -> str:
    if days_held >= config.horizon:
        return "horizon_limit"
    if card.u_tilde is not None and card.u_tilde < config.exit_u_max:
        return "hysteresis_u"
    if card.e_hat is not None and card.e_hat < config.exit_e_max:
        return "hysteresis_e"
    return "hysteresis_u"


def _record_closed_trade(
    pos: _Position,
    exit_date: date,
    exit_price: float,
    holding_days: int,
    exit_reason: str,
    fee_rate: float,
) -> tuple[dict[str, Any], float, float, float]:
    notional = pos.shares * exit_price
    exit_fee = notional * fee_rate
    proceeds = notional - exit_fee
    net_pnl = proceeds - pos.entry_cost_total
    entry_avg_price = (pos.entry_notional_total / pos.shares) if pos.shares > 0 else 0.0
    net_return_pct = (net_pnl / pos.entry_cost_total * 100.0) if pos.entry_cost_total > 0.0 else 0.0
    trade = {
        "entry_date": pos.entry_date.isoformat(),
        "exit_date": exit_date.isoformat(),
        "symbol": pos.symbol,
        "shares": _format_trade_shares(pos.shares, is_crypto_symbol(pos.symbol)),
        "entry_avg_price": entry_avg_price,
        "exit_price": exit_price,
        "entry_cost": pos.entry_cost_total,
        "exit_proceeds": proceeds,
        "fees": pos.fees_paid + exit_fee,
        "net_pnl": net_pnl,
        "net_return_pct": net_return_pct,
        "holding_days": holding_days,
        "max_drawdown_pct": pos.max_drawdown_pct,
        "exit_reason": exit_reason,
    }
    return trade, proceeds, exit_fee, notional


def _filter_fresh_news(
    bounded_news: dict[str, list[dict[str, Any]]],
    fresh_start_et: datetime,
) -> dict[str, list[dict[str, Any]]]:
    fresh: dict[str, list[dict[str, Any]]] = {}
    for sym, items in bounded_news.items():
        kept = []
        for item in items:
            created_et = _to_et_datetime(item.get("created_at"))
            if created_et is not None and created_et >= fresh_start_et:
                kept.append(item)
        if kept:
            fresh[sym] = kept
    return fresh


def _compute_episode_metrics(
    trades: list[dict[str, Any]],
    total_new_candidates: int,
    evaluated_candidates: int,
    entered_trades: int,
    top_ups_count: int,
    skipped_slot_or_cash_cap: int,
) -> dict[str, Any]:
    trade_returns = [float(t["net_return_pct"]) for t in trades]
    trade_pnls = [float(t["net_pnl"]) for t in trades]
    holding_days_list = [int(t["holding_days"]) for t in trades]
    trade_mdds = [float(t["max_drawdown_pct"]) for t in trades]

    wins = [r for r in trade_returns if r > 0.0]
    losses = [r for r in trade_returns if r < 0.0]
    gross_profit = sum(p for p in trade_pnls if p > 0.0)
    gross_loss = abs(sum(p for p in trade_pnls if p < 0.0))

    avg_win = statistics.fmean(wins) if wins else 0.0
    avg_loss = statistics.fmean(losses) if losses else 0.0
    mean_ret = statistics.fmean(trade_returns) if trade_returns else 0.0
    median_ret = statistics.median(trade_returns) if trade_returns else 0.0
    if len(trade_returns) >= 2:
        std_ret = statistics.stdev(trade_returns)
        trade_sharpe = (mean_ret / std_ret) if std_ret > 0.0 else 0.0
    else:
        trade_sharpe = 0.0

    exit_reasons = {key: 0 for key in _EXIT_REASON_KEYS}
    for trade in trades:
        reason = str(trade.get("exit_reason") or "")
        exit_reasons[reason] = exit_reasons.get(reason, 0) + 1

    coverage_pct = (entered_trades / total_new_candidates * 100.0) if total_new_candidates > 0 else 0.0
    return {
        "total_new_candidates": total_new_candidates,
        "evaluated_candidates": evaluated_candidates,
        "entered_trades": entered_trades,
        "coverage_pct": coverage_pct,
        "top_ups_count": top_ups_count,
        "skipped_slot_or_cash_cap": skipped_slot_or_cash_cap,
        "win_rate_pct": (len(wins) / len(trade_returns) * 100.0) if trade_returns else 0.0,
        "profit_factor": (gross_profit / gross_loss) if gross_loss > 0.0 else None,
        "payoff_ratio": (avg_win / abs(avg_loss)) if wins and losses and avg_loss != 0.0 else None,
        "expectancy_pct": mean_ret,
        "mean_trade_return_pct": mean_ret,
        "mean_net_return_pct": mean_ret,
        "median_net_return_pct": median_ret,
        "best_trade_pct": max(trade_returns) if trade_returns else 0.0,
        "worst_trade_pct": min(trade_returns) if trade_returns else 0.0,
        "trade_sharpe": trade_sharpe,
        "event_sharpe": trade_sharpe,
        "avg_holding_days": statistics.fmean(holding_days_list) if holding_days_list else 0.0,
        "median_holding_days": statistics.median(holding_days_list) if holding_days_list else 0.0,
        "min_holding_days": min(holding_days_list) if holding_days_list else 0,
        "max_holding_days": max(holding_days_list) if holding_days_list else 0,
        "total_position_days": sum(holding_days_list),
        "exit_reasons": exit_reasons,
        "avg_trade_mdd_pct": statistics.fmean(trade_mdds) if trade_mdds else 0.0,
    }


def run_backtest(
    symbols: list[str],
    trading_days: list[date],
    bars_by_symbol: dict[str, pd.DataFrame],
    spy_bars: pd.DataFrame,
    config: PolicyConfig | None = None,
    mode: str = "fbpa",
    starting_equity: float = DEFAULT_STARTING_EQUITY,
    compound: bool = True,
    max_candidates_per_day: int = DEFAULT_MAX_CANDIDATES_PER_DAY,
    max_news_symbols: int = DEFAULT_MAX_NEWS_SYMBOLS,
    deidentify: bool = False,
    deepseek_api_key: str = "",
    deepseek_model: str = DEFAULT_DEEPSEEK_MODEL,
    news_client=None,
    llm_caller: LLMCaller | None = None,
    log: logging.Logger | None = None,
    finbert_model: str = DEFAULT_FINBERT_MODEL,
    finbert_device: str = "auto",
    finbert_scorer: FinbertScorer | None = None,
    hf_llm_model: str = DEFAULT_HF_LLM_MODEL,
    hf_llm_device: str = "auto",
    hf_llm_caller: LLMCaller | None = None,
    stop_loss_pct: float = 0.0,
    trailing_stop: bool = False,
    stop_atr_mult: float = 0.0,
) -> dict[str, Any]:
    """Simulate a point-in-time FBPA swing portfolio with next-open execution."""
    mode_key = mode.strip().lower()
    if mode_key not in _VALID_MODES:
        raise ValueError(
            f"Unsupported mode '{mode}'. Expected 'fbpa', 'no-news', 'finbert', 'hybrid', or 'rules-only'."
        )
    if starting_equity <= 0.0 or not math.isfinite(starting_equity):
        raise ValueError("starting_equity must be a positive finite number.")

    cfg = config or PolicyConfig()
    if cfg.horizon < 1:
        raise ValueError("horizon must be >= 1.")
    if cfg.max_positions < 1:
        raise ValueError("max_positions must be >= 1.")
    if cfg.fee_bps < 0.0 or not math.isfinite(cfg.fee_bps):
        raise ValueError("fee_bps must be a non-negative finite number.")
    if not math.isfinite(stop_loss_pct) or stop_loss_pct < 0.0 or stop_loss_pct >= 100.0:
        raise ValueError("stop_loss_pct must be in [0, 100).")
    if not math.isfinite(stop_atr_mult) or stop_atr_mult < 0.0:
        raise ValueError("stop_atr_mult must be a non-negative finite number.")
    if stop_loss_pct > 0.0 and stop_atr_mult > 0.0:
        raise ValueError("Cannot specify both stop_loss_pct and stop_atr_mult.")
    if trailing_stop and stop_loss_pct <= 0.0 and stop_atr_mult <= 0.0:
        raise ValueError("trailing_stop requires stop_loss_pct > 0 or stop_atr_mult > 0.")

    active_finbert_scorer: FinbertScorer | None = None
    if mode_key in ("finbert", "hybrid"):
        active_finbert_scorer = (
            finbert_scorer
            if finbert_scorer is not None
            else load_finbert_scorer(finbert_model, finbert_device)
        )

    active_hf_llm_caller: LLMCaller | None = None
    if mode_key == "hybrid":
        active_hf_llm_caller = (
            hf_llm_caller
            if hf_llm_caller is not None
            else load_hf_llm_caller(hf_llm_model, hf_llm_device)
        )

    active_log = log or logger
    fee_rate = float(cfg.fee_bps) / 10_000.0
    eval_days = sorted({_to_date(d) for d in trading_days})
    universe_symbols = _clean_symbols(symbols)
    has_crypto = any(is_crypto_symbol(sym) for sym in universe_symbols)
    periods_per_year = _CRYPTO_TRADING_DAYS_PER_YEAR if has_crypto else _TRADING_DAYS_PER_YEAR

    norm_bars: dict[str, pd.DataFrame] = {}
    price_lookup: dict[str, dict[date, tuple[float, float, float, float]]] = {}
    atr_lookup: dict[str, dict[date, float]] = {}
    for sym in universe_symbols:
        df = _normalize_bar_frame(bars_by_symbol.get(sym, pd.DataFrame(columns=_BAR_COLUMNS)))
        if not df.empty:
            norm_bars[sym] = df
            price_lookup[sym] = _build_price_lookup(df)
            if stop_atr_mult > 0.0:
                atr_lookup[sym] = _compute_prior_atr_lookup(df)
    spy_df = _normalize_bar_frame(spy_bars)

    cash = float(starting_equity)
    positions: dict[str, _Position] = {}
    pending_orders: list[_PendingOrder] = []
    trades: list[dict[str, Any]] = []
    equity_curve: list[dict[str, Any]] = []
    pos_counts: list[int] = []
    exposure_pcts: list[float] = []
    exposed_days = 0
    total_fees = 0.0
    total_traded_notional = 0.0
    total_new_candidates = 0
    evaluated_candidates = 0
    entered_trades = 0
    top_ups_count = 0
    skipped_slot_or_cash_cap = 0
    fallback_count = 0
    fact_cache: dict[tuple[Any, ...], Any] = {}

    prefetched_news: dict[str, list[dict]] = {}
    if mode_key != "rules-only" and len(eval_days) >= 2:
        news_start_et = (
            datetime(eval_days[0].year, eval_days[0].month, eval_days[0].day, 16, 0, tzinfo=ET_TZ)
            - timedelta(days=3)
        )
        news_end_et = (
            datetime(eval_days[-2].year, eval_days[-2].month, eval_days[-2].day, 23, 59, 59, tzinfo=timezone.utc)
            if has_crypto
            else datetime(eval_days[-2].year, eval_days[-2].month, eval_days[-2].day, 16, 0, tzinfo=ET_TZ)
        )
        active_log.info(
            "Pre-fetching Alpaca news for %d symbol(s) (%s to %s)...",
            len(universe_symbols),
            news_start_et.date().isoformat(),
            news_end_et.date().isoformat(),
        )
        prefetched_news = fetch_bounded_news(
            news_client,
            universe_symbols,
            news_start_et,
            news_end_et,
            max_news_symbols=max_news_symbols,
        )
        total_articles = sum(len(items) for items in prefetched_news.values())
        active_sym_count = sum(1 for items in prefetched_news.values() if items)
        active_log.info(
            "Pre-fetched %d news item(s) across %d symbol(s).",
            total_articles,
            active_sym_count,
        )

    last_idx = len(eval_days) - 1
    for idx, day_d in enumerate(eval_days):
        # Advance active trading-bar counts for open positions whose market is open today.
        for sym, pos in positions.items():
            if day_d > pos.entry_date and price_lookup.get(sym, {}).get(day_d) is not None:
                pos.active_bars_held += 1

        # Morning D open: execute Sells first to free slots and cash, then Buys/TopUps in rank order;
        # keep orders deferred when an asset's market is closed on day_d (e.g. equities on weekends).
        deferred_orders: list[_PendingOrder] = []
        if pending_orders:
            ready_sells: list[_PendingOrder] = []
            ready_entries: list[_PendingOrder] = []
            for order in pending_orders:
                bar_pair = price_lookup.get(order.symbol, {}).get(day_d)
                if bar_pair is None or bar_pair[0] <= 0.0:
                    if order.action == "Buy" or order.symbol in positions:
                        deferred_orders.append(order)
                    continue
                if order.action == "Sell":
                    ready_sells.append(order)
                else:
                    ready_entries.append(order)
            ready_entries.sort(key=lambda item: item.rank)
            pending_orders = []

            for order in ready_sells:
                pos = positions.get(order.symbol)
                bar_pair = price_lookup.get(order.symbol, {}).get(day_d)
                if pos is None or bar_pair is None or bar_pair[0] <= 0.0:
                    continue
                open_px = bar_pair[0]
                trade, proceeds, exit_fee, notional = _record_closed_trade(
                    pos=pos,
                    exit_date=day_d,
                    exit_price=open_px,
                    holding_days=pos.active_bars_held,
                    exit_reason=order.exit_reason,
                    fee_rate=fee_rate,
                )
                cash += proceeds
                total_fees += exit_fee
                total_traded_notional += notional
                trades.append(trade)
                del positions[order.symbol]
                active_log.debug(
                    "%s SELL %s qty=%s px=%.4f pnl=%.2f reason=%s",
                    day_d,
                    order.symbol,
                    trade["shares"],
                    open_px,
                    trade["net_pnl"],
                    order.exit_reason,
                )

            for order in ready_entries:
                bar_pair = price_lookup.get(order.symbol, {}).get(day_d)
                if bar_pair is None or bar_pair[0] <= 0.0:
                    skipped_slot_or_cash_cap += 1
                    continue
                open_px = bar_pair[0]
                sym_is_crypto = is_crypto_symbol(order.symbol)
                unit_cost = open_px * (1.0 + fee_rate)
                max_affordable = _round_qty(cash / unit_cost, open_px, sym_is_crypto) if unit_cost > 0.0 else 0.0
                qty = _round_qty(min(order.planned_shares, max_affordable), open_px, sym_is_crypto)

                if order.action == "Buy":
                    if order.symbol in positions or len(positions) >= cfg.max_positions or qty <= 0.0:
                        skipped_slot_or_cash_cap += 1
                        continue
                    notional = qty * open_px
                    fee = notional * fee_rate
                    cash = max(0.0, cash - (notional + fee))
                    total_fees += fee
                    total_traded_notional += notional
                    entered_trades += 1
                    card = replace(order.card, entry_date=day_d, days_held=0)
                    positions[order.symbol] = _Position(
                        symbol=order.symbol,
                        shares=qty,
                        entry_date=day_d,
                        entry_day_idx=idx,
                        entry_notional_total=notional,
                        entry_cost_total=notional + fee,
                        fees_paid=fee,
                        peak_close=0.0,
                        max_drawdown_pct=0.0,
                        card=card,
                        entry_atr=atr_lookup.get(order.symbol, {}).get(day_d, 0.0),
                        active_bars_held=0,
                        last_close=open_px,
                    )
                    active_log.debug(
                        "%s BUY %s qty=%s px=%.4f fee=%.2f",
                        day_d,
                        order.symbol,
                        _format_log_qty(qty, sym_is_crypto),
                        open_px,
                        fee,
                    )
                else:
                    pos = positions.get(order.symbol)
                    if pos is None:
                        continue
                    # Preserve initial entry_date and active bar clock across top-ups.
                    pos.card = replace(order.card, entry_date=pos.entry_date, days_held=pos.active_bars_held)
                    if qty <= 0.0:
                        skipped_slot_or_cash_cap += 1
                        continue
                    notional = qty * open_px
                    fee = notional * fee_rate
                    cash = max(0.0, cash - (notional + fee))
                    total_fees += fee
                    total_traded_notional += notional
                    top_ups_count += 1
                    pos.shares += qty
                    pos.entry_notional_total += notional
                    pos.entry_cost_total += notional + fee
                    pos.fees_paid += fee
                    if stop_atr_mult > 0.0:
                        new_atr = atr_lookup.get(order.symbol, {}).get(day_d, 0.0)
                        if new_atr > 0.0:
                            pos.entry_atr = new_atr
                    active_log.debug(
                        "%s TOPUP %s qty=%s px=%.4f fee=%.2f",
                        day_d,
                        order.symbol,
                        _format_log_qty(qty, sym_is_crypto),
                        open_px,
                        fee,
                    )

        # Intraday D protective stop-loss check against daily Open (gap fill) and Low.
        if (stop_loss_pct > 0.0 or stop_atr_mult > 0.0) and positions:
            for sym in sorted(list(positions.keys())):
                pos = positions[sym]
                bar_tuple = price_lookup.get(sym, {}).get(day_d)
                if bar_tuple is None:
                    continue
                open_px, _, low_px, _ = bar_tuple
                if open_px <= 0.0 or low_px <= 0.0:
                    continue
                entry_avg = pos.entry_notional_total / pos.shares if pos.shares > 0.0 else open_px
                ref_px = max(entry_avg, pos.peak_close) if trailing_stop else entry_avg
                stop_px = _compute_stop_price(ref_px, pos.entry_atr, stop_loss_pct, stop_atr_mult)
                if stop_px is None or stop_px <= 0.0:
                    continue
                if open_px <= stop_px:
                    fill_px = open_px
                elif low_px <= stop_px:
                    fill_px = stop_px
                else:
                    continue

                dd_ref = pos.peak_close if pos.peak_close > 0.0 else entry_avg
                if dd_ref > 0.0 and fill_px < dd_ref:
                    pos.max_drawdown_pct = max(pos.max_drawdown_pct, ((dd_ref - fill_px) / dd_ref) * 100.0)

                trade, proceeds, exit_fee, notional = _record_closed_trade(
                    pos=pos,
                    exit_date=day_d,
                    exit_price=fill_px,
                    holding_days=pos.active_bars_held + 1,
                    exit_reason="stop_loss",
                    fee_rate=fee_rate,
                )
                cash += proceeds
                total_fees += exit_fee
                total_traded_notional += notional
                trades.append(trade)
                del positions[sym]
                deferred_orders = [o for o in deferred_orders if o.symbol != sym]
                active_log.debug(
                    "%s STOP %s qty=%s px=%.4f pnl=%.2f stop=%.4f",
                    day_d,
                    sym,
                    trade["shares"],
                    fill_px,
                    trade["net_pnl"],
                    stop_px,
                )

        # Close D mark-to-market and intra-trade drawdown tracking.
        invested_d = 0.0
        close_prices_d: dict[str, float] = {}
        for sym, pos in positions.items():
            bar_tuple = price_lookup.get(sym, {}).get(day_d)
            if bar_tuple is not None:
                close_px = bar_tuple[3]
                pos.last_close = close_px
                if pos.peak_close <= 0.0 or close_px >= pos.peak_close:
                    pos.peak_close = close_px
                else:
                    dd_pct = ((pos.peak_close - close_px) / pos.peak_close) * 100.0
                    pos.max_drawdown_pct = max(pos.max_drawdown_pct, dd_pct)
            else:
                close_px = pos.last_close if pos.last_close > 0.0 else (
                    pos.peak_close if pos.peak_close > 0.0 else pos.entry_notional_total / pos.shares
                )
            close_prices_d[sym] = close_px
            invested_d += pos.shares * close_px

        equity_d = cash + invested_d
        pos_count_d = len(positions)
        if pos_count_d > 0:
            exposed_days += 1
        pos_counts.append(pos_count_d)
        exposure_pcts.append((invested_d / equity_d * 100.0) if equity_d > 0.0 else 0.0)
        equity_curve.append(
            {
                "date": day_d.isoformat(),
                "equity": equity_d,
                "cash": cash,
                "invested": invested_d,
                "positions": pos_count_d,
            }
        )

        # Final day settlement at latest available close <= trading_days[-1].
        if idx == last_idx:
            for sym in sorted(list(positions.keys())):
                pos = positions[sym]
                close_px = close_prices_d[sym]
                trade, proceeds, exit_fee, notional = _record_closed_trade(
                    pos=pos,
                    exit_date=day_d,
                    exit_price=close_px,
                    holding_days=pos.active_bars_held + 1,
                    exit_reason="window_end",
                    fee_rate=fee_rate,
                )
                cash += proceeds
                total_fees += exit_fee
                total_traded_notional += notional
                trades.append(trade)
                del positions[sym]
            if trades:
                equity_curve[-1]["equity"] = cash
                equity_curve[-1]["cash"] = cash
                equity_curve[-1]["invested"] = 0.0
                equity_curve[-1]["positions"] = 0
            active_log.info(
                "[%d/%d] %s | equity=$%s | open=0 | settled final day",
                idx + 1,
                len(eval_days),
                day_d.isoformat(),
                f"{equity_curve[-1]['equity']:,.2f}",
            )
            continue

        if mode_key == "rules-only":
            active_log.info(
                "[%d/%d] %s | equity=$%s | open=%d | rules-only",
                idx + 1,
                len(eval_days),
                day_d.isoformat(),
                f"{equity_d:,.2f}",
                len(positions),
            )
            pending_orders = deferred_orders
            continue

        # Post-close D decisions strictly bounded to 16:00 ET (equities) / 23:59:59 UTC (crypto).
        window_end_et = datetime(day_d.year, day_d.month, day_d.day, 16, 0, tzinfo=ET_TZ)
        window_start_et = window_end_et - timedelta(days=3)
        fresh_start_et = window_end_et - timedelta(days=1)
        bounded_news_eq = _slice_news_window(prefetched_news, window_start_et, window_end_et)
        if has_crypto:
            window_end_utc = datetime(day_d.year, day_d.month, day_d.day, 23, 59, 59, tzinfo=timezone.utc)
            window_start_utc = window_end_utc - timedelta(days=3)
            fresh_start_utc = window_end_utc - timedelta(days=1)
            bounded_news_cr = _slice_news_window(prefetched_news, window_start_utc, window_end_utc)
        else:
            bounded_news_cr = {}
            fresh_start_utc = fresh_start_et

        include_news = mode_key in ("fbpa", "finbert", "hybrid")
        sizing_equity = equity_d if compound else float(starting_equity)
        next_orders: list[_PendingOrder] = list(deferred_orders)
        deferred_buy_count = sum(1 for order in deferred_orders if order.action == "Buy")
        pending_sells_count = 0
        held_eval_count = 0
        queued_buys_count = 0
        day_fallbacks = 0
        first_fallback_msg = ""
        day_fact_evals = 0
        cache_size_start = len(fact_cache)

        # 1. Re-evaluate open positions that have a bar on day_d first so sells free slots for new entries.
        for sym in sorted(positions.keys()):
            if price_lookup.get(sym, {}).get(day_d) is None:
                continue
            pos = positions[sym]
            close_px = close_prices_d[sym]
            days_held = pos.active_bars_held
            current_weight = (pos.shares * close_px / equity_d) if equity_d > 0.0 else 0.0
            sym_is_crypto = is_crypto_symbol(sym)
            sym_news = bounded_news_cr if sym_is_crypto else bounded_news_eq
            snap = build_causal_snapshot(
                symbol=sym,
                as_of_date=day_d,
                stock_bars=norm_bars.get(sym, pd.DataFrame(columns=_BAR_COLUMNS)),
                spy_bars=spy_df,
                raw_news=sym_news.get(sym, []),
                prior_card=pos.card,
                current_weight=current_weight,
                deidentify=deidentify,
                include_news=include_news,
                days_held=days_held,
            )
            held_eval_count += 1
            if include_news:
                day_fact_evals += 1
            action, target_weight, card, used_fallback = evaluate_snapshot(
                snapshot=snap,
                api_key=deepseek_api_key,
                model=finbert_model if mode_key in ("finbert", "hybrid") else deepseek_model,
                mode=mode_key,
                config=cfg,
                open_positions=len(positions) - pending_sells_count,
                llm_caller=llm_caller,
                finbert_scorer=active_finbert_scorer,
                fact_cache=fact_cache,
                hf_llm_caller=active_hf_llm_caller,
                hf_llm_model=hf_llm_model,
            )
            if used_fallback:
                fallback_count += 1
                day_fallbacks += 1
                if not first_fallback_msg:
                    first_fallback_msg = card.rationale
            if action == "Sell":
                reason = _classify_exit_reason(card, days_held, cfg)
                pending_sells_count += 1
                next_orders.append(
                    _PendingOrder(
                        symbol=sym,
                        action="Sell",
                        planned_shares=pos.shares,
                        rank=0,
                        card=card,
                        exit_reason=reason,
                    )
                )
            elif action == "TopUp" and close_px > 0.0:
                entry_avg = (pos.entry_notional_total / pos.shares) if pos.shares > 0.0 else 0.0
                if entry_avg > 0.0 and close_px < entry_avg:
                    pos.card = replace(
                        card,
                        entry_date=pos.entry_date,
                        days_held=days_held,
                        action="Hold",
                        target_weight=current_weight,
                    )
                else:
                    target_shares = _round_qty((target_weight * sizing_equity) / close_px, close_px, sym_is_crypto)
                    shortfall = _round_qty(target_shares - pos.shares, close_px, sym_is_crypto)
                    if shortfall > 0.0:
                        next_orders.append(
                            _PendingOrder(
                                symbol=sym,
                                action="TopUp",
                                planned_shares=shortfall,
                                rank=len(next_orders),
                                card=card,
                            )
                        )
                    else:
                        pos.card = replace(card, entry_date=pos.entry_date, days_held=days_held)
            else:
                pos.card = replace(card, entry_date=pos.entry_date, days_held=days_held)

        # 2. Screen fresh-news candidates and evaluate up to max_candidates_per_day.
        fresh_eq = _filter_fresh_news(bounded_news_eq, fresh_start_et)
        fresh_cr = _filter_fresh_news(bounded_news_cr, fresh_start_utc) if has_crypto else {}
        fresh_news = {
            sym: items
            for sym in universe_symbols
            for items in [fresh_cr.get(sym) if is_crypto_symbol(sym) else fresh_eq.get(sym)]
            if items
        }
        held_or_deferred = set(positions.keys()) | {o.symbol for o in deferred_orders if o.action == "Buy"}
        ranked_candidates = rank_daily_candidates(
            day_d=day_d,
            bars_by_symbol=norm_bars,
            spy_bars=spy_df,
            news_by_symbol=fresh_news,
            held_symbols=held_or_deferred,
            max_candidates_per_day=max_candidates_per_day,
        )
        total_new_candidates += len(ranked_candidates)
        projected_open = len(positions) - pending_sells_count + deferred_buy_count

        for rank_idx, sym in enumerate(ranked_candidates):
            bar_tuple = price_lookup.get(sym, {}).get(day_d)
            if bar_tuple is None or bar_tuple[3] <= 0.0:
                continue
            close_px = bar_tuple[3]
            evaluated_candidates += 1
            if include_news:
                day_fact_evals += 1
            sym_is_crypto = is_crypto_symbol(sym)
            sym_news = bounded_news_cr if sym_is_crypto else bounded_news_eq
            snap = build_causal_snapshot(
                symbol=sym,
                as_of_date=day_d,
                stock_bars=norm_bars.get(sym, pd.DataFrame(columns=_BAR_COLUMNS)),
                spy_bars=spy_df,
                raw_news=sym_news.get(sym, []),
                prior_card=None,
                current_weight=0.0,
                deidentify=deidentify,
                include_news=include_news,
                days_held=0,
            )
            action, target_weight, card, used_fallback = evaluate_snapshot(
                snapshot=snap,
                api_key=deepseek_api_key,
                model=finbert_model if mode_key in ("finbert", "hybrid") else deepseek_model,
                mode=mode_key,
                config=cfg,
                open_positions=projected_open,
                llm_caller=llm_caller,
                finbert_scorer=active_finbert_scorer,
                fact_cache=fact_cache,
                hf_llm_caller=active_hf_llm_caller,
                hf_llm_model=hf_llm_model,
            )
            if used_fallback:
                fallback_count += 1
                day_fallbacks += 1
                if not first_fallback_msg:
                    first_fallback_msg = card.rationale
            if action == "Buy":
                planned_shares = _round_qty((target_weight * sizing_equity) / close_px, close_px, sym_is_crypto)
                if planned_shares > 0.0:
                    projected_open += 1
                    queued_buys_count += 1
                    next_orders.append(
                        _PendingOrder(
                            symbol=sym,
                            action="Buy",
                            planned_shares=planned_shares,
                            rank=100 + rank_idx,
                            card=card,
                        )
                    )
                else:
                    skipped_slot_or_cash_cap += 1

        day_cache_misses = len(fact_cache) - cache_size_start
        day_cache_hits = max(0, (day_fact_evals - day_fallbacks) - day_cache_misses)
        if day_fallbacks > 0:
            active_log.warning(
                "[%d/%d] %s | %d evaluation fallback(s) (first: %s)",
                idx + 1,
                len(eval_days),
                day_d.isoformat(),
                day_fallbacks,
                first_fallback_msg,
            )
        active_log.info(
            "[%d/%d] %s | equity=$%s | open=%d | held=%d | cand=%d | buys=%d | sells=%d | cache_hits=%d | fallbacks=%d",
            idx + 1,
            len(eval_days),
            day_d.isoformat(),
            f"{equity_d:,.2f}",
            len(positions),
            held_eval_count,
            len(ranked_candidates),
            queued_buys_count,
            pending_sells_count,
            day_cache_hits,
            day_fallbacks,
        )
        pending_orders = next_orders

    trade_pnls = [float(t["net_pnl"]) for t in trades]
    portfolio_metrics = _compute_equity_metrics(
        equity_curve=equity_curve,
        starting_equity=starting_equity,
        total_fees=total_fees,
        trade_pnls=trade_pnls,
        exposed_days=exposed_days,
        exposure_pcts=exposure_pcts,
        periods_per_year=periods_per_year,
    )
    portfolio_metrics.pop("equity_curve", None)

    benchmarks = simulate_spy_benchmarks(
        spy_bars=spy_df,
        trading_days=eval_days,
        starting_equity=starting_equity,
        fee_bps=cfg.fee_bps,
        periods_per_year=periods_per_year,
    )
    spy_bh_ret = float(benchmarks["buy_and_hold"]["total_net_return_pct"])
    avg_equity = (
        statistics.fmean(float(row["equity"]) for row in equity_curve)
        if equity_curve
        else float(starting_equity)
    )
    portfolio_metrics.update(
        {
            "mode": mode_key,
            "excess_return_vs_spy_pct": float(portfolio_metrics["total_net_return_pct"]) - spy_bh_ret,
            "total_fees_paid": float(total_fees),
            "fee_drag_pct": (float(total_fees) / float(starting_equity) * 100.0),
            "avg_concurrent_positions": statistics.fmean(pos_counts) if pos_counts else 0.0,
            "max_concurrent_positions": max(pos_counts) if pos_counts else 0,
            "turnover_pct": (total_traded_notional / avg_equity * 100.0) if avg_equity > 0.0 else 0.0,
            "fallback_count": fallback_count,
        }
    )

    episode_metrics = _compute_episode_metrics(
        trades=trades,
        total_new_candidates=total_new_candidates,
        evaluated_candidates=evaluated_candidates,
        entered_trades=entered_trades,
        top_ups_count=top_ups_count,
        skipped_slot_or_cash_cap=skipped_slot_or_cash_cap,
    )
    return {
        "portfolio": portfolio_metrics,
        "episodes": episode_metrics,
        "benchmarks": benchmarks,
        "trades": trades,
        "equity_curve": equity_curve,
    }


def _parse_cli_date(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value.strip())
    raise ValueError(f"Invalid date value: {value!r}")


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the FBPA swing backtester."""
    parser = argparse.ArgumentParser(
        description="Point-in-time FBPA daily/multi-day swing trading backtester."
    )
    parser.add_argument("tickers", nargs="*", help="Optional explicit ticker symbols for smoke tests.")
    parser.add_argument(
        "--check",
        choices=("spus", "sp500", "crypto", "spus_and_crypto"),
        default=None,
        help="Universe constituent preset.",
    )
    parser.add_argument("--universe-file", default=None, help="Optional local CSV override for universe constituents.")
    parser.add_argument("--start", "--start-date", dest="start", type=date.fromisoformat, required=True, help="Start date (YYYY-MM-DD).")
    parser.add_argument("--end", "--end-date", dest="end", type=date.fromisoformat, required=True, help="End date (YYYY-MM-DD).")
    parser.add_argument("--horizon", type=int, default=5, help="Maximum holding horizon in trading days.")
    parser.add_argument("--equity", type=float, default=DEFAULT_STARTING_EQUITY, help="Starting account equity.")
    parser.add_argument("--no-compound", action="store_true", help="Size positions off starting equity instead of MTM equity.")
    parser.add_argument("--max-positions", type=int, default=5, help="Maximum concurrent open positions.")
    parser.add_argument("--fee-bps", type=float, default=DEFAULT_FEE_BPS, help="One-sided transaction fee in bps.")
    parser.add_argument("--stop-loss-pct", type=float, default=0.0, help="Optional protective stop-loss %% in (0, 100); 0 disables.")
    parser.add_argument("--stop-atr-mult", type=float, default=0.0, help="Optional 14-day ATR stop multiplier (> 0; mutually exclusive with --stop-loss-pct).")
    parser.add_argument("--trailing-stop", action="store_true", help="Trail stop from highest prior close instead of average entry price.")
    parser.add_argument("--max-candidates-per-day", type=int, default=DEFAULT_MAX_CANDIDATES_PER_DAY, help="Max fresh-news candidates evaluated per day.")
    parser.add_argument("--max-news-symbols", type=int, default=DEFAULT_MAX_NEWS_SYMBOLS, help="Max tagged symbols allowed per news article.")
    parser.add_argument("--k-samples", type=int, default=3, help="Number of Portfolio Manager samples per evaluation.")
    parser.add_argument("--temperature", type=float, default=0.3, help="Portfolio Manager sampling temperature.")
    parser.add_argument("--delta-0", type=float, default=0.005, help="Upside calibration offset delta_0.")
    parser.add_argument("--lambda-mom", type=float, default=0.12, help="5-day excess return momentum coefficient.")
    parser.add_argument("--entry-u-min", type=float, default=0.52, help="Minimum calibrated upside probability for entry.")
    parser.add_argument("--entry-e-min", type=float, default=0.15, help="Minimum median expected net return pct for entry.")
    parser.add_argument("--entry-worst-min", type=float, default=0.18, help="Minimum worst-case expected net return pct for entry.")
    parser.add_argument("--high-u-min", type=float, default=0.57, help="Calibrated upside threshold for full 1.0x slot sizing.")
    parser.add_argument("--exit-u-max", type=float, default=0.45, help="Hysteretic exit floor on calibrated upside probability.")
    parser.add_argument("--exit-e-max", type=float, default=-0.10, help="Hysteretic exit floor on median expected net return pct.")
    parser.add_argument("--mode", choices=("fbpa", "no-news", "finbert", "hybrid", "rules-only"), default="fbpa", help="Backtest mode.")
    parser.add_argument("--deidentify", action="store_true", help="Mask ticker symbols in news text before LLM calls.")
    parser.add_argument("--feed", choices=("sip", "iex"), default="sip", help="Alpaca historical bar data feed.")
    parser.add_argument("--deepseek-model", default=DEFAULT_DEEPSEEK_MODEL, help="DeepSeek model identifier.")
    parser.add_argument("--finbert-model", default=DEFAULT_FINBERT_MODEL, help="HuggingFace FinBERT model identifier(s), comma-separated.")
    parser.add_argument("--finbert-device", choices=("auto", "cpu", "cuda", "mps"), default="auto", help="Device for local FinBERT inference.")
    parser.add_argument("--hf-llm-model", default=DEFAULT_HF_LLM_MODEL, help="HuggingFace causal instruct model identifier for --mode hybrid.")
    parser.add_argument("--hf-llm-device", choices=("auto", "cpu", "cuda", "mps"), default="auto", help="Device for local HuggingFace LLM inference in --mode hybrid.")
    parser.add_argument("--csv", default=None, help="Optional path to export closed trades CSV.")
    parser.add_argument("--json", action="store_true", help="Print strict JSON report to stdout.")
    parser.add_argument("--log-file", default=None, help="Optional custom path for DEBUG execution log.")
    parser.add_argument("--no-log-file", action="store_true", help="Disable writing a .log file.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable DEBUG logging on stderr.")
    parser.add_argument("-q", "--quiet", action="store_true", help="Only emit WARNING/ERROR logs on stderr.")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    """Validate CLI flag combinations, bounds, and required credentials before network calls."""
    has_check = bool(args.check)
    has_tickers = bool(args.tickers)
    has_file = bool(args.universe_file)
    if has_check and has_tickers:
        raise ValueError("Cannot specify both --check and positional TICKERS.")
    if has_tickers and has_file:
        raise ValueError("Cannot specify both positional TICKERS and --universe-file.")
    if not has_check and not has_tickers and not has_file:
        raise ValueError("Specify --check {spus,sp500,crypto,spus_and_crypto}, --universe-file, or positional TICKERS.")

    start_date = _parse_cli_date(args.start)
    end_date = _parse_cli_date(args.end)
    if start_date > end_date:
        raise ValueError("start date must be <= end date.")

    if args.horizon < 1:
        raise ValueError("horizon must be >= 1.")
    if args.equity <= 0.0 or not math.isfinite(args.equity):
        raise ValueError("equity must be a positive finite number.")
    if args.max_positions < 1:
        raise ValueError("max_positions must be >= 1.")
    if args.fee_bps < 0.0 or not math.isfinite(args.fee_bps):
        raise ValueError("fee_bps must be a non-negative finite number.")
    if not math.isfinite(args.stop_loss_pct) or args.stop_loss_pct < 0.0 or args.stop_loss_pct >= 100.0:
        raise ValueError("stop_loss_pct must be in [0, 100).")
    if not math.isfinite(args.stop_atr_mult) or args.stop_atr_mult < 0.0:
        raise ValueError("stop_atr_mult must be a non-negative finite number.")
    if args.stop_loss_pct > 0.0 and args.stop_atr_mult > 0.0:
        raise ValueError("Cannot specify both --stop-loss-pct and --stop-atr-mult.")
    if args.trailing_stop and args.stop_loss_pct <= 0.0 and args.stop_atr_mult <= 0.0:
        raise ValueError("trailing_stop requires --stop-loss-pct > 0 or --stop-atr-mult > 0.")
    if args.max_candidates_per_day < 1:
        raise ValueError("max_candidates_per_day must be >= 1.")
    if args.max_news_symbols < 1:
        raise ValueError("max_news_symbols must be >= 1.")
    if args.k_samples < 1:
        raise ValueError("k_samples must be >= 1.")
    if args.temperature < 0.0 or not math.isfinite(args.temperature):
        raise ValueError("temperature must be a non-negative finite number.")

    mode_key = str(args.mode).strip().lower()
    if mode_key not in _VALID_MODES:
        raise ValueError(
            f"Unsupported mode '{args.mode}'. Expected 'fbpa', 'no-news', 'finbert', 'hybrid', or 'rules-only'."
        )
    if mode_key in ("fbpa", "no-news") and not (os.environ.get("DEEPSEEK_API_KEY") or "").strip():
        raise ValueError("DEEPSEEK_API_KEY is required for --mode fbpa and --mode no-news.")
    _parse_finbert_model_names(args.finbert_model)
    if not isinstance(args.hf_llm_model, str) or not args.hf_llm_model.strip():
        raise ValueError("hf_llm_model must be a non-empty string.")


def _fmt_num(value: float | None, suffix: str = "", decimals: int = 2) -> str:
    if value is None or not math.isfinite(value):
        return "N/A"
    return f"{value:.{decimals}f}{suffix}"


def _render_table(rows: list[list[str]], headers: list[str]) -> str:
    try:
        from tabulate import tabulate

        return tabulate(rows, headers=headers, tablefmt="github")
    except ImportError:
        widths = [len(h) for h in headers]
        for row in rows:
            for idx, cell in enumerate(row):
                widths[idx] = max(widths[idx], len(str(cell)))
        header_line = " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
        sep_line = "-+-".join("-" * widths[i] for i in range(len(headers)))
        body_lines = [
            " | ".join(str(cell).ljust(widths[i]) for i, cell in enumerate(row))
            for row in rows
        ]
        return "\n".join([header_line, sep_line, *body_lines])


def format_summary(report: dict[str, Any]) -> str:
    """Format portfolio, episode, and benchmark comparison tables (tabulate or plain-text fallback)."""
    portfolio = report["portfolio"]
    episodes = report["episodes"]
    benchmarks = report["benchmarks"]
    bh = benchmarks["buy_and_hold"]
    ma = benchmarks["ma20"]
    mode_label = str(portfolio.get("mode", "fbpa"))

    headers = ["Metric", f"Strategy ({mode_label})", "SPY Buy-and-Hold", "SPY 1/20-Day MA"]
    comp_rows = [
        ["Total Net Return", _fmt_num(portfolio["total_net_return_pct"], "%"), _fmt_num(bh["total_net_return_pct"], "%"), _fmt_num(ma["total_net_return_pct"], "%")],
        ["Exposure-Adj Return", _fmt_num(portfolio["exposure_adjusted_return_pct"], "%"), _fmt_num(bh["exposure_adjusted_return_pct"], "%"), _fmt_num(ma["exposure_adjusted_return_pct"], "%")],
        ["Exposed Days", str(portfolio["exposed_days"]), str(bh["exposed_days"]), str(ma["exposed_days"])],
        ["Avg Capital Exposure", _fmt_num(portfolio["avg_capital_exposure_pct"], "%"), _fmt_num(bh["avg_capital_exposure_pct"], "%"), _fmt_num(ma["avg_capital_exposure_pct"], "%")],
        ["Sharpe Ratio", _fmt_num(portfolio["sharpe_ratio"]), _fmt_num(bh["sharpe_ratio"]), _fmt_num(ma["sharpe_ratio"])],
        ["Sortino Ratio", _fmt_num(portfolio["sortino_ratio"]), _fmt_num(bh["sortino_ratio"]), _fmt_num(ma["sortino_ratio"])],
        ["Calmar Ratio", _fmt_num(portfolio["calmar_ratio"]), _fmt_num(bh["calmar_ratio"]), _fmt_num(ma["calmar_ratio"])],
        ["Profit Factor", _fmt_num(portfolio["profit_factor"]), _fmt_num(bh["profit_factor"]), _fmt_num(ma["profit_factor"])],
        ["Max Drawdown", _fmt_num(portfolio["max_drawdown_pct"], "%"), _fmt_num(bh["max_drawdown_pct"], "%"), _fmt_num(ma["max_drawdown_pct"], "%")],
    ]

    ep_rows = [
        ["Total Trades", str(portfolio["total_trades"])],
        ["Candidates (New / Eval)", f"{episodes['total_new_candidates']} / {episodes['evaluated_candidates']}"],
        ["Coverage", _fmt_num(episodes["coverage_pct"], "%")],
        ["Top-Ups / Skipped", f"{episodes['top_ups_count']} / {episodes['skipped_slot_or_cash_cap']}"],
        ["Win Rate", _fmt_num(episodes["win_rate_pct"], "%")],
        ["Mean Trade Return", _fmt_num(episodes["mean_trade_return_pct"], "%")],
        ["Trade Sharpe", _fmt_num(episodes["trade_sharpe"])],
        ["Avg Holding Days", _fmt_num(episodes["avg_holding_days"])],
        ["Avg Trade MDD", _fmt_num(episodes["avg_trade_mdd_pct"], "%")],
        ["Total Fees Paid", f"${portfolio['total_fees']:.2f} ({_fmt_num(portfolio['fee_drag_pct'], '%')})"],
        ["Turnover", _fmt_num(portfolio["turnover_pct"], "%")],
        ["Excess Return vs SPY", _fmt_num(portfolio["excess_return_vs_spy_pct"], "%")],
    ]

    return "\n".join(
        [
            "Benchmark Comparison",
            _render_table(comp_rows, headers),
            "",
            "Portfolio & Episode Summary",
            _render_table(ep_rows, ["Metric", "Value"]),
        ]
    )


def _default_log_path(now: datetime | None = None) -> str:
    stamp = (now or datetime.now(ET_TZ)).strftime("%Y%m%d_%H%M%S")
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_dir, "logs", f"backtest_{stamp}.log")


def _configure_logging(log_file: str | None, verbose: bool, quiet: bool) -> None:
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    console_level = logging.WARNING if quiet else (logging.DEBUG if verbose else logging.INFO)
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(console_level)
    console.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"))
    logger.addHandler(console)

    if log_file:
        parent = os.path.dirname(os.path.abspath(log_file))
        if parent:
            os.makedirs(parent, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(file_handler)


def _write_trades_csv(path: str, trades: list[dict[str, Any]]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=TRADE_CSV_COLUMNS)
        writer.writeheader()
        for trade in trades:
            writer.writerow({col: trade.get(col, "") for col in TRADE_CSV_COLUMNS})


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for the FBPA swing backtester."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        validate_args(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    log_path = None if args.no_log_file else (args.log_file or _default_log_path())
    _configure_logging(log_path, verbose=args.verbose, quiet=args.quiet)

    alpaca_key = os.environ.get("ALPACA_API_KEY") or os.environ.get("APCA_API_KEY_ID")
    alpaca_secret = os.environ.get("ALPACA_SECRET_KEY") or os.environ.get("APCA_API_SECRET_KEY")
    if not alpaca_key or not alpaca_secret:
        print("Error: Set ALPACA_API_KEY and ALPACA_SECRET_KEY environment variables.", file=sys.stderr)
        return 2

    trading_client = TradingClient(alpaca_key, alpaca_secret, paper=True)
    data_client = StockHistoricalDataClient(alpaca_key, alpaca_secret)
    news_client = NewsClient(alpaca_key, alpaca_secret)
    feed = DataFeed.SIP if args.feed == "sip" else DataFeed.IEX

    universe = resolve_universe(
        check=args.check,
        tickers=args.tickers or None,
        universe_file=args.universe_file,
        trading_client=trading_client,
    )
    start_date = _parse_cli_date(args.start)
    end_date = _parse_cli_date(args.end)
    logger.info(
        "Resolving universe and trading days (%s to %s | mode=%s | feed=%s)...",
        start_date.isoformat(),
        end_date.isoformat(),
        args.mode,
        args.feed,
    )
    trading_days = get_trading_days(data_client, start_date, end_date, feed, symbols=universe)
    bars_start = start_date - timedelta(days=DEFAULT_WARMUP_DAYS)
    logger.info(
        "Fetching daily bars for %d symbol(s) (%s to %s)...",
        len(universe),
        bars_start.isoformat(),
        end_date.isoformat(),
    )
    all_bars = fetch_daily_bars_batched(data_client, universe + ["SPY"], bars_start, end_date, feed)
    logger.info(
        "Loaded bars for %d/%d universe symbol(s) across %d trading day(s).",
        sum(1 for sym in universe if sym in all_bars),
        len(universe),
        len(trading_days),
    )
    spy_bars = (
        all_bars.get("SPY", pd.DataFrame(columns=_BAR_COLUMNS))
        if "SPY" in universe
        else all_bars.pop("SPY", pd.DataFrame(columns=_BAR_COLUMNS))
    )

    config = PolicyConfig(
        horizon=args.horizon,
        max_positions=args.max_positions,
        fee_bps=args.fee_bps,
        k_samples=args.k_samples,
        temperature=args.temperature,
        delta_0=args.delta_0,
        lambda_mom=args.lambda_mom,
        entry_u_min=args.entry_u_min,
        entry_e_min=args.entry_e_min,
        entry_worst_min=args.entry_worst_min,
        high_u_min=args.high_u_min,
        exit_u_max=args.exit_u_max,
        exit_e_max=args.exit_e_max,
    )

    report = run_backtest(
        symbols=universe,
        trading_days=trading_days,
        bars_by_symbol=all_bars,
        spy_bars=spy_bars,
        config=config,
        mode=args.mode,
        starting_equity=args.equity,
        compound=not args.no_compound,
        max_candidates_per_day=args.max_candidates_per_day,
        max_news_symbols=args.max_news_symbols,
        deidentify=args.deidentify,
        deepseek_api_key=(os.environ.get("DEEPSEEK_API_KEY") or "").strip(),
        deepseek_model=args.deepseek_model,
        finbert_model=args.finbert_model,
        finbert_device=args.finbert_device,
        hf_llm_model=args.hf_llm_model,
        hf_llm_device=args.hf_llm_device,
        stop_loss_pct=args.stop_loss_pct,
        trailing_stop=args.trailing_stop,
        stop_atr_mult=args.stop_atr_mult,
        news_client=news_client,
        log=logger,
    )

    if args.csv:
        _write_trades_csv(args.csv, report["trades"])

    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(format_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
