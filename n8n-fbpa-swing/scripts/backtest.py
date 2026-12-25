"""Point-in-time Alpaca data loader, daily event screener, and SPY benchmarks."""

from __future__ import annotations

import math
import statistics
from datetime import date, datetime, time, timezone
from typing import Any

import pandas as pd
from alpaca.data.enums import DataFeed
from alpaca.data.requests import NewsRequest, StockBarsRequest
from alpaca.data.timeframe import TimeFrame

from scripts.fbpa_engine import ET_TZ

BARS_BATCH_SIZE = 200
NEWS_BATCH_SIZE = 50
DEFAULT_FEE_BPS = 10.0
DEFAULT_MAX_CANDIDATES_PER_DAY = 10
DEFAULT_MAX_NEWS_SYMBOLS = 3
_BAR_COLUMNS = ["date", "open", "high", "low", "close", "volume"]
_MIN_RVOL = 0.1
_MAX_RVOL = 20.0
_PRIOR_VOL_WINDOW = 20
_MA20_WINDOW = 20
_TRADING_DAYS_PER_YEAR = 252.0


def _to_date(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def _to_et_datetime(value: Any, assume_tz: timezone | Any = timezone.utc) -> datetime | None:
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
    return dt.astimezone(ET_TZ)


def _clean_symbols(symbols: list[str]) -> list[str]:
    return list(dict.fromkeys(sym.strip().upper() for sym in symbols if isinstance(sym, str) and sym.strip()))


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


def _bars_to_dataframe(raw_bars: list[Any], start_date: date, end_date: date) -> pd.DataFrame:
    rows: list[tuple[datetime, dict[str, Any]]] = []
    for bar in raw_bars:
        ts_et = _to_et_datetime(getattr(bar, "timestamp", None))
        if ts_et is None:
            continue
        bar_date = ts_et.date()
        if bar_date < start_date or bar_date > end_date:
            continue
        rows.append(
            (
                ts_et,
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
) -> dict[str, pd.DataFrame]:
    """Fetch daily Alpaca bars in batches of 200 and normalize columns/dates in ET."""
    clean_symbols = _clean_symbols(symbols)
    if not clean_symbols or end_date < start_date:
        return {}

    start_dt = datetime.combine(start_date, time(0, 0), tzinfo=ET_TZ)
    end_dt = datetime.combine(end_date, time(23, 59, 59), tzinfo=ET_TZ)
    result: dict[str, pd.DataFrame] = {}

    for i in range(0, len(clean_symbols), BARS_BATCH_SIZE):
        batch = clean_symbols[i : i + BARS_BATCH_SIZE]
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
            df = _bars_to_dataframe(sym_bars, start_date, end_date)
            if not df.empty:
                result[sym.strip().upper()] = df

    return result


def get_trading_days(
    data_client,
    start_date: date,
    end_date: date,
    feed: DataFeed,
) -> list[date]:
    """Return sorted unique US trading dates in [start_date, end_date] from SPY daily bars."""
    if end_date < start_date:
        return []
    bars_map = fetch_daily_bars_batched(data_client, ["SPY"], start_date, end_date, feed)
    spy_df = bars_map.get("SPY")
    if spy_df is None or spy_df.empty:
        return []
    return sorted({d for d in spy_df["date"].tolist() if start_date <= d <= end_date})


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

    seen_per_symbol: dict[str, set[tuple[str, str, str]]] = {sym: set() for sym in clean_symbols}

    for i in range(0, len(clean_symbols), NEWS_BATCH_SIZE):
        batch = clean_symbols[i : i + NEWS_BATCH_SIZE]
        page_token: str | None = None
        seen_tokens: set[str] = set()

        while True:
            req = NewsRequest(
                symbols=",".join(batch),
                start=start_et,
                end=end_et,
                sort="desc",
                page_token=page_token,
            )
            articles, next_token = _extract_news_page(news_client.get_news(req))

            for article in articles:
                art_symbols = _clean_symbols(list(getattr(article, "symbols", None) or []))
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

                for sym in art_symbols:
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
    """Rank unheld fresh-news candidates by |r_D - r_SPY_D| * clamped(RVOL) descending."""
    if max_candidates_per_day <= 0:
        return []

    cutoff = _to_date(day_d)
    held_norm = {s.strip().upper() for s in held_symbols}

    spy_df = _normalize_bar_frame(spy_bars, max_date=cutoff)
    if spy_df.empty or spy_df["date"].iloc[-1] != cutoff:
        return []
    spy_prior = spy_df[spy_df["date"] < cutoff]
    if spy_prior.empty:
        return []
    spy_prev_close = float(spy_prior["close"].iloc[-1])
    spy_close_d = float(spy_df["close"].iloc[-1])
    if spy_prev_close <= 0.0 or not math.isfinite(spy_prev_close) or not math.isfinite(spy_close_d):
        return []
    r_spy_d = (spy_close_d / spy_prev_close) - 1.0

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
        rvol = min(max(vol_d / avg_vol_20d, _MIN_RVOL), _MAX_RVOL)
        score = abs(r_d - r_spy_d) * rvol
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
) -> dict[str, Any]:
    ending_equity = float(equity_curve[-1]["equity"]) if equity_curve else float(starting_equity)
    total_return_pct = ((ending_equity / starting_equity) - 1.0) * 100.0
    n_days = len(equity_curve)
    if n_days > 0 and ending_equity > 0.0:
        annualized_return_pct = (((ending_equity / starting_equity) ** (_TRADING_DAYS_PER_YEAR / n_days)) - 1.0) * 100.0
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
        sharpe_ratio = (mean_r / std_r) * math.sqrt(_TRADING_DAYS_PER_YEAR) if std_r > 0.0 else 0.0
        downside = [min(r, 0.0) for r in daily_returns]
        downside_dev = math.sqrt(sum(d * d for d in downside) / len(downside))
        sortino_ratio: float | None = (
            (mean_r / downside_dev) * math.sqrt(_TRADING_DAYS_PER_YEAR) if downside_dev > 0.0 else None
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

    valid_days = [d for d in eval_days if d in bar_map]
    last_idx = len(valid_days) - 1
    for idx, day_d in enumerate(valid_days):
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

        invested = shares * close_px
        equity = cash + invested
        if shares > 0:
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
            if shares > 0:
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
    )


def simulate_spy_benchmarks(
    spy_bars: pd.DataFrame,
    trading_days: list[date],
    starting_equity: float = 100_000.0,
    fee_bps: float = DEFAULT_FEE_BPS,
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
        "buy_and_hold": _simulate_single_spy_rule(spy_df, eval_days, starting_equity, fee_rate, use_ma20=False),
        "ma20": _simulate_single_spy_rule(spy_df, eval_days, starting_equity, fee_rate, use_ma20=True),
    }
