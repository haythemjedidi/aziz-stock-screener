"""Universe resolution for the FBPA daily/multi-day swing trading backtester."""

from __future__ import annotations

import csv
import io
import os
import time
import urllib.request

SPUS_HOLDINGS_URL = "https://www.sp-funds.com/wp-content/uploads/data/TidalFG_Holdings_SPUS.csv"
SP500_CONSTITUENTS_URL = (
    "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
)

_NON_TICKER_VALUES = frozenset({"CASH", "OTHER", "FGXXX", "USD"})
_TICKER_COLUMNS = ("StockTicker", "Symbol", "Ticker", "symbol", "ticker")
_ALLOWED_EXCHANGES = frozenset({"NASDAQ", "NYSE", "ARCA"})
_UNIVERSE_SOURCES = {
    "spus": (SPUS_HOLDINGS_URL, "spus_holdings.csv"),
    "sp500": (SP500_CONSTITUENTS_URL, "sp500_constituents.csv"),
}


def normalize_symbol(symbol: str) -> str:
    """Normalize a raw equity ticker symbol and filter non-ticker rows."""
    if not isinstance(symbol, str):
        return ""
    cleaned = symbol.strip().upper()
    if not cleaned or "&" in cleaned or any(ch.isspace() for ch in cleaned):
        return ""
    if cleaned in _NON_TICKER_VALUES:
        return ""
    return cleaned.replace("-", ".").replace("/", ".")


def load_tickers_from_csv(csv_text: str) -> list[str]:
    """Extract normalized, deduplicated ticker symbols from CSV text."""
    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))
    if not reader.fieldnames:
        return []

    column = next((col for col in _TICKER_COLUMNS if col in reader.fieldnames), None)
    if column is None:
        raise ValueError(f"CSV does not contain any recognized ticker column: {reader.fieldnames}")

    seen: set[str] = set()
    tickers: list[str] = []
    for row in reader:
        symbol = normalize_symbol(row.get(column) or "")
        if symbol and symbol not in seen:
            seen.add(symbol)
            tickers.append(symbol)
    return tickers


def _read_or_fetch_csv(
    check: str,
    cache_dir: str,
    cache_ttl_seconds: int,
) -> str:
    """Read cached universe CSV if within TTL, otherwise download and cache it."""
    url, cache_filename = _UNIVERSE_SOURCES[check]
    cache_path = os.path.join(cache_dir, cache_filename)

    if (
        cache_ttl_seconds > 0
        and os.path.isfile(cache_path)
        and (time.time() - os.path.getmtime(cache_path)) < cache_ttl_seconds
    ):
        with open(cache_path, encoding="utf-8") as fh:
            return fh.read()

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        csv_text = resp.read().decode("utf-8", errors="replace")

    os.makedirs(cache_dir, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as fh:
        fh.write(csv_text)
    return csv_text


def _filter_tradable_symbols(symbols: list[str], trading_client) -> list[str]:
    """Intersect resolved symbols with active tradable NASDAQ/NYSE/ARCA assets."""
    from alpaca.trading.enums import AssetClass, AssetStatus
    from alpaca.trading.requests import GetAssetsRequest

    req = GetAssetsRequest(status=AssetStatus.ACTIVE, asset_class=AssetClass.US_EQUITY)
    assets = trading_client.get_all_assets(req)

    tradable: set[str] = set()
    for asset in assets:
        if not getattr(asset, "tradable", False):
            continue
        status = getattr(asset, "status", None)
        if status is not None and getattr(status, "value", status) != AssetStatus.ACTIVE.value:
            continue
        asset_class = getattr(asset, "asset_class", None)
        if asset_class is not None and getattr(asset_class, "value", asset_class) != AssetClass.US_EQUITY.value:
            continue
        exchange = getattr(asset, "exchange", None)
        if getattr(exchange, "value", exchange) not in _ALLOWED_EXCHANGES:
            continue
        sym = normalize_symbol(getattr(asset, "symbol", ""))
        if sym:
            tradable.add(sym)

    return [sym for sym in symbols if sym in tradable]


def resolve_universe(
    check: str | None = None,
    tickers: list[str] | None = None,
    universe_file: str | None = None,
    trading_client=None,
    cache_dir: str = "/tmp",
    cache_ttl_seconds: int = 86_400,
) -> list[str]:
    """Resolve and optionally tradability-filter a stock universe."""
    if check is not None and tickers is not None:
        raise ValueError("Specify either 'check' or 'tickers', not both.")
    if check is None and tickers is None and universe_file is None:
        raise ValueError("Specify either 'check' ('spus'/'sp500') or 'tickers'.")

    if tickers is not None:
        if universe_file is not None:
            raise ValueError("Specify either 'tickers' or 'universe_file', not both.")
        seen: set[str] = set()
        resolved: list[str] = []
        for raw in tickers:
            sym = normalize_symbol(raw)
            if sym and sym not in seen:
                seen.add(sym)
                resolved.append(sym)
        if not resolved:
            raise ValueError("Explicit ticker list resolved to zero valid symbols.")
    else:
        if check is not None:
            check_key = check.strip().lower()
            if check_key not in _UNIVERSE_SOURCES:
                raise ValueError(f"Unsupported universe check '{check}'. Expected 'spus' or 'sp500'.")
        else:
            check_key = ""

        if universe_file is not None:
            with open(universe_file, encoding="utf-8") as fh:
                csv_text = fh.read()
        else:
            csv_text = _read_or_fetch_csv(check_key, cache_dir=cache_dir, cache_ttl_seconds=cache_ttl_seconds)

        resolved = load_tickers_from_csv(csv_text)

    if trading_client is not None:
        resolved = _filter_tradable_symbols(resolved, trading_client)

    return resolved
