import importlib.util
import os
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import URLError


def _load_scan_gappers():
    if importlib.util.find_spec("alpaca") is not None and importlib.util.find_spec("pandas") is not None:
        import n8n.aziz.scripts.scan_gappers as sg

        return sg

    fake_modules = {}
    if importlib.util.find_spec("pandas") is None:
        fake_pd = types.ModuleType("pandas")

        class _FakeDF:
            def __init__(self, rows=None):
                self.rows = rows or []
                self.empty = len(self.rows) == 0

        fake_pd.DataFrame = _FakeDF
        fake_modules["pandas"] = fake_pd

    if importlib.util.find_spec("alpaca") is None:
        for mod_name in (
            "alpaca",
            "alpaca.trading",
            "alpaca.trading.client",
            "alpaca.trading.requests",
            "alpaca.trading.enums",
            "alpaca.data",
            "alpaca.data.historical",
            "alpaca.data.requests",
            "alpaca.data.timeframe",
            "alpaca.data.enums",
        ):
            fake_modules[mod_name] = types.ModuleType(mod_name)

        for attr in ("TradingClient", "GetAssetsRequest", "AssetClass", "AssetStatus"):
            setattr(fake_modules["alpaca.trading.client"], attr, MagicMock())
            setattr(fake_modules["alpaca.trading.requests"], attr, MagicMock())
            setattr(fake_modules["alpaca.trading.enums"], attr, MagicMock())

        for attr in (
            "StockHistoricalDataClient",
            "NewsClient",
            "StockSnapshotRequest",
            "StockBarsRequest",
            "NewsRequest",
            "TimeFrame",
            "DataFeed",
        ):
            setattr(fake_modules["alpaca.data.historical"], attr, MagicMock())
            setattr(fake_modules["alpaca.data.requests"], attr, MagicMock())
            setattr(fake_modules["alpaca.data.timeframe"], attr, MagicMock())
            setattr(fake_modules["alpaca.data.enums"], attr, MagicMock())

        fake_modules["alpaca.data.enums"].DataFeed.IEX.value = "iex"

    with patch.dict(sys.modules, fake_modules):
        import n8n.aziz.scripts.scan_gappers as sg

        return sg


scan_gappers = _load_scan_gappers()

SAMPLE_SPUS_CSV = """Date,Account,StockTicker,CUSIP,SecurityName,Shares,Price,MarketValue,Weightings
12/17/2026,SPUS,AAPL,037833100,Apple Inc,1361636,326.57,444669468.52,13.96%
12/17/2026,SPUS,GOOGL,02079K305,Alphabet Inc,547552,266.0,145648832.0,4.57%
12/17/2026,SPUS,MCHP,595017104,Microchip Technology,1000,64.53,64530.0,0.01%
12/17/2026,SPUS,MCHP,595017104,Microchip Technology,1000,64.53,64530.0,0.01%
12/17/2026,SPUS,ZERO,000000001,Zero Price Equity,10,0.0,0.0,0.00%
12/17/2026,SPUS,BLNK,000000002,Blank Price Equity,10,,0.0,0.00%
12/17/2026,SPUS,NANS,000000003,NaN Price Equity,10,NaN,0.0,0.00%
12/17/2026,SPUS,INFS,000000004,Inf Price Equity,10,inf,0.0,0.00%
12/17/2026,SPUS,003654100CVR,003654100CVR,ABIOMED INC,405,0.0,0.0,0.00%
12/17/2026,SPUS,2602335D,BBG01Y2F01K3,TPG Inc,14708,0.0,0.0,0.00%
12/17/2026,SPUS,Cash&Other,CASH,Cash,1,1.0,1.0,0.00%
"""


class TestScanGappersSpus(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache_path = os.path.join(self.tmp.name, "spus_holdings.csv")

    def tearDown(self):
        self.tmp.cleanup()

    def test_parse_spus_csv_filters_cvrs_and_keeps_5_letter_equities(self):
        tickers = scan_gappers.parse_spus_csv(SAMPLE_SPUS_CSV)
        self.assertEqual(tickers, ["AAPL", "GOOGL", "MCHP"])

    def test_parse_spus_csv_rejects_html_error_page(self):
        self.assertEqual(
            scan_gappers.parse_spus_csv("<!doctype html><html><body>Not Found</body></html>"),
            [],
        )

    def test_parse_spus_csv_rejects_missing_price_column(self):
        csv_no_price = "Date,Account,StockTicker\n12/17/2026,SPUS,AAPL\n"
        self.assertEqual(scan_gappers.parse_spus_csv(csv_no_price), [])

    def test_fetch_spus_symbols_populates_cache_on_miss_with_no_leftover_tmp(self):
        fake_resp = MagicMock()
        fake_resp.read.return_value = SAMPLE_SPUS_CSV.encode("utf-8")
        fake_resp.__enter__.return_value = fake_resp
        with patch.object(scan_gappers.urllib.request, "urlopen", return_value=fake_resp):
            tickers = scan_gappers.fetch_spus_symbols(cache_path=self.cache_path, ttl_seconds=86400)
        self.assertEqual(tickers, ["AAPL", "GOOGL", "MCHP"])
        self.assertTrue(os.path.exists(self.cache_path))
        self.assertEqual(os.listdir(self.tmp.name), ["spus_holdings.csv"])

    def test_fetch_spus_symbols_raises_runtime_error_when_offline_and_no_cache(self):
        with patch.object(scan_gappers.urllib.request, "urlopen", side_effect=URLError("offline")):
            with self.assertRaises(RuntimeError):
                scan_gappers.fetch_spus_symbols(cache_path=self.cache_path, ttl_seconds=86400)

    def test_fetch_spus_symbols_refreshes_when_fresh_cache_is_corrupt_or_html(self):
        with open(self.cache_path, "wb") as fh:
            fh.write(b"\xff\xfe<!doctype html>corrupt")
        fake_resp = MagicMock()
        fake_resp.read.return_value = SAMPLE_SPUS_CSV.encode("utf-8")
        fake_resp.__enter__.return_value = fake_resp
        with patch.object(scan_gappers.urllib.request, "urlopen", return_value=fake_resp):
            tickers = scan_gappers.fetch_spus_symbols(cache_path=self.cache_path, ttl_seconds=86400)
        self.assertEqual(tickers, ["AAPL", "GOOGL", "MCHP"])

    def test_fetch_spus_symbols_survives_unwritable_cache_and_invalid_utf8_stale_cache(self):
        with open(self.cache_path, "wb") as fh:
            fh.write(b"\xff\xfeinvalid-utf8")
        old_ts = time.time() - 90000
        os.utime(self.cache_path, (old_ts, old_ts))

        fake_resp = MagicMock()
        fake_resp.read.return_value = SAMPLE_SPUS_CSV.encode("utf-8")
        fake_resp.__enter__.return_value = fake_resp
        with patch.object(scan_gappers.urllib.request, "urlopen", return_value=fake_resp):
            with patch.object(scan_gappers.os, "replace", side_effect=PermissionError("ro")):
                tickers = scan_gappers.fetch_spus_symbols(cache_path=self.cache_path, ttl_seconds=86400)
        self.assertEqual(tickers, ["AAPL", "GOOGL", "MCHP"])
        self.assertEqual(os.listdir(self.tmp.name), ["spus_holdings.csv"])

    def test_fetch_spus_symbols_uses_fresh_cache_without_network(self):
        with open(self.cache_path, "w", encoding="utf-8") as fh:
            fh.write(SAMPLE_SPUS_CSV)
        with patch.object(scan_gappers.urllib.request, "urlopen", side_effect=AssertionError("network called")):
            tickers = scan_gappers.fetch_spus_symbols(cache_path=self.cache_path, ttl_seconds=86400)
        self.assertEqual(tickers, ["AAPL", "GOOGL", "MCHP"])

    def test_fetch_spus_symbols_falls_back_to_stale_cache_on_network_error(self):
        with open(self.cache_path, "w", encoding="utf-8") as fh:
            fh.write(SAMPLE_SPUS_CSV)
        old_ts = time.time() - 90000
        os.utime(self.cache_path, (old_ts, old_ts))

        with patch.object(scan_gappers.urllib.request, "urlopen", side_effect=URLError("offline")):
            tickers = scan_gappers.fetch_spus_symbols(cache_path=self.cache_path, ttl_seconds=86400)
        self.assertEqual(tickers, ["AAPL", "GOOGL", "MCHP"])

    def test_fetch_spus_symbols_does_not_overwrite_cache_with_html_response(self):
        with open(self.cache_path, "w", encoding="utf-8") as fh:
            fh.write(SAMPLE_SPUS_CSV)
        old_ts = time.time() - 90000
        os.utime(self.cache_path, (old_ts, old_ts))

        fake_resp = MagicMock()
        fake_resp.read.return_value = b"<!doctype html><html>Error</html>"
        fake_resp.__enter__.return_value = fake_resp
        with patch.object(scan_gappers.urllib.request, "urlopen", return_value=fake_resp):
            tickers = scan_gappers.fetch_spus_symbols(cache_path=self.cache_path, ttl_seconds=86400)
        self.assertEqual(tickers, ["AAPL", "GOOGL", "MCHP"])
        with open(self.cache_path, "r", encoding="utf-8") as fh:
            self.assertIn("StockTicker", fh.read())

    def test_resolve_scan_symbols_spus_and_custom_intersection(self):
        trading_client = MagicMock()
        with patch.object(scan_gappers, "get_tradable_us_symbols", return_value=["AAPL", "GME"]) as mock_us:
            self.assertEqual(
                scan_gappers.resolve_scan_symbols(trading_client, None, spus_only=False),
                ["AAPL", "GME"],
            )
            mock_us.assert_called_once()

        with patch.object(scan_gappers, "fetch_spus_symbols", return_value=["AAPL", "GOOGL", "MCHP"]):
            self.assertEqual(
                scan_gappers.resolve_scan_symbols(trading_client, None, spus_only=True),
                ["AAPL", "GOOGL", "MCHP"],
            )
            self.assertEqual(
                scan_gappers.resolve_scan_symbols(trading_client, ["MCHP", "GME"], spus_only=True),
                ["MCHP"],
            )
            self.assertEqual(
                scan_gappers.resolve_scan_symbols(trading_client, ["GME"], spus_only=True),
                [],
            )

        data_client = MagicMock()
        with patch.object(scan_gappers, "fetch_spus_symbols", return_value=["AAPL", "MCHP"]):
            df = scan_gappers.scan_market(
                trading_client,
                data_client,
                scan_gappers.DataFeed.IEX,
                2000.0,
                400000.0,
                custom_symbols=["GME"],
                spus_only=True,
            )
        self.assertTrue(df.empty)
        data_client.get_stock_snapshot.assert_not_called()

    def test_format_dataframe_table_falls_back_when_tabulate_missing(self):
        import pandas as pd

        df = pd.DataFrame([{"Ticker": "MCHP", "Price": 63.35}])
        with patch.object(pd.DataFrame, "to_markdown", side_effect=ImportError("no tabulate")):
            out = scan_gappers.format_dataframe_table(df)
        self.assertIn("MCHP", out)
        self.assertIn("63.35", out)

    def test_get_tradable_us_symbols_excludes_etfs_and_etns_by_default(self):
        from types import SimpleNamespace

        assets = [
            SimpleNamespace(symbol="AAPL", tradable=True, exchange="NASDAQ", name="Apple Inc. Common Stock"),
            SimpleNamespace(symbol="SCHW", tradable=True, exchange="NYSE", name="Charles Schwab Corporation"),
            SimpleNamespace(symbol="NTRS", tradable=True, exchange="NASDAQ", name="Northern Trust Corporation"),
            SimpleNamespace(symbol="QQQ", tradable=True, exchange="NASDAQ", name="Invesco QQQ Trust"),
            SimpleNamespace(symbol="IEF", tradable=True, exchange="NASDAQ", name="iShares 7-10 Year Treasury Bond ETF"),
            SimpleNamespace(symbol="GLL", tradable=True, exchange="ARCA", name="ProShares UltraShort Gold"),
            SimpleNamespace(symbol="BULZ", tradable=True, exchange="ARCA", name="Bank of Montreal MicroSectors FANG Index 3X Leveraged ETNs"),
            SimpleNamespace(symbol="TQQQ", tradable=True, exchange="NASDAQ", name="ProShares UltraPro QQQ"),
            SimpleNamespace(symbol="VXX", tradable=True, exchange="BATS", name="iPath Series B S&P 500 VIX Short-Term Futures ETN"),
            SimpleNamespace(symbol="SPY", tradable=True, exchange="ARCA", name="SPDR S&P 500 ETF Trust"),
            SimpleNamespace(symbol="ATTR", tradable=True, exchange="NYSE", name="Fund Entity", attributes=["etf"]),
        ]
        tc = MagicMock()
        tc.get_all_assets.return_value = assets

        filtered = scan_gappers.get_tradable_us_symbols(tc)
        self.assertEqual(filtered, ["AAPL", "SCHW", "NTRS"])

        unfiltered = scan_gappers.get_tradable_us_symbols(tc, exclude_etfs=False)
        for etf in ("QQQ", "IEF", "GLL", "BULZ", "SPY"):
            self.assertIn(etf, unfiltered)
