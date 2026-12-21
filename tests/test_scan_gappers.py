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
        import scripts.scan_gappers as sg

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
        import scripts.scan_gappers as sg

        return sg


scan_gappers = _load_scan_gappers()

SAMPLE_SPUS_CSV = """Date,Account,StockTicker,CUSIP,SecurityName,Shares,Price,MarketValue,Weightings
12/17/2026,SPUS,AAPL,037833100,Apple Inc,1361636,326.57,444669468.52,13.96%
12/17/2026,SPUS,GOOGL,02079K305,Alphabet Inc,547552,266.0,145648832.0,4.57%
12/17/2026,SPUS,MCHP,595017104,Microchip Technology,1000,64.53,64530.0,0.01%
12/17/2026,SPUS,MCHP,595017104,Microchip Technology,1000,64.53,64530.0,0.01%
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
