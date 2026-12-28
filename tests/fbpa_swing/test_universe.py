# tests/fbpa_swing/test_universe.py
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "n8n", "fbpa-swing"))

from scripts.universe import (
    SP500_CONSTITUENTS_URL,
    SPUS_HOLDINGS_URL,
    crypto_news_symbol,
    is_crypto_symbol,
    load_tickers_from_csv,
    normalize_symbol,
    resolve_universe,
)


class TestUniverse(unittest.TestCase):
    def test_normalize_symbol_handles_share_classes_and_whitespace(self):
        self.assertEqual(normalize_symbol(" brk-b "), "BRK.B")
        self.assertEqual(normalize_symbol("BF/B"), "BF.B")
        self.assertEqual(normalize_symbol("aapl"), "AAPL")
        self.assertEqual(normalize_symbol("Cash&Other"), "")
        self.assertEqual(normalize_symbol("FGXXX"), "")
        self.assertEqual(normalize_symbol("USD"), "")
        self.assertEqual(normalize_symbol("OTHER"), "")
        self.assertEqual(normalize_symbol("Cash & Other"), "")

    def test_load_tickers_from_csv_supports_spus_and_sp500_headers(self):
        spus_csv = "Account,StockTicker,Weight\nSPUS,AAPL,5.1\nSPUS,MSFT,4.8\nSPUS,Cash&Other,0.1\nSPUS,AAPL,1.0\n"
        sp500_csv = "Symbol,Security,GICS Sector\nAAPL,Apple Inc.,IT\nBRK-B,Berkshire,Financials\n"
        self.assertEqual(load_tickers_from_csv(spus_csv), ["AAPL", "MSFT"])
        self.assertEqual(load_tickers_from_csv(sp500_csv), ["AAPL", "BRK.B"])

    def test_resolve_universe_validates_check_and_tickers_exclusivity(self):
        with self.assertRaises(ValueError):
            resolve_universe(check=None, tickers=None)
        with self.assertRaises(ValueError):
            resolve_universe(check="spus", tickers=["AAPL"])
        with self.assertRaises(ValueError):
            resolve_universe(check="nasdaq100", tickers=None)
        with self.assertRaises(ValueError):
            resolve_universe(check=None, tickers=[])

    def test_resolve_universe_uses_local_universe_file_and_tradable_filter(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "custom.csv")
            with open(csv_path, "w", encoding="utf-8") as fh:
                fh.write("Symbol\nAAPL\nMSFT\nDELISTED\nOTCMKT\n")
            mock_tc = MagicMock()
            mock_tc.get_all_assets.return_value = [
                SimpleNamespace(symbol="AAPL", tradable=True, exchange="NASDAQ"),
                SimpleNamespace(symbol="MSFT", tradable=True, exchange="NYSE"),
                SimpleNamespace(symbol="DELISTED", tradable=False, exchange="NYSE"),
                SimpleNamespace(symbol="OTCMKT", tradable=True, exchange="OTC"),
            ]
            result = resolve_universe(check="sp500", universe_file=csv_path, trading_client=mock_tc)
            self.assertEqual(result, ["AAPL", "MSFT"])

    def test_resolve_universe_caches_downloaded_csv_for_ttl(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_resp = MagicMock()
            fake_resp.read.return_value = b"Symbol,Security\nNVDA,NVIDIA\nAVGO,Broadcom\n"
            fake_resp.__enter__.return_value = fake_resp
            with patch("scripts.universe.urllib.request.urlopen", return_value=fake_resp) as mock_open:
                first = resolve_universe(check="sp500", cache_dir=tmpdir, cache_ttl_seconds=86400)
                second = resolve_universe(check="sp500", cache_dir=tmpdir, cache_ttl_seconds=86400)
            self.assertEqual(first, ["NVDA", "AVGO"])
            self.assertEqual(second, ["NVDA", "AVGO"])
            self.assertEqual(mock_open.call_count, 1)
            self.assertTrue(os.path.isfile(os.path.join(tmpdir, "sp500_constituents.csv")))

    def test_resolve_universe_supports_explicit_tickers_and_spus_download(self):
        self.assertEqual(
            resolve_universe(tickers=[" aapl ", "brk-b", "AAPL", "Cash&Other"]),
            ["AAPL", "BRK.B"],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_resp = MagicMock()
            fake_resp.read.return_value = b"Account,StockTicker,Weight\nSPUS,AAPL,5.0\nSPUS,FGXXX,0.2\n"
            fake_resp.__enter__.return_value = fake_resp
            with patch("scripts.universe.urllib.request.urlopen", return_value=fake_resp) as mock_open:
                res = resolve_universe(check="spus", cache_dir=tmpdir, cache_ttl_seconds=0)
            self.assertEqual(res, ["AAPL"])
            self.assertTrue(os.path.isfile(os.path.join(tmpdir, "spus_holdings.csv")))
            called_req = mock_open.call_args[0][0]
            called_url = getattr(called_req, "full_url", called_req)
            self.assertEqual(called_url, SPUS_HOLDINGS_URL)
            self.assertIn("constituents.csv", SP500_CONSTITUENTS_URL)

    def test_crypto_symbology_preserves_pairs_and_keeps_equity_share_classes(self):
        self.assertTrue(is_crypto_symbol("btc/usd"))
        self.assertTrue(is_crypto_symbol("ETH/USDC"))
        self.assertFalse(is_crypto_symbol("BF/B"))
        self.assertFalse(is_crypto_symbol("AAPL"))
        self.assertFalse(is_crypto_symbol("USD"))

        self.assertEqual(normalize_symbol(" btc/usd "), "BTC/USD")
        self.assertEqual(normalize_symbol("BF/B"), "BF.B")
        self.assertEqual(crypto_news_symbol("BTC/USD"), "BTCUSD")
        self.assertEqual(crypto_news_symbol("AAPL"), "AAPL")

    def test_resolve_universe_crypto_spus_and_mixed_tickers_with_stablecoin_filter(self):
        from alpaca.trading.enums import AssetClass, AssetStatus

        with self.assertRaises(ValueError):
            resolve_universe(check="crypto", trading_client=None)
        with self.assertRaises(ValueError):
            resolve_universe(check="spus_and_crypto", trading_client=None)

        eq_assets = [
            SimpleNamespace(symbol="AAPL", tradable=True, status=AssetStatus.ACTIVE, asset_class=AssetClass.US_EQUITY, exchange="NASDAQ"),
            SimpleNamespace(symbol="BRK/B", tradable=True, status=AssetStatus.ACTIVE, asset_class=AssetClass.US_EQUITY, exchange="NYSE"),
            SimpleNamespace(symbol="OTC1", tradable=True, status=AssetStatus.ACTIVE, asset_class=AssetClass.US_EQUITY, exchange="OTC"),
        ]
        cr_assets = [
            SimpleNamespace(symbol="BTC/USD", tradable=True, status=AssetStatus.ACTIVE, asset_class=AssetClass.CRYPTO),
            SimpleNamespace(symbol="ETH/USD", tradable=True, status=AssetStatus.ACTIVE, asset_class=AssetClass.CRYPTO),
            SimpleNamespace(symbol="SOL/USD", tradable=False, status=AssetStatus.ACTIVE, asset_class=AssetClass.CRYPTO),
            SimpleNamespace(symbol="USDC/USD", tradable=True, status=AssetStatus.ACTIVE, asset_class=AssetClass.CRYPTO),
            SimpleNamespace(symbol="USDT/USD", tradable=True, status=AssetStatus.ACTIVE, asset_class=AssetClass.CRYPTO),
            SimpleNamespace(symbol="ETH/BTC", tradable=True, status=AssetStatus.ACTIVE, asset_class=AssetClass.CRYPTO),
        ]

        def fake_get_all_assets(req):
            if req.asset_class == AssetClass.CRYPTO:
                return cr_assets
            return eq_assets

        mock_tc = MagicMock()
        mock_tc.get_all_assets.side_effect = fake_get_all_assets

        self.assertEqual(resolve_universe(check="crypto", trading_client=mock_tc), ["BTC/USD", "ETH/USD"])

        with tempfile.TemporaryDirectory() as tmpdir:
            fake_resp = MagicMock()
            fake_resp.read.return_value = b"Account,StockTicker\nSPUS,AAPL\n"
            fake_resp.__enter__.return_value = fake_resp
            with patch("scripts.universe.urllib.request.urlopen", return_value=fake_resp):
                combined = resolve_universe(check="spus_and_crypto", trading_client=mock_tc, cache_dir=tmpdir, cache_ttl_seconds=0)
        self.assertEqual(combined, ["AAPL", "BTC/USD", "ETH/USD"])

        mixed = resolve_universe(tickers=["aapl", "btc/usd", "SOL/USD", "BRK-B", "OTC1"], trading_client=mock_tc)
        self.assertEqual(mixed, ["AAPL", "BTC/USD", "BRK.B"])
