import base64
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zlib

from n8n.aziz.scripts.build_colab_notebook import DEFAULT_OUTPUT, build_notebook, encode_bundle, load_bundle_sources


class TestAzizColabNotebook(unittest.TestCase):
    def test_notebook_up_to_date_clean_defaults_and_no_emojis(self):
        proc = subprocess.run(
            [sys.executable, "n8n/aziz/scripts/build_colab_notebook.py", "--check"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertTrue(os.path.exists(DEFAULT_OUTPUT))

        with open(DEFAULT_OUTPUT, "r", encoding="utf-8") as fh:
            raw = fh.read()

        # Project strict rule: no emojis in code or notebooks
        for ch in raw:
            self.assertLess(ord(ch), 0x1F300, f"Unexpected emoji char U+{ord(ch):X}")

        nb = json.loads(raw)
        self.assertEqual(nb.get("nbformat"), 4)
        all_code = "\n".join(
            "".join(c.get("source", []))
            for c in nb.get("cells", [])
            if c.get("cell_type") == "code"
        )
        self.assertIn('strategy = "zba2024"', all_code)
        self.assertIn("risk_pct = 1.0", all_code)
        self.assertIn("max_leverage = 1.0", all_code)
        self.assertIn("allow_short = False", all_code)
        self.assertIn("exclude_etfs = True", all_code)
        self.assertIn("matplotlib", all_code)
        self.assertIn("SPY Buy-and-Hold", all_code)
        self.assertIn("benchmark", all_code)
        for label in ("Sharpe Ratio", "Sortino Ratio", "Calmar Ratio", "Profit Factor", "% Winning Trades", "Payoff Ratio", "Expectancy"):
            self.assertIn(label, all_code)

        # Verify bundle unpacks and imports cleanly in isolation
        sources = load_bundle_sources("n8n/aziz/scripts")
        encoded = encode_bundle(sources)
        unpacked = json.loads(zlib.decompress(base64.b64decode(encoded)).decode("utf-8"))
        self.assertIn("orb_screener.py", unpacked)
        self.assertIn("backtest.py", unpacked)
        with tempfile.TemporaryDirectory() as tmpdir:
            sdir = os.path.join(tmpdir, "scripts")
            os.makedirs(sdir, exist_ok=True)
            with open(os.path.join(sdir, "__init__.py"), "w", encoding="utf-8") as fh:
                fh.write("")
            for fname, content in unpacked.items():
                with open(os.path.join(sdir, fname), "w", encoding="utf-8") as fh:
                    fh.write(content)
            chk = subprocess.run(
                [sys.executable, "-c", "from scripts import backtest, orb_screener; print('OK')"],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(chk.returncode, 0, msg=chk.stderr)
            self.assertEqual(chk.stdout.strip(), "OK")


if __name__ == "__main__":
    unittest.main()
