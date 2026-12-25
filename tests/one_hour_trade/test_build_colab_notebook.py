import ast
import base64
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
import zlib
from unittest.mock import MagicMock, patch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "n8n", "one-hour-trade", "scripts")
BUILDER_PATH = os.path.join(SCRIPTS_DIR, "build_colab_notebook.py")


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_colab_notebook", BUILDER_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {BUILDER_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_colab_notebook"] = mod
    spec.loader.exec_module(mod)
    return mod


class TestBuildColabNotebook(unittest.TestCase):
    def test_bundle_roundtrip_matches_scripts_verbatim(self):
        mod = _load_builder()
        sources = mod.load_bundle_sources(SCRIPTS_DIR)
        self.assertEqual(
            set(sources.keys()),
            {
                "scan_runners.py",
                "place_oto_order.py",
                "manage_position.py",
                "log_run.py",
                "backtest.py",
            },
        )
        encoded = mod.encode_bundle(sources)
        decoded = json.loads(zlib.decompress(base64.b64decode(encoded)).decode("utf-8"))
        self.assertEqual(decoded, sources)

    def test_notebook_structure_syntax_and_no_emojis(self):
        mod = _load_builder()
        nb = mod.build_notebook_dict(
            SCRIPTS_DIR, default_start="2026-11-24", default_end="2026-12-23"
        )
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(nb["nbformat_minor"], 5)
        raw_json = json.dumps(nb, ensure_ascii=False)
        for ch in raw_json:
            self.assertLessEqual(ord(ch), 127, f"Unexpected non-ASCII/emoji char {ch!r}")
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 5)
        for idx, cell in enumerate(code_cells):
            src = "".join(cell["source"])
            ast.parse(src, filename=f"cell_{idx}.py")

    def test_unpack_cell_extracts_and_imports_backtest(self):
        mod = _load_builder()
        nb = mod.build_notebook_dict(
            SCRIPTS_DIR, default_start="2026-11-24", default_end="2026-12-23"
        )
        setup_src = "".join(nb["cells"][1]["source"])
        with tempfile.TemporaryDirectory() as tmpdir:
            ns = {
                "__name__": "__main__",
                "ONE_HOUR_DIR_OVERRIDE": tmpdir,
                "SKIP_PIP_INSTALL": True,
            }
            exec(compile(setup_src, "cell_1.py", "exec"), ns)
            for fname, expected in mod.load_bundle_sources(SCRIPTS_DIR).items():
                with open(os.path.join(tmpdir, fname), "r", encoding="utf-8") as fh:
                    self.assertEqual(fh.read(), expected)
            self.assertTrue(callable(ns["backtest"].run_backtest))

    def test_param_parsing_validation_and_zero_trade_charts(self):
        mod = _load_builder()
        nb = mod.build_notebook_dict(
            SCRIPTS_DIR, default_start="2026-11-24", default_end="2026-12-23"
        )
        params_src = "".join(nb["cells"][3]["source"])
        charts_src = "".join(nb["cells"][5]["source"])
        ns = {}
        exec(compile(params_src, "cell_3.py", "exec"), ns)
        self.assertIsNone(ns["parse_tickers_input"](""))
        self.assertIsNone(ns["parse_tickers_input"](" ,  "))
        self.assertEqual(
            ns["parse_tickers_input"]("aapl, tsla nvda aapl"), ["AAPL", "TSLA", "NVDA"]
        )
        with self.assertRaises(ValueError):
            ns["validate_notebook_params"](
                "2026-12-10", "2026-12-01", 100000.0, 2.0, 1, 0.0, False, ""
            )
        with self.assertRaises(ValueError):
            ns["validate_notebook_params"](
                "2026-12-01", "2026-12-10", 100000.0, 5.0, 1, 0.0, False, ""
            )
        with self.assertRaises(ValueError):
            ns["validate_notebook_params"](
                "2026-12-01", "2026-12-10", 100000.0, 2.0, 1, 0.0, True, ""
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "trades.csv")
            with open(csv_path, "w", encoding="utf-8") as fh:
                fh.write("date,ticker\n")
            chart_ns = {
                "result": {
                    "summary": {"starting_equity": 100000.0, "ending_equity": 100000.0},
                    "trades": [],
                },
                "CSV_PATH": csv_path,
                "download_csv": True,
                "HEADLESS_PLOT": True,
            }
            exec(compile(charts_src, "cell_5.py", "exec"), chart_ns)

    def test_cli_write_and_check_detects_staleness(self):
        mod = _load_builder()
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "out.ipynb")
            rc = mod.main(["--output", out_path, "--scripts-dir", SCRIPTS_DIR])
            self.assertEqual(rc, 0)
            self.assertEqual(
                mod.main(["--output", out_path, "--scripts-dir", SCRIPTS_DIR, "--check"]),
                0,
            )
            with open(out_path, "a", encoding="utf-8") as fh:
                fh.write(" ")
            self.assertNotEqual(
                mod.main(["--output", out_path, "--scripts-dir", SCRIPTS_DIR, "--check"]),
                0,
            )

    def test_checked_in_notebook_is_up_to_date(self):
        mod = _load_builder()
        notebook_path = os.path.join(
            REPO_ROOT, "n8n", "one-hour-trade", "one_hour_trade_backtest_colab.ipynb"
        )
        self.assertTrue(os.path.isfile(notebook_path), f"Missing {notebook_path}")
        self.assertEqual(mod.main(["--check"]), 0)

    def test_unpack_non_colab_cwd_fallback_without_override(self):
        mod = _load_builder()
        nb = mod.build_notebook_dict(
            SCRIPTS_DIR, default_start="2026-11-24", default_end="2026-12-23"
        )
        setup_src = "".join(nb["cells"][1]["source"])
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_cwd = os.getcwd()
            orig_isdir = os.path.isdir
            try:
                os.chdir(tmpdir)
                with patch(
                    "os.path.isdir",
                    side_effect=lambda p: False if p == "/content" else orig_isdir(p),
                ):
                    ns = {"__name__": "__main__", "SKIP_PIP_INSTALL": True}
                    exec(compile(setup_src, "cell_1.py", "exec"), ns)
                    expected_dir = os.path.join(tmpdir, "one_hour_trade")
                    self.assertEqual(os.path.realpath(ns["WORK_DIR"]), os.path.realpath(expected_dir))
                    self.assertTrue(os.path.isfile(os.path.join(expected_dir, "backtest.py")))
            finally:
                os.chdir(orig_cwd)

    def test_credentials_cell_prompts_via_getpass_in_colab_non_tty(self):
        mod = _load_builder()
        nb = mod.build_notebook_dict(
            SCRIPTS_DIR, default_start="2026-11-24", default_end="2026-12-23"
        )
        cred_src = "".join(nb["cells"][2]["source"])
        fake_colab = types.ModuleType("google.colab")
        fake_userdata = types.ModuleType("google.colab.userdata")
        fake_userdata.get = lambda _name: ""
        fake_colab.userdata = fake_userdata
        fake_google = types.ModuleType("google")
        fake_google.colab = fake_colab
        saved_env = {
            k: os.environ.pop(k, None)
            for k in ("ALPACA_API_KEY", "APCA_API_KEY_ID", "ALPACA_SECRET_KEY", "APCA_API_SECRET_KEY", "DEEPSEEK_API_KEY")
        }
        try:
            with patch.dict(
                sys.modules,
                {"google": fake_google, "google.colab": fake_colab, "google.colab.userdata": fake_userdata},
            ), patch("sys.stdin.isatty", return_value=False), patch(
                "getpass.getpass", side_effect=["key_from_prompt", "secret_from_prompt"]
            ):
                ns = {}
                exec(compile(cred_src, "cell_2.py", "exec"), ns)
                self.assertEqual(os.environ.get("ALPACA_API_KEY"), "key_from_prompt")
                self.assertEqual(os.environ.get("ALPACA_SECRET_KEY"), "secret_from_prompt")
        finally:
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_all_invalid_param_bounds_and_cell4_fails_before_api_calls(self):
        mod = _load_builder()
        nb = mod.build_notebook_dict(
            SCRIPTS_DIR, default_start="2026-11-24", default_end="2026-12-23"
        )
        params_src = "".join(nb["cells"][3]["source"])
        run_src = "".join(nb["cells"][4]["source"])
        ns = {}
        exec(compile(params_src, "cell_3.py", "exec"), ns)
        invalid_cases = [
            ("2026-12-01", "2026-12-10", 0.0, 2.0, 1, 0.0, False, "", 20),
            ("2026-12-01", "2026-12-10", float("nan"), 2.0, 1, 0.0, False, "", 20),
            ("2026-12-01", "2026-12-10", float("inf"), 2.0, 1, 0.0, False, "", 20),
            ("2026-12-01", "2026-12-10", 100000.0, 0.5, 1, 0.0, False, "", 20),
            ("2026-12-01", "2026-12-10", 100000.0, float("nan"), 1, 0.0, False, "", 20),
            ("2026-12-01", "2026-12-10", 100000.0, 2.0, 0, 0.0, False, "", 20),
            ("2026-12-01", "2026-12-10", 100000.0, 2.0, 1, -0.01, False, "", 20),
            ("2026-12-01", "2026-12-10", 100000.0, 2.0, 1, 0.0, False, "", 0),
        ]
        for args in invalid_cases:
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {args}"):
                ns["validate_notebook_params"](*args)

        mock_scan = MagicMock()
        mock_bt = MagicMock()
        run_ns = dict(ns)
        run_ns.update(
            {
                "risk_pct": 0.5,
                "scan_runners": mock_scan,
                "backtest": mock_bt,
                "LOG_PATH": "/tmp/unused.log",
                "CSV_PATH": "/tmp/unused.csv",
            }
        )
        with self.assertRaises(ValueError):
            exec(compile(run_src, "cell_4.py", "exec"), run_ns)
        mock_scan.get_clients.assert_not_called()
        mock_bt.run_backtest.assert_not_called()

    def test_filled_trades_chart_drawdown_matches_backtest_summary(self):
        mod = _load_builder()
        nb = mod.build_notebook_dict(
            SCRIPTS_DIR, default_start="2026-11-24", default_end="2026-12-23"
        )
        charts_src = "".join(nb["cells"][5]["source"])
        fake_mpl = types.ModuleType("matplotlib")
        fake_mpl.use = lambda *_a, **_kw: None
        fake_plt = types.ModuleType("matplotlib.pyplot")
        fake_ax = MagicMock()
        fake_fig = MagicMock()
        fake_plt.subplots = MagicMock(return_value=(fake_fig, [fake_ax, fake_ax, fake_ax]))
        fake_plt.tight_layout = MagicMock()
        fake_plt.close = MagicMock()
        fake_plt.show = MagicMock()
        fake_mpl.pyplot = fake_plt

        sys.path.insert(0, SCRIPTS_DIR)
        try:
            import backtest as bt_mod
        finally:
            if sys.path and sys.path[0] == SCRIPTS_DIR:
                sys.path.pop(0)

        trades = [
            {"date": "2026-12-01", "ticker": "AAA", "status": "loss", "pnl": -2000.0, "r_multiple": -1.0},
            {"date": "2026-12-02", "ticker": "BBB", "status": "loss", "pnl": -1960.0, "r_multiple": -1.0},
        ]
        summary = bt_mod.compute_portfolio_metrics(trades, starting_equity=100000.0)
        self.assertEqual(summary["max_drawdown_pct"], 3.96)

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "trades.csv")
            with open(csv_path, "w", encoding="utf-8") as fh:
                fh.write("date,ticker\n")
            chart_ns = {
                "result": {"summary": summary, "trades": trades},
                "CSV_PATH": csv_path,
                "download_csv": False,
                "HEADLESS_PLOT": True,
            }
            with patch.dict(
                sys.modules,
                {"matplotlib": fake_mpl, "matplotlib.pyplot": fake_plt},
            ):
                exec(compile(charts_src, "cell_5.py", "exec"), chart_ns)

            self.assertAlmostEqual(float(chart_ns["_df"]["drawdown_pct"].max()), 3.96, places=2)
            fake_plt.subplots.assert_called_once()
            fake_plt.close.assert_called_once_with(fake_fig)

    def test_check_detects_script_drift_in_copied_scripts_dir(self):
        mod = _load_builder()
        with tempfile.TemporaryDirectory() as tmpdir:
            scripts_copy = os.path.join(tmpdir, "scripts")
            shutil.copytree(SCRIPTS_DIR, scripts_copy, ignore=shutil.ignore_patterns("__pycache__"))
            out_path = os.path.join(tmpdir, "out.ipynb")
            self.assertEqual(
                mod.main(["--output", out_path, "--scripts-dir", scripts_copy]), 0
            )
            self.assertEqual(
                mod.main(["--output", out_path, "--scripts-dir", scripts_copy, "--check"]), 0
            )
            with open(os.path.join(scripts_copy, "backtest.py"), "a", encoding="utf-8") as fh:
                fh.write("\n# drift\n")
            self.assertNotEqual(
                mod.main(["--output", out_path, "--scripts-dir", scripts_copy, "--check"]), 0
            )


if __name__ == "__main__":
    unittest.main()
