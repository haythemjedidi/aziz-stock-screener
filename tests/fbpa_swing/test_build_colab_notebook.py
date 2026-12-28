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
FBPA_ROOT = os.path.join(REPO_ROOT, "n8n", "fbpa-swing")
SCRIPTS_DIR = os.path.join(FBPA_ROOT, "scripts")
BUILDER_PATH = os.path.join(SCRIPTS_DIR, "build_colab_notebook.py")
NOTEBOOK_PATH = os.path.join(FBPA_ROOT, "fbpa_swing_backtest_colab.ipynb")


def _load_builder():
    if not os.path.isfile(BUILDER_PATH):
        raise FileNotFoundError(f"Missing builder script: {BUILDER_PATH}")
    spec = importlib.util.spec_from_file_location("fbpa_build_colab_notebook", BUILDER_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {BUILDER_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fbpa_build_colab_notebook"] = mod
    spec.loader.exec_module(mod)
    return mod


def _restore_scripts_modules(saved_path, saved_modules):
    sys.path[:] = saved_path
    for name in ("scripts", "scripts.universe", "scripts.fbpa_engine", "scripts.backtest"):
        if name in saved_modules:
            sys.modules[name] = saved_modules[name]
        else:
            sys.modules.pop(name, None)


class TestBuildColabNotebook(unittest.TestCase):
    def test_notebook_structure_syntax_and_no_emojis(self):
        mod = _load_builder()
        nb = mod.build_notebook_dict(
            SCRIPTS_DIR, default_start="2026-11-01", default_end="2026-11-30"
        )
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(nb["nbformat_minor"], 5)

        raw_json = json.dumps(nb, ensure_ascii=False)
        for ch in raw_json:
            self.assertLessEqual(ord(ch), 127, f"Unexpected non-ASCII/emoji char {ch!r}")
        self.assertNotIn("n8n-fbpa-swing", raw_json)

        with open(BUILDER_PATH, "r", encoding="utf-8") as fh:
            builder_src = fh.read()
        for ch in builder_src:
            self.assertLessEqual(ord(ch), 127, f"Unexpected non-ASCII/emoji char {ch!r} in builder")
        self.assertNotIn("n8n-fbpa-swing", builder_src)

        self.assertEqual(nb["cells"][0]["cell_type"], "markdown")
        intro_text = "".join(nb["cells"][0]["source"]).lower()
        self.assertIn("finbert", intro_text)
        self.assertIn("gpu", intro_text)
        self.assertIn("sip", intro_text)
        self.assertIn("iex", intro_text)

        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 5)
        for idx, cell in enumerate(code_cells):
            src = "".join(cell["source"])
            ast.parse(src, filename=f"cell_{idx}.py")

    def test_bundle_roundtrip_and_unpack_into_scripts_package(self):
        mod = _load_builder()
        sources = mod.load_bundle_sources(SCRIPTS_DIR)
        self.assertEqual(
            set(sources.keys()),
            {"universe.py", "fbpa_engine.py", "backtest.py"},
        )
        encoded = mod.encode_bundle(sources)
        decoded = json.loads(zlib.decompress(base64.b64decode(encoded)).decode("utf-8"))
        self.assertEqual(decoded, sources)

        nb = mod.build_notebook_dict(
            SCRIPTS_DIR, default_start="2026-11-01", default_end="2026-11-30"
        )
        setup_src = "".join(nb["cells"][1]["source"])
        saved_path = list(sys.path)
        saved_modules = {
            name: sys.modules[name]
            for name in ("scripts", "scripts.universe", "scripts.fbpa_engine", "scripts.backtest")
            if name in sys.modules
        }
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                ns = {
                    "__name__": "__main__",
                    "FBPA_DIR_OVERRIDE": tmpdir,
                    "SKIP_PIP_INSTALL": True,
                }
                exec(compile(setup_src, "cell_1.py", "exec"), ns)
                pkg_dir = os.path.join(tmpdir, "scripts")
                self.assertTrue(os.path.isfile(os.path.join(pkg_dir, "__init__.py")))
                for fname, expected in sources.items():
                    with open(os.path.join(pkg_dir, fname), "r", encoding="utf-8") as fh:
                        self.assertEqual(fh.read(), expected)

                import scripts.backtest as imported_bt
                import scripts.fbpa_engine as imported_eng

                self.assertTrue(
                    os.path.realpath(imported_bt.__file__).startswith(os.path.realpath(pkg_dir))
                )
                self.assertTrue(
                    os.path.realpath(imported_eng.__file__).startswith(os.path.realpath(pkg_dir))
                )
                self.assertTrue(callable(imported_bt.run_backtest))
                self.assertTrue(callable(imported_eng.load_finbert_scorer))
        finally:
            _restore_scripts_modules(saved_path, saved_modules)

        # Verify non-Colab cwd fallback when FBPA_DIR_OVERRIDE is unset and /content is absent.
        saved_path = list(sys.path)
        saved_modules = {
            name: sys.modules[name]
            for name in ("scripts", "scripts.universe", "scripts.fbpa_engine", "scripts.backtest")
            if name in sys.modules
        }
        orig_cwd = os.getcwd()
        orig_isdir = os.path.isdir
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                os.chdir(tmpdir)
                with patch(
                    "os.path.isdir",
                    side_effect=lambda p: False if p == "/content" else orig_isdir(p),
                ):
                    ns = {"__name__": "__main__", "SKIP_PIP_INSTALL": True}
                    exec(compile(setup_src, "cell_1.py", "exec"), ns)
                    expected_dir = os.path.join(tmpdir, "fbpa_swing")
                    self.assertEqual(
                        os.path.realpath(ns["WORK_DIR"]), os.path.realpath(expected_dir)
                    )
                    self.assertTrue(
                        os.path.isfile(os.path.join(expected_dir, "scripts", "backtest.py"))
                    )
        finally:
            os.chdir(orig_cwd)
            _restore_scripts_modules(saved_path, saved_modules)

    def test_credentials_cell_prefers_colab_secrets_env_and_optional_deepseek(self):
        mod = _load_builder()
        nb = mod.build_notebook_dict(
            SCRIPTS_DIR, default_start="2026-11-01", default_end="2026-11-30"
        )
        cred_src = "".join(nb["cells"][2]["source"])
        env_keys = (
            "ALPACA_API_KEY",
            "APCA_API_KEY_ID",
            "ALPACA_SECRET_KEY",
            "APCA_API_SECRET_KEY",
            "DEEPSEEK_API_KEY",
        )
        saved_env = {k: os.environ.pop(k, None) for k in env_keys}
        try:
            # 1. Colab secrets preferred over os.environ; missing DEEPSEEK_API_KEY does not prompt.
            fake_google = types.ModuleType("google")
            fake_colab = types.ModuleType("google.colab")
            fake_userdata = types.ModuleType("google.colab.userdata")
            secret_values = {
                "ALPACA_API_KEY": "secret_alpaca_key",
                "ALPACA_SECRET_KEY": "secret_alpaca_secret",
                "DEEPSEEK_API_KEY": "",
            }
            fake_userdata.get = lambda name: secret_values.get(name, "")
            fake_colab.userdata = fake_userdata
            fake_google.colab = fake_colab

            os.environ["ALPACA_API_KEY"] = "env_alpaca_key"
            os.environ["ALPACA_SECRET_KEY"] = "env_alpaca_secret"
            with patch.dict(
                sys.modules,
                {
                    "google": fake_google,
                    "google.colab": fake_colab,
                    "google.colab.userdata": fake_userdata,
                },
            ), patch("sys.stdin.isatty", return_value=False), patch(
                "getpass.getpass", side_effect=AssertionError("Should not prompt")
            ):
                exec(compile(cred_src, "cell_2.py", "exec"), {})
                self.assertEqual(os.environ.get("ALPACA_API_KEY"), "secret_alpaca_key")
                self.assertEqual(os.environ.get("ALPACA_SECRET_KEY"), "secret_alpaca_secret")
                self.assertIsNone(os.environ.get("DEEPSEEK_API_KEY"))

            # 2. Falls back to os.environ when Colab secrets are empty; optional DeepSeek propagates.
            secret_values.clear()
            os.environ["ALPACA_API_KEY"] = "env_alpaca_key"
            os.environ["ALPACA_SECRET_KEY"] = "env_alpaca_secret"
            os.environ["DEEPSEEK_API_KEY"] = "env_deepseek_key"
            with patch.dict(
                sys.modules,
                {
                    "google": fake_google,
                    "google.colab": fake_colab,
                    "google.colab.userdata": fake_userdata,
                },
            ), patch("sys.stdin.isatty", return_value=False), patch(
                "getpass.getpass", side_effect=AssertionError("Should not prompt")
            ):
                exec(compile(cred_src, "cell_2.py", "exec"), {})
                self.assertEqual(os.environ.get("ALPACA_API_KEY"), "env_alpaca_key")
                self.assertEqual(os.environ.get("ALPACA_SECRET_KEY"), "env_alpaca_secret")
                self.assertEqual(os.environ.get("DEEPSEEK_API_KEY"), "env_deepseek_key")

            # 3. Prompts via getpass only for required Alpaca creds when neither secrets nor env exist.
            for k in env_keys:
                os.environ.pop(k, None)
            with patch.dict(
                sys.modules,
                {
                    "google": fake_google,
                    "google.colab": fake_colab,
                    "google.colab.userdata": fake_userdata,
                },
            ), patch("sys.stdin.isatty", return_value=False), patch(
                "getpass.getpass", side_effect=["prompt_key", "prompt_secret"]
            ) as mock_prompt:
                exec(compile(cred_src, "cell_2.py", "exec"), {})
                self.assertEqual(mock_prompt.call_count, 2)
                self.assertEqual(os.environ.get("ALPACA_API_KEY"), "prompt_key")
                self.assertEqual(os.environ.get("ALPACA_SECRET_KEY"), "prompt_secret")
                self.assertIsNone(os.environ.get("DEEPSEEK_API_KEY"))
        finally:
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_param_validation_finbert_vs_fbpa_and_custom_tickers(self):
        mod = _load_builder()
        nb = mod.build_notebook_dict(
            SCRIPTS_DIR, default_start="2026-11-01", default_end="2026-11-30"
        )
        params_src = "".join(nb["cells"][3]["source"])
        run_src = "".join(nb["cells"][4]["source"])
        ns = {}
        exec(compile(params_src, "cell_3.py", "exec"), ns)

        self.assertEqual(ns["mode"], "finbert")
        self.assertEqual(ns["finbert_model"], "ProsusAI/finbert")
        self.assertEqual(ns["stop_loss_pct"], 5.0)
        self.assertEqual(ns["k_samples"], 1)
        self.assertEqual(ns["stop_atr_mult"], 0.0)
        self.assertFalse(ns["trailing_stop"])
        self.assertIsNone(ns["parse_tickers_input"](""))
        self.assertIsNone(ns["parse_tickers_input"](" , ;  "))
        self.assertEqual(
            ns["parse_tickers_input"]("aapl, msft; nvda aapl"),
            ["AAPL", "MSFT", "NVDA"],
        )

        # finbert and rules-only do not require DEEPSEEK_API_KEY.
        start_dt, end_dt, parsed = ns["validate_notebook_params"](
            "spus", "", "2026-11-01", "2026-11-30", "finbert", "sip",
            100000.0, 5, 5, 10.0, "ProsusAI/finbert", "auto", "",
        )
        self.assertEqual(start_dt.isoformat(), "2026-11-01")
        self.assertEqual(end_dt.isoformat(), "2026-11-30")
        self.assertIsNone(parsed)

        ns["validate_notebook_params"](
            "sp500", "", "2026-11-01", "2026-11-30", "rules-only", "iex",
            100000.0, 5, 5, 0.0, "", "cpu", "",
        )

        _, _, custom = ns["validate_notebook_params"](
            "custom_tickers", "aapl, nvda", "2026-11-01", "2026-11-30", "finbert", "sip",
            50000.0, 5, 3, 10.0, "ProsusAI/finbert", "cuda", "",
        )
        self.assertEqual(custom, ["AAPL", "NVDA"])

        # fbpa and no-news require DEEPSEEK_API_KEY.
        for llm_mode in ("fbpa", "no-news"):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {llm_mode}"):
                ns["validate_notebook_params"](
                    "spus", "", "2026-11-01", "2026-11-30", llm_mode, "sip",
                    100000.0, 5, 5, 10.0, "ProsusAI/finbert", "auto", "",
                )
            ns["validate_notebook_params"](
                "spus", "", "2026-11-01", "2026-11-30", llm_mode, "sip",
                100000.0, 5, 5, 10.0, "ProsusAI/finbert", "auto", "sk-test",
            )

        invalid_cases = [
            # Empty tickers with custom_tickers preset
            ("custom_tickers", " , ", "2026-11-01", "2026-11-30", "finbert", "sip", 100000.0, 5, 5, 10.0, "ProsusAI/finbert", "auto", ""),
            # Invalid preset
            ("nasdaq", "", "2026-11-01", "2026-11-30", "finbert", "sip", 100000.0, 5, 5, 10.0, "ProsusAI/finbert", "auto", ""),
            # Reversed dates
            ("spus", "", "2026-12-01", "2026-11-01", "finbert", "sip", 100000.0, 5, 5, 10.0, "ProsusAI/finbert", "auto", ""),
            # Invalid mode / feed
            ("spus", "", "2026-11-01", "2026-11-30", "bogus", "sip", 100000.0, 5, 5, 10.0, "ProsusAI/finbert", "auto", ""),
            ("spus", "", "2026-11-01", "2026-11-30", "finbert", "bats", 100000.0, 5, 5, 10.0, "ProsusAI/finbert", "auto", ""),
            # Invalid equity / horizon / max_positions / fee_bps
            ("spus", "", "2026-11-01", "2026-11-30", "finbert", "sip", 0.0, 5, 5, 10.0, "ProsusAI/finbert", "auto", ""),
            ("spus", "", "2026-11-01", "2026-11-30", "finbert", "sip", float("nan"), 5, 5, 10.0, "ProsusAI/finbert", "auto", ""),
            ("spus", "", "2026-11-01", "2026-11-30", "finbert", "sip", float("inf"), 5, 5, 10.0, "ProsusAI/finbert", "auto", ""),
            ("spus", "", "2026-11-01", "2026-11-30", "finbert", "sip", 100000.0, 0, 5, 10.0, "ProsusAI/finbert", "auto", ""),
            ("spus", "", "2026-11-01", "2026-11-30", "finbert", "sip", 100000.0, 5, 0, 10.0, "ProsusAI/finbert", "auto", ""),
            ("spus", "", "2026-11-01", "2026-11-30", "finbert", "sip", 100000.0, 5, 5, -0.5, "ProsusAI/finbert", "auto", ""),
            ("spus", "", "2026-11-01", "2026-11-30", "finbert", "sip", 100000.0, 5, 5, float("nan"), "ProsusAI/finbert", "auto", ""),
            # Empty finbert model / invalid device
            ("spus", "", "2026-11-01", "2026-11-30", "finbert", "sip", 100000.0, 5, 5, 10.0, "  ", "auto", ""),
            ("spus", "", "2026-11-01", "2026-11-30", "finbert", "sip", 100000.0, 5, 5, 10.0, "ProsusAI/finbert", "tpu", ""),
            # Invalid stop_loss_pct / trailing_stop without positive stop_loss_pct
            ("spus", "", "2026-11-01", "2026-11-30", "finbert", "sip", 100000.0, 5, 5, 10.0, "ProsusAI/finbert", "auto", "", -1.0, False),
            ("spus", "", "2026-11-01", "2026-11-30", "finbert", "sip", 100000.0, 5, 5, 10.0, "ProsusAI/finbert", "auto", "", 100.0, False),
            ("spus", "", "2026-11-01", "2026-11-30", "finbert", "sip", 100000.0, 5, 5, 10.0, "ProsusAI/finbert", "auto", "", 0.0, True),
            # Invalid stop_atr_mult or mutually exclusive pct + atr conflict
            ("spus", "", "2026-11-01", "2026-11-30", "finbert", "sip", 100000.0, 5, 5, 10.0, "ProsusAI/finbert", "auto", "", 0.0, False, -1.0),
            ("spus", "", "2026-11-01", "2026-11-30", "finbert", "sip", 100000.0, 5, 5, 10.0, "ProsusAI/finbert", "auto", "", 0.0, False, float("nan")),
            ("spus", "", "2026-11-01", "2026-11-30", "finbert", "sip", 100000.0, 5, 5, 10.0, "ProsusAI/finbert", "auto", "", 5.0, False, 1.5),
        ]
        for args in invalid_cases:
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {args}"):
                ns["validate_notebook_params"](*args)

        ns["validate_notebook_params"](
            "spus", "", "2026-11-01", "2026-11-30", "finbert", "sip",
            100000.0, 5, 5, 10.0, "ProsusAI/finbert", "auto", "", 5.0, True, 0.0,
        )
        ns["validate_notebook_params"](
            "spus", "", "2026-11-01", "2026-11-30", "finbert", "sip",
            100000.0, 5, 5, 10.0, "ProsusAI/finbert", "auto", "", 0.0, True, 1.5,
        )

        # Cell 4 must fail fast before creating Alpaca clients or invoking universe/backtest.
        mock_universe = MagicMock()
        mock_bt = MagicMock()
        mock_eng = MagicMock()
        run_ns = dict(ns)
        run_ns.update(
            {
                "universe_preset": "custom_tickers",
                "tickers": "",
                "fbpa_universe": mock_universe,
                "fbpa_backtest": mock_bt,
                "fbpa_engine": mock_eng,
                "LOG_PATH": "/tmp/unused_fbpa.log",
                "CSV_PATH": "/tmp/unused_fbpa.csv",
            }
        )
        with self.assertRaises(ValueError):
            exec(compile(run_src, "cell_4.py", "exec"), run_ns)
        mock_universe.resolve_universe.assert_not_called()
        mock_bt.run_backtest.assert_not_called()

    def test_hybrid_mode_colab_params_validation_and_forwarding(self):
        mod = _load_builder()
        nb = mod.build_notebook_dict(
            SCRIPTS_DIR, default_start="2026-11-01", default_end="2026-11-30"
        )
        params_src = "".join(nb["cells"][3]["source"])
        run_src = "".join(nb["cells"][4]["source"])
        ns = {}
        exec(compile(params_src, "cell_3.py", "exec"), ns)

        self.assertEqual(ns["mode"], "finbert")
        self.assertIn("hybrid", ns["_VALID_MODES"])
        self.assertIn('"hybrid"', params_src)
        self.assertIn("Qwen/Qwen2.5-1.5B-Instruct", params_src)
        self.assertEqual(ns["hf_llm_model"], "Qwen/Qwen2.5-3B-Instruct")
        self.assertEqual(ns["hf_llm_device"], "auto")
        self.assertEqual(ns["deepseek_model"], "deepseek-v4-pro")
        self.assertEqual(ns["k_samples"], 1)

        # hybrid mode requires no DEEPSEEK_API_KEY
        start_dt, end_dt, _ = ns["validate_notebook_params"](
            "spus", "", "2026-11-01", "2026-11-30", "hybrid", "iex",
            100000.0, 5, 5, 10.0, "ProsusAI/finbert,yiyanghkust/finbert-tone", "auto", "",
            hf_llm_model_val="Qwen/Qwen2.5-3B-Instruct",
            hf_llm_device_val="cuda",
        )
        self.assertEqual(start_dt.isoformat(), "2026-11-01")
        self.assertEqual(end_dt.isoformat(), "2026-11-30")

        # hybrid validates empty finbert segment, empty hf_llm_model, and invalid hf_llm_device
        with self.assertRaises(ValueError):
            ns["validate_notebook_params"](
                "spus", "", "2026-11-01", "2026-11-30", "hybrid", "iex",
                100000.0, 5, 5, 10.0, "ProsusAI/finbert,", "auto", "",
                hf_llm_model_val="Qwen/Qwen2.5-3B-Instruct", hf_llm_device_val="auto",
            )
        with self.assertRaises(ValueError):
            ns["validate_notebook_params"](
                "spus", "", "2026-11-01", "2026-11-30", "hybrid", "iex",
                100000.0, 5, 5, 10.0, "ProsusAI/finbert", "auto", "",
                hf_llm_model_val="  ", hf_llm_device_val="auto",
            )
        with self.assertRaises(ValueError):
            ns["validate_notebook_params"](
                "spus", "", "2026-11-01", "2026-11-30", "hybrid", "iex",
                100000.0, 5, 5, 10.0, "ProsusAI/finbert", "auto", "",
                hf_llm_model_val="Qwen/Qwen2.5-3B-Instruct", hf_llm_device_val="tpu",
            )
        with self.assertRaises(ValueError):
            ns["validate_notebook_params"](
                "spus", "", "2026-11-01", "2026-11-30", "hybrid", "iex",
                100000.0, 5, 5, 10.0, "ProsusAI/finbert", "auto", "",
                hf_llm_model_val="Qwen/Qwen2.5-3B-Instruct", hf_llm_device_val="auto",
                k_samples_val=0,
            )

        # Cell 4 forwards hf_llm_model and hf_llm_device without DEEPSEEK_API_KEY
        mock_universe = MagicMock()
        mock_universe.resolve_universe.return_value = ["AAPL"]
        mock_bt = MagicMock()
        mock_bt.DEFAULT_WARMUP_DAYS = 45
        mock_bt.DEFAULT_DEEPSEEK_MODEL = "deepseek-v4-pro"
        mock_bt._BAR_COLUMNS = ["date", "open", "high", "low", "close", "volume"]
        mock_bt.get_trading_days.return_value = []
        mock_bt.fetch_daily_bars_batched.return_value = {}
        mock_bt.run_backtest.return_value = {"trades": []}
        mock_bt.format_summary.return_value = "summary"
        mock_eng = MagicMock()
        mock_eng.DEFAULT_FINBERT_MODEL = "ProsusAI/finbert"
        mock_eng.DEFAULT_HF_LLM_MODEL = "Qwen/Qwen2.5-3B-Instruct"

        run_ns = dict(ns)
        run_ns.update(
            {
                "mode": "hybrid",
                "hf_llm_model": "Qwen/Qwen2.5-3B-Instruct",
                "hf_llm_device": "cuda",
                "fbpa_universe": mock_universe,
                "fbpa_backtest": mock_bt,
                "fbpa_engine": mock_eng,
                "LOG_PATH": "/tmp/unused_fbpa.log",
                "CSV_PATH": "/tmp/unused_fbpa.csv",
            }
        )
        with patch.dict(os.environ, {"ALPACA_API_KEY": "k", "ALPACA_SECRET_KEY": "s"}, clear=True):
            exec(compile(run_src, "cell_4.py", "exec"), run_ns)
        self.assertEqual(mock_bt.run_backtest.call_args.kwargs["mode"], "hybrid")
        self.assertEqual(mock_bt.run_backtest.call_args.kwargs["hf_llm_model"], "Qwen/Qwen2.5-3B-Instruct")
        self.assertEqual(mock_bt.run_backtest.call_args.kwargs["hf_llm_device"], "cuda")
        self.assertEqual(mock_eng.PolicyConfig.call_args.kwargs["k_samples"], 1)

    def test_crypto_presets_mixed_tickers_and_crypto_client_forwarding(self):
        mod = _load_builder()
        nb = mod.build_notebook_dict(
            SCRIPTS_DIR, default_start="2026-11-01", default_end="2026-11-30"
        )
        params_src = "".join(nb["cells"][3]["source"])
        run_src = "".join(nb["cells"][4]["source"])
        ns = {}
        exec(compile(params_src, "cell_3.py", "exec"), ns)

        self.assertIn("crypto", ns["_VALID_UNIVERSE_PRESETS"])
        self.assertIn("spus_and_crypto", ns["_VALID_UNIVERSE_PRESETS"])
        self.assertEqual(
            ns["parse_tickers_input"]("btc/usd, AAPL, eth/usd"),
            ["BTC/USD", "AAPL", "ETH/USD"],
        )
        ns["validate_notebook_params"](
            "crypto", "", "2026-11-01", "2026-11-30", "finbert", "sip",
            100000.0, 5, 5, 10.0, "ProsusAI/finbert", "auto", "",
        )
        ns["validate_notebook_params"](
            "spus_and_crypto", "", "2026-11-01", "2026-11-30", "finbert", "sip",
            100000.0, 5, 5, 10.0, "ProsusAI/finbert", "auto", "",
        )

        mock_universe = MagicMock()
        mock_universe.is_crypto_symbol.side_effect = lambda s: "/" in str(s)
        mock_universe.resolve_universe.return_value = ["AAPL", "BTC/USD"]
        mock_bt = MagicMock()
        mock_bt.DEFAULT_WARMUP_DAYS = 45
        mock_bt.DEFAULT_DEEPSEEK_MODEL = "deepseek-v4-pro"
        mock_bt._BAR_COLUMNS = ["date", "open", "high", "low", "close", "volume"]
        mock_bt.get_trading_days.return_value = []
        mock_bt.fetch_daily_bars_batched.return_value = {}
        mock_bt.run_backtest.return_value = {"trades": []}
        mock_bt.format_summary.return_value = "summary"
        mock_eng = MagicMock()
        mock_eng.DEFAULT_FINBERT_MODEL = "ProsusAI/finbert"
        mock_eng.DEFAULT_HF_LLM_MODEL = "Qwen/Qwen2.5-3B-Instruct"

        run_ns = dict(ns)
        run_ns.update(
            {
                "universe_preset": "spus_and_crypto",
                "mode": "finbert",
                "fbpa_universe": mock_universe,
                "fbpa_backtest": mock_bt,
                "fbpa_engine": mock_eng,
                "LOG_PATH": "/tmp/unused_fbpa.log",
                "CSV_PATH": "/tmp/unused_fbpa.csv",
            }
        )
        with patch.dict(os.environ, {"ALPACA_API_KEY": "k", "ALPACA_SECRET_KEY": "s"}, clear=True):
            exec(compile(run_src, "cell_4.py", "exec"), run_ns)

        td_kwargs = mock_bt.get_trading_days.call_args.kwargs
        self.assertEqual(td_kwargs["symbols"], ["AAPL", "BTC/USD"])
        self.assertIsNotNone(td_kwargs["crypto_data_client"])
        fb_kwargs = mock_bt.fetch_daily_bars_batched.call_args.kwargs
        self.assertIsNotNone(fb_kwargs["crypto_data_client"])

    def test_cell5_charts_zero_and_nonempty_trades_headless(self):
        mod = _load_builder()
        nb = mod.build_notebook_dict(
            SCRIPTS_DIR, default_start="2026-11-01", default_end="2026-11-30"
        )
        charts_src = "".join(nb["cells"][5]["source"])

        def _make_fake_mpl():
            fake_mpl = types.ModuleType("matplotlib")
            fake_mpl.use = MagicMock()
            fake_plt = types.ModuleType("matplotlib.pyplot")
            fake_axes = [MagicMock(), MagicMock(), MagicMock()]
            fake_fig = MagicMock()
            fake_plt.subplots = MagicMock(return_value=(fake_fig, fake_axes))
            fake_plt.tight_layout = MagicMock()
            fake_plt.close = MagicMock()
            fake_plt.show = MagicMock()
            fake_mpl.pyplot = fake_plt
            return fake_mpl, fake_plt, fake_fig, fake_axes

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "fbpa_trades.csv")
            with open(csv_path, "w", encoding="utf-8") as fh:
                fh.write("entry_date,exit_date,symbol\n")

            # Case 1: Empty trades and empty equity curve.
            fake_mpl, fake_plt, fake_fig, fake_axes = _make_fake_mpl()
            with patch.dict(
                sys.modules, {"matplotlib": fake_mpl, "matplotlib.pyplot": fake_plt}
            ):
                exec(
                    compile(charts_src, "cell_5.py", "exec"),
                    {
                        "report": {
                            "portfolio": {"starting_equity": 100000.0},
                            "trades": [],
                            "equity_curve": [],
                            "benchmarks": {"buy_and_hold": {"equity_curve": []}},
                        },
                        "CSV_PATH": csv_path,
                        "download_csv": True,
                        "HEADLESS_PLOT": True,
                    },
                )
            fake_plt.subplots.assert_not_called()

            # Case 2: Empty trades with populated equity curve and SPY benchmark.
            fake_mpl, fake_plt, fake_fig, fake_axes = _make_fake_mpl()
            with patch.dict(
                sys.modules, {"matplotlib": fake_mpl, "matplotlib.pyplot": fake_plt}
            ):
                exec(
                    compile(charts_src, "cell_5.py", "exec"),
                    {
                        "report": {
                            "portfolio": {"starting_equity": 100000.0},
                            "trades": [],
                            "equity_curve": [
                                {"date": "2026-11-02", "equity": 100000.0},
                                {"date": "2026-11-03", "equity": 100000.0},
                            ],
                            "benchmarks": {
                                "buy_and_hold": {
                                    "equity_curve": [
                                        {"date": "2026-11-02", "equity": 100000.0},
                                        {"date": "2026-11-03", "equity": 101200.0},
                                    ]
                                }
                            },
                        },
                        "CSV_PATH": csv_path,
                        "download_csv": False,
                        "HEADLESS_PLOT": True,
                    },
                )
            fake_mpl.use.assert_called_once_with("Agg")
            fake_plt.subplots.assert_called_once()
            fake_axes[2].hist.assert_not_called()
            fake_axes[2].text.assert_called_once()
            fake_plt.close.assert_called_once_with(fake_fig)
            fake_plt.show.assert_not_called()

            # Case 3: Non-empty trades + benchmarks; drawdown matches backtest.py calculation.
            saved_path = list(sys.path)
            saved_modules = {
                name: sys.modules[name]
                for name in ("scripts", "scripts.universe", "scripts.fbpa_engine", "scripts.backtest")
                if name in sys.modules
            }
            try:
                sys.path.insert(0, FBPA_ROOT)
                from scripts import backtest as bt_mod

                eq_curve = [
                    {"date": "2026-11-02", "equity": 100000.0},
                    {"date": "2026-11-03", "equity": 102000.0},
                    {"date": "2026-11-04", "equity": 96900.0},
                ]
                metrics = bt_mod._compute_equity_metrics(
                    equity_curve=eq_curve,
                    starting_equity=100000.0,
                    total_fees=20.0,
                    trade_pnls=[2000.0, -5100.0],
                    exposed_days=3,
                    exposure_pcts=[50.0, 50.0, 50.0],
                )
            finally:
                _restore_scripts_modules(saved_path, saved_modules)

            trades = [
                {"entry_date": "2026-11-02", "exit_date": "2026-11-03", "symbol": "AAA", "net_pnl": 2000.0},
                {"entry_date": "2026-11-03", "exit_date": "2026-11-04", "symbol": "BBB", "net_pnl": -5100.0},
            ]
            fake_mpl, fake_plt, fake_fig, fake_axes = _make_fake_mpl()
            chart_ns = {
                "report": {
                    "portfolio": metrics,
                    "trades": trades,
                    "equity_curve": eq_curve,
                    "benchmarks": {
                        "buy_and_hold": {
                            "equity_curve": [
                                {"date": "2026-11-02", "equity": 100000.0},
                                {"date": "2026-11-03", "equity": 100500.0},
                                {"date": "2026-11-04", "equity": 99800.0},
                            ]
                        }
                    },
                },
                "CSV_PATH": csv_path,
                "download_csv": False,
                "HEADLESS_PLOT": True,
            }
            with patch.dict(
                sys.modules, {"matplotlib": fake_mpl, "matplotlib.pyplot": fake_plt}
            ):
                exec(compile(charts_src, "cell_5.py", "exec"), chart_ns)

            self.assertAlmostEqual(
                float(chart_ns["_eq_df"]["drawdown_pct"].max()),
                float(metrics["max_drawdown_pct"]),
                places=4,
            )
            self.assertEqual(fake_axes[0].plot.call_count, 2)
            fake_axes[2].hist.assert_called_once()
            fake_plt.close.assert_called_once_with(fake_fig)
            fake_plt.show.assert_not_called()

    def test_checked_in_notebook_is_up_to_date_and_detects_drift(self):
        mod = _load_builder()
        self.assertTrue(os.path.isfile(NOTEBOOK_PATH), f"Missing {NOTEBOOK_PATH}")
        self.assertEqual(mod.main(["--check"]), 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            missing_path = os.path.join(tmpdir, "missing.ipynb")
            self.assertNotEqual(
                mod.main(["--output", missing_path, "--scripts-dir", SCRIPTS_DIR, "--check"]),
                0,
            )

            scripts_copy = os.path.join(tmpdir, "scripts")
            shutil.copytree(
                SCRIPTS_DIR, scripts_copy, ignore=shutil.ignore_patterns("__pycache__")
            )
            out_path = os.path.join(tmpdir, "out.ipynb")
            self.assertEqual(
                mod.main(["--output", out_path, "--scripts-dir", scripts_copy]), 0
            )
            self.assertEqual(
                mod.main(["--output", out_path, "--scripts-dir", scripts_copy, "--check"]),
                0,
            )
            with open(out_path, "a", encoding="utf-8") as fh:
                fh.write(" ")
            self.assertNotEqual(
                mod.main(["--output", out_path, "--scripts-dir", scripts_copy, "--check"]),
                0,
            )

            self.assertEqual(
                mod.main(["--output", out_path, "--scripts-dir", scripts_copy]), 0
            )
            with open(os.path.join(scripts_copy, "backtest.py"), "a", encoding="utf-8") as fh:
                fh.write("\n# drift\n")
            self.assertNotEqual(
                mod.main(["--output", out_path, "--scripts-dir", scripts_copy, "--check"]),
                0,
            )


if __name__ == "__main__":
    unittest.main()
