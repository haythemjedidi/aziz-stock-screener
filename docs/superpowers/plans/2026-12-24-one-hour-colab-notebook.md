# 1-Hour Trade Google Colab Notebook Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a generator script and self-contained Google Colab `.ipynb` notebook that bundles all five `n8n-1-hour-trade` strategy scripts, exposes Colab `#@param` form inputs, runs `backtest.run_backtest`, renders charts, and exports CSV results.

**Architecture:** `n8n-1-hour-trade/scripts/build_colab_notebook.py` reads the five scripts in `n8n-1-hour-trade/scripts/`, `zlib`+`base64`-encodes them into a collapsed setup cell inside `n8n-1-hour-trade/one_hour_trade_backtest_colab.ipynb`, and emits Colab form cells for credentials, parameters, execution, and `matplotlib` visualization. Tests in `tests/one_hour_trade/test_build_colab_notebook.py` verify byte-for-byte unpacking, Python syntax, parameter validation, non-Colab fallback, zero-trade plotting, and `--check` staleness detection.

**Tech Stack:** Python 3 stdlib (`json`, `zlib`, `base64`, `argparse`, `unittest`), Jupyter nbformat v4.5 JSON, Google Colab `#@param` forms & `userdata`, `alpaca-py`, `pandas`, `tabulate`, `matplotlib`.

**Spec:** [2026-12-24-one-hour-colab-notebook-design.md](file:///home/jedidi/Desktop/freellm/aziz-stock-screener/docs/superpowers/specs/2026-12-24-one-hour-colab-notebook-design.md)

## Global Constraints

- **No Emojis:** Zero emojis in any Python file, generated `.ipynb`, test, or documentation.
- **No Strategy Drift:** Do not modify `scan_runners.py`, `place_oto_order.py`, `manage_position.py`, `log_run.py`, or `backtest.py`; bundle their exact contents verbatim.
- **Valid Notebook Format:** Output must be valid nbformat `4.5` JSON (`nbformat: 4`, `nbformat_minor: 5`) with `colab` form metadata where applicable.
- **Credentials Hygiene:** Never embed API keys; prefer `google.colab.userdata` with blank `#@param` / `getpass` fallback.
- **Test Runner:** Verify with `python3 -m unittest` on both the new test file and the full `tests/one_hour_trade` suite.

## Review Focus

- Empty or mixed-delimiter `tickers` input (`""`, `"  "`, `"aapl, tsla nvda"`) must normalize to `None` when blank or `["AAPL", "TSLA", "NVDA"]` without empty strings.
- Invalid parameters (`start_date > end_date`, `risk_pct` outside `[1.0, 3.0]`, `max_open_positions < 1`, `equity <= 0`, `limit_offset < 0`, or `use_ai=True` without `DEEPSEEK_API_KEY`) must raise a clear `ValueError` before making API calls.
- Zero-trade backtest results (`trades == []`) must complete summary printing, chart rendering, and CSV generation cleanly without `KeyError` or empty-axis failures.
- Non-Colab execution (no `google.colab` package, `/content` not writable) must fall back to a writable local directory and skip `google.colab.files.download` cleanly.
- Checked-in `.ipynb` staleness: `--check` must fail when the `.ipynb` differs from `n8n-1-hour-trade/scripts/*.py` and pass when freshly generated.

---

### Task 1: Notebook Generator, Bundler, and Input/Chart Cells

**Files:**
- Create: `n8n-1-hour-trade/scripts/build_colab_notebook.py`
- Test: `tests/one_hour_trade/test_build_colab_notebook.py`

**Interfaces:**
- Consumes: `n8n-1-hour-trade/scripts/{scan_runners,place_oto_order,manage_position,log_run,backtest}.py`
- Produces:
  - `BUNDLE_FILENAMES: tuple[str, ...]`
  - `load_bundle_sources(scripts_dir: str) -> dict[str, str]`
  - `encode_bundle(sources: dict[str, str]) -> str`
  - `build_notebook_dict(scripts_dir: str, default_start: str | None = None, default_end: str | None = None) -> dict`
  - `write_notebook(output_path: str, scripts_dir: str | None = None, default_start: str | None = None, default_end: str | None = None) -> str`
  - `main(argv: list[str] | None = None) -> int` (supports `--output`, `--scripts-dir`, `--check`)

- [ ] **Step 1: Write failing tests for bundle encoding, notebook schema, cell syntax, input normalization/validation, non-Colab fallback, zero-trade charting, and `--check`**

```python
# tests/one_hour_trade/test_build_colab_notebook.py
import ast
import base64
import importlib.util
import json
import os
import sys
import tempfile
import unittest
import zlib
from unittest.mock import MagicMock, patch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "n8n-1-hour-trade", "scripts")
BUILDER_PATH = os.path.join(SCRIPTS_DIR, "build_colab_notebook.py")


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_colab_notebook", BUILDER_PATH)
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
            {"scan_runners.py", "place_oto_order.py", "manage_position.py", "log_run.py", "backtest.py"},
        )
        encoded = mod.encode_bundle(sources)
        decoded = json.loads(zlib.decompress(base64.b64decode(encoded)).decode("utf-8"))
        self.assertEqual(decoded, sources)

    def test_notebook_structure_syntax_and_no_emojis(self):
        mod = _load_builder()
        nb = mod.build_notebook_dict(SCRIPTS_DIR, default_start="2026-11-24", default_end="2026-12-23")
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(nb["nbformat_minor"], 5)
        raw_json = json.dumps(nb)
        for ch in raw_json:
            self.assertLessEqual(ord(ch), 0x26FF, f"Unexpected non-ASCII/emoji char {ch!r}")
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 5)
        for idx, cell in enumerate(code_cells):
            src = "".join(cell["source"])
            ast.parse(src, filename=f"cell_{idx}.py")

    def test_unpack_cell_extracts_and_imports_backtest(self):
        mod = _load_builder()
        nb = mod.build_notebook_dict(SCRIPTS_DIR, default_start="2026-11-24", default_end="2026-12-23")
        setup_src = "".join(nb["cells"][1]["source"])
        with tempfile.TemporaryDirectory() as tmpdir:
            ns = {"__name__": "__main__", "ONE_HOUR_DIR_OVERRIDE": tmpdir, "SKIP_PIP_INSTALL": True}
            exec(compile(setup_src, "cell_1.py", "exec"), ns)
            for fname, expected in mod.load_bundle_sources(SCRIPTS_DIR).items():
                with open(os.path.join(tmpdir, fname), "r", encoding="utf-8") as fh:
                    self.assertEqual(fh.read(), expected)
            self.assertTrue(callable(ns["backtest"].run_backtest))

    def test_param_parsing_validation_and_zero_trade_charts(self):
        mod = _load_builder()
        nb = mod.build_notebook_dict(SCRIPTS_DIR, default_start="2026-11-24", default_end="2026-12-23")
        params_src = "".join(nb["cells"][3]["source"])
        charts_src = "".join(nb["cells"][5]["source"])
        ns = {}
        exec(compile(params_src, "cell_3.py", "exec"), ns)
        self.assertIsNone(ns["parse_tickers_input"](""))
        self.assertIsNone(ns["parse_tickers_input"](" ,  "))
        self.assertEqual(ns["parse_tickers_input"]("aapl, tsla nvda aapl"), ["AAPL", "TSLA", "NVDA"])
        with self.assertRaises(ValueError):
            ns["validate_notebook_params"]("2026-12-10", "2026-12-01", 100000.0, 2.0, 1, 0.0, False, "")
        with self.assertRaises(ValueError):
            ns["validate_notebook_params"]("2026-12-01", "2026-12-10", 100000.0, 5.0, 1, 0.0, False, "")
        with self.assertRaises(ValueError):
            ns["validate_notebook_params"]("2026-12-01", "2026-12-10", 100000.0, 2.0, 1, 0.0, True, "")

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "trades.csv")
            with open(csv_path, "w", encoding="utf-8") as fh:
                fh.write("date,ticker\n")
            chart_ns = {
                "result": {"summary": {"starting_equity": 100000.0, "ending_equity": 100000.0}, "trades": []},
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
            self.assertEqual(mod.main(["--output", out_path, "--scripts-dir", SCRIPTS_DIR, "--check"]), 0)
            with open(out_path, "a", encoding="utf-8") as fh:
                fh.write(" ")
            self.assertNotEqual(mod.main(["--output", out_path, "--scripts-dir", SCRIPTS_DIR, "--check"]), 0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests/one_hour_trade/test_build_colab_notebook.py -v`
Expected: FAIL (`FileNotFoundError` / `ImportError` because `build_colab_notebook.py` does not exist yet).

- [ ] **Step 3: Implement `n8n-1-hour-trade/scripts/build_colab_notebook.py`**

Implement `BUNDLE_FILENAMES`, `load_bundle_sources(scripts_dir)`, `encode_bundle(sources)`, `build_notebook_dict(scripts_dir, default_start=None, default_end=None)`, `write_notebook(output_path, scripts_dir=None, default_start=None, default_end=None)`, and `main(argv=None)`.
Ensure:
- Default `default_start` / `default_end` fall back to deterministic ISO dates (30 days prior through yesterday in `America/New_York`, or fixed defaults when passed) so `--check` and repeated builds are deterministic when `--default-start` / `--default-end` match the existing file or via reading existing dates during `--check` (better: derive `default_end` as a fixed sensible date or preserve stable defaults like `"2026-11-24"` / `"2026-12-23"` or today-minus-30d with `--check` passing existing dates, OR keep stable default dates in the builder unless overridden so `--check` is 100% deterministic across days!). Let's pin deterministic default dates (`default_end = "2026-12-23"`, `default_start = "2026-11-24"`) and note in the form/markdown that users pick their range with the date pickers — that way `--check` never spuriously fails tomorrow!
- Every code cell is pure valid Python (Colab `#@title` and `#@param` are Python comments, so `ast.parse` succeeds cleanly without stripping).
- Cell 1 checks `os.environ.get("SKIP_PIP_INSTALL")` or `globals().get("SKIP_PIP_INSTALL")` and uses `importlib.util.find_spec` so already-installed packages aren't re-installed, and honors `globals().get("ONE_HOUR_DIR_OVERRIDE")` or `/content/one_hour_trade` (falling back to `./one_hour_trade` if `/content` does not exist/is not writable).
- Cell 2 reads `google.colab.userdata.get(...)` cleanly in a `try/except`, checks manual `#@param` overrides (`alpaca_api_key`, `alpaca_secret_key`, `deepseek_api_key`), prompts via `getpass` only if keys are still missing and `sys.stdin.isatty()`, and sets `os.environ["ALPACA_API_KEY"]`, `os.environ["ALPACA_SECRET_KEY"]`, and `os.environ["DEEPSEEK_API_KEY"]`.
- Cell 3 defines `#@param` form variables for all `run_backtest` options plus `parse_tickers_input(raw: str) -> list[str] | None` and `validate_notebook_params(...)`.
- Cell 4 validates inputs, sets up `backtest.configure_logging`, instantiates `trading_client, data_client = scan_runners.get_clients()`, creates `NewsClient` when `use_ai=True`, calls `backtest.run_backtest(...)`, prints the summary block and formatted trades table.
- Cell 5 renders equity curve, drawdown %, and R-multiple histogram when filled trades exist (printing a clean message on 0 filled trades) and triggers `google.colab.files.download(CSV_PATH)` inside `try/except ImportError`.
- Strict no-emoji rule across every string.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m unittest tests/one_hour_trade/test_build_colab_notebook.py -v`
Expected: PASS (5/5 tests pass).

- [ ] **Step 5: Commit**

```bash
git add n8n-1-hour-trade/scripts/build_colab_notebook.py tests/one_hour_trade/test_build_colab_notebook.py
git commit -m "feat(one-hour-trade): add Colab notebook bundler and tests"
```

---

### Task 2: Generate Checked-in Colab Notebook & Update README

**Files:**
- Create: `n8n-1-hour-trade/one_hour_trade_backtest_colab.ipynb`
- Modify: `n8n-1-hour-trade/README.md`
- Modify: `tests/one_hour_trade/test_build_colab_notebook.py` (add checked-in notebook freshness test)

**Interfaces:**
- Consumes: `build_colab_notebook.main` from Task 1
- Produces: Checked-in `n8n-1-hour-trade/one_hour_trade_backtest_colab.ipynb` and documented rebuild command in `n8n-1-hour-trade/README.md`.

- [ ] **Step 1: Add failing test asserting checked-in `.ipynb` exists and passes `--check`**

Add `test_checked_in_notebook_is_up_to_date` to `tests/one_hour_trade/test_build_colab_notebook.py` checking `n8n-1-hour-trade/one_hour_trade_backtest_colab.ipynb` exists and `mod.main(["--check"]) == 0`.

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests/one_hour_trade/test_build_colab_notebook.py::TestBuildColabNotebook::test_checked_in_notebook_is_up_to_date -v`
Expected: FAIL because `one_hour_trade_backtest_colab.ipynb` has not been generated yet.

- [ ] **Step 3: Generate `n8n-1-hour-trade/one_hour_trade_backtest_colab.ipynb` and document it in `n8n-1-hour-trade/README.md`**

Run `python3 n8n-1-hour-trade/scripts/build_colab_notebook.py` and add a concise **Google Colab Notebook** subsection under Section 7 (`Historical Backtesting`) of `n8n-1-hour-trade/README.md` covering uploading `one_hour_trade_backtest_colab.ipynb`, setting Colab Secrets (`ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, optional `DEEPSEEK_API_KEY`), and rebuilding after script edits (`python3 n8n-1-hour-trade/scripts/build_colab_notebook.py --check`).

- [ ] **Step 4: Run full verification suite**

Run:
`python3 -m unittest discover -s tests/one_hour_trade -v`
`python3 n8n-1-hour-trade/scripts/build_colab_notebook.py --check`
Expected: All tests in `tests/one_hour_trade` PASS (0 failures, 0 errors) and `--check` exits `0`.

- [ ] **Step 5: Commit**

```bash
git add n8n-1-hour-trade/one_hour_trade_backtest_colab.ipynb n8n-1-hour-trade/README.md tests/one_hour_trade/test_build_colab_notebook.py
git commit -m "feat(one-hour-trade): generate Colab backtest notebook and update README"
```
