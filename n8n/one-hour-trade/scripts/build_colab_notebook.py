#!/usr/bin/env python3
"""
Builds and verifies the standalone Google Colab backtest notebook for
The 1-Hour Trade strategy by bundling the production scripts verbatim.
"""

import argparse
import base64
import json
import os
import sys
import zlib

BUNDLE_FILENAMES: tuple[str, ...] = (
    "scan_runners.py",
    "place_oto_order.py",
    "manage_position.py",
    "log_run.py",
    "backtest.py",
)

DEFAULT_START_DATE = "2026-11-24"
DEFAULT_END_DATE = "2026-12-23"

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_OUTPUT = os.path.join(
    os.path.dirname(_SCRIPTS_DIR), "one_hour_trade_backtest_colab.ipynb"
)


def load_bundle_sources(scripts_dir: str) -> dict[str, str]:
    """Reads all bundled 1-Hour Trade strategy modules from `scripts_dir`."""
    sources: dict[str, str] = {}
    for fname in BUNDLE_FILENAMES:
        path = os.path.join(scripts_dir, fname)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing required bundle module: {path}")
        with open(path, "r", encoding="utf-8") as fh:
            sources[fname] = fh.read()
    return sources


def encode_bundle(sources: dict[str, str]) -> str:
    """Compresses and base64-encodes a `{filename: source}` mapping."""
    payload = json.dumps(sources, sort_keys=True, separators=(",", ":")).encode("utf-8")
    compressed = zlib.compress(payload, level=9)
    return base64.b64encode(compressed).decode("ascii")


def _to_source_lines(text: str) -> list[str]:
    lines = text.splitlines(keepends=True)
    return lines if lines else [""]


def _markdown_cell(cell_id: str, text: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": _to_source_lines(text.strip("\n")),
    }


def _code_cell(cell_id: str, code: str, collapsed_form: bool = False) -> dict:
    metadata: dict = {}
    if collapsed_form:
        metadata["cellView"] = "form"
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": metadata,
        "outputs": [],
        "source": _to_source_lines(code.strip("\n")),
    }


def _build_cell_1_setup(bundle_b64: str) -> str:
    return f'''#@title 1. Install Dependencies & Unpack Bundled Modules
import base64
import importlib.util
import json
import os
import subprocess
import sys
import zlib

if not globals().get("SKIP_PIP_INSTALL") and not os.environ.get("SKIP_PIP_INSTALL"):
    _pkg_map = {{
        "alpaca": "alpaca-py",
        "pandas": "pandas",
        "tabulate": "tabulate",
        "matplotlib": "matplotlib",
    }}
    _missing = [pkg for mod_name, pkg in _pkg_map.items() if importlib.util.find_spec(mod_name) is None]
    if _missing:
        print("Installing packages:", ", ".join(_missing))
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *_missing])

_BUNDLE_B64 = "{bundle_b64}"

_override_dir = globals().get("ONE_HOUR_DIR_OVERRIDE")
if _override_dir:
    WORK_DIR = str(_override_dir)
elif os.path.isdir("/content") and os.access("/content", os.W_OK):
    WORK_DIR = "/content/one_hour_trade"
else:
    WORK_DIR = os.path.abspath("one_hour_trade")

os.makedirs(WORK_DIR, exist_ok=True)
_bundle_files = json.loads(zlib.decompress(base64.b64decode(_BUNDLE_B64)).decode("utf-8"))
for _fname, _content in _bundle_files.items():
    with open(os.path.join(WORK_DIR, _fname), "w", encoding="utf-8") as _fh:
        _fh.write(_content)

if WORK_DIR not in sys.path:
    sys.path.insert(0, WORK_DIR)

for _stale in [
    "backtest",
    "scan_runners",
    "one_hour_bt_scan_runners",
    "one_hour_bt_place_oto",
    "one_hour_bt_manage_pos",
    "one_hour_bt_log_run",
]:
    sys.modules.pop(_stale, None)

import scan_runners
import backtest

CSV_PATH = os.path.join(WORK_DIR, "backtest_trades.csv")
LOG_PATH = os.path.join(WORK_DIR, "backtest.log")
print(f"Unpacked {{len(_bundle_files)}} modules into {{WORK_DIR}}")
'''


def _build_cell_2_credentials() -> str:
    return '''#@title 2. API Credentials
#@markdown Leave fields blank to read from Google Colab Secrets (`ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, optional `DEEPSEEK_API_KEY`).
alpaca_api_key = ""  #@param {type:"string"}
alpaca_secret_key = ""  #@param {type:"string"}
deepseek_api_key = ""  #@param {type:"string"}

import getpass
import os
import sys

def _read_colab_secret(name: str) -> str:
    try:
        from google.colab import userdata
        return (userdata.get(name) or "").strip()
    except Exception:
        return ""

def _resolve_secret(param_val: str, env_names: tuple[str, ...], prompt_label: str, required: bool = True) -> str:
    val = (param_val or "").strip()
    if not val:
        for name in env_names:
            val = _read_colab_secret(name)
            if val:
                break
    if not val:
        for name in env_names:
            val = (os.environ.get(name) or "").strip()
            if val:
                break
    if not val and required and (
        sys.stdin.isatty() or "google.colab" in sys.modules or "ipykernel" in sys.modules
    ):
        try:
            val = getpass.getpass(f"Enter {prompt_label}: ").strip()
        except (EOFError, OSError):
            val = ""
    return val

_alpaca_key = _resolve_secret(alpaca_api_key, ("ALPACA_API_KEY", "APCA_API_KEY_ID"), "ALPACA_API_KEY", required=True)
_alpaca_secret = _resolve_secret(alpaca_secret_key, ("ALPACA_SECRET_KEY", "APCA_API_SECRET_KEY"), "ALPACA_SECRET_KEY", required=True)
_deepseek_key = _resolve_secret(deepseek_api_key, ("DEEPSEEK_API_KEY",), "DEEPSEEK_API_KEY", required=False)

if _alpaca_key:
    os.environ["ALPACA_API_KEY"] = _alpaca_key
if _alpaca_secret:
    os.environ["ALPACA_SECRET_KEY"] = _alpaca_secret
if _deepseek_key:
    os.environ["DEEPSEEK_API_KEY"] = _deepseek_key

print("ALPACA_API_KEY:", "set" if os.environ.get("ALPACA_API_KEY") else "MISSING")
print("ALPACA_SECRET_KEY:", "set" if os.environ.get("ALPACA_SECRET_KEY") else "MISSING")
print("DEEPSEEK_API_KEY:", "set" if os.environ.get("DEEPSEEK_API_KEY") else "not set (only needed if use_ai=True)")
'''


def _build_cell_3_parameters(default_start: str, default_end: str) -> str:
    return f'''#@title 3. Backtest Parameters
#@markdown Comma or space-separated tickers (leave empty for full US runner universe).
tickers = ""  #@param {{type:"string"}}
start_date = "{default_start}"  #@param {{type:"date"}}
end_date = "{default_end}"  #@param {{type:"date"}}
feed = "sip"  #@param ["sip", "iex"]
starting_equity = 100000.0  #@param {{type:"number"}}
risk_pct = 2.0  #@param {{type:"number"}}
max_open_positions = 1  #@param {{type:"integer"}}
compound = True  #@param {{type:"boolean"}}
limit_offset = 0.0  #@param {{type:"number"}}
resistance_action = "tighten"  #@param ["tighten", "exit"]
max_rvol_days = 20  #@param {{type:"integer"}}
use_ai = False  #@param {{type:"boolean"}}
deepseek_model = "deepseek-chat"  #@param {{type:"string"}}
verbose_logs = False  #@param {{type:"boolean"}}

import math
import re
from datetime import date

def parse_tickers_input(raw: str) -> list[str] | None:
    """Normalizes comma/space-separated tickers into an uppercase deduplicated list or None."""
    tokens = [t.strip().upper() for t in re.split(r"[\\s,;]+", raw or "") if t.strip()]
    if not tokens:
        return None
    seen: set[str] = set()
    ordered: list[str] = []
    for sym in tokens:
        if sym not in seen:
            seen.add(sym)
            ordered.append(sym)
    return ordered

def validate_notebook_params(
    start_str: str,
    end_str: str,
    equity_val: float,
    risk_pct_val: float,
    max_open_pos: int,
    limit_off: float,
    use_ai_flag: bool,
    deepseek_key_val: str,
    max_rvol_days_val: int = 20,
) -> tuple[date, date]:
    """Validates form parameters before issuing any Alpaca or DeepSeek requests."""
    start_dt = date.fromisoformat(str(start_str).strip())
    end_dt = date.fromisoformat(str(end_str).strip())
    if start_dt > end_dt:
        raise ValueError(f"start_date ({{start_dt}}) must be <= end_date ({{end_dt}}).")
    if not math.isfinite(float(equity_val)) or float(equity_val) <= 0:
        raise ValueError("starting_equity must be a positive finite number.")
    if not (1.0 <= float(risk_pct_val) <= 3.0):
        raise ValueError(f"risk_pct must be between 1.0 and 3.0, got {{risk_pct_val}}.")
    if int(max_open_pos) < 1:
        raise ValueError(f"max_open_positions must be >= 1, got {{max_open_pos}}.")
    if not math.isfinite(float(limit_off)) or float(limit_off) < 0:
        raise ValueError("limit_offset must be a finite number >= 0.0.")
    if int(max_rvol_days_val) < 1:
        raise ValueError(f"max_rvol_days must be >= 1, got {{max_rvol_days_val}}.")
    if use_ai_flag and not (deepseek_key_val or "").strip():
        raise ValueError("DEEPSEEK_API_KEY is required when use_ai is enabled.")
    return start_dt, end_dt

parsed_tickers = parse_tickers_input(tickers)
print("Tickers:", parsed_tickers if parsed_tickers else "Full US runner universe")
print(f"Window: {{start_date}} to {{end_date}} | Feed: {{feed.upper()}} | Equity: ${{float(starting_equity):,.2f}} | Risk: {{float(risk_pct):.2f}}%")
'''


def _build_cell_4_run() -> str:
    return '''#@title 4. Run Backtest
import os
import pandas as pd
from alpaca.data.enums import DataFeed
from alpaca.data.historical import NewsClient

deepseek_key_env = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
start_dt, end_dt = validate_notebook_params(
    start_date,
    end_date,
    starting_equity,
    risk_pct,
    max_open_positions,
    limit_offset,
    use_ai,
    deepseek_key_env,
    max_rvol_days,
)
parsed_tickers = parse_tickers_input(tickers)

if not (os.environ.get("ALPACA_API_KEY") or os.environ.get("APCA_API_KEY_ID")):
    raise RuntimeError("Missing ALPACA_API_KEY. Run Cell 2 or add it to Colab Secrets.")
if not (os.environ.get("ALPACA_SECRET_KEY") or os.environ.get("APCA_API_SECRET_KEY")):
    raise RuntimeError("Missing ALPACA_SECRET_KEY. Run Cell 2 or add it to Colab Secrets.")

backtest.configure_logging(log_file=LOG_PATH, verbose=bool(verbose_logs), quiet=False)
trading_client, data_client = scan_runners.get_clients()
news_client = None
if use_ai:
    _ak = os.environ.get("ALPACA_API_KEY") or os.environ.get("APCA_API_KEY_ID")
    _sk = os.environ.get("ALPACA_SECRET_KEY") or os.environ.get("APCA_API_SECRET_KEY")
    news_client = NewsClient(_ak, _sk)

selected_feed = DataFeed.SIP if feed == "sip" else DataFeed.IEX

result = backtest.run_backtest(
    trading_client=trading_client,
    data_client=data_client,
    news_client=news_client,
    start_date=start_dt,
    end_date=end_dt,
    feed=selected_feed,
    starting_equity=float(starting_equity),
    risk_pct=float(risk_pct),
    custom_symbols=parsed_tickers,
    max_open_positions=int(max_open_positions),
    compound=bool(compound),
    limit_offset=float(limit_offset),
    resistance_action=resistance_action,
    use_ai=bool(use_ai),
    deepseek_api_key=deepseek_key_env,
    deepseek_model=deepseek_model.strip() or "deepseek-chat",
    csv_path=CSV_PATH,
    max_rvol_days=int(max_rvol_days),
)

s = result["summary"]
pf_display = "inf" if s["profit_factor"] is None else s["profit_factor"]
print("\\n=== 1-HOUR TRADE BACKTEST SUMMARY ===")
print(f"Range:           {start_dt.isoformat()} to {end_dt.isoformat()} ({feed.upper()})")
print(f"Starting Equity: ${s['starting_equity']:,.2f}")
print(f"Ending Equity:   ${s['ending_equity']:,.2f} ({s['total_return_pct']:+.2f}%)")
print(f"Signals:         {s['signals']} | Filled Trades: {s['trades']} | No-Fills: {s['no_fills']} | Invalid: {s['invalid']}")
print(f"Win Rate:        {s['win_rate_pct']:.2f}% | Avg R: {s['avg_r']:+.2f}R | Profit Factor: {pf_display}")
print(f"Max Drawdown:    {s['max_drawdown_pct']:.2f}%")
print("=====================================\\n")

if result["trades"]:
    trades_df = pd.DataFrame(result["trades"])
    print(scan_runners.format_dataframe_table(trades_df))
else:
    print("No candidate trades were generated in this window.")
'''


def _build_cell_5_charts() -> str:
    return '''#@title 5. Equity & Drawdown Charts + CSV Download
download_csv = True  #@param {type:"boolean"}

import os
import pandas as pd

_trades = result.get("trades", [])
_filled = [t for t in _trades if t.get("status") in ("win", "loss", "eod_close")]

if not _filled:
    print("No filled trades to chart.")
else:
    import matplotlib

    if globals().get("HEADLESS_PLOT") or os.environ.get("HEADLESS_PLOT"):
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    _df = pd.DataFrame(_filled).copy()
    _start_eq = float(result["summary"]["starting_equity"])
    _df["cum_pnl"] = _df["pnl"].astype(float).cumsum()
    _df["equity"] = _start_eq + _df["cum_pnl"]
    _df["peak_equity"] = _df["equity"].cummax().clip(lower=_start_eq)
    _df["drawdown_pct"] = (
        ((_df["peak_equity"] - _df["equity"]) / _df["peak_equity"]).where(_df["peak_equity"] > 0, 0.0)
        * 100.0
    )

    _x = [0, *range(1, len(_df) + 1)]
    _eq_series = [_start_eq, *_df["equity"].tolist()]
    _dd_series = [0.0, *_df["drawdown_pct"].tolist()]
    fig, axes = plt.subplots(3, 1, figsize=(11, 10))

    axes[0].plot(_x, _eq_series, marker="o", linewidth=1.8, color="#1f77b4")
    axes[0].axhline(_start_eq, linestyle="--", linewidth=1.0, color="#666666")
    axes[0].set_title("Cumulative Equity Curve (Filled Trades)")
    axes[0].set_ylabel("Equity ($)")
    axes[0].grid(True, alpha=0.3)

    axes[1].fill_between(_x, _dd_series, 0.0, color="#d62728", alpha=0.35)
    axes[1].plot(_x, _dd_series, marker="o", linewidth=1.2, color="#d62728")
    axes[1].set_title("Drawdown (%)")
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].grid(True, alpha=0.3)

    _r_vals = _df["r_multiple"].astype(float)
    axes[2].hist(_r_vals, bins=min(20, max(5, len(_r_vals))), color="#2ca02c", edgecolor="black", alpha=0.75)
    axes[2].axvline(0.0, linestyle="--", linewidth=1.0, color="#333333")
    axes[2].set_title("R-Multiple Distribution")
    axes[2].set_xlabel("R-Multiple")
    axes[2].set_ylabel("Trades")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    if globals().get("HEADLESS_PLOT") or os.environ.get("HEADLESS_PLOT"):
        plt.close(fig)
    else:
        plt.show()

if download_csv and os.path.isfile(CSV_PATH):
    try:
        from google.colab import files
        files.download(CSV_PATH)
    except ImportError:
        print(f"CSV saved at: {CSV_PATH}")
'''


def build_notebook_dict(
    scripts_dir: str,
    default_start: str | None = None,
    default_end: str | None = None,
) -> dict:
    """Builds the complete nbformat v4.5 dictionary for Google Colab."""
    sources = load_bundle_sources(scripts_dir)
    bundle_b64 = encode_bundle(sources)
    start_str = default_start or DEFAULT_START_DATE
    end_str = default_end or DEFAULT_END_DATE

    intro_md = (
        "# The 1-Hour Trade - Historical Backtester (Google Colab)\n\n"
        "Self-contained backtester bundling the production `n8n/one-hour-trade` modules:\n"
        "`scan_runners.py`, `place_oto_order.py`, `manage_position.py`, `log_run.py`, and `backtest.py`.\n\n"
        "## Quick Start\n"
        "1. Run **Cell 1** to install dependencies and unpack the bundled modules.\n"
        "2. Add `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` (plus optional `DEEPSEEK_API_KEY` if enabling AI filtering) "
        "to Colab Secrets (the key icon on the left sidebar) or paste them in **Cell 2**.\n"
        "3. Configure date range, tickers, risk, and feed in **Cell 3**.\n"
        "4. Run **Cell 4** to execute the point-in-time backtest, then **Cell 5** for charts and CSV export.\n\n"
        "> Note: `sip` feed requires an Alpaca Market Data Plus subscription; switch `feed` to `iex` if using the free data tier."
    )

    cells = [
        _markdown_cell("intro", intro_md),
        _code_cell("setup_bundle", _build_cell_1_setup(bundle_b64), collapsed_form=True),
        _code_cell("credentials", _build_cell_2_credentials(), collapsed_form=True),
        _code_cell("parameters", _build_cell_3_parameters(start_str, end_str), collapsed_form=True),
        _code_cell("run_backtest", _build_cell_4_run(), collapsed_form=False),
        _code_cell("charts_export", _build_cell_5_charts(), collapsed_form=True),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {
                "name": "one_hour_trade_backtest_colab.ipynb",
                "provenance": [],
            },
            "kernelspec": {
                "display_name": "Python 3",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
            },
        },
        "cells": cells,
    }


def render_notebook_json(
    scripts_dir: str,
    default_start: str | None = None,
    default_end: str | None = None,
) -> str:
    """Renders the notebook dictionary to deterministic formatted JSON."""
    nb = build_notebook_dict(
        scripts_dir=scripts_dir,
        default_start=default_start,
        default_end=default_end,
    )
    return json.dumps(nb, indent=1, ensure_ascii=True) + "\n"


def write_notebook(
    output_path: str,
    scripts_dir: str | None = None,
    default_start: str | None = None,
    default_end: str | None = None,
) -> str:
    """Writes the generated Colab `.ipynb` file to `output_path`."""
    resolved_scripts = scripts_dir or _SCRIPTS_DIR
    rendered = render_notebook_json(
        resolved_scripts,
        default_start=default_start,
        default_end=default_end,
    )
    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(rendered)
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate or verify the bundled Google Colab backtest notebook."
    )
    parser.add_argument(
        "--output",
        default=_DEFAULT_OUTPUT,
        help="Destination .ipynb path.",
    )
    parser.add_argument(
        "--scripts-dir",
        default=_SCRIPTS_DIR,
        help="Directory containing the 5 1-Hour Trade scripts.",
    )
    parser.add_argument(
        "--default-start",
        default=DEFAULT_START_DATE,
        help="Default start_date form value (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--default-end",
        default=DEFAULT_END_DATE,
        help="Default end_date form value (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that --output is up to date without modifying it.",
    )
    args = parser.parse_args(argv)

    expected = render_notebook_json(
        scripts_dir=args.scripts_dir,
        default_start=args.default_start,
        default_end=args.default_end,
    )
    if args.check:
        if not os.path.isfile(args.output):
            print(f"Notebook missing: {args.output}", file=sys.stderr)
            return 1
        with open(args.output, "r", encoding="utf-8") as fh:
            actual = fh.read()
        if actual != expected:
            print(
                f"Notebook is stale: {args.output}. Re-run build_colab_notebook.py.",
                file=sys.stderr,
            )
            return 1
        return 0

    write_notebook(
        output_path=args.output,
        scripts_dir=args.scripts_dir,
        default_start=args.default_start,
        default_end=args.default_end,
    )
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
