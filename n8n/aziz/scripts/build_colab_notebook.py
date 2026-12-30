#!/usr/bin/env python3
"""
Builds and verifies the standalone Google Colab backtest notebook for
Zarattini, Barbon, & Aziz (2024) 5m ORB (`--strategy zba2024`) and legacy Aziz strategies.
"""

import argparse
import base64
import json
import os
import sys
import zlib

BUNDLE_FILENAMES: tuple[str, ...] = (
    "scan_gappers.py",
    "place_order.py",
    "log_run.py",
    "orb_screener.py",
    "backtest.py",
)

DEFAULT_START_DATE = "2026-11-01"
DEFAULT_END_DATE = "2026-11-30"

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT = os.path.join(
    os.path.dirname(_SCRIPTS_DIR), "aziz_orb_backtest_colab.ipynb"
)


def load_bundle_sources(scripts_dir: str) -> dict[str, str]:
    """Reads all bundled Aziz ORB strategy modules from `scripts_dir`."""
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

_override_dir = globals().get("AZIZ_DIR_OVERRIDE")
if _override_dir:
    WORK_DIR = str(_override_dir)
elif os.path.isdir("/content") and os.access("/content", os.W_OK):
    WORK_DIR = "/content/aziz_orb"
else:
    WORK_DIR = os.path.abspath("aziz_orb")

SCRIPTS_DIR = os.path.join(WORK_DIR, "scripts")
os.makedirs(SCRIPTS_DIR, exist_ok=True)
with open(os.path.join(SCRIPTS_DIR, "__init__.py"), "w", encoding="utf-8") as _fh:
    _fh.write("")

_bundle_files = json.loads(zlib.decompress(base64.b64decode(_BUNDLE_B64)).decode("utf-8"))
for _fname, _content in _bundle_files.items():
    with open(os.path.join(SCRIPTS_DIR, _fname), "w", encoding="utf-8") as _fh:
        _fh.write(_content)

if WORK_DIR in sys.path:
    sys.path.remove(WORK_DIR)
sys.path.insert(0, WORK_DIR)

for _stale in (
    "scripts",
    "scripts.scan_gappers",
    "scripts.place_order",
    "scripts.log_run",
    "scripts.orb_screener",
    "scripts.backtest",
):
    sys.modules.pop(_stale, None)

from scripts import scan_gappers as aziz_gappers
from scripts import orb_screener
from scripts import backtest as aziz_backtest

CSV_PATH = os.path.join(WORK_DIR, "aziz_orb_trades.csv")
print(f"Unpacked {{len(_bundle_files)}} modules into {{SCRIPTS_DIR}}")
'''


def _build_cell_2_credentials() -> str:
    return '''#@title 2. Alpaca API Credentials
#@markdown Leave fields blank to read from Google Colab Secrets (`ALPACA_API_KEY`, `ALPACA_SECRET_KEY`).
alpaca_api_key = ""  #@param {type:"string"}
alpaca_secret_key = ""  #@param {type:"string"}

import getpass
import os
import sys

def _read_colab_secret(name: str) -> str:
    try:
        from google.colab import userdata
        return (userdata.get(name) or "").strip()
    except Exception:
        return ""

def _resolve_secret(param_val: str, env_names: tuple[str, ...], prompt_label: str) -> str:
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
    if not val and (sys.stdin.isatty() or "google.colab" in sys.modules or "ipykernel" in sys.modules):
        try:
            val = getpass.getpass(f"Enter {prompt_label}: ").strip()
        except (EOFError, OSError):
            val = ""
    return val

_alpaca_key = _resolve_secret(alpaca_api_key, ("ALPACA_API_KEY", "APCA_API_KEY_ID"), "ALPACA_API_KEY")
_alpaca_secret = _resolve_secret(alpaca_secret_key, ("ALPACA_SECRET_KEY", "APCA_API_SECRET_KEY"), "ALPACA_SECRET_KEY")

if _alpaca_key:
    os.environ["ALPACA_API_KEY"] = _alpaca_key
if _alpaca_secret:
    os.environ["ALPACA_SECRET_KEY"] = _alpaca_secret

print("ALPACA_API_KEY:", "set" if os.environ.get("ALPACA_API_KEY") else "MISSING")
print("ALPACA_SECRET_KEY:", "set" if os.environ.get("ALPACA_SECRET_KEY") else "MISSING")
'''


def _build_cell_3_parameters(default_start: str, default_end: str) -> str:
    return f'''#@title 3. Backtest Parameters
strategy = "zba2024"  #@param ["zba2024", "aziz", "legacy"]
universe = "spus"  #@param ["spus", "full_us"]
custom_tickers = ""  #@param {{type:"string"}}
feed = "sip"  #@param ["sip", "iex"]
start_date = "{default_start}"  #@param {{type:"date"}}
end_date = "{default_end}"  #@param {{type:"date"}}
starting_equity = 100000.0  #@param {{type:"number"}}
risk_pct = 1.0  #@param {{type:"number"}}
max_leverage = 1.0  #@param {{type:"number"}}
allow_short = False  #@param {{type:"boolean"}}
exclude_etfs = True  #@param {{type:"boolean"}}
compound = True  #@param {{type:"boolean"}}
enforce_price_filter = True  #@param {{type:"boolean"}}

custom_symbols = [s.strip().upper() for s in custom_tickers.replace(",", " ").split() if s.strip()]
spus_only = (universe == "spus") and not custom_symbols
print(f"Strategy={{strategy}} | Window={{start_date}}..{{end_date}} | Feed={{feed}} | Risk={{risk_pct}}% | MaxLev={{max_leverage}}x | AllowShort={{allow_short}} | ExcludeETFs={{exclude_etfs}}")
'''


def _build_cell_4_run() -> str:
    return '''#@title 4. Run Backtest & Visualize Results vs SPY
from datetime import date
import os
import pandas as pd
from alpaca.data.enums import DataFeed

trading_client, data_client, news_client = aziz_gappers.get_clients()
selected_feed = DataFeed.SIP if feed == "sip" else DataFeed.IEX

result = aziz_backtest.run_backtest(
    trading_client=trading_client,
    data_client=data_client,
    news_client=news_client,
    start_date=date.fromisoformat(start_date),
    end_date=date.fromisoformat(end_date),
    feed=selected_feed,
    starting_equity=float(starting_equity),
    risk_pct=float(risk_pct),
    rr=2.0,
    custom_symbols=custom_symbols or None,
    allow_short=bool(allow_short),
    spus_only=bool(spus_only),
    use_ai=False,
    enforce_price_filter=bool(enforce_price_filter),
    compound=bool(compound),
    csv_path=CSV_PATH,
    strategy=strategy,
    max_leverage=float(max_leverage),
    exclude_etfs=bool(exclude_etfs),
)

s = result["summary"]
bm = result.get("benchmark") or {}
eq_curve = result.get("equity_curve") or []
trades_df = pd.DataFrame(result["trades"])

def _fmt_ratio(val, suffix: str = ""):
    if val is None:
        return "N/A"
    return f"{val:.2f}{suffix}"

def _fmt_pct(val):
    if val is None:
        return "N/A"
    return f"{val:+.2f}%"

bench_rows = [
    {"Metric": "Starting Equity ($)", f"Strategy ({strategy})": f"${s['starting_equity']:,.2f}", "SPY Buy-and-Hold": f"${s['starting_equity']:,.2f}" if bm else "N/A"},
    {"Metric": "Ending Equity ($)", f"Strategy ({strategy})": f"${s['ending_equity']:,.2f}", "SPY Buy-and-Hold": f"${bm['spy_ending_equity']:,.2f}" if bm else "N/A"},
    {"Metric": "Total Net Return (%)", f"Strategy ({strategy})": _fmt_pct(s['total_return_pct']), "SPY Buy-and-Hold": _fmt_pct(bm.get('spy_return_pct')) if bm else "N/A"},
    {"Metric": "Annualized Return (%)", f"Strategy ({strategy})": _fmt_pct(s.get('annualized_return_pct')), "SPY Buy-and-Hold": _fmt_pct(bm.get('spy_annualized_return_pct')) if bm else "N/A"},
    {"Metric": "Excess Return vs SPY (%)", f"Strategy ({strategy})": _fmt_pct(bm.get('excess_return_pct')) if bm else "N/A", "SPY Buy-and-Hold": "0.00%" if bm else "N/A"},
    {"Metric": "Sharpe Ratio", f"Strategy ({strategy})": _fmt_ratio(s.get('sharpe_ratio')), "SPY Buy-and-Hold": _fmt_ratio(bm.get('spy_sharpe')) if bm else "N/A"},
    {"Metric": "Sortino Ratio", f"Strategy ({strategy})": _fmt_ratio(s.get('sortino_ratio')), "SPY Buy-and-Hold": _fmt_ratio(bm.get('spy_sortino')) if bm else "N/A"},
    {"Metric": "Calmar Ratio", f"Strategy ({strategy})": _fmt_ratio(s.get('calmar_ratio')), "SPY Buy-and-Hold": _fmt_ratio(bm.get('spy_calmar')) if bm else "N/A"},
    {"Metric": "Profit Factor", f"Strategy ({strategy})": "inf" if s.get('profit_factor') is None else f"{s['profit_factor']:.2f}", "SPY Buy-and-Hold": "N/A"},
    {"Metric": "Max Drawdown (%)", f"Strategy ({strategy})": f"{s['max_drawdown_pct']:.2f}%", "SPY Buy-and-Hold": f"{bm['spy_max_drawdown_pct']:.2f}%" if bm else "N/A"},
    {"Metric": "Max DD Duration (days)", f"Strategy ({strategy})": str(s.get('max_drawdown_duration_days', 0)), "SPY Buy-and-Hold": str(bm.get('spy_max_drawdown_duration_days', 0)) if bm else "N/A"},
    {"Metric": "Exposed / Trading Days", f"Strategy ({strategy})": f"{s.get('exposed_days', 0)} / {len(eq_curve)}", "SPY Buy-and-Hold": f"{len(eq_curve)} / {len(eq_curve)}" if bm else "N/A"},
]

trade_stats_rows = [
    {"Metric": "Signals / Filled / No-Fills", "Value": f"{s['signals']} / {s['trades']} / {s['no_fills']} (invalid={s['invalid']})"},
    {"Metric": "% Winning Trades (Win Rate)", "Value": f"{s['win_rate_pct']:.2f}% ({s.get('wins', 0)}W / {s.get('losses', 0)}L / {s.get('breakevens', 0)}BE)"},
    {"Metric": "Long / Short Win Rate", "Value": f"Long {s.get('long_win_rate_pct', 0.0):.2f}% ({s.get('long_trades', 0)}) | Short {s.get('short_win_rate_pct', 0.0):.2f}% ({s.get('short_trades', 0)})"},
    {"Metric": "Avg Win / Avg Loss ($)", "Value": f"${s.get('avg_win_pnl', 0.0):,.2f} / ${s.get('avg_loss_pnl', 0.0):,.2f}"},
    {"Metric": "Payoff Ratio (Avg W/L)", "Value": _fmt_ratio(s.get('payoff_ratio'))},
    {"Metric": "Expectancy ($ / Trade)", "Value": f"${s.get('expectancy_pnl', 0.0):+,.2f}"},
    {"Metric": "Avg R-Multiple", "Value": f"{s['avg_r']:+.2f}R"},
    {"Metric": "Mean Trade Return (%)", "Value": f"{s.get('mean_trade_return_pct', 0.0):+.4f}%"},
    {"Metric": "Trade Sharpe", "Value": _fmt_ratio(s.get('trade_sharpe'))},
    {"Metric": "Largest Win / Loss ($)", "Value": f"${s.get('largest_win_pnl', 0.0):+,.2f} / ${s.get('largest_loss_pnl', 0.0):+,.2f}"},
    {"Metric": "Max Win / Loss Streak", "Value": f"{s.get('max_win_streak', 0)}W / {s.get('max_loss_streak', 0)}L"},
]

print("=== BENCHMARK & RISK RATIO COMPARISON ===")
print(pd.DataFrame(bench_rows).to_string(index=False))
print("\\n=== PORTFOLIO & TRADE STATISTICS ===")
print(pd.DataFrame(trade_stats_rows).to_string(index=False))

if eq_curve or not trades_df.empty:
    import matplotlib
    if globals().get("HEADLESS_PLOT") or os.environ.get("HEADLESS_PLOT"):
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 12))

    if eq_curve:
        eq_df = pd.DataFrame(eq_curve)
        eq_df["equity"] = eq_df["equity"].astype(float)
        eq_df["peak"] = eq_df["equity"].cummax().clip(lower=float(starting_equity))
        eq_df["dd_pct"] = ((eq_df["peak"] - eq_df["equity"]) / eq_df["peak"]) * 100.0
        x_idx = range(len(eq_df))

        ax1.plot(x_idx, eq_df["equity"], marker="o", markersize=3, linewidth=1.8, color="#0284c7", label=f"Strategy ({strategy})")
        spy_curve = bm.get("equity_curve") or []
        if spy_curve:
            spy_df = pd.DataFrame(spy_curve)
            spy_df["equity"] = spy_df["equity"].astype(float)
            spy_df["peak"] = spy_df["equity"].cummax().clip(lower=float(starting_equity))
            spy_df["dd_pct"] = ((spy_df["peak"] - spy_df["equity"]) / spy_df["peak"]) * 100.0
            spy_map = dict(zip(spy_df["date"], spy_df["equity"]))
            spy_dd_map = dict(zip(spy_df["date"], spy_df["dd_pct"]))
            ax1.plot(x_idx, [spy_map.get(d) for d in eq_df["date"]], linestyle="--", linewidth=1.6, color="#ea580c", label="SPY Buy-and-Hold")
            ax2.plot(x_idx, [spy_dd_map.get(d) for d in eq_df["date"]], linestyle="--", linewidth=1.3, color="#ea580c", label="SPY Buy-and-Hold DD")

        ax1.axhline(float(starting_equity), color="#64748b", linestyle=":", linewidth=1.0)
        ax1.set_title(f"Equity Curve: Strategy ({strategy}) vs SPY Buy-and-Hold")
        ax1.set_ylabel("Equity ($)")
        ax1.legend(loc="best")
        ax1.grid(alpha=0.25)

        ax2.fill_between(x_idx, eq_df["dd_pct"], color="#dc2626", alpha=0.28, label=f"Strategy ({strategy}) DD")
        ax2.plot(x_idx, eq_df["dd_pct"], linewidth=1.2, color="#dc2626")
        ax2.set_title("Drawdown Comparison (%)")
        ax2.set_ylabel("Drawdown %")
        ax2.legend(loc="best")
        ax2.grid(alpha=0.25)

    if not trades_df.empty:
        closed = trades_df[trades_df["status"].isin(["win", "loss", "eod_close"])].copy()
        if not closed.empty:
            by_sym = closed.groupby("ticker")["pnl"].sum().sort_values(ascending=True).tail(15)
            colors = ["#16a34a" if v >= 0 else "#dc2626" for v in by_sym.values]
            by_sym.plot(kind="barh", ax=ax3, color=colors)
        else:
            ax3.text(0.5, 0.5, "No filled trades in window.", ha="center", va="center", transform=ax3.transAxes)
    else:
        ax3.text(0.5, 0.5, "No trades in window.", ha="center", va="center", transform=ax3.transAxes)
    ax3.set_title("Net P&L by Ticker (Top 15)")
    ax3.set_xlabel("P&L ($)")
    ax3.grid(alpha=0.25)

    plt.tight_layout()
    if globals().get("HEADLESS_PLOT") or os.environ.get("HEADLESS_PLOT"):
        plt.close(fig)
    else:
        plt.show()

if not trades_df.empty:
    print("\\nTrade Log (saved to:", CSV_PATH, "):")
    display(trades_df.tail(50)) if "display" in globals() else print(trades_df.tail(50).to_string(index=False))
else:
    print("No trades executed during this window.")
'''


def build_notebook(scripts_dir: str = _SCRIPTS_DIR) -> dict:
    """Constructs the complete nbformat-4 Colab notebook dictionary."""
    sources = load_bundle_sources(scripts_dir)
    bundle_b64 = encode_bundle(sources)
    cells = [
        _markdown_cell(
            "cell-intro",
            "# Zarattini, Barbon, & Aziz (2024) 5-Minute ORB Backtester (Colab)\n\n"
            "Runs the systematic 5m Opening Range Breakout pipeline (SSRN 4729284) directly against Alpaca historical bars:\n"
            "- Pre-market filter (`Close > $5.00`, `14d AvgVol >= 1,000,000`, `ATR(14) > $0.50`, prior 14d `09:30-09:35 ET` avg volume)\n"
            "- `09:35 ET` Stocks in Play ranking (`RVOL >= 1.0`, Top 20)\n"
            "- 5m direction filter (bullish long OR high, bearish short OR low, doji skipped; `--allow-short` off default)\n"
            "- `0.10 * ATR(14)` stop, no fixed take-profit, `1.0%` risk & `1.0x` no-leverage sizing, forced `15:59 ET` EoD exit",
        ),
        _code_cell("cell-setup", _build_cell_1_setup(bundle_b64), collapsed_form=True),
        _code_cell("cell-creds", _build_cell_2_credentials()),
        _code_cell("cell-params", _build_cell_3_parameters(DEFAULT_START_DATE, DEFAULT_END_DATE)),
        _code_cell("cell-run", _build_cell_4_run()),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "colab": {"provenance": []},
        },
        "cells": cells,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build/verify ZBA 2024 ORB Google Colab notebook.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Target .ipynb path.")
    parser.add_argument("--check", action="store_true", help="Verify checked-in notebook matches generated output.")
    args = parser.parse_args(argv)

    nb = build_notebook(_SCRIPTS_DIR)
    rendered = json.dumps(nb, indent=2) + "\n"

    if args.check:
        if not os.path.exists(args.output):
            print(f"Missing generated notebook at {args.output}", file=sys.stderr)
            return 1
        with open(args.output, "r", encoding="utf-8") as fh:
            existing = fh.read()
        if existing != rendered:
            print(f"Notebook {args.output} is out of date; re-run build_colab_notebook.py.", file=sys.stderr)
            return 1
        print(f"Notebook check passed: {args.output}")
        return 0

    parent = os.path.dirname(os.path.abspath(args.output))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        fh.write(rendered)
    print(f"Wrote Colab notebook: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
