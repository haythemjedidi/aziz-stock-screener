#!/usr/bin/env python3
"""
Builds and verifies the standalone Google Colab backtest notebook for
the FBPA daily/multi-day swing trading strategy by bundling the production
scripts verbatim.
"""

import argparse
import base64
import json
import os
import sys
import zlib

BUNDLE_FILENAMES: tuple[str, ...] = (
    "universe.py",
    "fbpa_engine.py",
    "backtest.py",
)

DEFAULT_START_DATE = "2026-11-01"
DEFAULT_END_DATE = "2026-11-30"

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_OUTPUT = os.path.join(
    os.path.dirname(_SCRIPTS_DIR), "fbpa_swing_backtest_colab.ipynb"
)


def load_bundle_sources(scripts_dir: str) -> dict[str, str]:
    """Reads all bundled FBPA swing strategy modules from `scripts_dir`."""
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
        "transformers": "transformers",
        "torch": "torch",
    }}
    _missing = [pkg for mod_name, pkg in _pkg_map.items() if importlib.util.find_spec(mod_name) is None]
    if _missing:
        print("Installing packages:", ", ".join(_missing))
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *_missing])

_BUNDLE_B64 = "{bundle_b64}"

_override_dir = globals().get("FBPA_DIR_OVERRIDE")
if _override_dir:
    WORK_DIR = str(_override_dir)
elif os.path.isdir("/content") and os.access("/content", os.W_OK):
    WORK_DIR = "/content/fbpa_swing"
else:
    WORK_DIR = os.path.abspath("fbpa_swing")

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
    "scripts.universe",
    "scripts.fbpa_engine",
    "scripts.backtest",
):
    sys.modules.pop(_stale, None)

from scripts import universe as fbpa_universe
from scripts import fbpa_engine
from scripts import backtest as fbpa_backtest

CSV_PATH = os.path.join(WORK_DIR, "fbpa_trades.csv")
LOG_PATH = os.path.join(WORK_DIR, "fbpa_backtest.log")
print(f"Unpacked {{len(_bundle_files)}} modules into {{SCRIPTS_DIR}}")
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
print("DEEPSEEK_API_KEY:", "set" if os.environ.get("DEEPSEEK_API_KEY") else "not set (only needed for fbpa / no-news modes)")
'''


def _build_cell_3_parameters(default_start: str, default_end: str) -> str:
    return f'''#@title 3. Backtest Parameters
universe_preset = "spus"  #@param ["spus", "crypto", "spus_and_crypto", "sp500", "custom_tickers"]
#@markdown Comma or space-separated tickers (e.g. AAPL, BTC/USD when universe_preset is custom_tickers).
tickers = ""  #@param {{type:"string"}}
start_date = "{default_start}"  #@param {{type:"date"}}
end_date = "{default_end}"  #@param {{type:"date"}}
mode = "finbert"  #@param ["finbert", "hybrid", "fbpa", "no-news", "rules-only"]
feed = "sip"  #@param ["sip", "iex"]
starting_equity = 100000.0  #@param {{type:"number"}}
horizon = 5  #@param {{type:"integer"}}
max_positions = 5  #@param {{type:"integer"}}
fee_bps = 10.0  #@param {{type:"number"}}
stop_loss_pct = 5.0  #@param {{type:"number"}}
stop_atr_mult = 0.0  #@param {{type:"number"}}
trailing_stop = False  #@param {{type:"boolean"}}
compound = True  #@param {{type:"boolean"}}
deidentify = False  #@param {{type:"boolean"}}
finbert_model = "ProsusAI/finbert"  #@param {{type:"string"}}
finbert_device = "auto"  #@param ["auto", "cuda", "cpu", "mps"]
hf_llm_model = "Qwen/Qwen2.5-3B-Instruct"  #@param ["Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"] {{allow-input: true}}
hf_llm_device = "auto"  #@param ["auto", "cuda", "cpu", "mps"]
k_samples = 1  #@param [1, 3] {{type:"raw"}}
deepseek_model = "deepseek-v4-pro"  #@param {{type:"string"}}
verbose_logs = False  #@param {{type:"boolean"}}

import math
import re
from datetime import date

_VALID_UNIVERSE_PRESETS = frozenset({{"spus", "crypto", "spus_and_crypto", "sp500", "custom_tickers"}})
_VALID_MODES = frozenset({{"finbert", "hybrid", "fbpa", "no-news", "rules-only"}})
_VALID_FEEDS = frozenset({{"sip", "iex"}})
_VALID_DEVICES = frozenset({{"auto", "cuda", "cpu", "mps"}})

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
    universe_preset_val: str,
    tickers_raw: str,
    start_str: str,
    end_str: str,
    mode_val: str,
    feed_val: str,
    equity_val: float,
    horizon_val: int,
    max_positions_val: int,
    fee_bps_val: float,
    finbert_model_val: str,
    finbert_device_val: str,
    deepseek_key_val: str,
    stop_loss_pct_val: float = 0.0,
    trailing_stop_val: bool = False,
    stop_atr_mult_val: float = 0.0,
    hf_llm_model_val: str = "Qwen/Qwen2.5-3B-Instruct",
    hf_llm_device_val: str = "auto",
    k_samples_val: int = 1,
) -> tuple[date, date, list[str] | None]:
    """Validates form parameters before issuing any Alpaca, HuggingFace, or DeepSeek requests."""
    preset_key = (universe_preset_val or "").strip().lower()
    if preset_key not in _VALID_UNIVERSE_PRESETS:
        raise ValueError(
            f"Unsupported universe_preset '{{universe_preset_val}}'. "
            "Expected 'spus', 'crypto', 'spus_and_crypto', 'sp500', or 'custom_tickers'."
        )
    parsed = parse_tickers_input(tickers_raw)
    if preset_key == "custom_tickers" and not parsed:
        raise ValueError("tickers must be non-empty when universe_preset is 'custom_tickers'.")

    start_dt = date.fromisoformat(str(start_str).strip())
    end_dt = date.fromisoformat(str(end_str).strip())
    if start_dt > end_dt:
        raise ValueError(f"start_date ({{start_dt}}) must be <= end_date ({{end_dt}}).")

    mode_key = (mode_val or "").strip().lower()
    if mode_key not in _VALID_MODES:
        raise ValueError(
            f"Unsupported mode '{{mode_val}}'. "
            "Expected 'finbert', 'hybrid', 'fbpa', 'no-news', or 'rules-only'."
        )
    feed_key = (feed_val or "").strip().lower()
    if feed_key not in _VALID_FEEDS:
        raise ValueError(f"Unsupported feed '{{feed_val}}'. Expected 'sip' or 'iex'.")

    if not math.isfinite(float(equity_val)) or float(equity_val) <= 0:
        raise ValueError("starting_equity must be a positive finite number.")
    if int(horizon_val) < 1:
        raise ValueError(f"horizon must be >= 1, got {{horizon_val}}.")
    if int(max_positions_val) < 1:
        raise ValueError(f"max_positions must be >= 1, got {{max_positions_val}}.")
    if int(k_samples_val) < 1:
        raise ValueError(f"k_samples must be >= 1, got {{k_samples_val}}.")
    if not math.isfinite(float(fee_bps_val)) or float(fee_bps_val) < 0:
        raise ValueError("fee_bps must be a finite number >= 0.0.")
    if (
        not math.isfinite(float(stop_loss_pct_val))
        or float(stop_loss_pct_val) < 0.0
        or float(stop_loss_pct_val) >= 100.0
    ):
        raise ValueError("stop_loss_pct must be a finite number in [0, 100).")
    if not math.isfinite(float(stop_atr_mult_val)) or float(stop_atr_mult_val) < 0.0:
        raise ValueError("stop_atr_mult must be a finite number >= 0.0.")
    if float(stop_loss_pct_val) > 0.0 and float(stop_atr_mult_val) > 0.0:
        raise ValueError("Cannot specify both stop_loss_pct and stop_atr_mult.")
    if bool(trailing_stop_val) and float(stop_loss_pct_val) <= 0.0 and float(stop_atr_mult_val) <= 0.0:
        raise ValueError("trailing_stop requires stop_loss_pct > 0 or stop_atr_mult > 0.")

    if mode_key in ("finbert", "hybrid"):
        fb_raw = (finbert_model_val or "").strip()
        fb_parts = [part.strip() for part in fb_raw.split(",")] if fb_raw else []
        if not fb_parts or any(not part for part in fb_parts):
            raise ValueError(
                f"finbert_model must be a non-empty string (or comma-separated list) when mode is '{{mode_key}}'."
            )
        device_key = (finbert_device_val or "").strip().lower()
        if device_key not in _VALID_DEVICES:
            raise ValueError(
                f"Unsupported finbert_device '{{finbert_device_val}}'. "
                "Expected 'auto', 'cuda', 'cpu', or 'mps'."
            )

    if mode_key == "hybrid":
        if not (hf_llm_model_val or "").strip():
            raise ValueError("hf_llm_model must be a non-empty string when mode is 'hybrid'.")
        hf_dev_key = (hf_llm_device_val or "").strip().lower()
        if hf_dev_key not in _VALID_DEVICES:
            raise ValueError(
                f"Unsupported hf_llm_device '{{hf_llm_device_val}}'. "
                "Expected 'auto', 'cuda', 'cpu', or 'mps'."
            )

    if mode_key in ("fbpa", "no-news") and not (deepseek_key_val or "").strip():
        raise ValueError("DEEPSEEK_API_KEY is required when mode is 'fbpa' or 'no-news'.")

    return start_dt, end_dt, parsed

parsed_tickers = parse_tickers_input(tickers)
print(f"Universe: {{universe_preset}}", parsed_tickers if universe_preset == "custom_tickers" else "")
print(
    f"Window: {{start_date}} to {{end_date}} | Mode: {{mode}} | Feed: {{feed.upper()}} "
    f"| Equity: ${{float(starting_equity):,.2f}} | Horizon: {{int(horizon)}}d | Max Pos: {{int(max_positions)}}"
)
'''


def _build_cell_4_run() -> str:
    return '''#@title 4. Run Backtest
import os
from datetime import timedelta
import pandas as pd
from alpaca.data.enums import DataFeed
from alpaca.data.historical import CryptoHistoricalDataClient, NewsClient, StockHistoricalDataClient
from alpaca.trading.client import TradingClient

deepseek_key_env = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
start_dt, end_dt, parsed_tickers = validate_notebook_params(
    universe_preset,
    tickers,
    start_date,
    end_date,
    mode,
    feed,
    starting_equity,
    horizon,
    max_positions,
    fee_bps,
    finbert_model,
    finbert_device,
    deepseek_key_env,
    stop_loss_pct,
    trailing_stop,
    stop_atr_mult,
    hf_llm_model_val=hf_llm_model,
    hf_llm_device_val=hf_llm_device,
    k_samples_val=k_samples,
)

alpaca_key_env = (os.environ.get("ALPACA_API_KEY") or os.environ.get("APCA_API_KEY_ID") or "").strip()
alpaca_secret_env = (os.environ.get("ALPACA_SECRET_KEY") or os.environ.get("APCA_API_SECRET_KEY") or "").strip()
if not alpaca_key_env:
    raise RuntimeError("Missing ALPACA_API_KEY. Run Cell 2 or add it to Colab Secrets.")
if not alpaca_secret_env:
    raise RuntimeError("Missing ALPACA_SECRET_KEY. Run Cell 2 or add it to Colab Secrets.")

fbpa_backtest._configure_logging(LOG_PATH, verbose=bool(verbose_logs), quiet=False)
trading_client = TradingClient(alpaca_key_env, alpaca_secret_env, paper=True)
data_client = StockHistoricalDataClient(alpaca_key_env, alpaca_secret_env)
news_client = NewsClient(alpaca_key_env, alpaca_secret_env)

_preset = universe_preset.strip().lower()
fbpa_backtest.logger.info(
    "Resolving universe and trading days (%s to %s | mode=%s | feed=%s)...",
    start_dt.isoformat(),
    end_dt.isoformat(),
    mode.strip().lower(),
    feed.strip().lower(),
)
universe = fbpa_universe.resolve_universe(
    check=None if _preset == "custom_tickers" else _preset,
    tickers=parsed_tickers if _preset == "custom_tickers" else None,
    trading_client=trading_client,
)
selected_feed = DataFeed.SIP if feed.strip().lower() == "sip" else DataFeed.IEX
_has_crypto = _preset in ("crypto", "spus_and_crypto") or any(
    fbpa_universe.is_crypto_symbol(sym) for sym in universe
)
crypto_data_client = CryptoHistoricalDataClient(alpaca_key_env, alpaca_secret_env) if _has_crypto else None
trading_days = fbpa_backtest.get_trading_days(
    data_client,
    start_dt,
    end_dt,
    selected_feed,
    symbols=universe,
    crypto_data_client=crypto_data_client,
)
bars_start = start_dt - timedelta(days=fbpa_backtest.DEFAULT_WARMUP_DAYS)
fbpa_backtest.logger.info(
    "Fetching daily bars for %d symbol(s) (%s to %s)...",
    len(universe),
    bars_start.isoformat(),
    end_dt.isoformat(),
)
all_bars = fbpa_backtest.fetch_daily_bars_batched(
    data_client,
    universe + ["SPY"],
    bars_start,
    end_dt,
    selected_feed,
    crypto_data_client=crypto_data_client,
)
fbpa_backtest.logger.info(
    "Loaded bars for %d/%d universe symbol(s) across %d trading day(s).",
    sum(1 for sym in universe if sym in all_bars),
    len(universe),
    len(trading_days),
)
spy_bars = (
    all_bars.get("SPY", pd.DataFrame(columns=fbpa_backtest._BAR_COLUMNS))
    if "SPY" in universe
    else all_bars.pop("SPY", pd.DataFrame(columns=fbpa_backtest._BAR_COLUMNS))
)

policy_config = fbpa_engine.PolicyConfig(
    horizon=int(horizon),
    max_positions=int(max_positions),
    fee_bps=float(fee_bps),
    k_samples=int(k_samples),
)

report = fbpa_backtest.run_backtest(
    symbols=universe,
    trading_days=trading_days,
    bars_by_symbol=all_bars,
    spy_bars=spy_bars,
    config=policy_config,
    mode=mode.strip().lower(),
    starting_equity=float(starting_equity),
    compound=bool(compound),
    deidentify=bool(deidentify),
    deepseek_api_key=deepseek_key_env,
    deepseek_model=(deepseek_model or "").strip() or fbpa_backtest.DEFAULT_DEEPSEEK_MODEL,
    finbert_model=(finbert_model or "").strip() or fbpa_engine.DEFAULT_FINBERT_MODEL,
    finbert_device=(finbert_device or "auto").strip().lower(),
    hf_llm_model=(hf_llm_model or "").strip() or fbpa_engine.DEFAULT_HF_LLM_MODEL,
    hf_llm_device=(hf_llm_device or "auto").strip().lower(),
    stop_loss_pct=float(stop_loss_pct),
    trailing_stop=bool(trailing_stop),
    stop_atr_mult=float(stop_atr_mult),
    news_client=news_client,
    log=fbpa_backtest.logger,
)

fbpa_backtest._write_trades_csv(CSV_PATH, report["trades"])
print(fbpa_backtest.format_summary(report))
if report["trades"]:
    print("\\nClosed Trades:")
    print(pd.DataFrame(report["trades"]).to_string(index=False))
else:
    print("\\nNo closed trades were generated in this window.")
'''


def _build_cell_5_charts() -> str:
    return '''#@title 5. Equity Curve, Drawdown & Net P&L Charts + CSV Download
download_csv = True  #@param {type:"boolean"}

import os
import pandas as pd

_equity_curve = report.get("equity_curve", [])
_trades = report.get("trades", [])
_spy_curve = report.get("benchmarks", {}).get("buy_and_hold", {}).get("equity_curve", [])

if not _equity_curve and not _trades:
    print("No equity curve or trades to chart.")
else:
    import matplotlib

    if globals().get("HEADLESS_PLOT") or os.environ.get("HEADLESS_PLOT"):
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    _start_eq = float(report["portfolio"]["starting_equity"])
    fig, axes = plt.subplots(3, 1, figsize=(11, 10))

    if _equity_curve:
        _eq_df = pd.DataFrame(_equity_curve).copy()
        _eq_df["equity"] = _eq_df["equity"].astype(float)
        _eq_df["peak_equity"] = _eq_df["equity"].cummax().clip(lower=_start_eq)
        _eq_df["drawdown_pct"] = (
            ((_eq_df["peak_equity"] - _eq_df["equity"]) / _eq_df["peak_equity"]).where(
                _eq_df["peak_equity"] > 0, 0.0
            )
            * 100.0
        )

        _x = range(len(_eq_df))
        axes[0].plot(_x, _eq_df["equity"], linewidth=1.8, color="#1f77b4", label="FBPA Portfolio")
        if _spy_curve:
            _spy_map = {str(row["date"]): float(row["equity"]) for row in _spy_curve}
            _spy_aligned = [_spy_map.get(str(d)) for d in _eq_df["date"]]
            if any(v is not None for v in _spy_aligned):
                axes[0].plot(_x, _spy_aligned, linewidth=1.5, linestyle="--", color="#ff7f0e", label="SPY Buy-and-Hold")
        axes[0].axhline(_start_eq, linestyle=":", linewidth=1.0, color="#666666")
        axes[0].set_title("Portfolio Equity Curve vs SPY Buy-and-Hold")
        axes[0].set_ylabel("Equity ($)")
        axes[0].legend(loc="best")
        axes[0].grid(True, alpha=0.3)

        axes[1].fill_between(_x, _eq_df["drawdown_pct"], 0.0, color="#d62728", alpha=0.35)
        axes[1].plot(_x, _eq_df["drawdown_pct"], linewidth=1.2, color="#d62728")
        axes[1].set_title("Portfolio Drawdown (%)")
        axes[1].set_ylabel("Drawdown (%)")
        axes[1].grid(True, alpha=0.3)
    else:
        _eq_df = pd.DataFrame(columns=["date", "equity", "peak_equity", "drawdown_pct"])
        axes[0].text(0.5, 0.5, "No equity curve data.", ha="center", va="center", transform=axes[0].transAxes)
        axes[0].set_title("Portfolio Equity Curve vs SPY Buy-and-Hold")
        axes[1].text(0.5, 0.5, "No drawdown data.", ha="center", va="center", transform=axes[1].transAxes)
        axes[1].set_title("Portfolio Drawdown (%)")

    if _trades:
        _pnl_vals = pd.Series([float(t["net_pnl"]) for t in _trades], dtype=float)
        axes[2].hist(
            _pnl_vals,
            bins=min(20, max(5, len(_pnl_vals))),
            color="#2ca02c",
            edgecolor="black",
            alpha=0.75,
        )
        axes[2].axvline(0.0, linestyle="--", linewidth=1.0, color="#333333")
        axes[2].set_xlabel("Net P&L ($)")
        axes[2].set_ylabel("Trades")
    else:
        axes[2].text(
            0.5,
            0.5,
            "No closed trades in this window.",
            ha="center",
            va="center",
            transform=axes[2].transAxes,
        )
    axes[2].set_title("Closed-Trade Net P&L Distribution")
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
        "# FBPA Swing Backtester (Google Colab)\n\n"
        "Self-contained backtester bundling the production `n8n/fbpa-swing/scripts/` modules:\n"
        "`universe.py`, `fbpa_engine.py`, and `backtest.py`.\n\n"
        "## Supported Modes\n"
        "- `finbert` (default): local HuggingFace FinBERT (`ProsusAI/finbert`) Fact layer + deterministic Price/Action layers (no `DEEPSEEK_API_KEY` required).\n"
        "- `hybrid`: local FinBERT Fact encoder(s) (single or comma-separated models) + local HuggingFace causal instruct LLM (`Qwen/Qwen2.5-3B-Instruct`) for Market Strategist, Targeted Audit, and `K=3` Portfolio Manager layers (no `DEEPSEEK_API_KEY` required).\n"
        "- `fbpa`: decoupled DeepSeek Fact / Price / Action layers (`DEEPSEEK_API_KEY` required).\n"
        "- `no-news`: DeepSeek ablation with headlines stripped (`DEEPSEEK_API_KEY` required).\n"
        "- `rules-only`: zero-LLM SPY Buy-and-Hold and 1/20-Day MA baseline (no `DEEPSEEK_API_KEY` required).\n\n"
        "## Quick Start\n"
        "1. For `finbert` or `hybrid` mode, select a GPU runtime (`Runtime -> Change runtime type -> T4 GPU`) for faster scoring and local LLM generation.\n"
        "2. Run **Cell 1** to install missing dependencies and unpack the bundled `scripts/` package.\n"
        "3. Add `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` (plus optional `DEEPSEEK_API_KEY` for `fbpa`/`no-news`) "
        "to Colab Secrets or paste them in **Cell 2**.\n"
        "4. Configure universe, date range, mode, feed, and model options in **Cell 3**.\n"
        "5. Run **Cell 4** to execute the point-in-time backtest, then **Cell 5** for charts and CSV export.\n\n"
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
                "name": "fbpa_swing_backtest_colab.ipynb",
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
        description="Generate or verify the bundled FBPA Google Colab backtest notebook."
    )
    parser.add_argument(
        "--output",
        default=_DEFAULT_OUTPUT,
        help="Destination .ipynb path.",
    )
    parser.add_argument(
        "--scripts-dir",
        default=_SCRIPTS_DIR,
        help="Directory containing universe.py, fbpa_engine.py, and backtest.py.",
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
