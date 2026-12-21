import unittest
from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import pandas as pd

from scripts.backtest import (
    compute_portfolio_metrics,
    evaluate_candidates_at_time,
    simulate_bracket_trade,
)

ET_TZ = ZoneInfo("America/New_York")


def _make_minute_df(bars_by_sym: dict[str, list[tuple[datetime, float, float, float, float, int]]]) -> pd.DataFrame:
    rows = []
    idx = []
    for sym, entries in bars_by_sym.items():
        for ts, o, h, l, c, v in entries:
            idx.append((sym, ts))
            rows.append({"open": o, "high": h, "low": l, "close": c, "volume": v})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(idx, names=["symbol", "timestamp"]))
    return df


class TestBacktestCore(unittest.TestCase):
    def test_evaluate_0845_ignores_post_0845_bars_and_enforces_price_filter(self):
        d = date(2026, 12, 18)
        bars = _make_minute_df(
            {
                "MCHP": [
                    (datetime(2026, 12, 18, 8, 30, tzinfo=ET_TZ), 64.0, 64.5, 63.8, 64.2, 60000),
                    # Post-08:45 bar must be ignored by 08:45 evaluation
                    (datetime(2026, 12, 18, 9, 31, tzinfo=ET_TZ), 99.0, 99.5, 98.5, 99.0, 500000),
                ],
                "AAPL": [
                    (datetime(2026, 12, 18, 8, 30, tzinfo=ET_TZ), 150.0, 151.0, 149.5, 150.8, 80000),
                ],
            }
        )
        metrics = {
            "MCHP": {"atr": 2.0, "avg_vol": 1_000_000, "move_3d_pct": 1.0, "prev_rvol": 1.0},
            "AAPL": {"atr": 3.0, "avg_vol": 2_000_000, "move_3d_pct": 1.0, "prev_rvol": 1.0},
        }
        prev_closes = {"MCHP": 60.0, "AAPL": 140.0}

        rows_strict = evaluate_candidates_at_time(
            d,
            time(8, 45),
            metrics,
            prev_closes,
            bars,
            max_dollar_risk=2000.0,
            buying_power=400000.0,
            allow_short=False,
            enforce_price_filter=True,
        )
        by_sym = {r["Ticker"]: r for r in rows_strict}
        self.assertEqual(by_sym["MCHP"]["Price"], 64.2)
        self.assertEqual(by_sym["MCHP"]["Bias"], "LONG (Buy)")
        self.assertEqual(by_sym["AAPL"]["Bias"], "FILTERED OUT")

        rows_unfiltered = evaluate_candidates_at_time(
            d,
            time(8, 45),
            metrics,
            prev_closes,
            bars,
            max_dollar_risk=2000.0,
            buying_power=400000.0,
            allow_short=False,
            enforce_price_filter=False,
        )
        by_sym_unf = {r["Ticker"]: r for r in rows_unfiltered}
        self.assertEqual(by_sym_unf["AAPL"]["Bias"], "LONG (Buy)")

    def test_evaluate_0935_requalifies_faded_gap_and_resorts(self):
        d = date(2026, 12, 18)
        bars = _make_minute_df(
            {
                # FADE gapped pre-market, then opened flat (+0.5% < 2%) at 09:30 -> FILTERED OUT
                "FADE": [
                    (datetime(2026, 12, 18, 8, 30, tzinfo=ET_TZ), 21.0, 21.2, 20.9, 21.0, 60000),
                    (datetime(2026, 12, 18, 9, 30, tzinfo=ET_TZ), 20.1, 20.2, 20.0, 20.15, 30000),
                    (datetime(2026, 12, 18, 9, 35, tzinfo=ET_TZ), 20.15, 20.25, 20.1, 20.2, 10000),
                ],
                # RUNN opened +5%
                "RUNN": [
                    (datetime(2026, 12, 18, 8, 30, tzinfo=ET_TZ), 51.5, 52.0, 51.0, 51.5, 60000),
                    (datetime(2026, 12, 18, 9, 30, tzinfo=ET_TZ), 52.5, 53.0, 52.4, 52.9, 40000),
                    (datetime(2026, 12, 18, 9, 35, tzinfo=ET_TZ), 52.9, 53.1, 52.8, 53.0, 20000),
                ],
                # BIGG opened +12% -> should sort first ahead of RUNN
                "BIGG": [
                    (datetime(2026, 12, 18, 8, 30, tzinfo=ET_TZ), 31.0, 31.2, 30.8, 31.0, 60000),
                    (datetime(2026, 12, 18, 9, 30, tzinfo=ET_TZ), 33.6, 34.0, 33.5, 33.9, 50000),
                    (datetime(2026, 12, 18, 9, 35, tzinfo=ET_TZ), 33.9, 34.2, 33.8, 34.1, 25000),
                ],
            }
        )
        metrics = {
            s: {"atr": 3.0, "avg_vol": 1_000_000, "move_3d_pct": 1.0, "prev_rvol": 1.0}
            for s in ("FADE", "RUNN", "BIGG")
        }
        prev_closes = {"FADE": 20.0, "RUNN": 50.0, "BIGG": 30.0}

        rows = evaluate_candidates_at_time(
            d,
            time(9, 35),
            metrics,
            prev_closes,
            bars,
            max_dollar_risk=2000.0,
            buying_power=400000.0,
            allow_short=False,
            enforce_price_filter=True,
        )
        self.assertEqual([r["Ticker"] for r in rows], ["BIGG", "RUNN", "FADE"])
        self.assertEqual(rows[2]["Bias"], "FILTERED OUT")
        self.assertEqual(rows[0]["Bias"], "LONG (Buy)")

    def test_simulate_bracket_trade_same_bar_stop_priority_no_fill_eod_and_short(self):
        # 1. Same bar touches both stop and target -> stop wins conservatively (loss)
        # vwap = 50.00 -> stop = 49.95, entry = 50.25, stop_dist = 0.30, target = 50.85
        bars_same = pd.DataFrame(
            [
                {"open": 50.30, "high": 51.00, "low": 49.90, "close": 50.50, "volume": 10000},
            ],
            index=[datetime(2026, 12, 18, 9, 36, tzinfo=ET_TZ)],
        )
        res_same = simulate_bracket_trade(
            bars_same, "TEST", "long", ref_entry=50.25, vwap=50.00,
            equity=100000.0, risk_pct=2.0, rr=2.0, buying_power=400000.0,
        )
        self.assertEqual(res_same["status"], "loss")
        self.assertEqual(res_same["exit_price"], 49.95)
        self.assertLess(res_same["pnl"], 0)

        # 2. Limit entry never touched -> no_fill ($0 PnL)
        bars_nofill = pd.DataFrame(
            [
                {"open": 50.50, "high": 51.00, "low": 50.40, "close": 50.80, "volume": 10000},
            ],
            index=[datetime(2026, 12, 18, 9, 36, tzinfo=ET_TZ)],
        )
        res_nofill = simulate_bracket_trade(
            bars_nofill, "TEST", "long", ref_entry=50.25, vwap=50.00,
            equity=100000.0, risk_pct=2.0, rr=2.0, buying_power=400000.0,
        )
        self.assertEqual(res_nofill["status"], "no_fill")
        self.assertEqual(res_nofill["pnl"], 0.0)

        # 3. EOD exit when neither stop nor target hit
        bars_eod = pd.DataFrame(
            [
                {"open": 50.30, "high": 50.40, "low": 50.20, "close": 50.35, "volume": 10000},
                {"open": 50.35, "high": 50.60, "low": 50.30, "close": 50.55, "volume": 10000},
            ],
            index=[
                datetime(2026, 12, 18, 9, 36, tzinfo=ET_TZ),
                datetime(2026, 12, 18, 15, 59, tzinfo=ET_TZ),
            ],
        )
        res_eod = simulate_bracket_trade(
            bars_eod, "TEST", "long", ref_entry=50.25, vwap=50.00,
            equity=100000.0, risk_pct=2.0, rr=2.0, buying_power=400000.0,
        )
        self.assertEqual(res_eod["status"], "eod_close")
        self.assertEqual(res_eod["exit_price"], 50.55)
        self.assertAlmostEqual(res_eod["r_multiple"], 1.0, places=2)

        # 4. Short win: vwap = 50.00 -> stop = 50.05, entry = 49.75, stop_dist = 0.30, target = 49.15
        bars_short = pd.DataFrame(
            [
                {"open": 49.70, "high": 49.80, "low": 49.60, "close": 49.65, "volume": 10000},
                {"open": 49.65, "high": 49.70, "low": 49.10, "close": 49.15, "volume": 10000},
            ],
            index=[
                datetime(2026, 12, 18, 9, 36, tzinfo=ET_TZ),
                datetime(2026, 12, 18, 10, 5, tzinfo=ET_TZ),
            ],
        )
        res_short = simulate_bracket_trade(
            bars_short, "TEST", "short", ref_entry=49.75, vwap=50.00,
            equity=100000.0, risk_pct=2.0, rr=2.0, buying_power=400000.0,
        )
        self.assertEqual(res_short["status"], "win")
        self.assertEqual(res_short["exit_price"], 49.15)
        self.assertAlmostEqual(res_short["r_multiple"], 2.0, places=2)

    def test_compute_portfolio_metrics_excludes_no_fills_from_win_rate(self):
        trades = [
            {"status": "win", "pnl": 4000.0, "r_multiple": 2.0},
            {"status": "no_fill", "pnl": 0.0, "r_multiple": 0.0},
            {"status": "loss", "pnl": -2000.0, "r_multiple": -1.0},
            {"status": "no_fill", "pnl": 0.0, "r_multiple": 0.0},
            {"status": "win", "pnl": 4000.0, "r_multiple": 2.0},
        ]
        m = compute_portfolio_metrics(trades, starting_equity=100000.0)
        self.assertEqual(m["signals"], 5)
        self.assertEqual(m["trades"], 3)
        self.assertEqual(m["no_fills"], 2)
        self.assertEqual(m["win_rate_pct"], 66.67)
        self.assertEqual(m["avg_r"], 1.0)
        self.assertEqual(m["profit_factor"], 4.0)
        self.assertEqual(m["ending_equity"], 106000.0)
        self.assertEqual(m["total_return_pct"], 6.0)
        self.assertAlmostEqual(m["max_drawdown_pct"], round((2000.0 / 104000.0) * 100.0, 2), places=2)
