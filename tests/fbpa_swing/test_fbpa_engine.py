# tests/fbpa_swing/test_fbpa_engine.py
import json
import os
import sys
import unittest
from datetime import date, datetime, timezone
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "n8n", "fbpa-swing"))

from scripts.fbpa_engine import (
    DEEPSEEK_API_URL,
    DecisionCard,
    PolicyConfig,
    build_causal_snapshot,
    call_deepseek_json,
    decide_action,
    estimate_corroboration,
    evaluate_snapshot,
)

ET_TZ = ZoneInfo("America/New_York")


def _make_bars(n: int = 25, base: float = 100.0, step: float = 0.5) -> pd.DataFrame:
    dates = pd.bdate_range("2026-05-01", periods=n).date
    return pd.DataFrame(
        {
            "date": list(dates),
            "open": [base + i * step for i in range(n)],
            "high": [base + i * step + 1.0 for i in range(n)],
            "low": [base + i * step - 1.0 for i in range(n)],
            "close": [base + i * step + 0.2 for i in range(n)],
            "volume": [1_000_000 + i * 10_000 for i in range(n)],
        }
    )


class TestFbpaEngine(unittest.TestCase):
    def test_build_causal_snapshot_blocks_future_bars_and_post_close_news(self):
        stock_bars = _make_bars(25, 100.0)
        spy_bars = _make_bars(25, 500.0)
        as_of = stock_bars["date"].iloc[20]  # leave 4 future bars in DataFrame
        news = [
            {
                "headline": "ACME wins $500M government contract",
                "summary": "Official award.",
                "created_at": datetime(as_of.year, as_of.month, as_of.day, 15, 30, tzinfo=ET_TZ),
                "source": "benzinga",
            },
            {
                "headline": "ACME wins $500M government contract!",
                "summary": "Syndicated repeat.",
                "created_at": datetime(as_of.year, as_of.month, as_of.day, 15, 45, tzinfo=ET_TZ),
                "source": "yahoo",
            },
            {
                "headline": "FUTURE LEAK after 16:00 ET",
                "summary": "Should be masked.",
                "created_at": datetime(as_of.year, as_of.month, as_of.day, 16, 1, tzinfo=ET_TZ),
                "source": "benzinga",
            },
            {
                "headline": "STALE news older than 3 days",
                "summary": "Before window start.",
                "created_at": datetime(as_of.year, as_of.month, as_of.day, 15, 59, tzinfo=ET_TZ)
                - pd.Timedelta(days=3),
                "source": "benzinga",
            },
        ]
        snap = build_causal_snapshot("ACME", as_of, stock_bars, spy_bars, news)
        self.assertEqual(snap.price_rows[-1]["date"], as_of.isoformat())
        self.assertLessEqual(len(snap.price_rows), 20)
        self.assertEqual(len(snap.news_items), 1)
        self.assertEqual(snap.attention_repeats, 1)
        self.assertEqual(snap.days_held, 0)
        self.assertNotIn("FUTURE LEAK", json.dumps(snap.news_items))
        self.assertNotIn("STALE news", json.dumps(snap.news_items))

    def test_build_causal_snapshot_keeps_distinct_short_headlines_and_tracks_days_held_and_ar(self):
        stock_bars = _make_bars(10, base=100.0, step=1.0)
        spy_bars = _make_bars(10, base=100.0, step=0.5)
        entry_date = stock_bars["date"].iloc[6]
        as_of = stock_bars["date"].iloc[8]
        prior = DecisionCard(
            symbol="ACME",
            as_of_date=stock_bars["date"].iloc[7],
            entry_date=entry_date,
            days_held=1,
            q_t=0.70,
            p_mkt_t=0.40,
            delta_misprice=0.30,
            u_tilde=0.58,
            e_hat=0.35,
            target_weight=0.20,
            action="Hold",
            rationale="Prior thesis",
        )
        news = [
            {
                "headline": "ACME reports Q1 earnings beat",
                "summary": "Above consensus.",
                "created_at": datetime(as_of.year, as_of.month, as_of.day, 14, 0, tzinfo=timezone.utc),
                "source": "reuters",
            },
            {
                "headline": "ACME reports Q1 earnings miss",
                "summary": "Conflicting headline.",
                "created_at": datetime(as_of.year, as_of.month, as_of.day, 15, 0, tzinfo=timezone.utc),
                "source": "benzinga",
            },
        ]
        snap = build_causal_snapshot(
            "ACME",
            as_of,
            stock_bars,
            spy_bars,
            news,
            prior_card=prior,
            current_weight=0.16,
            days_held=2,
        )
        self.assertEqual(snap.days_held, 2)
        self.assertEqual(len(snap.news_items), 2)
        self.assertEqual(snap.attention_repeats, 0)
        expected_ar = ((107.2 / 106.2 - 1.0) - (103.7 / 103.2 - 1.0)) + (
            (108.2 / 107.2 - 1.0) - (104.2 / 103.7 - 1.0)
        )
        self.assertAlmostEqual(snap.ar_t, expected_ar, places=6)
        expected_r_exc_5d = (108.2 / 103.2 - 1.0) - (104.2 / 101.7 - 1.0)
        self.assertAlmostEqual(snap.r_exc_5d, expected_r_exc_5d, places=6)

        flat_snap = build_causal_snapshot("ACME", as_of, stock_bars, spy_bars, [])
        self.assertEqual(flat_snap.ar_t, 0.0)

    def test_build_causal_snapshot_deidentify_and_no_news(self):
        stock_bars = _make_bars(22, 100.0)
        spy_bars = _make_bars(22, 500.0)
        as_of = stock_bars["date"].iloc[-1]
        news = [
            {
                "headline": "NVDA announces new chip",
                "summary": "NVDA stock rises",
                "created_at": datetime(as_of.year, as_of.month, as_of.day, 10, 0, tzinfo=ET_TZ),
                "source": "benzinga",
                "symbols": ["NVDA"],
            }
        ]
        deid = build_causal_snapshot("NVDA", as_of, stock_bars, spy_bars, news, deidentify=True)
        self.assertNotIn("NVDA", deid.news_items[0]["headline"])
        self.assertNotIn("NVDA", deid.news_items[0]["summary"])
        self.assertNotIn("NVDA", json.dumps(deid.news_items))
        self.assertIn("[ENTITY_0]", deid.news_items[0]["headline"])
        no_news = build_causal_snapshot("NVDA", as_of, stock_bars, spy_bars, news, include_news=False)
        self.assertEqual(no_news.news_items, [])
        self.assertEqual(no_news.attention_repeats, 0)

    def test_estimate_corroboration_caps_weak_sources(self):
        self.assertAlmostEqual(
            estimate_corroboration(0.85, "official_release", "hard_numbers_or_filing"), 0.85
        )
        self.assertAlmostEqual(
            estimate_corroboration(0.85, "syndicated_repeat", "named_parties"), 0.65
        )
        self.assertAlmostEqual(
            estimate_corroboration(0.85, "rumor_or_speculation", "vague_rumor"), 0.45
        )
        self.assertAlmostEqual(
            estimate_corroboration(1.4, "official_release", "hard_numbers_or_filing"), 1.0
        )

    def test_decide_action_enforces_strict_entry_tiering_and_hysteretic_exit(self):
        cfg = PolicyConfig()  # max_positions=5 -> slot_cap=0.20
        # Fails worst-case floor E_min > 0.18 -> Wait
        act, w, _ = decide_action(0.60, 0.50, 0.18, 0.0, 0.0, 0, 0, cfg)
        self.assertEqual((act, w), ("Wait", 0.0))

        # Passes all gates, u_tilde in [0.52, 0.57) -> base tier 0.8 * 0.20 = 0.16
        act, w, _ = decide_action(0.55, 0.30, 0.20, 0.0, 0.0, 0, 0, cfg)
        self.assertEqual(act, "Buy")
        self.assertAlmostEqual(w, 0.16, places=4)

        # Passes high tier u_tilde >= 0.57 -> 1.0 * 0.20 = 0.20
        act, w, _ = decide_action(0.60, 0.40, 0.25, 0.0, 0.0, 0, 0, cfg)
        self.assertEqual(act, "Buy")
        self.assertAlmostEqual(w, 0.20, places=4)

        # At max_positions=5, new entry blocked -> Wait
        act, w, _ = decide_action(0.65, 0.60, 0.40, 0.0, 0.0, 0, 5, cfg)
        self.assertEqual((act, w), ("Wait", 0.0))

        # Hysteretic hold band: u_tilde=0.48 (between 0.45 and 0.52) while holding -> Hold
        act, w, _ = decide_action(0.485, 0.05, -0.05, 0.0, 0.16, 2, 1, cfg)
        self.assertEqual(act, "Hold")
        self.assertAlmostEqual(w, 0.16, places=4)

        # Full exit when u_tilde < 0.45, e_hat < -0.10, or days_held >= horizon
        act, w, _ = decide_action(0.40, 0.05, -0.10, 0.0, 0.16, 2, 1, cfg)
        self.assertEqual((act, w), ("Sell", 0.0))
        act, w, _ = decide_action(0.50, -0.11, -0.15, 0.0, 0.16, 2, 1, cfg)
        self.assertEqual((act, w), ("Sell", 0.0))
        act, w, _ = decide_action(0.60, 0.40, 0.25, 0.0, 0.16, 5, 1, cfg)
        self.assertEqual((act, w), ("Sell", 0.0))

        # Momentum calibration pushes u_tilde above entry threshold
        act, w, u_tilde = decide_action(0.50, 0.30, 0.20, 0.25, 0.0, 0, 0, cfg)
        self.assertAlmostEqual(u_tilde, 0.525, places=6)
        self.assertEqual(act, "Buy")
        self.assertAlmostEqual(w, 0.16, places=4)

    def test_decide_action_top_up_vs_hold_for_existing_position(self):
        cfg = PolicyConfig()  # slot_cap=0.20, base=0.16, high=0.20
        # Holding 0.16 and qualifying for high tier 0.20 -> TopUp (even at max_positions)
        act, w, _ = decide_action(0.60, 0.40, 0.25, 0.0, 0.16, 1, 5, cfg)
        self.assertEqual(act, "TopUp")
        self.assertAlmostEqual(w, 0.20, places=4)

        # Holding 0.20 and qualifying for high tier 0.20 -> Hold at current_weight
        act, w, _ = decide_action(0.60, 0.40, 0.25, 0.0, 0.20, 1, 5, cfg)
        self.assertEqual(act, "Hold")
        self.assertAlmostEqual(w, 0.20, places=4)

        # Holding 0.16 and qualifying for base tier 0.16 -> Hold at current_weight
        act, w, _ = decide_action(0.55, 0.30, 0.20, 0.0, 0.16, 1, 5, cfg)
        self.assertEqual(act, "Hold")
        self.assertAlmostEqual(w, 0.16, places=4)

    def test_evaluate_snapshot_no_news_skips_fact_layer_and_malformed_llm_falls_back(self):
        stock_bars = _make_bars(22, 100.0)
        spy_bars = _make_bars(22, 500.0)
        as_of = stock_bars["date"].iloc[-1]
        snap = build_causal_snapshot("AAPL", as_of, stock_bars, spy_bars, [], include_news=False)
        calls = []

        def fake_llm(system_prompt, user_payload, model, temperature, api_key):
            calls.append(system_prompt)
            if "Market Strategist" in system_prompt:
                return json.dumps({"p_mkt": 0.40, "rationale": "Neutral trend"})
            return json.dumps({"u": 0.62, "e_pct": 0.80, "needs_audit": False, "rationale": "Strong"})

        act, w, card, fallback = evaluate_snapshot(
            snap, "fake-key", "deepseek-chat", "no-news", PolicyConfig(), 0, llm_caller=fake_llm
        )
        self.assertFalse(fallback)
        self.assertIsNone(card.q_t)
        self.assertIsNone(card.delta_misprice)
        self.assertEqual(act, "Buy")
        self.assertEqual(len(calls), 4)  # 1 Strategist + 3 Manager (no News Analyst)

        def broken_llm(*args, **kwargs):
            return "not valid json"

        act2, w2, _, fallback2 = evaluate_snapshot(
            snap, "fake-key", "deepseek-chat", "fbpa", PolicyConfig(), 0, llm_caller=broken_llm
        )
        self.assertTrue(fallback2)
        self.assertEqual((act2, w2), ("Wait", 0.0))

        held_snap = build_causal_snapshot(
            "AAPL", as_of, stock_bars, spy_bars, [], current_weight=0.16, days_held=2, include_news=False
        )
        act3, w3, card3, fallback3 = evaluate_snapshot(
            held_snap, "fake-key", "deepseek-chat", "no-news", PolicyConfig(), 1, llm_caller=broken_llm
        )
        self.assertTrue(fallback3)
        self.assertEqual(act3, "Hold")
        self.assertAlmostEqual(w3, 0.16, places=4)
        self.assertEqual(card3.days_held, 2)

    def test_evaluate_snapshot_fbpa_runs_single_targeted_audit_on_conflict_and_masks_news_from_price(self):
        stock_bars = _make_bars(22, 100.0)
        spy_bars = _make_bars(22, 500.0)
        as_of = stock_bars["date"].iloc[-1]
        news = [
            {
                "headline": "ACME beats revenue guidance sharply",
                "summary": "Official 8-K release.",
                "created_at": datetime(as_of.year, as_of.month, as_of.day, 15, 0, tzinfo=ET_TZ),
                "source": "reuters",
            }
        ]
        snap = build_causal_snapshot("ACME", as_of, stock_bars, spy_bars, news, days_held=5, current_weight=0.16)
        recorded = []

        def fake_llm(system_prompt, user_payload, model, temperature, api_key):
            recorded.append((system_prompt, user_payload, temperature))
            if "News Analyst" in system_prompt:
                return json.dumps(
                    {
                        "q_t": 0.70,
                        "source_role": "official_release",
                        "specificity": "hard_numbers_or_filing",
                        "claims": ["Revenue guidance raised"],
                        "rationale": "Verified 8-K",
                    }
                )
            if "Market Strategist" in system_prompt:
                return json.dumps({"p_mkt": 0.90, "rationale": "Already priced in"})
            if "Targeted Audit" in system_prompt:
                return json.dumps({"audit_note": "Conflict confirmed: priced in."})
            return json.dumps({"u": 0.60, "e_pct": 0.50, "needs_audit": True, "rationale": "Eval"})

        act, w, card, fallback = evaluate_snapshot(
            snap, "fake-key", "deepseek-chat", "fbpa", PolicyConfig(), 1, llm_caller=fake_llm
        )
        self.assertFalse(fallback)
        self.assertAlmostEqual(card.q_t, 0.70, places=4)
        self.assertAlmostEqual(card.p_mkt_t, 0.90, places=4)
        self.assertAlmostEqual(card.delta_misprice, -0.20, places=4)
        # days_held=5 >= horizon=5 -> Sell even with high u_tilde
        self.assertEqual((act, w), ("Sell", 0.0))
        self.assertEqual(card.days_held, 5)

        # Price layer must not receive news text
        price_calls = [payload for sys_p, payload, _ in recorded if "Market Strategist" in sys_p]
        self.assertEqual(len(price_calls), 1)
        self.assertNotIn("beats revenue guidance", price_calls[0])

        # Exactly 1 targeted audit despite both cross-layer conflict and needs_audit=True
        audit_calls = [sys_p for sys_p, _, _ in recorded if "Targeted Audit" in sys_p]
        self.assertEqual(len(audit_calls), 1)

        # Manager calls run K=3 at temperature=0.3
        mgr_temps = [temp for sys_p, _, temp in recorded if "Portfolio Manager" in sys_p]
        self.assertEqual(mgr_temps, [0.3, 0.3, 0.3])

    def test_evaluate_snapshot_manager_audit_once_and_median_min_with_fenced_json(self):
        stock_bars = _make_bars(22, 100.0)
        spy_bars = _make_bars(22, 500.0)
        as_of = stock_bars["date"].iloc[-1]
        snap = build_causal_snapshot("AAPL", as_of, stock_bars, spy_bars, [], include_news=False)
        audit_count = 0
        mgr_idx = 0
        samples = [
            (0.55, 0.25, True),
            (0.60, 0.40, False),
            (0.65, 0.15, False),  # min e_pct=0.15 fails > 0.18 floor
            (0.58, 0.30, True),
            (0.60, 0.35, True),
            (0.62, 0.22, True),
        ]

        def fake_llm(system_prompt, user_payload, model, temperature, api_key):
            nonlocal audit_count, mgr_idx
            if "Market Strategist" in system_prompt:
                return "```json\n" + json.dumps({"p_mkt": 0.45, "rationale": "Fenced"}) + "\n```"
            if "Targeted Audit" in system_prompt:
                audit_count += 1
                return json.dumps({"audit_note": "Checked once."})
            u_val, e_val, flag = samples[mgr_idx]
            mgr_idx += 1
            return json.dumps({"u": u_val, "e_pct": e_val, "needs_audit": flag, "rationale": f"Sample {mgr_idx}"})

        act, w, card, fallback = evaluate_snapshot(
            snap, "fake-key", "deepseek-chat", "no-news", PolicyConfig(), 0, llm_caller=fake_llm
        )
        self.assertFalse(fallback)
        self.assertEqual(audit_count, 1)
        self.assertEqual(mgr_idx, 6)  # 3 initial + 3 post-audit
        # Post-audit median u=0.60, median e_pct=0.30, min e_pct=0.22 > 0.18 -> Buy high tier 0.20
        self.assertEqual(act, "Buy")
        self.assertAlmostEqual(w, 0.20, places=4)
        self.assertAlmostEqual(card.e_hat, 0.30, places=4)
        self.assertIn("Checked once.", card.rationale)

    def test_evaluate_snapshot_rejects_unknown_mode(self):
        stock_bars = _make_bars(22, 100.0)
        spy_bars = _make_bars(22, 500.0)
        snap = build_causal_snapshot("AAPL", stock_bars["date"].iloc[-1], stock_bars, spy_bars, [])
        with self.assertRaises(ValueError):
            evaluate_snapshot(snap, "fake-key", "deepseek-chat", "unknown", PolicyConfig(), 0)

    def test_evaluate_snapshot_rejects_invalid_policy_config_without_fallback(self):
        stock_bars = _make_bars(22, 100.0)
        spy_bars = _make_bars(22, 500.0)
        snap = build_causal_snapshot("AAPL", stock_bars["date"].iloc[-1], stock_bars, spy_bars, [], include_news=False)
        calls = []

        def fake_llm(system_prompt, user_payload, model, temperature, api_key):
            calls.append(system_prompt)
            if "Market Strategist" in system_prompt:
                return json.dumps({"p_mkt": 0.40, "rationale": "Neutral"})
            return json.dumps({"u": 0.60, "e_pct": 0.50, "needs_audit": False, "rationale": "Good"})

        with self.assertRaises(ValueError):
            evaluate_snapshot(
                snap,
                "fake-key",
                "deepseek-chat",
                "no-news",
                PolicyConfig(max_positions=0),
                0,
                llm_caller=fake_llm,
            )
        self.assertEqual(calls, [])

    def test_call_deepseek_json_posts_expected_payload(self):
        fake_body = json.dumps({"choices": [{"message": {"content": "```json\n{\"ok\": true}\n```"}}]})
        fake_resp = MagicMock()
        fake_resp.read.return_value = fake_body.encode("utf-8")
        fake_resp.__enter__.return_value = fake_resp
        with patch("scripts.fbpa_engine.urllib.request.urlopen", return_value=fake_resp) as mock_open:
            raw = call_deepseek_json("sys", "usr", "deepseek-chat", 0.3, "sk-test")
        self.assertIn("ok", raw)
        req, kwargs = mock_open.call_args[0][0], mock_open.call_args[1]
        self.assertEqual(req.full_url, DEEPSEEK_API_URL)
        self.assertEqual(kwargs.get("timeout"), 60)
        sent = json.loads(req.data.decode("utf-8"))
        self.assertEqual(sent["model"], "deepseek-chat")
        self.assertEqual(sent["temperature"], 0.3)
