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
    DEFAULT_FINBERT_MODEL,
    DEFAULT_HF_LLM_MODEL,
    DecisionCard,
    PolicyConfig,
    _parse_json_object,
    build_causal_snapshot,
    call_deepseek_json,
    decide_action,
    estimate_corroboration,
    evaluate_snapshot,
    load_finbert_scorer,
    load_hf_llm_caller,
    resolve_finbert_device,
    resolve_hf_device,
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

        # Negative 5d excess momentum blocks TopUp even when qualifying for high tier -> Hold
        act, w, _ = decide_action(0.65, 0.40, 0.25, -0.02, 0.16, 1, 5, cfg)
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

    def test_evaluate_snapshot_finbert_positive_catalyst_triggers_buy(self):
        stock_bars = _make_bars(22, 100.0)
        spy_bars = _make_bars(22, 500.0)
        as_of = stock_bars["date"].iloc[-1]
        news = [
            {
                "headline": "Corp beats Q3 EPS by $0.25",
                "summary": "Quarterly results exceeded estimates.",
                "created_at": datetime(as_of.year, as_of.month, as_of.day, 15, 0, tzinfo=ET_TZ),
                "source": "reuters",
            }
        ]
        snap = build_causal_snapshot("CORP", as_of, stock_bars, spy_bars, news)
        snap.ar_t = 0.01
        snap.r_exc_5d = 0.01
        seen_texts = []

        def fake_scorer(texts):
            seen_texts.extend(texts)
            return [{"positive": 0.92, "negative": 0.03, "neutral": 0.05} for _ in texts]

        act, w, card, fallback = evaluate_snapshot(
            snap,
            "",
            DEFAULT_FINBERT_MODEL,
            "finbert",
            PolicyConfig(),
            0,
            finbert_scorer=fake_scorer,
        )
        self.assertFalse(fallback)
        self.assertEqual(act, "Buy")
        self.assertAlmostEqual(w, 0.20, places=4)
        self.assertGreater(card.q_t, 0.8)
        self.assertAlmostEqual(card.q_t, 0.945, places=4)
        self.assertAlmostEqual(card.p_mkt_t, 0.523, places=4)
        self.assertAlmostEqual(card.delta_misprice, 0.422, places=4)
        self.assertEqual(len(seen_texts), 1)
        self.assertIn("Corp beats Q3 EPS by $0.25", seen_texts[0])

    def test_evaluate_snapshot_finbert_negative_news_exits_held_position(self):
        stock_bars = _make_bars(22, 100.0)
        spy_bars = _make_bars(22, 500.0)
        as_of = stock_bars["date"].iloc[-1]
        news = [
            {
                "headline": "Corp cuts full-year guidance after miss",
                "summary": "Revenue declined unexpectedly.",
                "created_at": datetime(as_of.year, as_of.month, as_of.day, 14, 30, tzinfo=ET_TZ),
                "source": "reuters",
            }
        ]
        snap = build_causal_snapshot(
            "CORP", as_of, stock_bars, spy_bars, news, current_weight=0.16, days_held=1
        )
        snap.ar_t = 0.0
        snap.r_exc_5d = 0.0

        def fake_scorer(texts):
            return [{"positive": 0.05, "negative": 0.90, "neutral": 0.05} for _ in texts]

        act, w, card, fallback = evaluate_snapshot(
            snap,
            "",
            DEFAULT_FINBERT_MODEL,
            "finbert",
            PolicyConfig(),
            1,
            finbert_scorer=fake_scorer,
        )
        self.assertFalse(fallback)
        self.assertEqual(act, "Sell")
        self.assertEqual(w, 0.0)
        self.assertAlmostEqual(card.q_t, 0.075, places=4)

    def test_evaluate_snapshot_finbert_empty_news_uses_neutral_qt_and_holds(self):
        stock_bars = _make_bars(22, 100.0)
        spy_bars = _make_bars(22, 500.0)
        as_of = stock_bars["date"].iloc[-1]
        snap = build_causal_snapshot("CORP", as_of, stock_bars, spy_bars, [])
        snap.ar_t = 0.01
        snap.r_exc_5d = 0.02
        scorer_mock = MagicMock()

        act, w, card, fallback = evaluate_snapshot(
            snap,
            "",
            DEFAULT_FINBERT_MODEL,
            "finbert",
            PolicyConfig(),
            0,
            finbert_scorer=scorer_mock,
        )
        scorer_mock.assert_not_called()
        self.assertFalse(fallback)
        self.assertEqual(act, "Wait")
        self.assertEqual(w, 0.0)
        self.assertAlmostEqual(card.q_t, 0.52, places=6)

        held_snap = build_causal_snapshot(
            "CORP", as_of, stock_bars, spy_bars, [], current_weight=0.20, days_held=1
        )
        held_snap.ar_t = 0.01
        held_snap.r_exc_5d = 0.02
        held_act, held_w, held_card, held_fallback = evaluate_snapshot(
            held_snap,
            "",
            DEFAULT_FINBERT_MODEL,
            "finbert",
            PolicyConfig(),
            1,
            finbert_scorer=scorer_mock,
        )
        scorer_mock.assert_not_called()
        self.assertFalse(held_fallback)
        self.assertEqual(held_act, "Hold")
        self.assertAlmostEqual(held_w, 0.20, places=6)
        self.assertAlmostEqual(held_card.q_t, 0.52, places=6)

    def test_evaluate_snapshot_finbert_repeats_and_error_fallback(self):
        stock_bars = _make_bars(22, 100.0)
        spy_bars = _make_bars(22, 500.0)
        as_of = stock_bars["date"].iloc[-1]
        news = [
            {
                "headline": "Corp surges on new order",
                "summary": "Repeated across outlets.",
                "created_at": datetime(as_of.year, as_of.month, as_of.day, 14, 0, tzinfo=ET_TZ),
                "source": "benzinga",
            }
        ]
        snap = build_causal_snapshot("CORP", as_of, stock_bars, spy_bars, news)
        snap.attention_repeats = 3

        def strong_scorer(texts):
            return [{"positive": 0.95, "negative": 0.02, "neutral": 0.03} for _ in texts]

        _, _, card, fallback = evaluate_snapshot(
            snap,
            "",
            DEFAULT_FINBERT_MODEL,
            "finbert",
            PolicyConfig(),
            0,
            finbert_scorer=strong_scorer,
        )
        self.assertFalse(fallback)
        self.assertLessEqual(card.q_t, 0.65)
        self.assertAlmostEqual(card.q_t, 0.65, places=6)

        def broken_scorer(texts):
            raise RuntimeError("boom")

        act_flat, w_flat, _, fb_flat = evaluate_snapshot(
            snap,
            "",
            DEFAULT_FINBERT_MODEL,
            "finbert",
            PolicyConfig(),
            0,
            finbert_scorer=broken_scorer,
        )
        self.assertTrue(fb_flat)
        self.assertEqual((act_flat, w_flat), ("Wait", 0.0))

        held_snap = build_causal_snapshot(
            "CORP", as_of, stock_bars, spy_bars, news, current_weight=0.16, days_held=2
        )
        act_held, w_held, _, fb_held = evaluate_snapshot(
            held_snap,
            "",
            DEFAULT_FINBERT_MODEL,
            "finbert",
            PolicyConfig(),
            1,
            finbert_scorer=broken_scorer,
        )
        self.assertTrue(fb_held)
        self.assertEqual(act_held, "Hold")
        self.assertAlmostEqual(w_held, 0.16, places=4)

        for bad_output in (
            [{"positive": float("nan"), "negative": 0.1, "neutral": 0.1}],
            [{"positive": 0.5, "negative": float("inf"), "neutral": 0.0}],
            [],
            [{"positive": 1.5, "negative": 0.0, "neutral": 0.0}],
        ):
            act_bad, w_bad, _, fb_bad = evaluate_snapshot(
                held_snap,
                "",
                DEFAULT_FINBERT_MODEL,
                "finbert",
                PolicyConfig(),
                1,
                finbert_scorer=lambda texts, out=bad_output: out,
            )
            self.assertTrue(fb_bad)
            self.assertEqual(act_bad, "Hold")
            self.assertAlmostEqual(w_bad, 0.16, places=4)

    def test_load_finbert_scorer_normalizes_labels_detects_device_and_errors_when_missing(self):
        with patch.dict(sys.modules, {"torch": None, "transformers": None}):
            with self.assertRaises(RuntimeError) as ctx:
                load_finbert_scorer(DEFAULT_FINBERT_MODEL, device="auto")
            self.assertIn("pip install transformers torch", str(ctx.exception))

        class _FakeTensor:
            def __init__(self, data):
                self._data = data
                self.moved_to = None

            def to(self, device):
                self.moved_to = device
                return self

            def detach(self):
                return self

            def cpu(self):
                return self

            def tolist(self):
                return self._data

        class _NoGrad:
            def __enter__(self):
                return None

            def __exit__(self, exc_type, exc, tb):
                return False

        def _make_fake_torch(cuda_available: bool, mps_available: bool = False):
            fake_torch = MagicMock()
            fake_torch.cuda.is_available.return_value = cuda_available
            fake_torch.backends.mps.is_available.return_value = mps_available
            fake_torch.no_grad.side_effect = _NoGrad
            fake_torch.softmax.side_effect = lambda logits, dim=-1: _FakeTensor(logits._data)
            return fake_torch

        fake_tokenizer = MagicMock()
        input_ids = _FakeTensor([[1, 2]])
        attention_mask = _FakeTensor([[1, 1]])
        fake_tokenizer.return_value = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

        fake_model = MagicMock()
        fake_model.config.id2label = {0: "NEGATIVE", 1: "Neutral", 2: "POSITIVE"}
        fake_model.return_value = MagicMock(logits=_FakeTensor([[0.10, 0.20, 0.70]]))

        fake_transformers = MagicMock()
        fake_transformers.AutoTokenizer.from_pretrained.return_value = fake_tokenizer
        fake_transformers.AutoModelForSequenceClassification.from_pretrained.return_value = fake_model

        fake_torch_cuda = _make_fake_torch(cuda_available=True)
        with patch.dict(sys.modules, {"torch": fake_torch_cuda, "transformers": fake_transformers}):
            self.assertEqual(resolve_finbert_device("auto"), "cuda")
            scorer = load_finbert_scorer("ProsusAI/finbert", device="auto")
            result = scorer(["Strong earnings"])

        fake_model.to.assert_called_with("cuda")
        fake_model.eval.assert_called_once()
        fake_tokenizer.assert_called_with(
            ["Strong earnings"],
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors="pt",
        )
        self.assertEqual(input_ids.moved_to, "cuda")
        self.assertEqual(attention_mask.moved_to, "cuda")
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result[0]["negative"], 0.10, places=6)
        self.assertAlmostEqual(result[0]["neutral"], 0.20, places=6)
        self.assertAlmostEqual(result[0]["positive"], 0.70, places=6)

        fake_torch_cpu = _make_fake_torch(cuda_available=False, mps_available=False)
        with patch.dict(sys.modules, {"torch": fake_torch_cpu, "transformers": fake_transformers}):
            self.assertEqual(resolve_finbert_device("auto"), "cpu")
            with self.assertRaises(RuntimeError):
                resolve_finbert_device("cuda")
            with self.assertRaises(ValueError):
                resolve_finbert_device("tpu")

    def test_evaluate_snapshot_caches_identical_headlines_across_fbpa_and_finbert(self):
        stock_bars = _make_bars(22, 100.0)
        spy_bars = _make_bars(22, 100.0)
        as_of_d0 = stock_bars["date"].iloc[-3]
        as_of_d1 = stock_bars["date"].iloc[-2]
        raw_news = [
            {
                "headline": "Corp raises full-year revenue guidance by $100M",
                "summary": "Management cited enterprise demand.",
                "created_at": datetime(as_of_d0.year, as_of_d0.month, as_of_d0.day, 11, 0, tzinfo=ET_TZ).isoformat(),
                "source": "prnewswire",
            }
        ]
        snap_d0 = build_causal_snapshot("AAA", as_of_d0, stock_bars, spy_bars, raw_news, current_weight=0.0, days_held=0)
        snap_d1 = build_causal_snapshot("AAA", as_of_d1, stock_bars, spy_bars, raw_news, current_weight=0.16, days_held=1)
        snap_repeat_diff = build_causal_snapshot(
            "AAA",
            as_of_d1,
            stock_bars,
            spy_bars,
            raw_news + [dict(raw_news[0]), dict(raw_news[0]), dict(raw_news[0])],
            current_weight=0.16,
            days_held=1,
        )

        # 1. DeepSeek FBPA mode caches News Analyst calls for identical headline/repeats
        llm_roles: list[str] = []

        def fake_llm(system_prompt, user_payload, model, temperature, api_key):
            if "News Analyst" in system_prompt:
                llm_roles.append("fact")
                return json.dumps({
                    "q_t": 0.85,
                    "source_role": "official_release",
                    "specificity": "hard_numbers_or_filing",
                    "claims": ["Raised guidance"],
                    "rationale": "Official release",
                })
            if "Market Strategist" in system_prompt:
                llm_roles.append("price")
                return json.dumps({"p_mkt": 0.50, "rationale": "Unpriced"})
            llm_roles.append("action")
            return json.dumps({"u": 0.65, "e_pct": 0.70, "needs_audit": False, "rationale": "Hold edge"})

        fbpa_cache: dict = {}
        cfg = PolicyConfig(k_samples=1)
        evaluate_snapshot(snap_d0, "sk-test", "deepseek-chat", "fbpa", cfg, 0, llm_caller=fake_llm, fact_cache=fbpa_cache)
        evaluate_snapshot(snap_d1, "sk-test", "deepseek-chat", "fbpa", cfg, 1, llm_caller=fake_llm, fact_cache=fbpa_cache)
        self.assertEqual(llm_roles.count("fact"), 1)
        self.assertEqual(llm_roles.count("price"), 2)

        # Different attention_repeats misses cache and re-evaluates fact layer
        evaluate_snapshot(snap_repeat_diff, "sk-test", "deepseek-chat", "fbpa", cfg, 1, llm_caller=fake_llm, fact_cache=fbpa_cache)
        self.assertEqual(llm_roles.count("fact"), 2)

        # 2. Local FinBERT mode skips redundant scorer forward passes on identical headlines
        scorer_calls = 0

        def counting_scorer(texts: list[str]) -> list[dict[str, float]]:
            nonlocal scorer_calls
            scorer_calls += 1
            return [{"positive": 0.90, "negative": 0.05, "neutral": 0.05} for _ in texts]

        finbert_cache: dict = {}
        _, _, c0, _ = evaluate_snapshot(
            snap_d0, "", "ProsusAI/finbert", "finbert", cfg, 0, finbert_scorer=counting_scorer, fact_cache=finbert_cache
        )
        _, _, c1, _ = evaluate_snapshot(
            snap_d1, "", "ProsusAI/finbert", "finbert", cfg, 1, finbert_scorer=counting_scorer, fact_cache=finbert_cache
        )
        self.assertEqual(scorer_calls, 1)
        self.assertAlmostEqual(c0.q_t, c1.q_t, places=6)

    def test_load_finbert_scorer_multi_model_ensemble_averages_probs_and_rejects_empty_segments(self):
        with self.assertRaises(ValueError):
            load_finbert_scorer("ProsusAI/finbert,", device="cpu")
        with self.assertRaises(ValueError):
            load_finbert_scorer(" ,ProsusAI/finbert", device="cpu")

        class _FakeTensor:
            def __init__(self, data):
                self._data = data

            def to(self, device):
                return self

            def detach(self):
                return self

            def cpu(self):
                return self

            def tolist(self):
                return self._data

        class _NoGrad:
            def __enter__(self):
                return None

            def __exit__(self, exc_type, exc, tb):
                return False

        fake_torch = MagicMock()
        fake_torch.cuda.is_available.return_value = False
        fake_torch.backends.mps.is_available.return_value = False
        fake_torch.no_grad.side_effect = _NoGrad
        fake_torch.softmax.side_effect = lambda logits, dim=-1: _FakeTensor(logits._data)

        tok_a = MagicMock(return_value={"input_ids": _FakeTensor([[1]])})
        tok_b = MagicMock(return_value={"input_ids": _FakeTensor([[2]])})
        mod_a = MagicMock()
        mod_a.config.id2label = {0: "positive", 1: "negative", 2: "neutral"}
        mod_a.return_value = MagicMock(logits=_FakeTensor([[0.80, 0.10, 0.10]]))
        mod_b = MagicMock()
        mod_b.config.id2label = {0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"}
        mod_b.return_value = MagicMock(logits=_FakeTensor([[0.30, 0.30, 0.40]]))

        fake_transformers = MagicMock()
        fake_transformers.AutoTokenizer.from_pretrained.side_effect = [tok_a, tok_b]
        fake_transformers.AutoModelForSequenceClassification.from_pretrained.side_effect = [mod_a, mod_b]

        with patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_transformers}):
            scorer = load_finbert_scorer("ProsusAI/finbert, yiyanghkust/finbert-tone", device="auto")
            rows = scorer(["Beat EPS estimates"])

        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["positive"], 0.60, places=6)
        self.assertAlmostEqual(rows[0]["negative"], 0.20, places=6)
        self.assertAlmostEqual(rows[0]["neutral"], 0.20, places=6)

    def test_load_hf_llm_caller_handles_chat_template_greedy_sampling_and_errors(self):
        with self.assertRaises(ValueError):
            load_hf_llm_caller("", device="cpu")
        with patch.dict(sys.modules, {"torch": None, "transformers": None}):
            with self.assertRaises(RuntimeError) as ctx:
                load_hf_llm_caller(DEFAULT_HF_LLM_MODEL, device="auto")
            self.assertIn("pip install transformers torch", str(ctx.exception))

        class _FakeInputIds:
            def __init__(self, rows):
                self._rows = rows
                self.shape = (len(rows), len(rows[0]))

            def to(self, device):
                return self

            def __getitem__(self, idx):
                return self._rows[idx]

        class _FakeOutSeq:
            def __init__(self, seq):
                self._seq = seq

            def __getitem__(self, sl):
                return self._seq[sl]

        class _NoGrad:
            def __enter__(self):
                return None

            def __exit__(self, exc_type, exc, tb):
                return False

        fake_torch = MagicMock()
        fake_torch.float16 = "float16"
        fake_torch.float32 = "float32"
        fake_torch.cuda.is_available.return_value = True
        fake_torch.backends.mps.is_available.return_value = False
        fake_torch.no_grad.side_effect = _NoGrad

        fake_tok = MagicMock()
        fake_tok.chat_template = "chat-tmpl"
        fake_tok.eos_token_id = 2
        fake_tok.pad_token_id = None
        fake_tok.apply_chat_template.return_value = "<chat>prompt</chat>"
        fake_tok.return_value = {"input_ids": _FakeInputIds([[10, 11, 12]])}
        fake_tok.decode.return_value = '{"p_mkt": 0.42, "rationale": "Underpriced"}'

        fake_model = MagicMock()
        fake_model.generate.return_value = [_FakeOutSeq([10, 11, 12, 99, 100])]

        fake_transformers = MagicMock()
        fake_transformers.AutoTokenizer.from_pretrained.return_value = fake_tok
        fake_transformers.AutoModelForCausalLM.from_pretrained.return_value = fake_model

        with patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_transformers}):
            self.assertEqual(resolve_hf_device("auto"), "cuda")
            caller = load_hf_llm_caller("Qwen/Qwen2.5-3B-Instruct", device="auto", max_new_tokens=128)
            out_greedy = caller("Sys", "User", "Qwen/Qwen2.5-3B-Instruct", 0.0, "")
            out_sample = caller("Sys", "User", "Qwen/Qwen2.5-3B-Instruct", 0.3, "")

        self.assertEqual(out_greedy, '{"p_mkt": 0.42, "rationale": "Underpriced"}')
        self.assertEqual(out_sample, '{"p_mkt": 0.42, "rationale": "Underpriced"}')
        fake_model.to.assert_called_with("cuda")
        fake_model.eval.assert_called_once()
        fake_tok.decode.assert_called_with([99, 100], skip_special_tokens=True)

        from_pretrained_kwargs = fake_transformers.AutoModelForCausalLM.from_pretrained.call_args_list[0].kwargs
        self.assertEqual(from_pretrained_kwargs.get("dtype"), "float16")
        self.assertNotIn("torch_dtype", from_pretrained_kwargs)

        greedy_kwargs = fake_model.generate.call_args_list[0].kwargs
        self.assertFalse(greedy_kwargs["do_sample"])
        self.assertNotIn("temperature", greedy_kwargs)
        self.assertNotIn("top_p", greedy_kwargs)
        self.assertEqual(greedy_kwargs["max_new_tokens"], 128)

        sample_kwargs = fake_model.generate.call_args_list[1].kwargs
        self.assertTrue(sample_kwargs["do_sample"])
        self.assertAlmostEqual(sample_kwargs["temperature"], 0.3, places=6)
        self.assertAlmostEqual(sample_kwargs["top_p"], 0.9, places=6)

        # Fallback prompt formatting when tokenizer has no chat_template
        fake_tok_plain = MagicMock()
        fake_tok_plain.chat_template = None
        fake_tok_plain.eos_token_id = 2
        fake_tok_plain.pad_token_id = 0
        fake_tok_plain.return_value = {"input_ids": _FakeInputIds([[1, 2]])}
        fake_tok_plain.decode.return_value = '{"u": 0.6, "e_pct": 0.5, "needs_audit": false, "rationale": "ok"}'
        fake_transformers.AutoTokenizer.from_pretrained.return_value = fake_tok_plain
        fake_torch.cuda.is_available.return_value = False
        with patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_transformers}):
            caller_cpu = load_hf_llm_caller("Tiny/Model", device="cpu")
            caller_cpu("SysPrompt", "UserPayload", "Tiny/Model", 0.0, "")
        prompt_arg = fake_tok_plain.call_args.args[0]
        self.assertIn("System: SysPrompt", prompt_arg)
        self.assertIn("User: UserPayload", prompt_arg)
        cpu_gen_kwargs = fake_model.generate.call_args_list[-1].kwargs
        self.assertEqual(cpu_gen_kwargs["max_new_tokens"], 512)

    def test_hybrid_json_repair_retry_and_partial_manager_sample_tolerance(self):
        stock_bars = _make_bars(22, 100.0)
        spy_bars = _make_bars(22, 100.0)
        as_of = stock_bars["date"].iloc[-2]
        raw_news = [
            {
                "headline": "Corp raises revenue guidance by $150M",
                "summary": "Official filing details raised FY outlook.",
                "created_at": datetime(as_of.year, as_of.month, as_of.day, 10, 0, tzinfo=ET_TZ).isoformat(),
                "source": "prnewswire",
            }
        ]
        snap = build_causal_snapshot("AAA", as_of, stock_bars, spy_bars, raw_news, current_weight=0.0, days_held=0)

        def fake_scorer(texts: list[str]) -> list[dict[str, float]]:
            return [{"positive": 0.90, "negative": 0.05, "neutral": 0.05} for _ in texts]

        calls: list[tuple[str, float]] = []
        price_attempt = {"n": 0}
        mgr_attempt = {"n": 0}

        def flaky_hf_llm(system_prompt: str, user_payload: str, model: str, temperature: float, api_key: str) -> str:
            calls.append((system_prompt, temperature))
            if "Market Strategist" in system_prompt:
                price_attempt["n"] += 1
                if price_attempt["n"] == 1:
                    return '{"p_mkt": 0.40, "rationale": "truncated'
                return '{"p_mkt": 0.40, "rationale": "Retry valid"}'
            mgr_attempt["n"] += 1
            # Sample 1 fails initial + repair retry; samples 2 and 3 succeed cleanly.
            if mgr_attempt["n"] in (1, 2):
                return "not valid json"
            return '{"u": 0.65, "e_pct": 0.75, "needs_audit": false, "rationale": "Valid sample"}'

        cfg = PolicyConfig(k_samples=3, temperature=0.3)
        action, weight, card, used_fb = evaluate_snapshot(
            snapshot=snap,
            api_key="",
            model=DEFAULT_FINBERT_MODEL,
            mode="hybrid",
            config=cfg,
            open_positions=0,
            finbert_scorer=fake_scorer,
            hf_llm_caller=flaky_hf_llm,
            hf_llm_model="Qwen/Qwen2.5-3B-Instruct",
        )
        self.assertFalse(used_fb)
        self.assertEqual(action, "Buy")
        self.assertGreater(weight, 0.0)
        self.assertAlmostEqual(card.p_mkt_t, 0.40, places=6)
        self.assertEqual(price_attempt["n"], 2)
        # Retry for price ran at temperature=0.0
        self.assertEqual(calls[1][1], 0.0)
        self.assertEqual(mgr_attempt["n"], 4)  # 2 tries for sample 1 + 1 each for samples 2 & 3

    def test_parse_json_object_extracts_embedded_object_and_rejects_non_dict(self):
        prose = 'Here is the evaluation:\n{"p_mkt": 0.45, "rationale": "Strong {volume} bar"}\nDone.'
        parsed = _parse_json_object(prose)
        self.assertEqual(parsed["p_mkt"], 0.45)
        self.assertEqual(parsed["rationale"], "Strong {volume} bar")
        with self.assertRaises(ValueError):
            _parse_json_object("[1, 2, 3]")
        with self.assertRaises(ValueError):
            _parse_json_object("no json here")

    def test_evaluate_snapshot_hybrid_uses_finbert_fact_and_hf_llm_layers_with_fallback(self):
        stock_bars = _make_bars(22, 100.0)
        spy_bars = _make_bars(22, 100.0)
        as_of = stock_bars["date"].iloc[-2]
        raw_news = [
            {
                "headline": "Corp raises revenue guidance by $150M",
                "summary": "Official filing details raised FY outlook.",
                "created_at": datetime(as_of.year, as_of.month, as_of.day, 10, 0, tzinfo=ET_TZ).isoformat(),
                "source": "prnewswire",
            }
        ]
        snap = build_causal_snapshot("AAA", as_of, stock_bars, spy_bars, raw_news, current_weight=0.0, days_held=0)

        scorer_calls = 0

        def fake_scorer(texts: list[str]) -> list[dict[str, float]]:
            nonlocal scorer_calls
            scorer_calls += 1
            return [{"positive": 0.90, "negative": 0.05, "neutral": 0.05} for _ in texts]

        seen_prompts: list[tuple[str, str, str]] = []

        def fake_hf_llm(system_prompt: str, user_payload: str, model: str, temperature: float, api_key: str) -> str:
            seen_prompts.append((system_prompt, user_payload, model))
            if "Market Strategist" in system_prompt:
                self.assertNotIn("revenue guidance", user_payload)
                return '{"p_mkt": 0.40, "rationale": "Unpriced"}'
            if "Targeted Audit" in system_prompt:
                return '{"audit_note": "Confirmed guidance upside"}'
            return '{"u": 0.65, "e_pct": 0.75, "needs_audit": false, "rationale": "Strong edge"}'

        cache: dict = {}
        cfg = PolicyConfig(k_samples=3, temperature=0.3)
        action, weight, card, used_fb = evaluate_snapshot(
            snapshot=snap,
            api_key="",
            model=DEFAULT_FINBERT_MODEL,
            mode="hybrid",
            config=cfg,
            open_positions=0,
            finbert_scorer=fake_scorer,
            hf_llm_caller=fake_hf_llm,
            hf_llm_model="Qwen/Qwen2.5-3B-Instruct",
            fact_cache=cache,
        )
        self.assertFalse(used_fb)
        self.assertEqual(action, "Buy")
        self.assertGreater(weight, 0.0)
        self.assertEqual(scorer_calls, 1)
        self.assertEqual(len(seen_prompts), 4)  # 1 Market Strategist + 3 Portfolio Manager
        self.assertTrue(all(m == "Qwen/Qwen2.5-3B-Instruct" for _, _, m in seen_prompts))
        self.assertIsNotNone(card.q_t)
        self.assertAlmostEqual(card.p_mkt_t, 0.40, places=6)

        # Second call with identical headline hits fact_cache
        evaluate_snapshot(
            snapshot=snap,
            api_key="",
            model=DEFAULT_FINBERT_MODEL,
            mode="hybrid",
            config=cfg,
            open_positions=0,
            finbert_scorer=fake_scorer,
            hf_llm_caller=fake_hf_llm,
            hf_llm_model="Qwen/Qwen2.5-3B-Instruct",
            fact_cache=cache,
        )
        self.assertEqual(scorer_calls, 1)

        # Malformed HF LLM response triggers safe Hybrid fallback
        act_fb, w_fb, card_fb, fb = evaluate_snapshot(
            snapshot=snap,
            api_key="",
            model=DEFAULT_FINBERT_MODEL,
            mode="hybrid",
            config=cfg,
            open_positions=0,
            finbert_scorer=fake_scorer,
            hf_llm_caller=lambda *a: "not-json",
            hf_llm_model="Qwen/Qwen2.5-3B-Instruct",
            fact_cache=cache,
        )
        self.assertTrue(fb)
        self.assertEqual(act_fb, "Wait")
        self.assertEqual(w_fb, 0.0)
        self.assertTrue(card_fb.rationale.startswith("Hybrid fallback:"))

    def test_build_causal_snapshot_crypto_uses_utc_cutoff_and_carries_spy_over_weekend(self):
        # Mon..Sun 2026-06-01..2026-06-07 (7 days); SPY only Mon..Fri (06-01..06-05).
        crypto_dates = [date(2026, 6, d) for d in range(1, 8)]
        crypto_closes = [100.0, 100.0, 100.0, 100.0, 100.0, 105.0, 110.25]  # +5% Sat, +5% Sun
        crypto_df = pd.DataFrame(
            [
                {"date": d, "open": c, "high": c + 1.0, "low": c - 1.0, "close": c, "volume": 0.45}
                for d, c in zip(crypto_dates, crypto_closes)
            ]
        )
        spy_dates = [date(2026, 6, d) for d in range(1, 6)]
        spy_df = pd.DataFrame(
            [
                {"date": d, "open": 500.0, "high": 501.0, "low": 499.0, "close": 500.0, "volume": 1_000_000}
                for d in spy_dates
            ]
        )
        sunday = date(2026, 6, 7)
        prior_card = DecisionCard(
            symbol="BTC/USD",
            as_of_date=date(2026, 6, 6),
            entry_date=date(2026, 6, 5),
            days_held=1,
            q_t=0.70,
            p_mkt_t=0.50,
            delta_misprice=0.20,
            u_tilde=0.55,
            e_hat=0.50,
            target_weight=0.20,
            action="Hold",
            rationale="prior",
        )
        raw_news = [
            {
                "headline": "BTC/USD surges past resistance at 18:00 ET",
                "summary": "BTCUSD breaks higher late Sunday UTC.",
                "created_at": datetime(2026, 6, 7, 22, 0, tzinfo=timezone.utc).isoformat(),
                "source": "coindesk",
            },
            {
                "headline": "BTC/USD Monday next-bar leak must be excluded",
                "summary": "Future bar article.",
                "created_at": datetime(2026, 6, 8, 0, 5, tzinfo=timezone.utc).isoformat(),
                "source": "coindesk",
            },
        ]
        snap = build_causal_snapshot(
            "BTC/USD",
            sunday,
            crypto_df,
            spy_df,
            raw_news,
            prior_card=prior_card,
            current_weight=0.20,
            deidentify=True,
            include_news=True,
            days_held=2,
        )
        # 5 bars prior to 2026-06-07 is 2026-06-02 (close 100.0 -> 110.25 = +10.25%), SPY carried at 500.0
        self.assertAlmostEqual(snap.r_exc_5d, 0.1025, places=6)
        # Held since Fri 06-05 close: +5% Sat + +5% Sun = +10% excess return vs flat weekend SPY
        self.assertAlmostEqual(snap.ar_t, 0.10, places=6)
        self.assertEqual(len(snap.news_items), 1)
        self.assertIn("[ENTITY_0]", snap.news_items[0]["headline"])
        self.assertNotIn("BTC/USD", snap.news_items[0]["headline"])
        self.assertNotIn("BTCUSD", snap.news_items[0]["summary"])
        self.assertAlmostEqual(snap.price_rows[-1]["volume"], 0.45, places=6)
