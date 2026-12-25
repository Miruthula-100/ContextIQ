"""Unit tests for Phase 8: src/feedback_loop.py."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.feedback_loop import (
    FeedbackLoopConfig,
    TargetChangeRegistry,
    compute_psi,
    compute_prototype_metrics,
    compute_scale_analysis,
    detect_drift_alerts,
)


class TestFeedbackLoop(unittest.TestCase):
    def test_config_save_and_load_roundtrip(self):
        cfg = FeedbackLoopConfig(
            relevant_threshold=62.0,
            max_crawl_urls_per_daily_run=300,
            max_target_volume_change_pct=15.0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cfg.json"
            cfg.save(p)
            loaded = FeedbackLoopConfig.load(p)
            self.assertEqual(loaded.relevant_threshold, 62.0)
            self.assertEqual(loaded.max_crawl_urls_per_daily_run, 300)
            self.assertEqual(loaded.max_target_volume_change_pct, 15.0)

    def test_approval_rejection_deferral_and_rollback(self):
        reg = TargetChangeRegistry(["remax.ca", "goodsite.com"])
        r_add = reg.propose("newbuilder.com/floor-plans", "ADD", "SECTION", 72.0, 25, "Strong")
        r_rej = reg.propose("badidea.com", "ADD", "SITE", 45.0, 10, "Weak")
        r_def = reg.propose("later.com/kitchens", "ADD", "SECTION", 55.0, 12, "Wait")
        r_rem = reg.propose("remax.ca", "REMOVE", "SITE", 14.0, 50, "Non-US", consecutive_bad_cycles=2)

        assert r_add and r_rej and r_def and r_rem
        reg.review(r_add.change_id, "APPROVED", "analyst_1", "Looks clean")
        reg.review(r_rej.change_id, "REJECTED", "analyst_1", "Too broad")
        reg.review(r_def.change_id, "DEFERRED", "analyst_1", "Need crawl")
        reg.review(r_rem.change_id, "APPROVED", "analyst_1", "Confirmed Canadian site")

        applied, blocked = reg.apply_approved(total_matched_sampled_traffic=1000)
        self.assertEqual(set(applied), {r_add.change_id, r_rem.change_id})
        self.assertEqual(blocked, [])
        self.assertIn("newbuilder.com/floor-plans", reg.current_targets)
        self.assertNotIn("remax.ca", reg.current_targets)

        # Rollback removal of remax.ca
        reg.rollback_change(r_rem.change_id, "lead_1", "Accidental rollback test")
        self.assertIn("remax.ca", reg.current_targets)
        self.assertEqual(reg.records[r_rem.change_id].status, "ROLLED_BACK")

        rates = reg.acceptance_rates()
        self.assertEqual(rates["reviewed_count"], 4)
        self.assertEqual(rates["acceptance_rate"], 0.5)
        self.assertEqual(rates["rejection_rate"], 0.25)

    def test_duplicate_prevention_and_already_covered_check(self):
        reg = TargetChangeRegistry(["example.com/real-estate"])
        # Already covered under /real-estate (path boundary respected)
        blocked_cov = reg.propose("example.com/real-estate/new-homes", "ADD", "PAGE", 70.0, 10, "Covered")
        self.assertIsNone(blocked_cov)

        first = reg.propose("brandnew.com/homes", "ADD", "SECTION", 68.0, 15, "New")
        dup = reg.propose("WWW.BRANDNEW.COM/homes/", "ADD", "SECTION", 68.0, 15, "Dup")
        self.assertIsNotNone(first)
        self.assertIsNone(dup)

    def test_safeguards_block_single_cycle_remove_and_volume_shock(self):
        cfg = FeedbackLoopConfig(
            min_consecutive_bad_cycles_for_remove=2,
            max_target_volume_change_pct=20.0,
        )
        reg = TargetChangeRegistry(["bigsite.com", "tempdip.com"], config=cfg)
        r_temp = reg.propose("tempdip.com", "REMOVE", "SITE", 30.0, 10, "1 bad run", consecutive_bad_cycles=1)
        assert r_temp
        reg.review(r_temp.change_id, "APPROVED", "reviewer")
        applied, blocked = reg.apply_approved(total_matched_sampled_traffic=1000)
        self.assertEqual(applied, [])
        self.assertEqual(len(blocked), 1)
        self.assertIn("tempdip.com", reg.current_targets)

        # Volume shock safeguard blocks > 20% net shift
        r_big = reg.propose("bigsite.com", "REMOVE", "SITE", 15.0, 500, "Huge", consecutive_bad_cycles=3)
        assert r_big
        reg.review(r_big.change_id, "APPROVED", "reviewer")
        applied2, blocked2 = reg.apply_approved(total_matched_sampled_traffic=1000)
        self.assertEqual(applied2, [])
        self.assertTrue(any("exceeds safeguard threshold" in b for b in blocked2))
        self.assertIn("bigsite.com", reg.current_targets)

    def test_psi_and_drift_alerts(self):
        base = np.array([70, 72, 68, 75, 71, 69, 73, 74, 70, 68] * 10, dtype=float)
        same = base.copy()
        shifted = np.array([25, 30, 28, 35, 22, 40, 20, 32, 27, 29] * 10, dtype=float)

        self.assertAlmostEqual(compute_psi(base, same), 0.0, places=4)
        self.assertGreater(compute_psi(base, shifted), 0.25)

        alerts = detect_drift_alerts(
            baseline_match_scores=base,
            current_match_scores=shifted,
            irrelevant_matched_share=0.22,
            missed_relevant_share=0.08,
            top_domain_share=0.86,
            crawl_failure_rate=0.45,
            rejection_rate=0.50,
        )
        metrics = {a.metric for a in alerts}
        self.assertIn("mean_score_shift", metrics)
        self.assertIn("score_distribution_psi", metrics)
        self.assertIn("irrelevant_matched_share", metrics)
        self.assertIn("missed_relevant_share", metrics)
        self.assertIn("top_domain_concentration", metrics)
        self.assertIn("crawl_failure_rate", metrics)
        self.assertIn("recommendation_rejection_rate", metrics)

    def test_scale_analysis_and_honest_prototype_metrics(self):
        scale = compute_scale_analysis()
        self.assertEqual(scale["bid_requests"]["total"], 100_000_000)
        self.assertEqual(scale["bid_requests"]["matched_requests_20pct"], 20_000_000)
        self.assertEqual(scale["bid_requests"]["missed_requests_80pct"], 80_000_000)
        self.assertGreater(scale["deduplication_assumptions"]["total_unique_urls"], 0)

        metrics = compute_prototype_metrics()
        gt = metrics["requires_ground_truth_or_live_campaign"]
        self.assertIsNone(gt["precision"])
        self.assertIsNone(gt["recall"])
        self.assertIsNone(gt["f1_score"])
        self.assertEqual(metrics["prototype_measured_or_heuristic"]["matched_urls_total"], 10000)
        self.assertEqual(metrics["prototype_measured_or_heuristic"]["missed_urls_total"], 10000)


if __name__ == "__main__":
    unittest.main()
