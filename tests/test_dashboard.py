"""Unit tests for Phase 10: dashboard/data_utils.py & submission files."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from dashboard.data_utils import (
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUT_DIR,
    compute_overview_metrics,
    filter_recommendations,
    filter_scored_urls,
    load_dashboard_data,
)


class TestDashboard(unittest.TestCase):
    def test_project_paths_and_real_outputs_load(self):
        self.assertTrue(DEFAULT_DATA_DIR.exists())
        self.assertTrue(DEFAULT_OUTPUT_DIR.exists())

        data = load_dashboard_data(DEFAULT_OUTPUT_DIR, DEFAULT_DATA_DIR)
        self.assertTrue(data.is_core_ready, f"Errors: {data.errors}")
        self.assertEqual(len(data.scored_matches), 10000)
        self.assertEqual(len(data.scored_misses), 10000)
        self.assertEqual(len(data.recommendations), 30)
        self.assertEqual(len(data.pending_review), 80)
        self.assertEqual(data.crawl_summary.get("successful_extractions"), 40)
        self.assertEqual(len(data.content_comparison_df), 40)
        self.assertEqual(data.content_comparison_summary.get("compared_urls_count"), 40)
        self.assertNotEqual(data.last_run_timestamp, "Unavailable")

        metrics = compute_overview_metrics(data)
        self.assertEqual(metrics["matched_urls"], 10000)
        self.assertEqual(metrics["missed_urls"], 10000)
        self.assertEqual(metrics["matched_est_full"], metrics["matched_sampled"] * 10)
        self.assertEqual(metrics["actionable_recs"], 30)
        self.assertEqual(metrics["pending_reviews"], 80)

    def test_missing_output_handling(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = load_dashboard_data(Path(tmp) / "empty_out", Path(tmp) / "empty_data")
            self.assertFalse(data.is_core_ready)
            self.assertTrue(len(data.errors) >= 2)
            m = compute_overview_metrics(data)
            self.assertEqual(m["matched_urls"], 0)
            self.assertEqual(m["targeting_coverage_pct"], 0.0)

    def test_empty_datasets_and_filters(self):
        empty = pd.DataFrame(columns=["url", "score", "band", "scored_from"])
        self.assertTrue(filter_scored_urls(empty, query="realtor").empty)
        empty_rec = pd.DataFrame(columns=["target", "action", "level", "reason"])
        self.assertTrue(filter_recommendations(empty_rec, actions=["add"]).empty)

        sample = pd.DataFrame([
            {"url": "realtor.com/a", "score": 80, "band": "Relevant", "scored_from": "url"},
            {"url": "espn.com/b", "score": 15, "band": "Irrelevant", "scored_from": "crawl"},
        ])
        f = filter_scored_urls(sample, score_range=(50.0, 100.0), bands=["Relevant"], query="realtor")
        self.assertEqual(len(f), 1)
        self.assertEqual(f.iloc[0]["url"], "realtor.com/a")

        rec_sample = pd.DataFrame([
            {"target": "realtor.com", "action": "remove", "level": "site", "reason": "narrow parent"},
            {"target": "elledecor.com/design-decorate", "action": "add", "level": "section", "reason": "missed opp"},
        ])
        rf = filter_recommendations(rec_sample, actions=["add"], levels=["section"], query="elledecor")
        self.assertEqual(len(rf), 1)
        self.assertEqual(rf.iloc[0]["target"], "elledecor.com/design-decorate")


if __name__ == "__main__":
    unittest.main()
