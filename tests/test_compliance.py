"""Dedicated assignment compliance tests for ContextIQ final deliverables."""

from pathlib import Path
import unittest

import pandas as pd

from src.match_auditor import (
    REQUIRED_SCORED_MATCHES_COLUMNS,
    TargetMatcher,
    _apply_crawl_overrides,
)
from src.miss_analyzer import REQUIRED_SCORED_MISSES_COLUMNS
from src.recommendation_engine import REQUIRED_RECOMMENDATION_COLUMNS
from src.reporting import validate_required_outputs


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"


class TestAssignmentCompliance(unittest.TestCase):
    def test_original_input_files_intact(self):
        match_df = pd.read_csv(DATA_DIR / "match_log.csv")
        miss_df = pd.read_csv(DATA_DIR / "miss_log.csv")
        target_df = pd.read_csv(DATA_DIR / "target_list.csv")
        self.assertEqual(len(match_df), 10000)
        self.assertEqual(len(miss_df), 10000)
        self.assertEqual(len(target_df), 1000)
        self.assertListEqual(list(match_df.columns), ["url", "sampled_count"])
        self.assertListEqual(list(miss_df.columns), ["url", "sampled_count"])
        self.assertListEqual(list(target_df.columns), ["target"])

    def test_required_csv_schemas_int_scores_and_lowercase_enums(self):
        val = validate_required_outputs(OUTPUT_DIR)
        self.assertEqual(val["scored_matches.csv"]["rows"], 10000)
        self.assertEqual(val["scored_misses.csv"]["rows"], 10000)

        sm = pd.read_csv(OUTPUT_DIR / "scored_matches.csv")
        sms = pd.read_csv(OUTPUT_DIR / "scored_misses.csv")
        recs = pd.read_csv(OUTPUT_DIR / "recommendations.csv")

        # Exact column names and ordering
        self.assertListEqual(list(sm.columns), REQUIRED_SCORED_MATCHES_COLUMNS)
        self.assertListEqual(list(sms.columns), REQUIRED_SCORED_MISSES_COLUMNS)
        self.assertListEqual(list(recs.columns), REQUIRED_RECOMMENDATION_COLUMNS)

        # Integer scores in [0, 100]
        for label, df in (("scored_matches", sm), ("scored_misses", sms), ("recommendations", recs)):
            self.assertTrue(pd.api.types.is_integer_dtype(df["score"]), f"{label} score not int: {df['score'].dtype}")
            self.assertGreaterEqual(int(df["score"].min()), 0)
            self.assertLessEqual(int(df["score"].max()), 100)

        # Valid scored_from values
        valid_src = {"url", "crawl", "crawl_failed"}
        self.assertTrue(set(sm["scored_from"].unique()).issubset(valid_src))
        self.assertTrue(set(sms["scored_from"].unique()).issubset(valid_src))

        # Lowercase action and level enums + integer counts + zero duplicates
        self.assertTrue(set(recs["action"].unique()).issubset({"add", "remove"}))
        self.assertTrue(set(recs["level"].unique()).issubset({"site", "section", "page"}))
        self.assertTrue(pd.api.types.is_integer_dtype(recs["url_count"]))
        self.assertTrue(pd.api.types.is_integer_dtype(recs["sampled_count"]))
        self.assertEqual(recs["target"].str.lower().nunique(), len(recs))

        # Preserve original input URLs byte-for-byte
        ml = pd.read_csv(DATA_DIR / "match_log.csv", dtype={"url": str})
        msl = pd.read_csv(DATA_DIR / "miss_log.csv", dtype={"url": str})
        self.assertTrue((sm["url"] == ml["url"]).all())
        self.assertTrue((sms["url"] == msl["url"]).all())

        # Every remove target must exist in target_list.csv
        tl = pd.read_csv(DATA_DIR / "target_list.csv", dtype={"target": str})
        tset = set(tl["target"].str.strip().str.lower())
        for rem_tgt in recs.loc[recs["action"] == "remove", "target"]:
            self.assertIn(rem_tgt.strip().lower(), tset, f"Remove target missing from target_list.csv: {rem_tgt}")

        # Zero already-covered net-new additions
        matcher = TargetMatcher(tl["target"].tolist())
        net_new = recs[recs["reason"].str.contains(r"\[CONFIRMED-ADD\]", regex=True, na=False)]
        for tgt in net_new["target"]:
            self.assertIsNone(matcher.match_url(tgt)[0], f"Net-new add already covered: {tgt}")

    def test_real_estate_vs_real_estate_agents_boundary_and_score_bounds(self):
        matcher = TargetMatcher(["example.com/real-estate"])
        self.assertEqual(matcher.match_url("example.com/real-estate"), ("example.com/real-estate", "EXACT"))
        self.assertEqual(matcher.match_url("example.com/real-estate/homes"), ("example.com/real-estate", "SECTION"))
        self.assertEqual(matcher.match_url("example.com/real-estate-agents"), (None, "UNMATCHED"))

        # Integer clamping boundary verification for 0 and 100
        raw_bounds = pd.Series([-12.4, 0.0, 59.6, 100.0, 118.9])
        clamped = raw_bounds.round().clip(0, 100).astype("int64").tolist()
        self.assertEqual(clamped, [0, 0, 60, 100, 100])

    def test_url_vs_content_score_delta_calculation(self):
        from src.crawler import summarize_crawl_results
        crawl_df = pd.DataFrame([
            {"crawl_status": "SUCCESS", "content_available": True, "from_cache": False, "url_score": 42.0, "final_score": 78.0},
            {"crawl_status": "SUCCESS", "content_available": True, "from_cache": True, "url_score": 46.0, "final_score": 30.0},
            {"crawl_status": "DEAD_LINK", "content_available": False, "from_cache": False, "url_score": 43.0, "final_score": 43.0},
        ])
        s = summarize_crawl_results(crawl_df)
        self.assertEqual(s["total_attempted"], 3)
        self.assertEqual(s["content_extracted"], 2)
        self.assertEqual(s["from_cache_count"], 1)
        self.assertAlmostEqual(s["avg_score_delta_on_success"], 10.0)

    def test_crawl_overrides_map_crawl_and_crawl_failed_correctly(self):
        scored = pd.DataFrame([
            {"url": "ok.com/story/123", "score": 43.0, "band": "Review", "scored_from": "url", "reason": "url only"},
            {"url": "fail.com/story/456", "score": 43.0, "band": "Review", "scored_from": "url", "reason": "url only"},
            {"url": "untouched.com/page", "score": 72.0, "band": "Relevant", "scored_from": "url", "reason": "url only"},
        ])
        crawl_log = pd.DataFrame([
            {"url": "ok.com/story/123", "crawl_status": "SUCCESS", "content_available": True, "final_score": 78.4, "final_reason": "Crawl: relevant"},
            {"url": "fail.com/story/456", "crawl_status": "DEAD_LINK", "content_available": False, "final_score": 43.0, "final_reason": "url only"},
        ])
        updated = _apply_crawl_overrides(scored, crawl_log).set_index("url")
        self.assertEqual(updated.loc["ok.com/story/123", "scored_from"], "crawl")
        self.assertAlmostEqual(float(updated.loc["ok.com/story/123", "score"]), 78.4)
        self.assertEqual(updated.loc["fail.com/story/456", "scored_from"], "crawl_failed")
        self.assertAlmostEqual(float(updated.loc["fail.com/story/456", "score"]), 43.0)
        self.assertEqual(updated.loc["untouched.com/page", "scored_from"], "url")

    def test_required_deliverables_exist(self):
        required_paths = [
            "main.py",
            "auth.py",
            "requirements.txt",
            "README.md",
            "dashboard/app.py",
            "dashboard/login.py",
            "dashboard/data_utils.py",
            "data/match_log.csv",
            "data/miss_log.csv",
            "data/target_list.csv",
            "outputs/scored_matches.csv",
            "outputs/scored_misses.csv",
            "outputs/recommendations.csv",
            "outputs/final_technical_report.md",
            "outputs/final_technical_report.pdf",
        ]
        for rel in required_paths:
            self.assertTrue((ROOT / rel).exists(), f"Missing deliverable: {rel}")


if __name__ == "__main__":
    unittest.main()
