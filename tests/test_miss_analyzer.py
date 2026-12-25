"""Unit tests for Phase 6: src/miss_analyzer.py."""

import unittest

import pandas as pd

from src.miss_analyzer import (
    REQUIRED_SCORED_MISSES_COLUMNS,
    analyze_misses,
)
from src.relevance_scorer import HybridRelevanceScorer


class TestMissAnalyzer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scorer = HybridRelevanceScorer(enable_semantic=False)

    def test_empty_miss_log_handled(self):
        empty_df = pd.DataFrame(columns=["url", "sampled_count"])
        target_df = pd.DataFrame({"target": ["realtor.com"]})
        res = analyze_misses(empty_df, target_df, scorer=self.scorer)
        self.assertEqual(res["summary"]["total_urls"], 0)
        self.assertEqual(res["summary"]["total_opportunities"], 0)
        self.assertListEqual(list(res["scored_misses_csv"].columns), REQUIRED_SCORED_MISSES_COLUMNS)

    def test_domain_grouping_requires_multiple_and_broad_relevance(self):
        # 3 strong relevant pages on a dedicated builder domain -> SITE
        miss_df = pd.DataFrame([
            {"url": "myhomebuilder.com/new-construction-single-family-homes", "sampled_count": 15},
            {"url": "myhomebuilder.com/floor-plans/3-bedroom-townhome", "sampled_count": 20},
            {"url": "myhomebuilder.com/mortgage-down-payment-guide", "sampled_count": 12},
            # Isolated single page on another domain -> MUST stay PAGE, NOT SITE!
            {"url": "isolatedsite.com/kitchen-remodel-floor-plans", "sampled_count": 10},
            # Irrelevant page -> MUST be rejected!
            {"url": "allrecipes.com/recipe/1234/chicken-pasta-dinner", "sampled_count": 25},
        ])
        target_df = pd.DataFrame({"target": ["realtor.com"]})
        res = analyze_misses(miss_df, target_df, scorer=self.scorer)
        opps = res["opportunities_df"].set_index("proposed_target")

        self.assertIn("myhomebuilder.com", opps.index)
        self.assertEqual(opps.loc["myhomebuilder.com", "proposed_level"], "SITE")
        self.assertEqual(opps.loc["myhomebuilder.com", "url_count"], 3)
        self.assertEqual(opps.loc["myhomebuilder.com", "sampled_count"], 47)
        self.assertEqual(opps.loc["myhomebuilder.com", "estimated_traffic"], 470)

        self.assertIn("isolatedsite.com/kitchen-remodel-floor-plans", opps.index)
        self.assertEqual(opps.loc["isolatedsite.com/kitchen-remodel-floor-plans", "proposed_level"], "PAGE")
        self.assertNotIn("isolatedsite.com", opps.index)

        # Irrelevant recipe excluded
        self.assertFalse(any("allrecipes" in t for t in opps.index))

    def test_section_grouping_and_existing_target_exclusion(self):
        miss_df = pd.DataFrame([
            # Two relevant URLs in same section -> SECTION recommendation!
            {"url": "metrofinance.com/mortgages/first-time-homebuyer-guide", "sampled_count": 14},
            {"url": "metrofinance.com/mortgages/closing-costs-down-payment", "sampled_count": 16},
            # Unrelated URL on same domain -> prevents whole-SITE promotion!
            {"url": "metrofinance.com/sports/nfl-playoffs-draft", "sampled_count": 10},
            {"url": "metrofinance.com/weather/hurricane-forecast", "sampled_count": 10},
            # Already matched by existing target list -> MUST NOT be recommended!
            {"url": "alreadycovered.com/real-estate/new-construction-homes", "sampled_count": 20},
        ])
        target_df = pd.DataFrame({"target": ["alreadycovered.com/real-estate"]})
        res = analyze_misses(miss_df, target_df, scorer=self.scorer)
        opps = res["opportunities_df"].set_index("proposed_target")

        self.assertIn("metrofinance.com/mortgages", opps.index)
        self.assertEqual(opps.loc["metrofinance.com/mortgages", "proposed_level"], "SECTION")
        self.assertEqual(opps.loc["metrofinance.com/mortgages", "estimated_traffic"], 300)
        self.assertNotIn("metrofinance.com", opps.index)
        self.assertFalse(any("alreadycovered.com" in t for t in opps.index))

    def test_no_duplicate_proposed_targets_and_exact_schema(self):
        miss_df = pd.DataFrame([
            {"url": "yellowbrickhome.com/red-house-living-room-bookcase-built-in", "sampled_count": 10},
            {"url": "financialsamurai.com/pay-off-mortgage-before-retirement", "sampled_count": 12},
        ])
        target_df = pd.DataFrame({"target": ["realtor.com"]})
        res = analyze_misses(miss_df, target_df, scorer=self.scorer)

        self.assertListEqual(list(res["scored_misses_csv"].columns), REQUIRED_SCORED_MISSES_COLUMNS)
        self.assertEqual(len(res["scored_misses_csv"]), 2)
        opps = res["opportunities_df"]
        self.assertEqual(opps["proposed_target"].nunique(), len(opps))

    def test_path_boundary_check_does_not_falsely_exclude_sibling_section(self):
        miss_df = pd.DataFrame([
            {"url": "goodsite.com/homes/new-construction-floor-plans", "sampled_count": 11},
        ])
        # Existing target is /home — must NOT block /homes!
        target_df = pd.DataFrame({"target": ["goodsite.com/home"]})
        res = analyze_misses(miss_df, target_df, scorer=self.scorer)
        self.assertEqual(res["summary"]["already_targeted_urls"], 0)
        self.assertIn("goodsite.com/homes/new-construction-floor-plans", res["opportunities_df"]["proposed_target"].values)


if __name__ == "__main__":
    unittest.main()
