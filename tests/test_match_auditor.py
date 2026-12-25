"""Unit tests for Phase 5: src/match_auditor.py."""

import unittest

import pandas as pd

from src.match_auditor import (
    REQUIRED_SCORED_MATCHES_COLUMNS,
    TargetMatcher,
    audit_matches,
)
from src.relevance_scorer import HybridRelevanceScorer


class TestMatchAuditor(unittest.TestCase):
    def test_exact_domain_section_matching(self):
        matcher = TargetMatcher([
            "realtor.com",
            "realtor.com/rentals",
            "realtor.com/rentals/austin",
        ])
        self.assertEqual(matcher.match_url("realtor.com/rentals/austin"), ("realtor.com/rentals/austin", "EXACT"))
        self.assertEqual(matcher.match_url("realtor.com/rentals/dallas"), ("realtor.com/rentals", "SECTION"))
        self.assertEqual(matcher.match_url("realtor.com/realestateforsale"), ("realtor.com", "SITE"))

    def test_invalid_path_prefix_boundary_rejected(self):
        matcher = TargetMatcher(["goodhousekeeping.com/home"])
        # Valid child path
        self.assertEqual(
            matcher.match_url("goodhousekeeping.com/home/cleaning/tips"),
            ("goodhousekeeping.com/home", "SECTION"),
        )
        # Invalid sibling prefix sharing characters ("homes" != "home")
        self.assertEqual(
            matcher.match_url("goodhousekeeping.com/homes/design"),
            (None, "UNMATCHED"),
        )
        self.assertEqual(
            matcher.match_url("goodhousekeeping.com/home-design/colors"),
            (None, "UNMATCHED"),
        )

    def test_subdomain_separation(self):
        matcher = TargetMatcher(["yahoo.com", "realestate.usnews.com"])
        # Root yahoo.com must NOT match finance.yahoo.com
        self.assertEqual(matcher.match_url("finance.yahoo.com/news/housing"), (None, "UNMATCHED"))
        # Leading www. normalizes cleanly to match yahoo.com
        self.assertEqual(matcher.match_url("www.yahoo.com/news/a"), ("yahoo.com", "SITE"))
        # Subdomain target must NOT match apex domain
        self.assertEqual(matcher.match_url("usnews.com/news"), (None, "UNMATCHED"))
        self.assertEqual(matcher.match_url("realestate.usnews.com/places"), ("realestate.usnews.com", "SITE"))

    def test_longest_prefix_selection(self):
        matcher = TargetMatcher([
            "homesandgardens.com",
            "homesandgardens.com/decor",
            "homesandgardens.com/decor/bathrooms",
        ])
        self.assertEqual(
            matcher.match_url("homesandgardens.com/decor/bathrooms/blue-tiles"),
            ("homesandgardens.com/decor/bathrooms", "SECTION"),
        )
        self.assertEqual(
            matcher.match_url("homesandgardens.com/decor/kitchens/islands"),
            ("homesandgardens.com/decor", "SECTION"),
        )

    def test_duplicate_and_invalid_targets_handled(self):
        matcher = TargetMatcher([
            "realtor.com",
            "https://www.Realtor.com/",
            "",
            "   ",
            None,  # type: ignore[list-item]
            "zillow.com/homes",
        ])
        self.assertEqual(matcher.unique_target_count, 2)
        self.assertEqual(matcher.duplicate_count, 1)
        self.assertEqual(matcher.invalid_count, 3)

    def test_empty_and_invalid_match_records(self):
        empty_df = pd.DataFrame(columns=["url", "sampled_count"])
        target_df = pd.DataFrame({"target": ["realtor.com"]})
        res = audit_matches(empty_df, target_df)
        self.assertEqual(res["summary"]["total_urls"], 0)
        self.assertListEqual(list(res["scored_matches_csv"].columns), REQUIRED_SCORED_MATCHES_COLUMNS)

        matcher = TargetMatcher(["realtor.com"])
        self.assertEqual(matcher.match_url(""), (None, "UNMATCHED"))
        self.assertEqual(matcher.match_url("   "), (None, "UNMATCHED"))

    def test_false_positive_identification_traffic_scaling_and_narrowing(self):
        match_df = pd.DataFrame([
            {"url": "realtor.com/realestateandhomes-search/austin_tx", "sampled_count": 20},
            {"url": "realtor.com/rentals", "sampled_count": 30},
            {"url": "rightmove.co.uk/property-to-rent/find.html", "sampled_count": 50},
        ])
        target_df = pd.DataFrame({"target": ["realtor.com", "rightmove.co.uk"]})
        scorer = HybridRelevanceScorer(enable_semantic=False)
        res = audit_matches(match_df, target_df, scorer=scorer)

        # Exact required schema
        self.assertListEqual(list(res["scored_matches_csv"].columns), REQUIRED_SCORED_MATCHES_COLUMNS)
        self.assertEqual(len(res["scored_matches_csv"]), 3)

        # Traffic scaled by 10x
        self.assertEqual(res["summary"]["total_sampled_traffic"], 100)
        self.assertEqual(res["summary"]["estimated_full_traffic"], 1000)
        self.assertEqual(res["summary"]["irrelevant_estimated_traffic"], 800)

        # realtor.com mixes relevant + irrelevant -> MUST recommend NARROW, not blind REMOVE!
        ta = res["target_audit_df"].set_index("target")
        self.assertEqual(ta.loc["realtor.com", "audit_action"], "NARROW")
        # rightmove.co.uk is 100% irrelevant -> MUST recommend REMOVE!
        self.assertEqual(ta.loc["rightmove.co.uk", "audit_action"], "REMOVE")

        # Top false positive is highest-traffic irrelevant URL
        self.assertEqual(
            res["top_false_positives"].iloc[0]["url"],
            "rightmove.co.uk/property-to-rent/find.html",
        )


if __name__ == "__main__":
    unittest.main()
