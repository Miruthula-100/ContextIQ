"""Unit tests for Phase 7: src/recommendation_engine.py."""

import unittest

import pandas as pd

from src.recommendation_engine import (
    REQUIRED_RECOMMENDATION_COLUMNS,
    generate_recommendations,
)


def _empty_target_audit():
    return pd.DataFrame(columns=[
        "target", "level", "url_count", "sampled_count", "avg_score",
        "relevant_count", "irrelevant_count", "irrelevant_sampled",
        "irrelevant_share", "audit_action", "reason",
    ])


def _empty_missed_opps():
    return pd.DataFrame(columns=[
        "proposed_target", "proposed_level", "opportunity_tier",
        "confidence", "score", "max_score", "url_count", "sampled_count", "reason",
    ])


class TestRecommendationEngine(unittest.TestCase):
    def test_empty_inputs_return_exact_schema(self):
        res = generate_recommendations(
            _empty_target_audit(),
            _empty_missed_opps(),
            pd.DataFrame(columns=["url", "score", "scored_from", "reason", "matched_target"]),
            pd.DataFrame(columns=["url", "sampled_count"]),
            pd.DataFrame(columns=["target"]),
        )
        self.assertListEqual(list(res["recommendations_df"].columns), REQUIRED_RECOMMENDATION_COLUMNS)
        self.assertEqual(len(res["recommendations_df"]), 0)
        self.assertEqual(len(res["pending_review_df"]), 0)

    def test_pure_remove_requires_multiple_urls(self):
        ta = pd.DataFrame([
            {
                "target": "remax.ca", "level": "SITE", "url_count": 10, "sampled_count": 200,
                "avg_score": 14.0, "relevant_count": 0, "irrelevant_count": 10,
                "irrelevant_sampled": 200, "irrelevant_share": 1.0, "audit_action": "REMOVE",
                "reason": "Canadian site.",
            },
            {
                "target": "singlebad.com/article-1", "level": "PAGE", "url_count": 1, "sampled_count": 20,
                "avg_score": 15.0, "relevant_count": 0, "irrelevant_count": 1,
                "irrelevant_sampled": 20, "irrelevant_share": 1.0, "audit_action": "REMOVE",
                "reason": "Single URL.",
            },
        ])
        res = generate_recommendations(ta, _empty_missed_opps(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame({"target": ["remax.ca", "singlebad.com/article-1"]}))
        recs = res["recommendations_df"]
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs.iloc[0]["target"], "remax.ca")
        self.assertEqual(recs.iloc[0]["action"], "remove")
        self.assertEqual(recs.iloc[0]["level"], "site")
        # Single-URL removal routed cleanly to pending human review
        self.assertEqual(len(res["pending_review_df"]), 1)
        self.assertEqual(res["pending_review_df"].iloc[0]["target"], "singlebad.com/article-1")
        self.assertEqual(res["summary"]["remove_pure_wasted_est"], 2000)

    def test_narrowing_emits_paired_remove_and_add(self):
        ta = pd.DataFrame([{
            "target": "realtor.com", "level": "SITE", "url_count": 5, "sampled_count": 150,
            "avg_score": 55.0, "relevant_count": 3, "irrelevant_count": 2,
            "irrelevant_sampled": 50, "irrelevant_share": 0.4, "audit_action": "NARROW",
            "reason": "Mixed listings & rentals.",
        }])
        sm = pd.DataFrame([
            {"url": "realtor.com/realestateandhomes-search/austin_tx", "score": 72.0, "scored_from": "url", "reason": "ok", "matched_target": "realtor.com"},
            {"url": "realtor.com/realestateandhomes-search/dallas_tx", "score": 71.0, "scored_from": "url", "reason": "ok", "matched_target": "realtor.com"},
            {"url": "realtor.com/realestateandhomes-search/denver_co", "score": 70.0, "scored_from": "url", "reason": "ok", "matched_target": "realtor.com"},
            {"url": "realtor.com/rentals/austin", "score": 8.0, "scored_from": "url", "reason": "bad", "matched_target": "realtor.com"},
            {"url": "realtor.com/apartments/nyc", "score": 10.0, "scored_from": "url", "reason": "bad", "matched_target": "realtor.com"},
        ])
        ml = pd.DataFrame([
            {"url": "realtor.com/realestateandhomes-search/austin_tx", "sampled_count": 30},
            {"url": "realtor.com/realestateandhomes-search/dallas_tx", "sampled_count": 40},
            {"url": "realtor.com/realestateandhomes-search/denver_co", "sampled_count": 30},
            {"url": "realtor.com/rentals/austin", "sampled_count": 25},
            {"url": "realtor.com/apartments/nyc", "sampled_count": 25},
        ])
        res = generate_recommendations(ta, _empty_missed_opps(), sm, ml, pd.DataFrame({"target": ["realtor.com"]}))
        recs = res["recommendations_df"]
        self.assertEqual(len(recs), 2)
        pairs = dict(zip(recs["target"], recs["action"]))
        self.assertEqual(pairs["realtor.com"], "remove")
        self.assertEqual(pairs["realtor.com/realestateandhomes-search"], "add")
        self.assertEqual(res["summary"]["narrow_wasted_est"], 500)
        self.assertEqual(res["summary"]["narrow_retained_est"], 1000)

    def test_existing_target_exclusion_path_boundary_and_review_gating(self):
        mo = pd.DataFrame([
            # Confirmed new page -> ADD
            {
                "proposed_target": "brandnew.com/homes/floor-plans", "proposed_level": "PAGE",
                "opportunity_tier": "CONFIRMED_RELEVANT", "confidence": "HIGH",
                "score": 68.0, "max_score": 68.0, "url_count": 1, "sampled_count": 12, "reason": "Strong.",
            },
            # Sibling path of existing /home (should NOT be blocked by /home!)
            {
                "proposed_target": "homesite.com/homes/kitchen-remodel", "proposed_level": "PAGE",
                "opportunity_tier": "CONFIRMED_RELEVANT", "confidence": "MEDIUM",
                "score": 64.0, "max_score": 64.0, "url_count": 1, "sampled_count": 10, "reason": "Valid sibling.",
            },
            # Already covered by existing /real-estate -> MUST be excluded!
            {
                "proposed_target": "covered.com/real-estate/new-homes", "proposed_level": "PAGE",
                "opportunity_tier": "CONFIRMED_RELEVANT", "confidence": "HIGH",
                "score": 70.0, "max_score": 70.0, "url_count": 1, "sampled_count": 15, "reason": "Already covered.",
            },
            # Unsupported SITE from only 2 URLs -> MUST NOT auto-add as SITE!
            {
                "proposed_target": "smallblog.com", "proposed_level": "SITE",
                "opportunity_tier": "CONFIRMED_RELEVANT", "confidence": "HIGH",
                "score": 65.0, "max_score": 65.0, "url_count": 2, "sampled_count": 20, "reason": "Too few URLs.",
            },
            # LOW-confidence HIGH_POTENTIAL_REVIEW -> held for human review, NOT auto-ADD!
            {
                "proposed_target": "maybe.com/paint-colors", "proposed_level": "PAGE",
                "opportunity_tier": "HIGH_POTENTIAL_REVIEW", "confidence": "LOW",
                "score": 54.0, "max_score": 54.0, "url_count": 1, "sampled_count": 10, "reason": "Borderline.",
            },
            # Duplicate of first confirmed page -> deduplicated!
            {
                "proposed_target": "BRANDNEW.COM/homes/floor-plans/", "proposed_level": "PAGE",
                "opportunity_tier": "CONFIRMED_RELEVANT", "confidence": "HIGH",
                "score": 68.0, "max_score": 68.0, "url_count": 1, "sampled_count": 12, "reason": "Dup.",
            },
        ])
        target_df = pd.DataFrame({"target": ["homesite.com/home", "covered.com/real-estate"]})
        res = generate_recommendations(_empty_target_audit(), mo, pd.DataFrame(), pd.DataFrame(), target_df)
        recs = res["recommendations_df"]
        targets = set(recs["target"].str.lower())
        self.assertEqual(len(recs), 2)
        self.assertSetEqual(targets, {"brandnew.com/homes/floor-plans", "homesite.com/homes/kitchen-remodel"})
        self.assertEqual(res["summary"]["net_new_add_est"], 220)
        pending_targets = set(res["pending_review_df"]["target"])
        self.assertIn("smallblog.com", pending_targets)
        self.assertIn("maybe.com/paint-colors", pending_targets)


if __name__ == "__main__":
    unittest.main()
