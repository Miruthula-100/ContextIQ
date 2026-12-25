"""Unit tests for Phase 3: src/relevance_scorer.py."""

import unittest

from src.relevance_scorer import HybridRelevanceScorer


class TestRelevanceScorer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scorer = HybridRelevanceScorer(enable_semantic=False)

    def test_high_intent_us_homebuilder_urls_are_relevant(self):
        urls = [
            "realtor.com/realestateandhomes-search/austin_tx",
            "realtor.com/realestateandhomes-search/florida/type-condo,townhome",
            "builderhouseplans.com/new-construction-single-family-floor-plans",
            "financialsamurai.com/pay-off-mortgage-before-retirement",
            "realtor.com/realestateforsale",
        ]
        for u in urls:
            res = self.scorer.score_url(u)
            self.assertGreaterEqual(res.score, 60.0, f"Expected Relevant for {u}, got {res.score} ({res.reason})")
            self.assertEqual(res.band, "Relevant")
            self.assertEqual(res.scored_from, "url")

        # Supporting design trend article should score Review/Relevant (never Irrelevant)
        kitchen = self.scorer.score_url("thespruce.com/2027-outdated-kitchen-trends-12247854")
        self.assertGreaterEqual(kitchen.score, 50.0)
        self.assertIn(kitchen.band, ("Review", "Relevant"))

    def test_keyword_traps_and_negatives_caught(self):
        traps = [
            "goodhousekeeping.com/home/craft-ideas/a74471010/napkin-folding-ideas",
            "countryliving.com/home-design/decorating-ideas/g316/decorate-mini-christmas-trees",
            "nypost.com/2026/11/09/real-estate/inside-jensen-huangs-38m-san-francisco-mansion",
            "rightmove.co.uk/property-to-rent/find.html",
            "realtor.com/rentals",
            "realtor.com/international/costa-rica",
            "inquirer.com/real-estate/commercial/industrial-warehouse-lease",
            "allrecipes.com/recipe/35151/traditional-filipino-lumpia",
            "yahoo.com/sports/nfl/articles/cowboys-linked-explosive-george-pickens-165945322.html",
        ]
        for u in traps:
            res = self.scorer.score_url(u)
            self.assertLess(res.score, 45.0, f"Expected trap suppressed for {u}, got {res.score} ({res.reason})")
            self.assertNotEqual(res.band, "Relevant")

    def test_opaque_url_gets_low_confidence_review(self):
        res = self.scorer.score_url("atlas.taboolanews.com/video-page/2220350646723528326")
        self.assertEqual(res.confidence, "LOW")
        self.assertTrue("Opaque" in res.reason or "opaque" in res.reason.lower())

    def test_content_rescoring_updates_scored_from_and_score(self):
        url = "example-news.com/story/123456"
        url_res = self.scorer.score_url(url)
        content_res = self.scorer.score_content(
            url,
            title="New Construction Townhomes and Floor Plans for First-Time Homebuyers",
            body_text="US homebuilders report strong mortgage demand for single-family homes and kitchens.",
        )
        self.assertEqual(content_res.scored_from, "crawl")
        self.assertGreater(content_res.score, url_res.score)
        self.assertEqual(content_res.band, "Relevant")

    def test_word_boundary_prevents_rent_substring_bug(self):
        res = self.scorer.score_url("example.com/different-parent-bedroom-paint-colors")
        self.assertNotIn("rent", res.matched_negative)
        self.assertNotIn("rentals", res.matched_negative)


if __name__ == "__main__":
    unittest.main()
