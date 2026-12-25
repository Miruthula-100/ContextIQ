"""Unit tests for Phase 2: src/url_processor.py."""

import unittest

from src.url_processor import extract_url_features, normalize_url, split_host


class TestURLProcessor(unittest.TestCase):
    def test_normalize_handles_scheme_www_trailing_slash(self):
        norm, host, path, special = normalize_url("HTTPS://www.Realtor.com/RealEstateForSale/")
        self.assertEqual(norm, "realtor.com/realestateforsale")
        self.assertEqual(host, "realtor.com")
        self.assertEqual(path, "/realestateforsale")
        self.assertFalse(special)

    def test_subdomains_kept_distinct(self):
        f1 = extract_url_features("yahoo.com/finance/real-estate")
        f2 = extract_url_features("finance.yahoo.com/news/housing-123456.html")
        f3 = extract_url_features("ca.finance.yahoo.com/quote/abc")
        self.assertEqual(f1.host, "yahoo.com")
        self.assertEqual(f1.subdomain, "")
        self.assertEqual(f2.host, "finance.yahoo.com")
        self.assertEqual(f2.subdomain, "finance")
        self.assertEqual(f2.root_domain, "yahoo.com")
        self.assertEqual(f3.subdomain, "ca.finance")
        self.assertEqual(f3.root_domain, "yahoo.com")

    def test_multipart_tld_splitting(self):
        self.assertEqual(split_host("rightmove.co.uk"), ("", "rightmove.co.uk", "co.uk"))
        self.assertEqual(split_host("www.homebeautiful.com.au".replace("www.", "")), ("", "homebeautiful.com.au", "com.au"))
        self.assertEqual(split_host("realestate.usnews.com"), ("realestate", "usnews.com", "com"))

        uk = extract_url_features("rightmove.co.uk/property-to-rent/find.html")
        self.assertTrue(uk.is_non_us_tld)
        self.assertEqual(uk.file_extension, "html")

    def test_compound_real_estate_token_expansion(self):
        f = extract_url_features("realtor.com/realestateandhomes-search/austin_tx")
        self.assertIn("real", f.meaningful_tokens)
        self.assertIn("estate", f.meaningful_tokens)
        self.assertIn("homes", f.meaningful_tokens)
        self.assertIn("austin", f.meaningful_tokens)
        self.assertIn("tx", f.meaningful_tokens)
        self.assertFalse(f.is_opaque)

    def test_edge_cases_commas_trailing_bracket_balanced_parens_unicode(self):
        f_bracket = extract_url_features("game8.co/games/pokemon-tcg-pocket/archives/477754]")
        self.assertTrue(f_bracket.normalized_url.endswith("477754"))
        self.assertTrue(f_bracket.has_special_chars)
        self.assertFalse(f_bracket.is_opaque)  # slug clearly says pokemon-tcg-pocket games

        f_parens = extract_url_features("grounded.fandom.com/wiki/armor_(grounded)")
        self.assertTrue(f_parens.normalized_url.endswith("_(grounded)"))

        f_unicode = extract_url_features("lotr.fandom.com/wiki/ar-pharazôn")
        self.assertTrue(f_unicode.has_non_ascii)

        f_comma = extract_url_features("realtor.com/realestateandhomes-search/florida/type-condo,townhome")
        self.assertTrue(f_comma.has_special_chars)
        self.assertIn("condo", f_comma.meaningful_tokens)
        self.assertIn("townhome", f_comma.meaningful_tokens)

        f_pct = extract_url_features("example.com/floor%20plans/new-homes")
        self.assertEqual(f_pct.normalized_url, "example.com/floor plans/new-homes")
        self.assertIn("floor", f_pct.meaningful_tokens)

    def test_opaque_detection_and_dates_and_hex(self):
        f_vid = extract_url_features("atlas.taboolanews.com/video-page/2220350646723528326")
        self.assertTrue(f_vid.is_opaque)
        self.assertIn("opaque_video_or_summary_id", f_vid.opaque_reasons)
        self.assertTrue(f_vid.has_numeric_id)

        f_root = extract_url_features("zillow.com")
        self.assertTrue(f_root.is_root_only)
        self.assertTrue(f_root.is_opaque)

        f_date = extract_url_features("nypost.com/2026/11/09/real-estate/inside-jensen-huangs-38m-san-francisco-mansion")
        self.assertTrue(f_date.has_date)
        self.assertEqual(f_date.date_str, "2026/11/09")
        self.assertFalse(f_date.is_opaque)

        f_hex = extract_url_features("apnews.com/article/north-korea-missile-bdc130f08bed4fd569bdd041ce2c67aa")
        self.assertTrue(f_hex.has_hex_id)


if __name__ == "__main__":
    unittest.main()
