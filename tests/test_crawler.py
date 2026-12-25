"""Unit tests for Phase 4: src/crawler.py (mocked HTTP, no internet required)."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock
from urllib import robotparser

import pandas as pd
import requests

from src.crawler import (
    CrawlCandidate,
    SelectiveCrawler,
    extract_main_content,
    select_crawl_candidates,
    summarize_crawl_results,
)
from src.relevance_scorer import HybridRelevanceScorer


def _fake_response(status_code: int, text: str = "", content_type: str = "text/html") -> requests.Response:
    resp = requests.Response()
    resp.status_code = status_code
    resp._content = text.encode("utf-8")
    resp.headers["Content-Type"] = content_type
    return resp


class TestCrawler(unittest.TestCase):
    def setUp(self):
        self.scorer = HybridRelevanceScorer(enable_semantic=False)

    def test_candidate_selection_prioritizes_opaque_and_borderline(self):
        matches = pd.DataFrame([
            {"url": "realtor.com/realestateandhomes-search/austin_tx/type-single-family-home", "sampled_count": 50, "score": 93.0, "confidence": "HIGH", "band": "Relevant"},
            {"url": "nypost.com/2026/11/09/real-estate/weird-story", "sampled_count": 40, "score": 48.0, "confidence": "LOW", "band": "Review"},
        ])
        misses = pd.DataFrame([
            {"url": "atlas.taboolanews.com/video-page/2220350646723528326", "sampled_count": 21, "score": 43.0, "confidence": "LOW", "band": "Review"},
            {"url": "espn.com/nfl/story/12345/cowboys-playoffs-draft", "sampled_count": 15, "score": 10.0, "confidence": "HIGH", "band": "Irrelevant"},
        ])
        cands = select_crawl_candidates(matches, misses, max_urls=10)
        urls = [c.url for c in cands]
        self.assertIn("atlas.taboolanews.com/video-page/2220350646723528326", urls)
        self.assertIn("nypost.com/2026/11/09/real-estate/weird-story", urls)
        # Clear HIGH-confidence URLs must NOT waste crawl budget
        self.assertNotIn("realtor.com/realestateandhomes-search/austin_tx/type-single-family-home", urls)
        self.assertNotIn("espn.com/nfl/story/12345/cowboys-playoffs-draft", urls)

    def test_extract_main_content_strips_boilerplate(self):
        html = """
        <html><head><title>New Construction Floor Plans Guide</title>
        <meta name="description" content="Best townhomes and single family homes for buyers."></head>
        <body><nav>Home | Menu | Privacy Policy</nav>
        <script>console.log('tracking')</script>
        <article><h1>Modern Kitchen Remodel & Floor Plans</h1>
        <p>First-time homebuyers comparing new construction townhomes love open-concept kitchens and energy-efficient layouts.</p>
        </article><footer>Copyright 2026 Example</footer></body></html>
        """
        title, meta, body = extract_main_content(html)
        self.assertIn("New Construction Floor Plans", title)
        self.assertNotIn("tracking", body)
        self.assertNotIn("Privacy Policy", body)
        self.assertNotIn("Copyright 2026", body)
        self.assertIn("open-concept kitchens", body)

    def test_crawl_success_rescoring_and_caching(self):
        good_html = (
            "<html><head><title>New Construction Homes & Mortgage Guide</title></head><body><article>"
            "<p>" + (
                "First-time homebuyers exploring new construction single-family homes and townhomes "
                "need clear floor plans, mortgage rates, down payment guidance, and kitchen remodel ideas. "
            ) * 3 + "</p></article></body></html>"
        )
        mock_get = MagicMock(return_value=_fake_response(200, good_html))
        allow_all = robotparser.RobotFileParser()
        allow_all.allow_all = True

        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / "cache.json"
            log_file = Path(tmp) / "crawl_log.csv"
            crawler = SelectiveCrawler(
                scorer=self.scorer,
                cache_path=cache_file,
                rate_limit_seconds=0.0,
                http_get=mock_get,
                robots_fetcher=lambda host: allow_all,
                sleep_fn=lambda _: None,
            )
            cand = CrawlCandidate(
                url="example.com/item/123456",
                normalized_url="example.com/item/123456",
                host="example.com",
                dataset_source="miss_log",
                url_score=43.0,
                confidence="LOW",
                sampled_count=20,
                is_opaque=True,
                priority_score=80.0,
                crawl_reason="Opaque URL",
            )
            df1 = crawler.crawl_batch([cand], save_log_path=log_file)
            self.assertEqual(df1.loc[0, "crawl_status"], "SUCCESS")
            self.assertEqual(df1.loc[0, "scored_from"], "crawl")
            self.assertGreater(df1.loc[0, "final_score"], 60.0)
            self.assertIsNotNone(df1.loc[0, "content_score"])
            self.assertGreater(df1.loc[0, "score_difference"], 0.0)
            self.assertFalse(bool(df1.loc[0, "from_cache"]))

            # Second run must use disk cache and NOT call http_get again
            df2 = crawler.crawl_batch([cand], save_log_path=log_file)
            self.assertTrue(bool(df2.loc[0, "from_cache"]))
            self.assertEqual(mock_get.call_count, 1)

    def test_robots_deadlink_paywall_js_only_statuses(self):
        disallow_all = robotparser.RobotFileParser()
        disallow_all.parse(["User-agent: *", "Disallow: /"])
        allow_all = robotparser.RobotFileParser()
        allow_all.allow_all = True

        def fake_robots(host):
            return disallow_all if host == "blocked-robots.com" else allow_all

        def fake_get(url, **kwargs):
            if "404" in url:
                return _fake_response(404, "Not found")
            if "paywall" in url:
                return _fake_response(200, "<html><body><p>Subscribe to continue reading this article.</p></body></html>")
            if "spa" in url:
                return _fake_response(200, '<html><body><div id="root"></div><script src="app.js"></script></body></html>')
            raise requests.exceptions.ConnectionError("offline")

        with tempfile.TemporaryDirectory() as tmp:
            crawler = SelectiveCrawler(
                scorer=self.scorer,
                cache_path=Path(tmp) / "c.json",
                rate_limit_seconds=0.0,
                max_retries=0,
                http_get=fake_get,
                robots_fetcher=fake_robots,
                sleep_fn=lambda _: None,
            )
            cands = [
                CrawlCandidate("blocked-robots.com/a", "blocked-robots.com/a", "blocked-robots.com", "miss_log", 43, "LOW", 10, True, 50, "test"),
                CrawlCandidate("dead.com/404", "dead.com/404", "dead.com", "miss_log", 43, "LOW", 10, True, 50, "test"),
                CrawlCandidate("news.com/paywall", "news.com/paywall", "news.com", "miss_log", 43, "LOW", 10, True, 50, "test"),
                CrawlCandidate("app.com/spa", "app.com/spa", "app.com", "miss_log", 43, "LOW", 10, True, 50, "test"),
                CrawlCandidate("offline.com/x", "offline.com/x", "offline.com", "miss_log", 43, "LOW", 10, True, 50, "test"),
            ]
            df = crawler.crawl_batch(cands, save_log_path=None)
            statuses = dict(zip(df["host"], df["crawl_status"]))
            self.assertEqual(statuses["blocked-robots.com"], "SKIPPED_ROBOTS")
            self.assertEqual(statuses["dead.com"], "DEAD_LINK")
            self.assertEqual(statuses["news.com"], "BLOCKED_OR_PAYWALL")
            self.assertEqual(statuses["app.com"], "JS_ONLY_PAGE")
            self.assertEqual(statuses["offline.com"], "NETWORK_ERROR")
            self.assertTrue((df["scored_from"] == "crawl_failed").all())
            summary = summarize_crawl_results(df)
            self.assertEqual(summary["total_attempted"], 5)
            self.assertEqual(summary["content_extracted"], 0)

    def test_rate_limiting_timeout_http_error_and_comparison_pipeline(self):
        from src.crawler import build_content_score_comparison, build_crawl_execution_summary
        from main import run_pipeline

        slept = []
        allow_all = robotparser.RobotFileParser()
        allow_all.allow_all = True

        def fake_get(url, **kwargs):
            if "timeout.com" in url:
                raise requests.exceptions.Timeout("read timed out")
            if "err500.com" in url:
                return _fake_response(500, "Server Error")
            html = (
                "<html><head><title>New Construction Single Family Floor Plans</title></head>"
                "<body><article><h1>Modern Townhomes and Mortgages</h1>"
                "<p>" + ("Buyers comparing new construction homes, floor plans, down payment options, and kitchen remodels. " * 4)
                + "</p></article></body></html>"
            )
            return _fake_response(200, html)

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            out_dir = Path(tmp) / "outputs"
            data_dir.mkdir()
            pd.DataFrame([
                {"url": "realtor.com/realestateandhomes-search/austin_tx", "sampled_count": 20},
                {"url": "remax.ca/ab/calgary-real-estate", "sampled_count": 15},
            ]).to_csv(data_dir / "match_log.csv", index=False)
            pd.DataFrame([
                {"url": "goodopaque.com/item/123456", "sampled_count": 25},
                {"url": "timeout.com/item/999999", "sampled_count": 18},
                {"url": "err500.com/item/888888", "sampled_count": 16},
            ]).to_csv(data_dir / "miss_log.csv", index=False)
            pd.DataFrame([{"target": "realtor.com"}, {"target": "remax.ca"}]).to_csv(data_dir / "target_list.csv", index=False)

            crawler = SelectiveCrawler(
                scorer=self.scorer,
                cache_path=Path(tmp) / "c.json",
                rate_limit_seconds=1.0,
                max_retries=1,
                http_get=fake_get,
                robots_fetcher=lambda h: allow_all,
                sleep_fn=lambda sec: slept.append(sec),
            )
            info = run_pipeline(
                mode="full",
                data_dir=data_dir,
                output_dir=out_dir,
                enable_crawl=True,
                max_crawl_urls=10,
                crawler_instance=crawler,
            )
            self.assertTrue(info["crawl_enabled"])
            self.assertGreaterEqual(info["crawl_attempts_recorded"], 3)
            self.assertEqual(info["crawl_successful_extractions"], 1)
            self.assertTrue(len(slept) >= 1, "Retry/rate-limit sleep should have fired")

            # Verify required comparison & summary files exist and failed crawls excluded from comparison!
            comp_df = pd.read_csv(out_dir / "content_score_comparison.csv")
            self.assertListEqual(
                list(comp_df.columns),
                ["url", "url_only_score", "content_score", "final_score", "score_difference", "classification_changed"],
            )
            self.assertEqual(len(comp_df), 1)
            self.assertEqual(comp_df.iloc[0]["url"], "goodopaque.com/item/123456")

            # Verify failed crawls retained URL-only score and scored_from='crawl_failed'
            sms = pd.read_csv(out_dir / "scored_misses.csv").set_index("url")
            self.assertEqual(sms.loc["goodopaque.com/item/123456", "scored_from"], "crawl")
            self.assertEqual(sms.loc["timeout.com/item/999999", "scored_from"], "crawl_failed")
            self.assertEqual(sms.loc["err500.com/item/888888", "scored_from"], "crawl_failed")
            self.assertTrue((out_dir / "crawl_execution_summary.json").exists())
            self.assertTrue((out_dir / "content_score_comparison.json").exists())


if __name__ == "__main__":
    unittest.main()
