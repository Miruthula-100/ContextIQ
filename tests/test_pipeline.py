"""Unit tests for Phase 9: main.py & src/reporting.py."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from main import run_pipeline
from src.match_auditor import REQUIRED_SCORED_MATCHES_COLUMNS
from src.miss_analyzer import REQUIRED_SCORED_MISSES_COLUMNS
from src.recommendation_engine import REQUIRED_RECOMMENDATION_COLUMNS
from src.reporting import generate_reports, validate_required_outputs


def _write_sample_inputs(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"url": "realtor.com/realestateandhomes-search/austin_tx", "sampled_count": 30},
        {"url": "realtor.com/realestateandhomes-search/dallas_tx", "sampled_count": 25},
        {"url": "realtor.com/rentals/austin", "sampled_count": 20},
        {"url": "remax.ca/ab/calgary-real-estate", "sampled_count": 15},
        {"url": "remax.ca/bc/vancouver-real-estate", "sampled_count": 15},
    ]).to_csv(data_dir / "match_log.csv", index=False)

    pd.DataFrame([
        {"url": "yellowbrickhome.com/red-house-living-room-bookcase-built-in", "sampled_count": 10},
        {"url": "espn.com/nfl/playoffs-draft", "sampled_count": 20},
        {"url": "allrecipes.com/recipe/1234/chicken-soup", "sampled_count": 18},
    ]).to_csv(data_dir / "miss_log.csv", index=False)

    pd.DataFrame([
        {"target": "realtor.com"},
        {"target": "remax.ca"},
    ]).to_csv(data_dir / "target_list.csv", index=False)


class TestPipelineAndReporting(unittest.TestCase):
    def test_full_pipeline_safe_default_no_crawl_and_report_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            out_dir = Path(tmp) / "outputs"
            _write_sample_inputs(data_dir)

            info = run_pipeline(mode="full", data_dir=data_dir, output_dir=out_dir, enable_crawl=False)
            self.assertFalse(info["crawl_enabled"])
            crawl_stage = [s for s in info["stages"] if s["stage"] == "Selective Webpage Crawling"][0]
            self.assertEqual(crawl_stage["status"], "SKIPPED")

            # Verify core CSV schemas
            val = validate_required_outputs(out_dir)
            self.assertEqual(val["scored_matches.csv"]["rows"], 5)
            self.assertEqual(val["scored_misses.csv"]["rows"], 3)
            self.assertListEqual(val["scored_matches.csv"]["columns"], REQUIRED_SCORED_MATCHES_COLUMNS)
            self.assertListEqual(val["scored_misses.csv"]["columns"], REQUIRED_SCORED_MISSES_COLUMNS)
            self.assertListEqual(val["recommendations.csv"]["columns"], REQUIRED_RECOMMENDATION_COLUMNS)

            # Verify Phase 8 + Phase 9 artifacts & 6 charts
            self.assertTrue((out_dir / "feedback_loop_config.json").exists())
            self.assertTrue((out_dir / "feedback_metrics.json").exists())
            self.assertTrue((out_dir / "feedback_loop_design.md").exists())
            self.assertTrue((out_dir / "analytical_summary.md").exists())
            self.assertTrue((out_dir / "analytical_summary.json").exists())
            charts = list((out_dir / "visualizations").glob("*.png"))
            self.assertEqual(len(charts), 6)

    def test_report_only_mode_runs_without_rescoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            out_dir = Path(tmp) / "outputs"
            _write_sample_inputs(data_dir)
            run_pipeline(mode="full", data_dir=data_dir, output_dir=out_dir, enable_crawl=False)

            # Delete summary & charts, then regenerate in report-only mode
            (out_dir / "analytical_summary.md").unlink()
            rep_info = run_pipeline(mode="report-only", data_dir=data_dir, output_dir=out_dir)
            self.assertEqual(rep_info["mode"], "report-only")
            self.assertTrue((out_dir / "analytical_summary.md").exists())

    def test_score_only_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            out_dir = Path(tmp) / "outputs"
            _write_sample_inputs(data_dir)

            run_pipeline(mode="score-only", data_dir=data_dir, output_dir=out_dir)
            self.assertTrue((out_dir / "scored_matches.csv").exists())
            self.assertTrue((out_dir / "scored_misses.csv").exists())
            self.assertFalse((out_dir / "recommendations.csv").exists())

    def test_missing_or_malformed_input_preserves_previous_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            out_dir = Path(tmp) / "outputs"
            _write_sample_inputs(data_dir)

            # First valid run
            run_pipeline(mode="full", data_dir=data_dir, output_dir=out_dir, enable_crawl=False)
            sentinel_before = (out_dir / "recommendations.csv").read_text(encoding="utf-8")

            # Corrupt match_log.csv schema
            (data_dir / "match_log.csv").write_text("bad_col,other\nfoo,1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                run_pipeline(mode="full", data_dir=data_dir, output_dir=out_dir)

            # Previous verified output MUST remain untouched!
            self.assertEqual((out_dir / "recommendations.csv").read_text(encoding="utf-8"), sentinel_before)

            # Missing file must also fail cleanly without touching previous outputs
            (data_dir / "match_log.csv").unlink()
            with self.assertRaises(FileNotFoundError):
                run_pipeline(mode="full", data_dir=data_dir, output_dir=out_dir)
            self.assertEqual((out_dir / "recommendations.csv").read_text(encoding="utf-8"), sentinel_before)


if __name__ == "__main__":
    unittest.main()
