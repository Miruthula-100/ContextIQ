"""Unit tests for Phase 1: src/data_loader.py (stdlib unittest)."""

import tempfile
import unittest
from pathlib import Path

from src.data_loader import (
    load_all_datasets,
    load_log_csv,
    load_target_list_csv,
)


class TestDataLoader(unittest.TestCase):
    def test_real_datasets_load_cleanly(self):
        bundle = load_all_datasets()
        self.assertEqual(len(bundle["match_df"]), 10000)
        self.assertEqual(len(bundle["miss_df"]), 10000)
        self.assertEqual(len(bundle["target_df"]), 1000)
        self.assertEqual(bundle["cross_checks"]["total_log_urls"], 20000)
        self.assertEqual(bundle["cross_checks"]["exact_match_miss_overlap"], 0)
        self.assertListEqual(list(bundle["match_df"].columns), ["url", "sampled_count"])
        self.assertListEqual(list(bundle["miss_df"].columns), ["url", "sampled_count"])
        self.assertListEqual(list(bundle["target_df"].columns), ["target"])

    def test_missing_column_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_csv = Path(tmp) / "bad.csv"
            bad_csv.write_text("link,count\nexample.com,5\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_log_csv(bad_csv, "bad.csv")

    def test_missing_and_duplicate_values_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_csv = Path(tmp) / "log.csv"
            log_csv.write_text(
                "url,sampled_count\n"
                "example.com/a,10\n"
                "example.com/a,10\n"
                "EXAMPLE.COM/A,12\n"
                ",5\n"
                "example.com/b,not_a_number\n"
                "example.com/c,0\n",
                encoding="utf-8",
            )
            df, report = load_log_csv(log_csv, "log.csv")
            self.assertEqual(len(df), 4)
            self.assertEqual(report.exact_duplicates, 1)
            self.assertEqual(report.case_insensitive_duplicates, 2)
            self.assertEqual(report.non_positive_counts, 1)
            self.assertTrue(len(report.warnings) >= 3)

    def test_target_list_handles_duplicates_and_blanks(self):
        with tempfile.TemporaryDirectory() as tmp:
            t_csv = Path(tmp) / "targets.csv"
            t_csv.write_text(
                'target\nrealtor.com\n"   "\nNA\nrealtor.com\nZillow.com/homes\n',
                encoding="utf-8",
            )
            df, report = load_target_list_csv(t_csv)
            self.assertEqual(len(df), 3)
            self.assertEqual(report.exact_duplicates, 1)
            self.assertEqual(report.missing_values["target"], 1)
            self.assertEqual(report.empty_strings, 2)  # NaN + quoted whitespace


if __name__ == "__main__":
    unittest.main()
