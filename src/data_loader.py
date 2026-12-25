"""
data_loader.py — Phase 1: Data Ingestion and Validation for ContextIQ.

Loads the three input CSV files safely (without modifying them):
  - match_log.csv  (columns: url, sampled_count)
  - miss_log.csv   (columns: url, sampled_count)
  - target_list.csv (columns: target)

Validates schemas, data types, missing values, duplicates, non-positive
traffic counts, and cross-dataset overlap, returning clean DataFrames
plus a structured validation report dictionary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd


DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

EXPECTED_LOG_COLUMNS = ["url", "sampled_count"]
EXPECTED_TARGET_COLUMNS = ["target"]
SAMPLE_MULTIPLIER = 10  # sampled_count represents a 1-in-10 traffic sample


@dataclass
class DatasetReport:
    """Summary of validation checks for a single CSV dataset."""

    name: str
    path: str
    row_count: int
    columns: List[str]
    missing_values: Dict[str, int]
    empty_strings: int
    exact_duplicates: int
    case_insensitive_duplicates: int
    total_sampled_count: int = 0
    estimated_full_traffic: int = 0
    non_positive_counts: int = 0
    min_sampled_count: int = 0
    max_sampled_count: int = 0
    median_sampled_count: float = 0.0
    warnings: List[str] = field(default_factory=list)


def _validate_columns(df: pd.DataFrame, expected: List[str], name: str) -> None:
    """Raise a clear ValueError if required columns are missing."""
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(
            f"{name} is missing required columns {missing}. "
            f"Found columns: {list(df.columns)}"
        )


def load_log_csv(path: Path | str, name: str) -> Tuple[pd.DataFrame, DatasetReport]:
    """
    Load and validate a traffic log CSV (match_log.csv or miss_log.csv).

    Parameters
    ----------
    path : Path or str
        Path to the CSV file.
    name : str
        Friendly dataset label for logs and reports.

    Returns
    -------
    (DataFrame, DatasetReport)
        Validated DataFrame (url as str, sampled_count as int64) and report.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Input file not found: {file_path}")

    # Read URL strictly as string so pandas never alters weird values
    df = pd.read_csv(file_path, dtype={"url": str}, keep_default_na=True)
    _validate_columns(df, EXPECTED_LOG_COLUMNS, name)

    warnings: List[str] = []

    missing_values = {col: int(df[col].isna().sum()) for col in EXPECTED_LOG_COLUMNS}
    empty_urls = int((df["url"].fillna("").str.strip() == "").sum())
    if missing_values["url"] > 0 or empty_urls > 0:
        warnings.append(f"Found {missing_values['url']} NaN and {empty_urls} empty URLs.")

    # Coerce sampled_count safely to numeric to detect bad values transparently
    numeric_counts = pd.to_numeric(df["sampled_count"], errors="coerce")
    bad_counts = int(numeric_counts.isna().sum()) - missing_values["sampled_count"]
    if bad_counts > 0:
        warnings.append(f"Found {bad_counts} non-numeric sampled_count values.")

    # Drop invalid rows only in memory (input file stays untouched)
    clean = df.copy()
    clean["sampled_count"] = numeric_counts
    valid_mask = (
        clean["url"].notna()
        & (clean["url"].str.strip() != "")
        & clean["sampled_count"].notna()
    )
    dropped = int((~valid_mask).sum())
    if dropped > 0:
        warnings.append(f"Filtered out {dropped} invalid rows in memory.")
        clean = clean.loc[valid_mask].copy()

    clean["url"] = clean["url"].str.strip()
    clean["sampled_count"] = clean["sampled_count"].astype("int64")

    exact_dups = int(clean.duplicated(subset=["url"]).sum())
    ci_dups = int(clean["url"].str.lower().duplicated().sum())
    if exact_dups > 0:
        warnings.append(f"Found {exact_dups} duplicate URLs.")
    if ci_dups > exact_dups:
        warnings.append(f"Found {ci_dups - exact_dups} case-insensitive duplicate URLs.")

    non_pos = int((clean["sampled_count"] <= 0).sum())
    if non_pos > 0:
        warnings.append(f"Found {non_pos} rows with non-positive sampled_count.")

    total_sampled = int(clean["sampled_count"].sum())
    report = DatasetReport(
        name=name,
        path=str(file_path),
        row_count=len(clean),
        columns=list(df.columns),
        missing_values=missing_values,
        empty_strings=empty_urls,
        exact_duplicates=exact_dups,
        case_insensitive_duplicates=ci_dups,
        total_sampled_count=total_sampled,
        estimated_full_traffic=total_sampled * SAMPLE_MULTIPLIER,
        non_positive_counts=non_pos,
        min_sampled_count=int(clean["sampled_count"].min()) if len(clean) else 0,
        max_sampled_count=int(clean["sampled_count"].max()) if len(clean) else 0,
        median_sampled_count=float(clean["sampled_count"].median()) if len(clean) else 0.0,
        warnings=warnings,
    )
    return clean.reset_index(drop=True), report


def load_target_list_csv(path: Path | str) -> Tuple[pd.DataFrame, DatasetReport]:
    """
    Load and validate target_list.csv.

    Returns
    -------
    (DataFrame, DatasetReport)
        Validated DataFrame with column `target` and report.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Input file not found: {file_path}")

    df = pd.read_csv(file_path, dtype={"target": str}, keep_default_na=True)
    _validate_columns(df, EXPECTED_TARGET_COLUMNS, "target_list.csv")

    warnings: List[str] = []
    missing_values = {"target": int(df["target"].isna().sum())}
    empty_targets = int((df["target"].fillna("").str.strip() == "").sum())
    if missing_values["target"] > 0 or empty_targets > 0:
        warnings.append(
            f"Found {missing_values['target']} NaN and {empty_targets} empty targets."
        )

    clean = df.copy()
    valid_mask = clean["target"].notna() & (clean["target"].str.strip() != "")
    dropped = int((~valid_mask).sum())
    if dropped > 0:
        warnings.append(f"Filtered out {dropped} invalid rows in memory.")
        clean = clean.loc[valid_mask].copy()

    clean["target"] = clean["target"].str.strip()

    exact_dups = int(clean.duplicated(subset=["target"]).sum())
    ci_dups = int(clean["target"].str.lower().duplicated().sum())
    if exact_dups > 0:
        warnings.append(f"Found {exact_dups} duplicate targets.")
    if ci_dups > exact_dups:
        warnings.append(f"Found {ci_dups - exact_dups} case-insensitive duplicate targets.")

    report = DatasetReport(
        name="target_list.csv",
        path=str(file_path),
        row_count=len(clean),
        columns=list(df.columns),
        missing_values=missing_values,
        empty_strings=empty_targets,
        exact_duplicates=exact_dups,
        case_insensitive_duplicates=ci_dups,
        warnings=warnings,
    )
    return clean.reset_index(drop=True), report


def load_all_datasets(
    data_dir: Path | str = DEFAULT_DATA_DIR,
) -> Dict[str, object]:
    """
    Load and cross-validate all three ContextIQ input CSV files.

    Returns a dictionary with keys:
      - match_df, miss_df, target_df
      - reports (dict of DatasetReport)
      - cross_checks (dict with overlap counts and total URLs)
    """
    data_path = Path(data_dir)
    match_df, match_report = load_log_csv(data_path / "match_log.csv", "match_log.csv")
    miss_df, miss_report = load_log_csv(data_path / "miss_log.csv", "miss_log.csv")
    target_df, target_report = load_target_list_csv(data_path / "target_list.csv")

    match_urls_ci = set(match_df["url"].str.lower())
    miss_urls_ci = set(miss_df["url"].str.lower())
    exact_overlap = len(match_urls_ci & miss_urls_ci)

    cross_checks = {
        "total_log_urls": len(match_df) + len(miss_df),
        "exact_match_miss_overlap": exact_overlap,
        "total_sampled_traffic": int(
            match_report.total_sampled_count + miss_report.total_sampled_count
        ),
        "estimated_full_traffic": int(
            match_report.estimated_full_traffic + miss_report.estimated_full_traffic
        ),
    }

    return {
        "match_df": match_df,
        "miss_df": miss_df,
        "target_df": target_df,
        "reports": {
            "match_log": match_report,
            "miss_log": miss_report,
            "target_list": target_report,
        },
        "cross_checks": cross_checks,
    }


def format_validation_summary(bundle: Dict[str, object]) -> str:
    """Return a clean human-readable validation report."""
    lines = ["=== ContextIQ Phase 1: Data Ingestion & Validation Summary ==="]
    for key in ("match_log", "miss_log", "target_list"):
        r: DatasetReport = bundle["reports"][key]
        lines.append(f"\n[{r.name}] rows={r.row_count:,} | columns={r.columns}")
        lines.append(
            f"  Missing={r.missing_values} | Empty={r.empty_strings} | "
            f"Duplicates={r.exact_duplicates} (case-insensitive={r.case_insensitive_duplicates})"
        )
        if r.total_sampled_count > 0:
            lines.append(
                f"  sampled_count: min={r.min_sampled_count}, median={r.median_sampled_count:.1f}, "
                f"max={r.max_sampled_count}, sum={r.total_sampled_count:,} "
                f"(est. 10x traffic: {r.estimated_full_traffic:,})"
            )
        if r.warnings:
            for w in r.warnings:
                lines.append(f"  WARNING: {w}")
        else:
            lines.append("  Status: CLEAN (no issues detected)")

    cc = bundle["cross_checks"]
    lines.append("\n[Cross-Dataset Checks]")
    lines.append(f"  Total log URLs (match + miss): {cc['total_log_urls']:,}")
    lines.append(f"  Exact match/miss URL overlap:  {cc['exact_match_miss_overlap']}")
    lines.append(
        f"  Combined sampled traffic:      {cc['total_sampled_traffic']:,} "
        f"(est. 10x full traffic: {cc['estimated_full_traffic']:,})"
    )
    return "\n".join(lines)


if __name__ == "__main__":
    data_bundle = load_all_datasets()
    print(format_validation_summary(data_bundle))
