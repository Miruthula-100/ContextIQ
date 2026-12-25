"""
data_utils.py — Pure-Python data loading & filtering helpers for ContextIQ Dashboard.

Kept separate from Streamlit imports so all dashboard data loading, error
handling, filtering, and metric logic can be thoroughly unit-tested offline.

Reads exclusively from actual project outputs/ and data/ — never recalculates
relevance scores or fabricates missing data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

SAMPLE_MULTIPLIER = 10
RELEVANT_THRESHOLD = 60.0
IRRELEVANT_THRESHOLD = 35.0

REQUIRED_CSV_COLUMNS = {
    "scored_matches.csv": ["url", "score", "scored_from", "reason", "matched_target"],
    "scored_misses.csv": ["url", "score", "scored_from", "reason"],
    "recommendations.csv": ["target", "action", "level", "score", "url_count", "sampled_count", "reason"],
}


@dataclass
class DashboardData:
    """Container for all real ContextIQ dashboard datasets and status messages."""

    scored_matches: pd.DataFrame = field(default_factory=pd.DataFrame)
    scored_misses: pd.DataFrame = field(default_factory=pd.DataFrame)
    match_audit_targets: pd.DataFrame = field(default_factory=pd.DataFrame)
    missed_opportunities: pd.DataFrame = field(default_factory=pd.DataFrame)
    recommendations: pd.DataFrame = field(default_factory=pd.DataFrame)
    pending_review: pd.DataFrame = field(default_factory=pd.DataFrame)
    feedback_metrics: Dict[str, object] = field(default_factory=dict)
    feedback_config: Dict[str, object] = field(default_factory=dict)
    pipeline_run_log: Dict[str, object] = field(default_factory=dict)
    crawl_summary: Dict[str, object] = field(default_factory=dict)
    content_comparison_summary: Dict[str, object] = field(default_factory=dict)
    content_comparison_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    @property
    def is_core_ready(self) -> bool:
        return (
            not self.scored_matches.empty
            and not self.scored_misses.empty
            and len(self.errors) == 0
        )

    @property
    def last_run_timestamp(self) -> str:
        ts = self.pipeline_run_log.get("completed_at")
        if ts:
            return str(ts)
        ts2 = self.feedback_metrics.get("generated_at")
        return str(ts2) if ts2 else "Unavailable"


def _safe_read_csv(
    path: Path,
    required_cols: Optional[List[str]] = None,
    critical: bool = False,
    warnings: Optional[List[str]] = None,
    errors: Optional[List[str]] = None,
) -> pd.DataFrame:
    if not path.exists():
        msg = f"Missing file: {path.name}"
        if critical and errors is not None:
            errors.append(msg)
        elif warnings is not None:
            warnings.append(msg)
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        msg = f"Could not read {path.name}: {exc}"
        if critical and errors is not None:
            errors.append(msg)
        elif warnings is not None:
            warnings.append(msg)
        return pd.DataFrame()

    if required_cols:
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            msg = f"Malformed schema in {path.name}: missing columns {missing}"
            if critical and errors is not None:
                errors.append(msg)
            elif warnings is not None:
                warnings.append(msg)
            return pd.DataFrame()
    return df


def _safe_read_json(path: Path, warnings: List[str]) -> Dict[str, object]:
    if not path.exists():
        warnings.append(f"Missing file: {path.name}")
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        warnings.append(f"Could not parse {path.name}: {exc}")
        return {}


def _attach_traffic_and_band(scored_df: pd.DataFrame, log_df: pd.DataFrame) -> pd.DataFrame:
    """Join sampled_count from raw log CSV and attach display band labels."""
    if scored_df.empty:
        return scored_df
    out = scored_df.copy()
    if not log_df.empty and {"url", "sampled_count"}.issubset(log_df.columns):
        out = out.merge(log_df[["url", "sampled_count"]], on="url", how="left")
        out["sampled_count"] = pd.to_numeric(out["sampled_count"], errors="coerce").fillna(0).astype("int64")
    else:
        out["sampled_count"] = 0
    out["estimated_traffic"] = out["sampled_count"] * SAMPLE_MULTIPLIER
    out["score"] = pd.to_numeric(out["score"], errors="coerce").fillna(0.0)
    out["band"] = out["score"].apply(
        lambda s: "Relevant" if s >= RELEVANT_THRESHOLD else ("Irrelevant" if s < IRRELEVANT_THRESHOLD else "Review")
    )
    return out


def load_dashboard_data(
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    data_dir: Path | str = DEFAULT_DATA_DIR,
) -> DashboardData:
    """Load all saved ContextIQ outputs cleanly with defensive error handling."""
    out_p = Path(output_dir)
    data_p = Path(data_dir)
    warnings: List[str] = []
    errors: List[str] = []

    sm_raw = _safe_read_csv(out_p / "scored_matches.csv", REQUIRED_CSV_COLUMNS["scored_matches.csv"], critical=True, warnings=warnings, errors=errors)
    sms_raw = _safe_read_csv(out_p / "scored_misses.csv", REQUIRED_CSV_COLUMNS["scored_misses.csv"], critical=True, warnings=warnings, errors=errors)
    recs = _safe_read_csv(out_p / "recommendations.csv", REQUIRED_CSV_COLUMNS["recommendations.csv"], critical=False, warnings=warnings, errors=errors)

    ml = _safe_read_csv(data_p / "match_log.csv", ["url", "sampled_count"], critical=False, warnings=warnings, errors=errors)
    msl = _safe_read_csv(data_p / "miss_log.csv", ["url", "sampled_count"], critical=False, warnings=warnings, errors=errors)

    ta = _safe_read_csv(out_p / "match_audit_targets.csv", None, critical=False, warnings=warnings, errors=errors)
    mo = _safe_read_csv(out_p / "missed_opportunities.csv", None, critical=False, warnings=warnings, errors=errors)
    pr = _safe_read_csv(out_p / "recommendations_pending_review.csv", None, critical=False, warnings=warnings, errors=errors)

    fb_metrics = _safe_read_json(out_p / "feedback_metrics.json", warnings)
    fb_config = _safe_read_json(out_p / "feedback_loop_config.json", warnings)
    run_log = _safe_read_json(out_p / "pipeline_run_log.json", warnings)
    crawl_sum = _safe_read_json(out_p / "crawl_execution_summary.json", warnings)
    comp_sum = _safe_read_json(out_p / "content_score_comparison.json", warnings)
    comp_df = _safe_read_csv(out_p / "content_score_comparison.csv", None, critical=False, warnings=warnings, errors=errors)

    sm = _attach_traffic_and_band(sm_raw, ml)
    sms = _attach_traffic_and_band(sms_raw, msl)

    return DashboardData(
        scored_matches=sm,
        scored_misses=sms,
        match_audit_targets=ta,
        missed_opportunities=mo,
        recommendations=recs,
        pending_review=pr,
        feedback_metrics=fb_metrics,
        feedback_config=fb_config,
        pipeline_run_log=run_log,
        crawl_summary=crawl_sum,
        content_comparison_summary=comp_sum,
        content_comparison_df=comp_df,
        warnings=warnings,
        errors=errors,
    )


def compute_overview_metrics(data: DashboardData) -> Dict[str, object]:
    """Compute top-level Executive Overview metrics strictly from loaded outputs."""
    sm = data.scored_matches
    sms = data.scored_misses

    m_urls = int(len(sm))
    ms_urls = int(len(sms))
    m_samp = int(sm["sampled_count"].sum()) if not sm.empty and "sampled_count" in sm.columns else 0
    ms_samp = int(sms["sampled_count"].sum()) if not sms.empty and "sampled_count" in sms.columns else 0
    total_samp = m_samp + ms_samp

    def _band_count(df: pd.DataFrame, band: str) -> int:
        if df.empty or "band" not in df.columns:
            return 0
        return int((df["band"] == band).sum())

    return {
        "matched_urls": m_urls,
        "missed_urls": ms_urls,
        "matched_relevant": _band_count(sm, "Relevant"),
        "matched_review": _band_count(sm, "Review"),
        "matched_irrelevant": _band_count(sm, "Irrelevant"),
        "missed_relevant": _band_count(sms, "Relevant"),
        "missed_review": _band_count(sms, "Review"),
        "missed_irrelevant": _band_count(sms, "Irrelevant"),
        "matched_sampled": m_samp,
        "matched_est_full": m_samp * SAMPLE_MULTIPLIER,
        "missed_sampled": ms_samp,
        "missed_est_full": ms_samp * SAMPLE_MULTIPLIER,
        "targeting_coverage_pct": round((m_samp / total_samp * 100.0) if total_samp > 0 else 0.0, 2),
        "actionable_recs": int(len(data.recommendations)),
        "pending_reviews": int(len(data.pending_review)),
    }


def filter_scored_urls(
    df: pd.DataFrame,
    score_range: Tuple[float, float] = (0.0, 100.0),
    bands: Optional[List[str]] = None,
    scored_from: Optional[List[str]] = None,
    query: str = "",
) -> pd.DataFrame:
    """Apply score range, band, scoring source, and substring URL search filters."""
    if df.empty:
        return df
    out = df.copy()
    low, high = score_range
    out = out[(out["score"] >= low) & (out["score"] <= high)]
    if bands:
        out = out[out["band"].isin(bands)]
    if scored_from and "scored_from" in out.columns:
        out = out[out["scored_from"].isin(scored_from)]
    if query.strip():
        q = query.strip().lower()
        out = out[out["url"].astype(str).str.lower().str.contains(q, regex=False)]
    return out.reset_index(drop=True)


def filter_recommendations(
    df: pd.DataFrame,
    actions: Optional[List[str]] = None,
    levels: Optional[List[str]] = None,
    query: str = "",
) -> pd.DataFrame:
    """Filter recommendations.csv cleanly by action, level, and target search."""
    if df.empty:
        return df
    out = df.copy()
    if actions and "action" in out.columns:
        wanted_a = {a.lower() for a in actions}
        out = out[out["action"].astype(str).str.lower().isin(wanted_a)]
    if levels and "level" in out.columns:
        wanted_l = {l.lower() for l in levels}
        out = out[out["level"].astype(str).str.lower().isin(wanted_l)]
    if query.strip():
        q = query.strip().lower()
        out = out[
            out["target"].astype(str).str.lower().str.contains(q, regex=False)
            | out["reason"].astype(str).str.lower().str.contains(q, regex=False)
        ]
    return out.reset_index(drop=True)
