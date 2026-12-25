"""
match_auditor.py — Phase 5 (Task 3): Existing Match Audit for ContextIQ.

Audits every URL in match_log.csv against target_list.csv using strict
contextual targeting rules:
  - Exact URL matching (highest specificity)
  - Domain-level matching (empty target path)
  - Section-level prefix matching with strict path boundaries ("/a" does NOT match "/ab")
  - Separate subdomains (leading "www." normalized away; all other subdomains stay distinct)
  - Longest and most specific matching target wins

Aggregates per-target health metrics, scales traffic using sampled_count * 10,
flags overly broad targets (preferring NARROW over blind domain REMOVE when a
domain also drives substantial relevant traffic), surfaces top high-impact false
positives, and exports outputs/scored_matches.csv with the EXACT schema:
    url, score, scored_from, reason, matched_target
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.data_loader import SAMPLE_MULTIPLIER
from src.relevance_scorer import (
    HybridRelevanceScorer,
    IRRELEVANT_THRESHOLD,
    RELEVANT_THRESHOLD,
    classify_band,
)
from src.url_processor import extract_url_features, normalize_url


DEFAULT_SCORED_MATCHES_PATH = (
    Path(__file__).resolve().parent.parent / "outputs" / "scored_matches.csv"
)
DEFAULT_TARGET_AUDIT_PATH = (
    Path(__file__).resolve().parent.parent / "outputs" / "match_audit_targets.csv"
)

REQUIRED_SCORED_MATCHES_COLUMNS = [
    "url",
    "score",
    "scored_from",
    "reason",
    "matched_target",
]


@dataclass(frozen=True)
class _IndexedTarget:
    raw_target: str
    normalized_url: str
    host: str
    path: str  # "" for domain-level, else lowercase "/seg/..."
    path_depth: int


def classify_target_level(raw_target: str, matched_url_count: int = 1) -> str:
    """Classify a target string as SITE, SECTION, or PAGE using URL structure & match fan-out."""
    feat = extract_url_features(raw_target)
    if feat.is_root_only:
        return "SITE"
    # If a target prefix matches multiple distinct URLs (e.g., nypost.com/2026/11/30/real-estate),
    # it is functionally operating as a SECTION target rather than a single PAGE.
    if matched_url_count >= 2:
        return "SECTION"
    if (
        feat.has_date
        or feat.has_numeric_id
        or feat.has_hex_id
        or bool(feat.file_extension)
        or feat.path_depth >= 3
        or (feat.path_depth >= 1 and feat.meaningful_token_count >= 5)
    ):
        return "PAGE"
    return "SECTION"


class TargetMatcher:
    """
    Fast, strict URL-to-target matcher implementing all assignment rules:
      1. Exact match beats prefix match beats domain match.
      2. Subdomains stay strictly separated (only leading www. is ignored).
      3. Section prefix matches obey path boundaries ("/home" != "/homes").
      4. Duplicate normalized targets are deduplicated deterministically.
    """

    def __init__(self, targets: List[str]) -> None:
        self._by_host: Dict[str, List[_IndexedTarget]] = defaultdict(list)
        self._seen_norm: Dict[str, _IndexedTarget] = {}
        self.duplicate_count = 0
        self.invalid_count = 0

        for raw in targets:
            if raw is None or not isinstance(raw, str) or not raw.strip():
                self.invalid_count += 1
                continue
            norm, host, path, _ = normalize_url(raw)
            if not host:
                self.invalid_count += 1
                continue
            if norm in self._seen_norm:
                self.duplicate_count += 1
                continue
            depth = len([s for s in path.split("/") if s]) if path else 0
            entry = _IndexedTarget(
                raw_target=raw.strip(),
                normalized_url=norm,
                host=host,
                path=path,
                path_depth=depth,
            )
            self._seen_norm[norm] = entry
            self._by_host[host].append(entry)

        # Sort each host's targets longest/most-specific path first so first match wins
        for host in self._by_host:
            self._by_host[host].sort(
                key=lambda t: (len(t.path), t.path_depth, len(t.normalized_url)),
                reverse=True,
            )

    @property
    def unique_target_count(self) -> int:
        return len(self._seen_norm)

    def match_url(self, raw_url: str) -> Tuple[Optional[str], str]:
        """
        Return (matched_target_string, match_type) for raw_url.

        match_type is one of: "EXACT", "SECTION", "SITE", "UNMATCHED".
        """
        if raw_url is None or not isinstance(raw_url, str) or not raw_url.strip():
            return None, "UNMATCHED"

        norm, host, path, _ = normalize_url(raw_url)
        if not host:
            return None, "UNMATCHED"

        candidates = self._by_host.get(host)
        if not candidates:
            return None, "UNMATCHED"

        # Exact match lookup first (O(1))
        exact = self._seen_norm.get(norm)
        if exact is not None:
            return exact.raw_target, "EXACT"

        # Longest valid path-boundary prefix or domain-level match
        for cand in candidates:
            if cand.path == "":
                return cand.raw_target, "SITE"
            if path == cand.path:
                return cand.raw_target, "EXACT"
            if path.startswith(cand.path + "/"):
                return cand.raw_target, "SECTION"

        return None, "UNMATCHED"


def _suggest_problematic_subsections(sub_df: pd.DataFrame, max_items: int = 3) -> str:
    """Identify the highest-impact irrelevant sub-sections beneath a broad target."""
    irr = sub_df[sub_df["band"] == "Irrelevant"]
    if irr.empty:
        return ""
    grouped = (
        irr.groupby("section_l2", as_index=False)
        .agg(url_count=("url", "count"), sampled=("sampled_count", "sum"))
        .sort_values(["sampled", "url_count"], ascending=False)
        .head(max_items)
    )
    return "; ".join(
        f"{r.section_l2} ({r.url_count} URLs, n={r.sampled})"
        for r in grouped.itertuples(index=False)
    )


def _apply_crawl_overrides(
    scored_df: pd.DataFrame, crawl_log_df: Optional[pd.DataFrame]
) -> pd.DataFrame:
    """
    Apply real crawl results honestly:
      - crawl_status == "SUCCESS" & content_available -> scored_from="crawl", update score & reason
      - attempted but failed crawl                     -> scored_from="crawl_failed", keep URL score & reason
      - unattempted URL                                -> leave scored_from="url"
    """
    if crawl_log_df is None or crawl_log_df.empty:
        return scored_df

    ok_by_norm: Dict[str, Tuple[float, str]] = {}
    failed_norms = set()
    for r in crawl_log_df.itertuples(index=False):
        norm_u = normalize_url(str(r.url))[0]
        if getattr(r, "crawl_status", "") == "SUCCESS" and bool(getattr(r, "content_available", False)):
            ok_by_norm[norm_u] = (float(r.final_score), str(r.final_reason))
        else:
            failed_norms.add(norm_u)

    out = scored_df.copy()
    score_idx = out.columns.get_loc("score")
    band_idx = out.columns.get_loc("band")
    src_idx = out.columns.get_loc("scored_from")
    reason_idx = out.columns.get_loc("reason")
    for idx, u in enumerate(out["url"]):
        key = normalize_url(str(u))[0]
        if key in ok_by_norm:
            new_score, new_reason = ok_by_norm[key]
            out.iat[idx, score_idx] = new_score
            out.iat[idx, band_idx] = classify_band(new_score)
            out.iat[idx, src_idx] = "crawl"
            out.iat[idx, reason_idx] = new_reason
        elif key in failed_norms:
            out.iat[idx, src_idx] = "crawl_failed"
    return out


def audit_matches(
    match_df: pd.DataFrame,
    target_df: pd.DataFrame,
    scorer: Optional[HybridRelevanceScorer] = None,
    crawl_log_df: Optional[pd.DataFrame] = None,
) -> Dict[str, object]:
    """
    Run the full Task 3 existing-match audit across all rows of match_df.

    Returns a dictionary containing:
      - scored_matches_full: DataFrame with full internal audit columns
      - scored_matches_csv:  DataFrame with exact required 5 CSV columns
      - target_audit_df:     Per-target quality, traffic, overbroad flags, and actions
      - top_false_positives: High-impact irrelevant matched URLs sorted by traffic
      - summary:             Aggregate audit statistics dictionary
    """
    if match_df is None or match_df.empty:
        empty_csv = pd.DataFrame(columns=REQUIRED_SCORED_MATCHES_COLUMNS)
        return {
            "scored_matches_full": empty_csv.copy(),
            "scored_matches_csv": empty_csv,
            "target_audit_df": pd.DataFrame(),
            "top_false_positives": pd.DataFrame(),
            "summary": {
                "total_urls": 0,
                "unmatched_urls": 0,
                "relevant_urls": 0,
                "review_urls": 0,
                "irrelevant_urls": 0,
                "total_sampled_traffic": 0,
                "estimated_full_traffic": 0,
                "irrelevant_sampled_traffic": 0,
                "irrelevant_estimated_traffic": 0,
                "unique_targets_matched": 0,
                "overbroad_targets": 0,
                "remove_candidate_targets": 0,
            },
        }

    active_scorer = scorer or HybridRelevanceScorer(enable_semantic=False)
    targets = target_df["target"].tolist() if (target_df is not None and "target" in target_df.columns) else []
    matcher = TargetMatcher(targets)

    # 1. Score all matched URLs
    scored = active_scorer.score_dataframe(match_df, url_col="url")
    scored = _apply_crawl_overrides(scored, crawl_log_df)

    # 2. Match every URL to its most specific target + attach structural fields
    matched_targets: List[str] = []
    match_types: List[str] = []
    hosts: List[str] = []
    section_l1s: List[str] = []
    section_l2s: List[str] = []

    for u in scored["url"]:
        tgt, mtype = matcher.match_url(u)
        matched_targets.append(tgt if tgt is not None else "UNMATCHED")
        match_types.append(mtype)
        feat = extract_url_features(u)
        hosts.append(feat.host)
        section_l1s.append(feat.section_l1)
        section_l2s.append(feat.section_l2)

    scored["matched_target"] = matched_targets
    scored["match_type"] = match_types
    scored["host"] = hosts
    scored["section_l1"] = section_l1s
    scored["section_l2"] = section_l2s
    scored["estimated_traffic"] = scored["sampled_count"].astype("int64") * SAMPLE_MULTIPLIER

    # 3. Per-target audit table
    target_rows: List[Dict[str, object]] = []
    for tgt, grp in scored.groupby("matched_target", sort=False):
        if tgt == "UNMATCHED":
            continue
        n_urls = int(len(grp))
        sampled_sum = int(grp["sampled_count"].sum())
        est_traffic = sampled_sum * SAMPLE_MULTIPLIER
        rel_cnt = int((grp["band"] == "Relevant").sum())
        rev_cnt = int((grp["band"] == "Review").sum())
        irr_cnt = int((grp["band"] == "Irrelevant").sum())
        irr_sampled = int(grp.loc[grp["band"] == "Irrelevant", "sampled_count"].sum())
        rel_sampled = int(grp.loc[grp["band"] == "Relevant", "sampled_count"].sum())
        irr_share = irr_cnt / n_urls
        rel_share = rel_cnt / n_urls
        avg_score = round(float(grp["score"].mean()), 1)
        med_score = round(float(grp["score"].median()), 1)
        level = classify_target_level(tgt, matched_url_count=n_urls)

        # Avoid recommending domain-wide removal merely because SOME pages are irrelevant
        is_overbroad = False
        if level in ("SITE", "SECTION") and irr_cnt >= 1 and rel_cnt >= 1:
            if irr_share >= 0.05 or irr_sampled >= 100:
                is_overbroad = True

        bad_subs = _suggest_problematic_subsections(grp)

        if (
            (irr_share >= 0.80 and rel_cnt == 0 and avg_score < IRRELEVANT_THRESHOLD)
            or (irr_share >= 0.70 and rel_cnt == 0 and n_urls >= 5 and avg_score < 40.0)
        ):
            audit_action = "REMOVE"
            action_reason = (
                f"Target matches {n_urls} URLs with {irr_cnt} irrelevant ({irr_share*100:.0f}%, "
                f"avg score {avg_score:.1f}, est. {est_traffic:,} traffic) and 0 relevant."
            )
            if bad_subs:
                action_reason += f" Top waste: {bad_subs}"
        elif is_overbroad:
            audit_action = "NARROW"
            action_reason = (
                f"Overbroad {level} target mixes {rel_cnt} relevant (n={rel_sampled:,}) and "
                f"{irr_cnt} irrelevant ({irr_share*100:.1f}%, n={irr_sampled:,}) URLs; "
                f"narrow or exclude off-topic sections rather than removing entire domain."
            )
            if bad_subs:
                action_reason += f" Top waste: {bad_subs}"
        elif avg_score < RELEVANT_THRESHOLD and rel_share < 0.25:
            audit_action = "REVIEW"
            action_reason = (
                f"Mixed/uncertain performance ({rel_cnt} relevant, {rev_cnt} review, {irr_cnt} irrelevant; "
                f"avg score {avg_score:.1f}, est. {est_traffic:,} traffic)."
            )
        else:
            audit_action = "KEEP"
            action_reason = (
                f"Healthy targeting ({rel_cnt}/{n_urls} relevant, avg score {avg_score:.1f}, "
                f"est. {est_traffic:,} traffic)."
            )

        target_rows.append(
            {
                "target": tgt,
                "level": level,
                "url_count": n_urls,
                "sampled_count": sampled_sum,
                "estimated_traffic": est_traffic,
                "avg_score": avg_score,
                "median_score": med_score,
                "min_score": round(float(grp["score"].min()), 1),
                "max_score": round(float(grp["score"].max()), 1),
                "relevant_count": rel_cnt,
                "review_count": rev_cnt,
                "irrelevant_count": irr_cnt,
                "irrelevant_sampled": irr_sampled,
                "irrelevant_est_traffic": irr_sampled * SAMPLE_MULTIPLIER,
                "irrelevant_share": round(irr_share, 4),
                "is_overbroad": is_overbroad,
                "audit_action": audit_action,
                "problematic_subsections": bad_subs,
                "reason": action_reason,
            }
        )

    target_audit_df = pd.DataFrame(target_rows)
    if not target_audit_df.empty:
        target_audit_df = target_audit_df.sort_values(
            ["irrelevant_est_traffic", "irrelevant_count", "estimated_traffic"],
            ascending=[False, False, False],
        ).reset_index(drop=True)

    # 4. Top false positives (irrelevant matched URLs ranked by traffic waste)
    top_fp = (
        scored[scored["band"] == "Irrelevant"]
        .sort_values(["estimated_traffic", "score"], ascending=[False, True])
        .reset_index(drop=True)
    )

    # 5. Exact required CSV deliverable (integer scores 0-100 on export)
    scored_matches_csv = scored[REQUIRED_SCORED_MATCHES_COLUMNS].copy()
    scored_matches_csv["score"] = (
        scored_matches_csv["score"].round().clip(0, 100).astype("int64")
    )

    total_sampled = int(scored["sampled_count"].sum())
    irr_sampled_total = int(scored.loc[scored["band"] == "Irrelevant", "sampled_count"].sum())
    rev_sampled_total = int(scored.loc[scored["band"] == "Review", "sampled_count"].sum())
    rel_sampled_total = int(scored.loc[scored["band"] == "Relevant", "sampled_count"].sum())

    summary = {
        "total_urls": int(len(scored)),
        "unmatched_urls": int((scored["matched_target"] == "UNMATCHED").sum()),
        "relevant_urls": int((scored["band"] == "Relevant").sum()),
        "review_urls": int((scored["band"] == "Review").sum()),
        "irrelevant_urls": int((scored["band"] == "Irrelevant").sum()),
        "relevant_sampled_traffic": rel_sampled_total,
        "review_sampled_traffic": rev_sampled_total,
        "irrelevant_sampled_traffic": irr_sampled_total,
        "total_sampled_traffic": total_sampled,
        "estimated_full_traffic": total_sampled * SAMPLE_MULTIPLIER,
        "irrelevant_estimated_traffic": irr_sampled_total * SAMPLE_MULTIPLIER,
        "unique_targets_in_list": matcher.unique_target_count,
        "duplicate_targets_ignored": matcher.duplicate_count,
        "unique_targets_matched": int(len(target_audit_df)),
        "overbroad_targets": int(target_audit_df["is_overbroad"].sum()) if not target_audit_df.empty else 0,
        "remove_candidate_targets": int((target_audit_df["audit_action"] == "REMOVE").sum()) if not target_audit_df.empty else 0,
        "match_type_counts": {k: int(v) for k, v in scored["match_type"].value_counts().items()},
    }

    return {
        "scored_matches_full": scored,
        "scored_matches_csv": scored_matches_csv,
        "target_audit_df": target_audit_df,
        "top_false_positives": top_fp,
        "summary": summary,
    }


def save_match_audit_outputs(
    audit_bundle: Dict[str, object],
    scored_matches_path: Path | str = DEFAULT_SCORED_MATCHES_PATH,
    target_audit_path: Optional[Path | str] = DEFAULT_TARGET_AUDIT_PATH,
) -> None:
    """Write scored_matches.csv (exact required schema) and optional target audit CSV."""
    sm_path = Path(scored_matches_path)
    sm_path.parent.mkdir(parents=True, exist_ok=True)
    csv_df: pd.DataFrame = audit_bundle["scored_matches_csv"]
    csv_df.to_csv(sm_path, index=False)

    if target_audit_path is not None:
        ta_path = Path(target_audit_path)
        ta_path.parent.mkdir(parents=True, exist_ok=True)
        audit_bundle["target_audit_df"].to_csv(ta_path, index=False)


if __name__ == "__main__":
    from src.data_loader import load_all_datasets

    bundle = load_all_datasets()
    scorer = HybridRelevanceScorer(enable_semantic=False)
    result = audit_matches(bundle["match_df"], bundle["target_df"], scorer=scorer)
    save_match_audit_outputs(result)

    s = result["summary"]
    print("=== ContextIQ Phase 5: Existing Match Audit Summary ===")
    print(f"Processed URLs:       {s['total_urls']:,} (unmatched: {s['unmatched_urls']})")
    print(f"Relevant (>=60):      {s['relevant_urls']:,} URLs | sampled={s['relevant_sampled_traffic']:,} (est. {s['relevant_sampled_traffic']*10:,})")
    print(f"Review (35-59.9):     {s['review_urls']:,} URLs | sampled={s['review_sampled_traffic']:,} (est. {s['review_sampled_traffic']*10:,})")
    print(f"Irrelevant (<35):     {s['irrelevant_urls']:,} URLs | sampled={s['irrelevant_sampled_traffic']:,} (est. {s['irrelevant_estimated_traffic']:,})")
    print(f"Match types:          {s['match_type_counts']}")
    print(f"Targets matched:      {s['unique_targets_matched']} / {s['unique_targets_in_list']}")
    print(f"Overbroad targets:    {s['overbroad_targets']} (NARROW recommended)")
    print(f"REMOVE candidates:    {s['remove_candidate_targets']}")

    print("\nTop 10 Highest-Impact False Positives:")
    for _, r in result["top_false_positives"].head(10).iterrows():
        print(
            f"  [score={r['score']:4.1f} | n={r['sampled_count']:3d} | est={r['estimated_traffic']:,}] "
            f"{r['url']}\n     matched_target={r['matched_target']} | {r['reason']}"
        )

    print("\nTop 12 Highest-Impact Problematic Targets (REMOVE / NARROW):")
    ta = result["target_audit_df"]
    bad = ta[ta["audit_action"].isin(["REMOVE", "NARROW"])].head(12)
    for _, r in bad.iterrows():
        print(
            f"  [{r['audit_action']:6s} | {r['level']:7s}] {r['target']}\n"
            f"     urls={r['url_count']} (rel={r['relevant_count']}, rev={r['review_count']}, irr={r['irrelevant_count']}) | "
            f"irr_est_traffic={r['irrelevant_est_traffic']:,} | avg_score={r['avg_score']:.1f}"
        )
