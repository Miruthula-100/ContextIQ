"""
recommendation_engine.py — Phase 7 (Task 5): Intelligent Recommendation Engine.

Combines Phase 5 match-audit findings and Phase 6 missed-opportunity evidence
into clean, deduplicated, contradiction-free targeting recommendations.

Outputs:
  - outputs/recommendations.csv (EXACT required schema):
        target, action, level, score, url_count, sampled_count, reason
  - outputs/recommendations_pending_review.csv (transparent human-review queue
        for single-URL removals, un-narrowable mixed targets, and LOW-confidence
        high-potential review misses — kept OUT of auto-actionable recommendations).

Key safeguards:
  - Never removes a target based on a single questionable URL (requires url_count >= 2).
  - Narrows overly broad targets using paired REMOVE (parent) + ADD (clean child
    section) recommendations only when >=1 clean multi-URL child section exists.
  - Never promotes HIGH_POTENTIAL_REVIEW misses (< 60 or LOW confidence) to
    confirmed ADD recommendations automatically.
  - Validates all new ADD targets against target_list.csv using strict
    path-boundary matching (TargetMatcher).
  - Prevents duplicate targets, contradictory ADD/REMOVE actions, and
    unsupported SITE-level additions from isolated URLs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd

from src.data_loader import SAMPLE_MULTIPLIER
from src.match_auditor import TargetMatcher
from src.relevance_scorer import IRRELEVANT_THRESHOLD, RELEVANT_THRESHOLD
from src.url_processor import extract_url_features, normalize_url


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

DEFAULT_RECOMMENDATIONS_PATH = DEFAULT_OUTPUT_DIR / "recommendations.csv"
DEFAULT_PENDING_REVIEW_PATH = DEFAULT_OUTPUT_DIR / "recommendations_pending_review.csv"

REQUIRED_RECOMMENDATION_COLUMNS = [
    "target",
    "action",
    "level",
    "score",
    "url_count",
    "sampled_count",
    "reason",
]

PENDING_REVIEW_COLUMNS = [
    "target",
    "review_type",
    "level",
    "score",
    "url_count",
    "sampled_count",
    "estimated_traffic",
    "reason",
]

# Evidence thresholds (documented in README)
MIN_REMOVE_URLS = 2
MIN_REMOVE_IRR_SHARE = 0.70
MAX_REMOVE_AVG_SCORE = 40.0

MIN_CHILD_SECTION_URLS = 2
MAX_CHILD_IRR_SHARE = 0.10
MIN_CHILD_AVG_SCORE = RELEVANT_THRESHOLD

MIN_CONFIRMED_ADD_MAX_SCORE = RELEVANT_THRESHOLD
ALLOWED_CONFIRMED_ADD_CONFIDENCE = {"HIGH", "MEDIUM"}
HIGH_POTENTIAL_REVIEW_FLOOR = 48.0
MIN_SITE_ADD_URLS = 3


def _find_clean_child_sections(
    parent_target: str,
    matched_urls_df: pd.DataFrame,
    existing_exact_norms: Set[str],
    max_children: int = 5,
) -> List[Dict[str, object]]:
    """
    Find genuinely clean, multi-URL child sections strictly deeper than parent_target.

    Used to convert overly broad NARROW targets into paired:
      REMOVE parent_target  +  ADD clean_child_section(s).
    """
    if matched_urls_df is None or matched_urls_df.empty:
        return []

    _, p_host, p_path, _ = normalize_url(parent_target)
    parent_segs = [s for s in p_path.split("/") if s] if p_path else []
    parent_depth = len(parent_segs)

    sub = matched_urls_df[matched_urls_df["matched_target"] == parent_target].copy()
    if sub.empty:
        return []

    # Try child depth = parent_depth + 1 first, then parent_depth + 2 for nested hubs
    # (e.g., zillow.com/homes/for_sale under zillow.com).
    child_candidates: Dict[str, Dict[str, object]] = {}
    used_norms: Set[str] = set()

    for step in (1, 2):
        target_depth = parent_depth + step
        grouped_rows: Dict[str, List[int]] = {}
        for idx, u in enumerate(sub["url"]):
            feat = extract_url_features(str(u))
            if feat.host != p_host:
                continue
            segs = [s for s in feat.path.split("/") if s]
            if len(segs) < target_depth:
                continue
            # Ensure child starts with parent segments strictly
            if parent_segs and segs[:parent_depth] != parent_segs:
                continue
            # Skip already-consumed deeper paths under a clean depth+1 section
            prefix = f"{p_host}/" + "/".join(segs[:target_depth])
            if any(prefix.startswith(u_norm + "/") or prefix == u_norm for u_norm in used_norms):
                continue
            last_seg = segs[target_depth - 1]
            # Avoid full article/property slugs or numeric-only folders as section targets
            if len(last_seg) >= 35 or last_seg.isdigit() or last_seg.endswith((".html", ".php")):
                continue
            grouped_rows.setdefault(prefix, []).append(idx)

        for child_path, indices in grouped_rows.items():
            if len(indices) < MIN_CHILD_SECTION_URLS:
                continue
            c_norm = normalize_url(child_path)[0]
            if c_norm in existing_exact_norms or c_norm in child_candidates:
                continue
            grp = sub.iloc[indices]
            n_urls = int(len(grp))
            rel_cnt = int((grp["score"] >= RELEVANT_THRESHOLD).sum())
            irr_cnt = int((grp["score"] < IRRELEVANT_THRESHOLD).sum())
            avg_score = round(float(grp["score"].mean()), 1)
            irr_share = irr_cnt / n_urls
            if rel_cnt >= MIN_CHILD_SECTION_URLS and irr_share <= MAX_CHILD_IRR_SHARE and avg_score >= MIN_CHILD_AVG_SCORE:
                sampled_sum = int(grp["sampled_count"].sum())
                child_candidates[c_norm] = {
                    "target": child_path,
                    "level": "SECTION",
                    "score": avg_score,
                    "url_count": n_urls,
                    "sampled_count": sampled_sum,
                    "relevant_count": rel_cnt,
                    "irrelevant_count": irr_cnt,
                    "parent_target": parent_target,
                }
                used_norms.add(c_norm)

    ranked = sorted(
        child_candidates.values(),
        key=lambda d: (int(d["sampled_count"]), float(d["score"]), int(d["url_count"])),
        reverse=True,
    )
    return ranked[:max_children]


def _check_required_cols(df: pd.DataFrame, required: List[str], label: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns {missing}. Found: {list(df.columns)}")


def generate_recommendations(
    target_audit_df: pd.DataFrame,
    missed_opportunities_df: pd.DataFrame,
    scored_matches_df: pd.DataFrame,
    match_log_df: pd.DataFrame,
    target_df: pd.DataFrame,
) -> Dict[str, object]:
    """
    Build final deduplicated, contradiction-free recommendations + human-review queue.

    Parameters
    ----------
    target_audit_df : outputs/match_audit_targets.csv
    missed_opportunities_df : outputs/missed_opportunities.csv
    scored_matches_df : outputs/scored_matches.csv
    match_log_df : data/match_log.csv (provides exact sampled_count per URL)
    target_df : data/target_list.csv (authoritative existing target list)

    Returns dict with:
      - recommendations_df:  DataFrame with exact 7 required columns
      - pending_review_df:   DataFrame with uncertain/human-review items
      - summary:             Honest counts & separated traffic impacts
    """
    # Validate schemas explicitly (do not assume)
    if target_audit_df is not None and not target_audit_df.empty:
        _check_required_cols(
            target_audit_df,
            [
                "target", "level", "url_count", "sampled_count", "avg_score",
                "relevant_count", "irrelevant_count", "irrelevant_sampled",
                "irrelevant_share", "audit_action", "reason",
            ],
            "match_audit_targets.csv",
        )
    if missed_opportunities_df is not None and not missed_opportunities_df.empty:
        _check_required_cols(
            missed_opportunities_df,
            [
                "proposed_target", "proposed_level", "opportunity_tier",
                "confidence", "score", "max_score", "url_count", "sampled_count", "reason",
            ],
            "missed_opportunities.csv",
        )
    if scored_matches_df is not None and not scored_matches_df.empty:
        _check_required_cols(
            scored_matches_df,
            ["url", "score", "scored_from", "reason", "matched_target"],
            "scored_matches.csv",
        )
    if match_log_df is not None and not match_log_df.empty:
        _check_required_cols(match_log_df, ["url", "sampled_count"], "match_log.csv")

    targets = (
        target_df["target"].dropna().astype(str).tolist()
        if (target_df is not None and "target" in target_df.columns)
        else []
    )
    matcher = TargetMatcher(targets)
    existing_exact_norms: Set[str] = {
        normalize_url(t)[0] for t in targets if t.strip()
    }

    # Merge scored_matches with exact sampled_count from match_log for child-section lookup
    if (
        scored_matches_df is not None
        and not scored_matches_df.empty
        and match_log_df is not None
        and not match_log_df.empty
    ):
        matched_with_traffic = scored_matches_df.merge(
            match_log_df[["url", "sampled_count"]], on="url", how="left"
        )
        matched_with_traffic["sampled_count"] = (
            matched_with_traffic["sampled_count"].fillna(0).astype("int64")
        )
    else:
        matched_with_traffic = pd.DataFrame(
            columns=["url", "score", "matched_target", "sampled_count"]
        )

    rec_rows: List[Dict[str, object]] = []
    pending_rows: List[Dict[str, object]] = []
    emitted_by_norm: Dict[str, str] = {}  # norm_target -> "ADD" | "REMOVE"

    def _emit(
        target: str,
        action: str,
        level: str,
        score: float,
        url_count: int,
        sampled_count: int,
        reason: str,
        priority_weight: float,
        category: str,
        irrelevant_sampled: int = 0,
    ) -> bool:
        norm_t = normalize_url(target)[0]
        if not norm_t:
            return False
        # Prevent duplicate recommendations AND contradictory ADD/REMOVE actions
        if norm_t in emitted_by_norm:
            return False
        emitted_by_norm[norm_t] = action.lower()
        rec_rows.append(
            {
                "target": target.strip(),
                "action": action.strip().lower(),
                "level": level.strip().lower(),
                "score": int(max(0, min(100, round(float(score))))),
                "url_count": int(url_count),
                "sampled_count": int(sampled_count),
                "reason": reason.strip(),
                "_priority": float(priority_weight),
                "_category": category,
                "_irr_sampled": int(irrelevant_sampled),
            }
        )
        return True

    def _queue_review(
        target: str,
        review_type: str,
        level: str,
        score: float,
        url_count: int,
        sampled_count: int,
        reason: str,
    ) -> None:
        pending_rows.append(
            {
                "target": target.strip(),
                "review_type": review_type,
                "level": level,
                "score": round(float(score), 1),
                "url_count": int(url_count),
                "sampled_count": int(sampled_count),
                "estimated_traffic": int(sampled_count) * SAMPLE_MULTIPLIER,
                "reason": reason.strip(),
            }
        )

    # ------------------------------------------------------------------
    # A. REMOVE strongly irrelevant targets (never from a single URL)
    # ------------------------------------------------------------------
    if target_audit_df is not None and not target_audit_df.empty:
        rem_df = target_audit_df[target_audit_df["audit_action"] == "REMOVE"]
        for row in rem_df.itertuples(index=False):
            tgt = str(row.target)
            level = str(row.level)
            n_urls = int(row.url_count)
            irr_cnt = int(row.irrelevant_count)
            rel_cnt = int(row.relevant_count)
            sampled = int(row.sampled_count)
            irr_sampled = int(row.irrelevant_sampled)
            avg_s = float(row.avg_score)
            irr_share = float(row.irrelevant_share)

            if (
                n_urls >= MIN_REMOVE_URLS
                and irr_cnt >= MIN_REMOVE_URLS
                and rel_cnt == 0
                and irr_share >= MIN_REMOVE_IRR_SHARE
                and avg_s < MAX_REMOVE_AVG_SCORE
            ):
                reason = (
                    f"[CONFIRMED-REMOVE] {irr_cnt}/{n_urls} matched URLs irrelevant ({irr_share*100:.0f}%, "
                    f"avg score {avg_s:.1f}, 0 relevant); eliminates est. {irr_sampled*SAMPLE_MULTIPLIER:,} wasted traffic. "
                    f"{row.reason}"
                )
                prio = irr_sampled * 1.2 + (40.0 - avg_s) * 2.0 + n_urls * 5.0
                _emit(
                    tgt, "REMOVE", level, avg_s, n_urls, sampled, reason,
                    priority_weight=prio, category="REMOVE_PURE", irrelevant_sampled=irr_sampled,
                )
            else:
                _queue_review(
                    tgt,
                    "SINGLE_URL_OR_LOW_EVIDENCE_REMOVE",
                    level,
                    avg_s,
                    n_urls,
                    sampled,
                    f"Held for human review (requires >= {MIN_REMOVE_URLS} URLs to auto-remove): {row.reason}",
                )

    # ------------------------------------------------------------------
    # B. NARROW overbroad targets (paired REMOVE parent + ADD clean child)
    # ------------------------------------------------------------------
    if target_audit_df is not None and not target_audit_df.empty:
        nar_df = target_audit_df[target_audit_df["audit_action"] == "NARROW"]
        for row in nar_df.itertuples(index=False):
            tgt = str(row.target)
            level = str(row.level)
            n_urls = int(row.url_count)
            rel_cnt = int(row.relevant_count)
            irr_cnt = int(row.irrelevant_count)
            sampled = int(row.sampled_count)
            irr_sampled = int(row.irrelevant_sampled)
            avg_s = float(row.avg_score)

            clean_children = _find_clean_child_sections(
                tgt, matched_with_traffic, existing_exact_norms
            )
            if clean_children:
                child_names = ", ".join(str(c["target"]) for c in clean_children[:3])
                rem_reason = (
                    f"[NARROW-PARENT] Overbroad {level} target mixes {rel_cnt} relevant and {irr_cnt} irrelevant URLs "
                    f"(est. {irr_sampled*SAMPLE_MULTIPLIER:,} wasted traffic); replace with clean section(s): {child_names}."
                )
                prio_parent = irr_sampled * 1.3 + n_urls * 0.5
                emitted_parent = _emit(
                    tgt, "REMOVE", level, avg_s, n_urls, sampled, rem_reason,
                    priority_weight=prio_parent, category="NARROW_REMOVE", irrelevant_sampled=irr_sampled,
                )
                if emitted_parent:
                    for ch in clean_children:
                        c_tgt = str(ch["target"])
                        c_score = float(ch["score"])
                        c_urls = int(ch["url_count"])
                        c_samp = int(ch["sampled_count"])
                        c_rel = int(ch["relevant_count"])
                        c_irr = int(ch["irrelevant_count"])
                        add_reason = (
                            f"[NARROW-REPLACEMENT] Clean child section replacing broad parent '{tgt}': "
                            f"{c_rel}/{c_urls} relevant, {c_irr} irrelevant, avg score {c_score:.1f} "
                            f"(retains est. {c_samp*SAMPLE_MULTIPLIER:,} traffic)."
                        )
                        prio_child = irr_sampled * 1.25 + min(3000.0, c_samp * 0.05) + c_score
                        _emit(
                            c_tgt, "ADD", "SECTION", c_score, c_urls, c_samp, add_reason,
                            priority_weight=prio_child, category="NARROW_ADD",
                        )
            else:
                _queue_review(
                    tgt,
                    "MIXED_TARGET_NO_CLEAN_CHILD",
                    level,
                    avg_s,
                    n_urls,
                    sampled,
                    f"Overbroad target mixes {rel_cnt} relevant & {irr_cnt} irrelevant URLs "
                    f"(est. {irr_sampled*SAMPLE_MULTIPLIER:,} waste) but lacks a clean >= {MIN_CHILD_SECTION_URLS}-URL child section; review manually.",
                )

    # ------------------------------------------------------------------
    # C. ADD confirmed missed opportunities (hold uncertain ones for review)
    # ------------------------------------------------------------------
    if missed_opportunities_df is not None and not missed_opportunities_df.empty:
        for row in missed_opportunities_df.itertuples(index=False):
            tgt = str(row.proposed_target)
            level = str(row.proposed_level)
            tier = str(row.opportunity_tier)
            conf = str(row.confidence)
            score = float(row.score)
            max_score = float(row.max_score)
            url_cnt = int(row.url_count)
            sampled = int(row.sampled_count)

            norm_t = normalize_url(tgt)[0]
            if not norm_t:
                continue

            # Strict target-list exclusion check (exact + path-boundary prefix)
            if norm_t in existing_exact_norms or matcher.match_url(tgt)[0] is not None:
                continue

            # Guard: never promote a SITE-level recommendation from < 3 supporting URLs
            if level == "SITE" and url_cnt < MIN_SITE_ADD_URLS:
                _queue_review(
                    tgt, "UNSUPPORTED_SITE_LEVEL", level, score, url_cnt, sampled,
                    f"Site-level addition requires >= {MIN_SITE_ADD_URLS} supporting URLs (found {url_cnt}).",
                )
                continue

            # Enforce score & confidence eligibility cleanly
            is_confirmed = (
                tier == "CONFIRMED_RELEVANT"
                and conf in ALLOWED_CONFIRMED_ADD_CONFIDENCE
                and (score >= MIN_CONFIRMED_ADD_MAX_SCORE or (level == "SECTION" and max_score >= MIN_CONFIRMED_ADD_MAX_SCORE))
            )

            if is_confirmed:
                avg_note = ""
                if level == "SECTION" and score < MIN_CONFIRMED_ADD_MAX_SCORE:
                    avg_note = f" (avg={score:.1f}, max={max_score:.1f} meets >=60 threshold)"
                reason = (
                    f"[CONFIRMED-ADD] Verified absent from target_list.csv; confidence={conf}{avg_note}; "
                    f"{url_cnt} supporting URL(s), est. {sampled*SAMPLE_MULTIPLIER:,} new traffic. {row.reason}"
                )
                prio = score * 8.0 + sampled * 3.0 + url_cnt * 60.0
                _emit(
                    tgt, "ADD", level, score, url_cnt, sampled, reason,
                    priority_weight=prio, category="MISSED_ADD",
                )
            elif score >= HIGH_POTENTIAL_REVIEW_FLOOR:
                _queue_review(
                    tgt,
                    "HIGH_POTENTIAL_MISSED_REVIEW",
                    level,
                    score,
                    url_cnt,
                    sampled,
                    f"Uncertain missed opportunity (tier={tier}, confidence={conf}, score={score:.1f}); "
                    f"verify content/relevance before adding. {row.reason}",
                )

    # Sort final recommendations by practical priority (evidence + traffic impact)
    if rec_rows:
        rec_full = pd.DataFrame(rec_rows).sort_values(
            ["_priority", "sampled_count", "score"], ascending=[False, False, False]
        ).reset_index(drop=True)
        recommendations_df = rec_full[REQUIRED_RECOMMENDATION_COLUMNS].copy()
        recommendations_df["score"] = (
            recommendations_df["score"].round().clip(0, 100).astype("int64")
        )
    else:
        rec_full = pd.DataFrame(
            columns=REQUIRED_RECOMMENDATION_COLUMNS + ["_priority", "_category", "_irr_sampled"]
        )
        recommendations_df = pd.DataFrame(columns=REQUIRED_RECOMMENDATION_COLUMNS)

    if pending_rows:
        pending_review_df = pd.DataFrame(pending_rows).sort_values(
            ["estimated_traffic", "score"], ascending=[False, False]
        ).reset_index(drop=True)
    else:
        pending_review_df = pd.DataFrame(columns=PENDING_REVIEW_COLUMNS)

    # Honest separated traffic impact metrics (avoid conflating retained vs new traffic)
    def _cat_sum(cat: str, col: str) -> int:
        if rec_full.empty:
            return 0
        return int(rec_full.loc[rec_full["_category"] == cat, col].sum())

    remove_pure_irr_sampled = _cat_sum("REMOVE_PURE", "_irr_sampled")
    narrow_remove_irr_sampled = _cat_sum("NARROW_REMOVE", "_irr_sampled")
    narrow_retained_sampled = _cat_sum("NARROW_ADD", "sampled_count")
    missed_add_sampled = _cat_sum("MISSED_ADD", "sampled_count")

    summary = {
        "total_recommendations": int(len(recommendations_df)),
        "add_count": int((recommendations_df["action"] == "add").sum()) if not recommendations_df.empty else 0,
        "remove_count": int((recommendations_df["action"] == "remove").sum()) if not recommendations_df.empty else 0,
        "site_count": int((recommendations_df["level"] == "site").sum()) if not recommendations_df.empty else 0,
        "section_count": int((recommendations_df["level"] == "section").sum()) if not recommendations_df.empty else 0,
        "page_count": int((recommendations_df["level"] == "page").sum()) if not recommendations_df.empty else 0,
        "narrow_pairs": int((rec_full["_category"] == "NARROW_REMOVE").sum()) if not rec_full.empty else 0,
        "narrow_add_children": int((rec_full["_category"] == "NARROW_ADD").sum()) if not rec_full.empty else 0,
        "missed_add_count": int((rec_full["_category"] == "MISSED_ADD").sum()) if not rec_full.empty else 0,
        "pending_review_count": int(len(pending_review_df)),
        "remove_pure_wasted_sampled": remove_pure_irr_sampled,
        "remove_pure_wasted_est": remove_pure_irr_sampled * SAMPLE_MULTIPLIER,
        "narrow_wasted_sampled": narrow_remove_irr_sampled,
        "narrow_wasted_est": narrow_remove_irr_sampled * SAMPLE_MULTIPLIER,
        "total_wasted_removed_sampled": remove_pure_irr_sampled + narrow_remove_irr_sampled,
        "total_wasted_removed_est": (remove_pure_irr_sampled + narrow_remove_irr_sampled) * SAMPLE_MULTIPLIER,
        "narrow_retained_sampled": narrow_retained_sampled,
        "narrow_retained_est": narrow_retained_sampled * SAMPLE_MULTIPLIER,
        "net_new_add_sampled": missed_add_sampled,
        "net_new_add_est": missed_add_sampled * SAMPLE_MULTIPLIER,
        "duplicate_count": int(len(recommendations_df) - recommendations_df["target"].str.lower().nunique()) if not recommendations_df.empty else 0,
    }

    return {
        "recommendations_df": recommendations_df,
        "pending_review_df": pending_review_df,
        "summary": summary,
    }


def save_recommendations(
    rec_bundle: Dict[str, object],
    recommendations_path: Path | str = DEFAULT_RECOMMENDATIONS_PATH,
    pending_review_path: Optional[Path | str] = DEFAULT_PENDING_REVIEW_PATH,
) -> None:
    """Save outputs/recommendations.csv (exact schema) and pending human-review CSV."""
    rec_path = Path(recommendations_path)
    rec_path.parent.mkdir(parents=True, exist_ok=True)
    rec_bundle["recommendations_df"].to_csv(rec_path, index=False)

    if pending_review_path is not None:
        rev_path = Path(pending_review_path)
        rev_path.parent.mkdir(parents=True, exist_ok=True)
        rec_bundle["pending_review_df"].to_csv(rev_path, index=False)


def run_from_saved_outputs(
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    data_dir: Path | str = DEFAULT_DATA_DIR,
) -> Dict[str, object]:
    """Load Phase 5/6 saved CSVs and generate Phase 7 deliverables cleanly."""
    out_p = Path(output_dir)
    data_p = Path(data_dir)
    ta_df = pd.read_csv(out_p / "match_audit_targets.csv")
    mo_df = pd.read_csv(out_p / "missed_opportunities.csv")
    sm_df = pd.read_csv(out_p / "scored_matches.csv")
    ml_df = pd.read_csv(data_p / "match_log.csv")
    t_df = pd.read_csv(data_p / "target_list.csv")

    bundle = generate_recommendations(ta_df, mo_df, sm_df, ml_df, t_df)
    save_recommendations(
        bundle,
        recommendations_path=out_p / "recommendations.csv",
        pending_review_path=out_p / "recommendations_pending_review.csv",
    )
    return bundle


if __name__ == "__main__":
    result = run_from_saved_outputs()
    s = result["summary"]
    print("=== ContextIQ Phase 7: Recommendation Engine Summary ===")
    print(f"Total actionable recommendations: {s['total_recommendations']}")
    print(f"  Actions: ADD={s['add_count']} (narrow_replacements={s['narrow_add_children']}, net_new_missed={s['missed_add_count']}) | REMOVE={s['remove_count']} (pure={s['remove_count'] - s['narrow_pairs']}, narrow_parents={s['narrow_pairs']})")
    print(f"  Levels:  SITE={s['site_count']} | SECTION={s['section_count']} | PAGE={s['page_count']}")
    print(f"Pending human review queue:       {s['pending_review_count']} items")
    print("\nSeparated Traffic Impact (10x scaling):")
    print(f"  Irrelevant waste eliminated (pure REMOVE):  {s['remove_pure_wasted_sampled']:,} sampled (est. {s['remove_pure_wasted_est']:,})")
    print(f"  Irrelevant waste eliminated (NARROW REMOVE):{s['narrow_wasted_sampled']:,} sampled (est. {s['narrow_wasted_est']:,})")
    print(f"  TOTAL waste eliminated:                     {s['total_wasted_removed_sampled']:,} sampled (est. {s['total_wasted_removed_est']:,})")
    print(f"  Relevant traffic RETAINED (NARROW ADD):     {s['narrow_retained_sampled']:,} sampled (est. {s['narrow_retained_est']:,})")
    print(f"  Net-NEW missed traffic (MISSED ADD):        {s['net_new_add_sampled']:,} sampled (est. {s['net_new_add_est']:,})")

    print("\nTop 10 Actionable Recommendations:")
    for i, r in result["recommendations_df"].head(10).iterrows():
        print(
            f"  {i+1:2d}. [{r['action']:6s} | {r['level']:7s} | score={r['score']:4.1f} | urls={r['url_count']:4d} | n={r['sampled_count']:6,}] {r['target']}\n"
            f"       {r['reason']}"
        )

    print("\nPending Human Review Breakdown:")
    if not result["pending_review_df"].empty:
        print(result["pending_review_df"]["review_type"].value_counts().to_string())
