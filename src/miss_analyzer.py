"""
miss_analyzer.py — Phase 6 (Task 4): Missed Opportunity Discovery for ContextIQ.

Analyzes all 10,000 URLs in miss_log.csv using the existing URL processor,
hybrid relevance scorer, scoring thresholds, and strict path-boundary target
matcher (reusing Phase 2, 3, 4, and 5 components consistently).

Discovers missed targeting opportunities at three evidence-based levels:
  - SITE:    Only when >=3 qualifying URLs exist on the exact host, broad
             host relevance holds (no mixed/off-topic portals), and <=25% of
             observed host URLs in miss_log are irrelevant.
  - SECTION: When >=2 qualifying URLs share a meaningful non-generic section
             path and <=35% of observed URLs in that section are irrelevant.
  - PAGE:    When relevance is isolated to a single webpage (avoids
             overgeneralizing from one URL).

Exports:
  - outputs/scored_misses.csv        (EXACT required schema: url, score, scored_from, reason)
  - outputs/missed_opportunities.csv (intermediate evidence table for Phase 7 & dashboard)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Set

import pandas as pd

from src.data_loader import SAMPLE_MULTIPLIER
from src.match_auditor import TargetMatcher, _apply_crawl_overrides
from src.relevance_scorer import (
    HybridRelevanceScorer,
    IRRELEVANT_THRESHOLD,
    OFF_TOPIC_HOSTS,
    RELEVANT_THRESHOLD,
)
from src.url_processor import extract_url_features, normalize_url


DEFAULT_SCORED_MISSES_PATH = (
    Path(__file__).resolve().parent.parent / "outputs" / "scored_misses.csv"
)
DEFAULT_MISSED_OPPS_PATH = (
    Path(__file__).resolve().parent.parent / "outputs" / "missed_opportunities.csv"
)

REQUIRED_SCORED_MISSES_COLUMNS = ["url", "score", "scored_from", "reason"]

# Minimum score for secondary high-potential Review opportunities (labeled separately!)
HIGH_POTENTIAL_REVIEW_FLOOR = 48.0

# Multi-topic portals & lifestyle brands where promoting the entire SITE risks massive waste
MULTI_TOPIC_PORTALS: Set[str] = {
    "yahoo.com", "finance.yahoo.com", "ca.finance.yahoo.com", "nypost.com",
    "nytimes.com", "wsj.com", "usatoday.com", "cbsnews.com", "cnbc.com",
    "forbes.com", "businessinsider.com", "chicagotribune.com", "boston.com",
    "bostonherald.com", "dallasnews.com", "courant.com", "aol.com",
    "huffpost.com", "dailymail.com", "boredpanda.com", "2.boredpanda.com",
    "buzzfeed.com", "goodhousekeeping.com", "countryliving.com",
    "housebeautiful.com", "thepioneerwoman.com", "realsimple.com",
    "popularmechanics.com", "bestlifeonline.com", "southernliving.com",
    "townandcountrymag.com", "vice.com", "cnet.com", "wlos.com", "kristv.com",
    "thestreet.com", "foxnews.com", "foxbusiness.com",
} | OFF_TOPIC_HOSTS

# Generic path segments that are too vague to recommend as standalone SECTION targets
GENERIC_SECTION_SEGMENTS: Set[str] = {
    "article", "articles", "story", "stories", "post", "posts", "entry",
    "news", "video", "videos", "video-page", "watch", "wiki", "life",
    "lifestyle", "en", "us", "amp", "p", "a", "g", "content", "digest",
    "featured", "latest", "trending", "topics", "topic", "category", "tag",
    "blog", "blogs", "2024", "2025", "2026", "2027",
}

_CONF_MULTIPLIER = {"HIGH": 1.10, "MEDIUM": 1.00, "LOW": 0.90}


def _is_meaningful_section(section_path: str) -> bool:
    """Return True if a section path (host/seg1[/seg2]) is specific enough to target."""
    parts = [p for p in section_path.split("/") if p]
    if len(parts) < 2:
        return False
    # Reject year-only sections (e.g., host/2026) and generic containers
    last_seg = parts[-1].lower()
    if last_seg.isdigit() or last_seg in GENERIC_SECTION_SEGMENTS:
        return False
    if len(parts) == 2 and parts[1].lower() in GENERIC_SECTION_SEGMENTS:
        return False
    # Reject URLs where the last segment looks like a full article slug with numeric ID
    if len(last_seg) >= 35 or (last_seg.endswith(".html") or last_seg.endswith(".php")):
        return False
    return True


def _priority_score(
    avg_score: float, url_count: int, sampled_count: int, confidence: str
) -> float:
    """Transparent composite ranking metric combining relevance, breadth, traffic, and confidence."""
    conf_mult = _CONF_MULTIPLIER.get(confidence, 1.0)
    breadth_bonus = min(20.0, math.log2(1 + url_count) * 6.0)
    traffic_bonus = min(25.0, math.log10(1 + sampled_count * SAMPLE_MULTIPLIER) * 7.5)
    return round((avg_score * 0.65 + breadth_bonus + traffic_bonus) * conf_mult, 2)


def _group_confidence(avg_score: float, url_count: int, tier: str) -> str:
    """Assign transparent confidence label to an opportunity recommendation."""
    if tier == "CONFIRMED_RELEVANT" and (avg_score >= 65.0 or url_count >= 2):
        return "HIGH"
    if tier == "CONFIRMED_RELEVANT" or (url_count >= 2 and avg_score >= 52.0):
        return "MEDIUM"
    return "LOW"


def analyze_misses(
    miss_df: pd.DataFrame,
    target_df: pd.DataFrame,
    scorer: Optional[HybridRelevanceScorer] = None,
    crawl_log_df: Optional[pd.DataFrame] = None,
) -> Dict[str, object]:
    """
    Analyze all records in miss_log.csv and discover SITE/SECTION/PAGE opportunities.

    Returns a dictionary containing:
      - scored_misses_full:    All miss URLs with full scoring + matching columns
      - scored_misses_csv:     Exact 4-column deliverable (url, score, scored_from, reason)
      - opportunities_df:      Intermediate deduplicated opportunity table with evidence
      - summary:               Aggregate miss-analysis statistics dictionary
    """
    if miss_df is None or miss_df.empty:
        empty_csv = pd.DataFrame(columns=REQUIRED_SCORED_MISSES_COLUMNS)
        return {
            "scored_misses_full": empty_csv.copy(),
            "scored_misses_csv": empty_csv,
            "opportunities_df": pd.DataFrame(),
            "summary": {
                "total_urls": 0,
                "relevant_urls": 0,
                "review_urls": 0,
                "irrelevant_urls": 0,
                "already_targeted_urls": 0,
                "qualifying_relevant_urls": 0,
                "qualifying_review_urls": 0,
                "total_opportunities": 0,
                "site_opportunities": 0,
                "section_opportunities": 0,
                "page_opportunities": 0,
                "total_opportunity_sampled_traffic": 0,
                "total_opportunity_est_traffic": 0,
            },
        }

    active_scorer = scorer or HybridRelevanceScorer(enable_semantic=False)
    targets = (
        target_df["target"].tolist()
        if (target_df is not None and "target" in target_df.columns)
        else []
    )
    matcher = TargetMatcher(targets)
    existing_target_norms: Set[str] = {normalize_url(t)[0] for t in targets if isinstance(t, str) and t.strip()}

    # 1. Score all missed URLs consistently using the shared hybrid scorer
    scored = active_scorer.score_dataframe(miss_df, url_col="url")
    scored = _apply_crawl_overrides(scored, crawl_log_df)

    # 2. Extract URL fields & verify target-list absence with strict path-boundary rules
    hosts: List[str] = []
    root_domains: List[str] = []
    section_l1s: List[str] = []
    section_l2s: List[str] = []
    is_opaques: List[bool] = []
    is_non_us: List[bool] = []
    already_targeted: List[bool] = []
    matched_existing: List[str] = []

    for u in scored["url"]:
        feat = extract_url_features(u)
        hosts.append(feat.host)
        root_domains.append(feat.root_domain)
        section_l1s.append(feat.section_l1)
        section_l2s.append(feat.section_l2)
        is_opaques.append(feat.is_opaque)
        is_non_us.append(feat.is_non_us_tld)
        tgt, _ = matcher.match_url(u)
        already_targeted.append(tgt is not None)
        matched_existing.append(tgt if tgt is not None else "")

    scored["host"] = hosts
    scored["root_domain"] = root_domains
    scored["section_l1"] = section_l1s
    scored["section_l2"] = section_l2s
    scored["is_opaque"] = is_opaques
    scored["is_non_us_tld"] = is_non_us
    scored["already_targeted"] = already_targeted
    scored["existing_target_match"] = matched_existing
    scored["estimated_traffic"] = scored["sampled_count"].astype("int64") * SAMPLE_MULTIPLIER

    # 3. Select qualifying opportunity URLs (exclude already targeted, non-US, opaque, off-topic/humor traps)
    has_trap_flag = scored["reason"].str.contains("Off-topic/trap", case=False, na=False)
    is_humor_domain = scored["host"].isin({"boredpanda.com", "2.boredpanda.com", "buzzfeed.com", "dailymotion.com"})
    is_generic_lifestyle_health = scored["url"].str.contains(
        r"/(?:health|what-to-buy|life/travel|entertaining/holidays|celebrities|sports|gaming|recipes)/",
        case=False,
        regex=True,
        na=False,
    )

    confirmed_mask = (
        (~scored["already_targeted"])
        & (scored["score"] >= RELEVANT_THRESHOLD)
        & (~scored["is_non_us_tld"])
        & (~has_trap_flag)
    )
    high_review_mask = (
        (~scored["already_targeted"])
        & (scored["score"] >= HIGH_POTENTIAL_REVIEW_FLOOR)
        & (scored["score"] < RELEVANT_THRESHOLD)
        & (~scored["is_opaque"])
        & (~scored["is_non_us_tld"])
        & (~has_trap_flag)
        & (~is_humor_domain)
        & (~is_generic_lifestyle_health)
    )

    qual = scored.loc[confirmed_mask | high_review_mask].copy()
    qual["opportunity_tier"] = qual["score"].apply(
        lambda s: "CONFIRMED_RELEVANT" if s >= RELEVANT_THRESHOLD else "HIGH_POTENTIAL_REVIEW"
    )

    # Precompute full host & section statistics across ALL miss_log URLs to avoid overgeneralizing
    host_total_counts = scored.groupby("host")["url"].count().to_dict()
    host_irr_counts = scored[scored["band"] == "Irrelevant"].groupby("host")["url"].count().to_dict()
    host_avg_scores = scored.groupby("host")["score"].mean().to_dict()

    sec2_total_counts = scored.groupby("section_l2")["url"].count().to_dict()
    sec2_irr_counts = scored[scored["band"] == "Irrelevant"].groupby("section_l2")["url"].count().to_dict()

    sec1_total_counts = scored.groupby("section_l1")["url"].count().to_dict()
    sec1_irr_counts = scored[scored["band"] == "Irrelevant"].groupby("section_l1")["url"].count().to_dict()

    # 4. Evidence-based hierarchical grouping: SITE -> SECTION (l2, then l1) -> PAGE
    opp_rows: List[Dict[str, object]] = []
    consumed_urls: Set[str] = set()
    emitted_targets: Set[str] = set()

    def _add_opportunity(
        proposed_target: str,
        level: str,
        grp: pd.DataFrame,
        note: str,
    ) -> None:
        norm_t = normalize_url(proposed_target)[0]
        if not norm_t or norm_t in emitted_targets or norm_t in existing_target_norms:
            return
        # Ensure proposed target itself isn't already covered by an existing site/section target
        # (For PAGE/SECTION, double-check strict TargetMatcher)
        if matcher.match_url(proposed_target)[0] is not None:
            return

        emitted_targets.add(norm_t)
        for u in grp["url"]:
            consumed_urls.add(u)

        url_cnt = int(len(grp))
        sampled_sum = int(grp["sampled_count"].sum())
        est_traffic = sampled_sum * SAMPLE_MULTIPLIER
        avg_s = round(float(grp["score"].mean()), 1)
        max_s = round(float(grp["score"].max()), 1)
        has_confirmed = bool((grp["opportunity_tier"] == "CONFIRMED_RELEVANT").any())
        tier = "CONFIRMED_RELEVANT" if has_confirmed else "HIGH_POTENTIAL_REVIEW"
        conf = _group_confidence(avg_s, url_cnt, tier)
        prio = _priority_score(avg_s, url_cnt, sampled_sum, conf)

        sample_urls = " | ".join(
            grp.sort_values(["score", "sampled_count"], ascending=False)["url"].head(3).tolist()
        )
        rep_url = grp.sort_values(["score", "sampled_count"], ascending=False).iloc[0]["url"]

        opp_rows.append(
            {
                "url": rep_url,
                "score": avg_s,
                "max_score": max_s,
                "band": "Relevant" if avg_s >= RELEVANT_THRESHOLD else "Review",
                "opportunity_tier": tier,
                "confidence": conf,
                "sampled_count": sampled_sum,
                "estimated_traffic": est_traffic,
                "url_count": url_cnt,
                "proposed_target": proposed_target,
                "proposed_level": level,
                "priority_score": prio,
                "supporting_urls": sample_urls,
                "reason": note,
            }
        )

    # Pass A: SITE-level opportunities (strict broad-relevance evidence!)
    for host, grp in qual.groupby("host"):
        if not host or host in MULTI_TOPIC_PORTALS:
            continue
        if len(grp) < 3:
            continue
        total_h = host_total_counts.get(host, len(grp))
        irr_h = host_irr_counts.get(host, 0)
        irr_share_h = irr_h / max(1, total_h)
        qual_share_h = len(grp) / max(1, total_h)
        avg_h = host_avg_scores.get(host, 0.0)

        if qual_share_h >= 0.60 and irr_share_h <= 0.25 and avg_h >= 52.0:
            _add_opportunity(
                proposed_target=host,
                level="SITE",
                grp=grp,
                note=(
                    f"Broad site relevance: {len(grp)}/{total_h} observed URLs qualify "
                    f"({qual_share_h*100:.0f}%, avg score {grp['score'].mean():.1f}, "
                    f"irrelevant={irr_h}); est. traffic {int(grp['sampled_count'].sum())*SAMPLE_MULTIPLIER:,}."
                ),
            )

    # Pass B1: SECTION-level (depth-2, e.g., elledecor.com/design-decorate/room-ideas)
    rem = qual[~qual["url"].isin(consumed_urls)]
    for sec2, grp in rem.groupby("section_l2"):
        if len(grp) < 2 or not _is_meaningful_section(sec2):
            continue
        if "/" not in sec2:
            continue
        total_s = sec2_total_counts.get(sec2, len(grp))
        irr_s = sec2_irr_counts.get(sec2, 0)
        if irr_s / max(1, total_s) <= 0.35 and grp["score"].mean() >= 50.0:
            _add_opportunity(
                proposed_target=sec2,
                level="SECTION",
                grp=grp,
                note=(
                    f"Section cluster ({len(grp)} supporting URLs, {irr_s} irrelevant out of {total_s} observed; "
                    f"avg score {grp['score'].mean():.1f}); est. traffic {int(grp['sampled_count'].sum())*SAMPLE_MULTIPLIER:,}."
                ),
            )

    # Pass B2: SECTION-level (depth-1, e.g., yahoo.com/finance -> check non-generic!)
    rem = qual[~qual["url"].isin(consumed_urls)]
    for sec1, grp in rem.groupby("section_l1"):
        if len(grp) < 2 or not _is_meaningful_section(sec1):
            continue
        if "/" not in sec1:
            continue
        total_s = sec1_total_counts.get(sec1, len(grp))
        irr_s = sec1_irr_counts.get(sec1, 0)
        if irr_s / max(1, total_s) <= 0.35 and grp["score"].mean() >= 50.0:
            _add_opportunity(
                proposed_target=sec1,
                level="SECTION",
                grp=grp,
                note=(
                    f"Section cluster ({len(grp)} supporting URLs, {irr_s} irrelevant out of {total_s} observed; "
                    f"avg score {grp['score'].mean():.1f}); est. traffic {int(grp['sampled_count'].sum())*SAMPLE_MULTIPLIER:,}."
                ),
            )

    # Pass C: PAGE-level isolated opportunities (never overgeneralize 1 URL to a site or section!)
    rem = qual[~qual["url"].isin(consumed_urls)]
    for _, row in rem.sort_values(["score", "sampled_count"], ascending=False).iterrows():
        single_df = pd.DataFrame([row])
        tier_label = (
            "Confirmed Relevant missed page"
            if row["opportunity_tier"] == "CONFIRMED_RELEVANT"
            else "High-potential Review page (verify before adding)"
        )
        _add_opportunity(
            proposed_target=row["url"],
            level="PAGE",
            grp=single_df,
            note=f"{tier_label}; isolated evidence (score={row['score']:.1f}, n={int(row['sampled_count'])}) — {row['reason']}",
        )

    opportunities_df = pd.DataFrame(opp_rows)
    if not opportunities_df.empty:
        opportunities_df = opportunities_df.sort_values(
            ["priority_score", "estimated_traffic", "score"],
            ascending=[False, False, False],
        ).reset_index(drop=True)

    # 5. Exact required deliverable scored_misses.csv (integer scores 0-100 on export)
    scored_misses_csv = scored[REQUIRED_SCORED_MISSES_COLUMNS].copy()
    scored_misses_csv["score"] = (
        scored_misses_csv["score"].round().clip(0, 100).astype("int64")
    )

    summary = {
        "total_urls": int(len(scored)),
        "relevant_urls": int((scored["band"] == "Relevant").sum()),
        "review_urls": int((scored["band"] == "Review").sum()),
        "irrelevant_urls": int((scored["band"] == "Irrelevant").sum()),
        "already_targeted_urls": int(scored["already_targeted"].sum()),
        "qualifying_relevant_urls": int(confirmed_mask.sum()),
        "qualifying_review_urls": int(high_review_mask.sum()),
        "total_opportunities": int(len(opportunities_df)),
        "site_opportunities": int((opportunities_df["proposed_level"] == "SITE").sum()) if not opportunities_df.empty else 0,
        "section_opportunities": int((opportunities_df["proposed_level"] == "SECTION").sum()) if not opportunities_df.empty else 0,
        "page_opportunities": int((opportunities_df["proposed_level"] == "PAGE").sum()) if not opportunities_df.empty else 0,
        "total_opportunity_sampled_traffic": int(opportunities_df["sampled_count"].sum()) if not opportunities_df.empty else 0,
        "total_opportunity_est_traffic": int(opportunities_df["estimated_traffic"].sum()) if not opportunities_df.empty else 0,
        "relevant_sampled_traffic": int(scored.loc[scored["band"] == "Relevant", "sampled_count"].sum()),
        "review_sampled_traffic": int(scored.loc[scored["band"] == "Review", "sampled_count"].sum()),
        "irrelevant_sampled_traffic": int(scored.loc[scored["band"] == "Irrelevant", "sampled_count"].sum()),
    }

    return {
        "scored_misses_full": scored,
        "scored_misses_csv": scored_misses_csv,
        "opportunities_df": opportunities_df,
        "summary": summary,
    }


def save_miss_analysis_outputs(
    analysis_bundle: Dict[str, object],
    scored_misses_path: Path | str = DEFAULT_SCORED_MISSES_PATH,
    missed_opps_path: Path | str = DEFAULT_MISSED_OPPS_PATH,
) -> None:
    """Save scored_misses.csv (exact schema) and missed_opportunities.csv (intermediate evidence)."""
    sm_path = Path(scored_misses_path)
    sm_path.parent.mkdir(parents=True, exist_ok=True)
    analysis_bundle["scored_misses_csv"].to_csv(sm_path, index=False)

    op_path = Path(missed_opps_path)
    op_path.parent.mkdir(parents=True, exist_ok=True)
    analysis_bundle["opportunities_df"].to_csv(op_path, index=False)


if __name__ == "__main__":
    from src.data_loader import load_all_datasets

    bundle = load_all_datasets()
    scorer = HybridRelevanceScorer(enable_semantic=False)
    res = analyze_misses(bundle["miss_df"], bundle["target_df"], scorer=scorer)
    save_miss_analysis_outputs(res)

    s = res["summary"]
    print("=== ContextIQ Phase 6: Missed Opportunity Discovery Summary ===")
    print(f"Analyzed URLs:             {s['total_urls']:,}")
    print(f"Relevant (>=60):           {s['relevant_urls']:,} | sampled={s['relevant_sampled_traffic']:,} (est. {s['relevant_sampled_traffic']*10:,})")
    print(f"Review (35-59.9):          {s['review_urls']:,} | sampled={s['review_sampled_traffic']:,} (est. {s['review_sampled_traffic']*10:,})")
    print(f"Irrelevant (<35):          {s['irrelevant_urls']:,} | sampled={s['irrelevant_sampled_traffic']:,} (est. {s['irrelevant_sampled_traffic']*10:,})")
    print(f"Already matched by list:   {s['already_targeted_urls']}")
    print(f"Qualifying opportunities:  {s['qualifying_relevant_urls']} Confirmed Relevant + {s['qualifying_review_urls']} High-Potential Review")
    print(
        f"Grouped recommendations:   {s['total_opportunities']} "
        f"(SITE={s['site_opportunities']}, SECTION={s['section_opportunities']}, PAGE={s['page_opportunities']})"
    )
    print(
        f"Opportunity traffic:       {s['total_opportunity_sampled_traffic']:,} sampled "
        f"(est. {s['total_opportunity_est_traffic']:,} full traffic)"
    )

    print("\nTop 20 Missed Opportunities:")
    for i, r in res["opportunities_df"].head(20).iterrows():
        print(
            f"  {i+1:2d}. [{r['proposed_level']:7s} | {r['opportunity_tier']:21s} | P={r['priority_score']:5.1f} | "
            f"score={r['score']:4.1f} | urls={r['url_count']} | est={r['estimated_traffic']:,}] {r['proposed_target']}"
        )
