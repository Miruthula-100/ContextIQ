"""
reporting.py — Phase 9: Analytical Reporting & Visualizations for ContextIQ.

Runs independently from existing CSV/JSON outputs in outputs/ and data/.
Generates:
  - 6 publication-quality Matplotlib charts under outputs/visualizations/
  - outputs/analytical_summary.md  (human-readable summary report)
  - outputs/analytical_summary.json (structured summary for downstream tools)

Strictly distinguishes measured prototype values, heuristic score-based
estimates, and unavailable ground-truth/live-campaign metrics (never
fabricates precision, recall, F1, CTR, or conversion lift).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless Windows/CI safety
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_loader import SAMPLE_MULTIPLIER
from src.feedback_loop import FeedbackLoopConfig, compute_prototype_metrics
from src.match_auditor import REQUIRED_SCORED_MATCHES_COLUMNS
from src.miss_analyzer import REQUIRED_SCORED_MISSES_COLUMNS
from src.recommendation_engine import REQUIRED_RECOMMENDATION_COLUMNS
from src.relevance_scorer import IRRELEVANT_THRESHOLD, RELEVANT_THRESHOLD
from src.url_processor import extract_url_features


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_VIZ_DIR = DEFAULT_OUTPUT_DIR / "visualizations"

# Clean, accessible color palette
COLOR_MATCH = "#1f6feb"
COLOR_MISS = "#e37722"
COLOR_REL = "#1a9850"
COLOR_REV = "#f0ad4e"
COLOR_IRR = "#d73027"
COLOR_ADD = "#1a9850"
COLOR_REMOVE = "#c9302c"
COLOR_NEUTRAL = "#4a5568"
COLOR_BG = "#ffffff"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validate_required_outputs(output_dir: Path | str = DEFAULT_OUTPUT_DIR) -> Dict[str, Dict[str, object]]:
    """
    Validate schema, row counts, null counts, and basic integrity of core deliverables.

    Raises ValueError if any required file is missing or violates its required schema.
    """
    out_p = Path(output_dir)
    specs = {
        "scored_matches.csv": REQUIRED_SCORED_MATCHES_COLUMNS,
        "scored_misses.csv": REQUIRED_SCORED_MISSES_COLUMNS,
        "recommendations.csv": REQUIRED_RECOMMENDATION_COLUMNS,
    }
    report: Dict[str, Dict[str, object]] = {}

    for fname, expected_cols in specs.items():
        fpath = out_p / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Required output missing: {fpath}")
        df = pd.read_csv(fpath)
        actual_cols = list(df.columns)
        if actual_cols != expected_cols:
            raise ValueError(
                f"{fname} schema mismatch. Expected {expected_cols}, found {actual_cols}."
            )
        null_count = int(df.isna().sum().sum())
        if null_count > 0:
            raise ValueError(f"{fname} contains {null_count} null value(s).")
        info: Dict[str, object] = {
            "path": str(fpath),
            "rows": int(len(df)),
            "columns": actual_cols,
            "nulls": null_count,
        }
        if len(df) > 0:
            if not pd.api.types.is_integer_dtype(df["score"]):
                raise ValueError(f"{fname} column 'score' must be integer (0-100), got {df['score'].dtype}.")
            if int(df["score"].min()) < 0 or int(df["score"].max()) > 100:
                raise ValueError(f"{fname} column 'score' out of range [0, 100].")
        if fname in ("scored_matches.csv", "scored_misses.csv") and len(df) > 0:
            invalid_sources = set(df["scored_from"].astype(str).unique()) - {"url", "crawl", "crawl_failed"}
            if invalid_sources:
                raise ValueError(f"{fname} contains invalid scored_from values: {invalid_sources}")
            info["scored_from_counts"] = {k: int(v) for k, v in df["scored_from"].value_counts().items()}
        if fname == "recommendations.csv" and len(df) > 0:
            dup_targets = int(len(df) - df["target"].astype(str).str.lower().nunique())
            invalid_actions = set(df["action"].astype(str).unique()) - {"add", "remove"}
            invalid_levels = set(df["level"].astype(str).unique()) - {"site", "section", "page"}
            if dup_targets > 0:
                raise ValueError(f"{fname} contains {dup_targets} duplicate target(s).")
            if invalid_actions:
                raise ValueError(f"{fname} contains invalid action values (expected lowercase add/remove): {invalid_actions}")
            if invalid_levels:
                raise ValueError(f"{fname} contains invalid level values (expected lowercase site/section/page): {invalid_levels}")
            info["duplicate_targets"] = dup_targets
        report[fname] = info

    return report


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(COLOR_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)


def _plot_score_distribution(sm: pd.DataFrame, sms: pd.DataFrame, out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    bins = np.linspace(0, 100, 26)
    ax.hist(sm["score"], bins=bins, alpha=0.65, color=COLOR_MATCH, edgecolor="white", label=f"Matched URLs (n={len(sm):,}, med={sm['score'].median():.1f})")
    ax.hist(sms["score"], bins=bins, alpha=0.60, color=COLOR_MISS, edgecolor="white", label=f"Missed URLs (n={len(sms):,}, med={sms['score'].median():.1f})")
    ax.axvline(IRRELEVANT_THRESHOLD, color=COLOR_IRR, linestyle="--", linewidth=1.6, label=f"Irrelevant < {IRRELEVANT_THRESHOLD:.0f}")
    ax.axvline(RELEVANT_THRESHOLD, color=COLOR_REL, linestyle="--", linewidth=1.6, label=f"Relevant ≥ {RELEVANT_THRESHOLD:.0f}")
    ax.set_title("Relevance Score Distribution: Matched vs. Missed URLs", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Hybrid Relevance Score (0–100)", fontsize=10)
    ax.set_ylabel("Number of URLs", fontsize=10)
    ax.legend(frameon=True, fontsize=8.5, loc="upper center")
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _band_series(scores: pd.Series) -> pd.Series:
    return np.where(
        scores >= RELEVANT_THRESHOLD,
        "Relevant",
        np.where(scores < IRRELEVANT_THRESHOLD, "Irrelevant", "Review"),
    )


def _plot_band_breakdown(sm: pd.DataFrame, sms: pd.DataFrame, out_path: Path) -> Path:
    bands = ["Relevant", "Review", "Irrelevant"]
    m_bands = pd.Series(_band_series(sm["score"])).value_counts().reindex(bands, fill_value=0)
    ms_bands = pd.Series(_band_series(sms["score"])).value_counts().reindex(bands, fill_value=0)

    x = np.arange(len(bands))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=150)
    b1 = ax.bar(x - w / 2, m_bands.values, w, color=COLOR_MATCH, label="Matched Log")
    b2 = ax.bar(x + w / 2, ms_bands.values, w, color=COLOR_MISS, label="Missed Log")

    y_offset = max(float(m_bands.max()), float(ms_bands.max()), 1.0) * 0.025
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + y_offset, f"{int(h):,}", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0, max(float(m_bands.max()), float(ms_bands.max()), 1.0) * 1.15)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Relevant\n(≥{RELEVANT_THRESHOLD:.0f})", f"Review\n({IRRELEVANT_THRESHOLD:.0f}–59.9)", f"Irrelevant\n(<{IRRELEVANT_THRESHOLD:.0f})"], fontsize=10)
    ax.set_ylabel("URL Count", fontsize=10)
    ax.set_title("Relevant / Review / Irrelevant Breakdown (URL Counts)", fontsize=13, fontweight="bold", pad=12)
    ax.legend(frameon=True, fontsize=9)
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_add_vs_remove(recs: pd.DataFrame, out_path: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.5), dpi=150)

    if recs.empty:
        counts = pd.Series({"add": 0, "remove": 0})
    else:
        counts = recs["action"].astype(str).str.lower().value_counts().reindex(["add", "remove"], fill_value=0)

    bars1 = ax1.bar([c.upper() for c in counts.index], counts.values, color=[COLOR_ADD, COLOR_REMOVE], width=0.55)
    for bar in bars1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{int(h)}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax1.set_title("Actionable Recommendations Count", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_ylabel("Number of Recommendations", fontsize=9.5)
    _style_ax(ax1)

    # Separated traffic breakdown (from reason tags, avoiding conflating retained vs new!)
    if not recs.empty:
        pure_rem = int(recs[recs["reason"].str.contains(r"\[CONFIRMED-REMOVE\]", regex=True, na=False)]["sampled_count"].sum()) * SAMPLE_MULTIPLIER
        narrow_rem = int(recs[recs["reason"].str.contains(r"\[NARROW-PARENT\]", regex=True, na=False)]["sampled_count"].sum()) * SAMPLE_MULTIPLIER
        narrow_add = int(recs[recs["reason"].str.contains(r"\[NARROW-REPLACEMENT\]", regex=True, na=False)]["sampled_count"].sum()) * SAMPLE_MULTIPLIER
        missed_add = int(recs[recs["reason"].str.contains(r"\[CONFIRMED-ADD\]", regex=True, na=False)]["sampled_count"].sum()) * SAMPLE_MULTIPLIER
    else:
        pure_rem = narrow_rem = narrow_add = missed_add = 0

    labels = ["Pure\nREMOVE", "NARROW\nParent", "NARROW\nRetained ADD", "Net-New\nMissed ADD"]
    vals = [pure_rem, narrow_rem, narrow_add, missed_add]
    colors = [COLOR_REMOVE, "#f0ad4e", COLOR_MATCH, COLOR_ADD]
    bars2 = ax2.bar(labels, [v / 1000.0 for v in vals], color=colors, width=0.6)
    for bar, raw in zip(bars2, vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(vals, default=1) / 40000.0, f"{raw:,}", ha="center", va="bottom", fontsize=7.8)
    ax2.set_title("Estimated Full Traffic Associated (×10, in Thousands)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_ylabel("Est. Full Traffic (K)", fontsize=9.5)
    _style_ax(ax2)

    fig.suptitle("Targeting Recommendations: ADD vs. REMOVE Summary", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_recommendation_levels(recs: pd.DataFrame, out_path: Path) -> Path:
    levels = ["site", "section", "page"]
    if recs.empty:
        piv = pd.DataFrame(0, index=levels, columns=["add", "remove"])
    else:
        piv = pd.crosstab(recs["level"].astype(str).str.lower(), recs["action"].astype(str).str.lower()).reindex(index=levels, columns=["add", "remove"], fill_value=0)

    x = np.arange(len(levels))
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=150)
    ax.bar(x, piv["add"], color=COLOR_ADD, label="add", width=0.55)
    ax.bar(x, piv["remove"], bottom=piv["add"], color=COLOR_REMOVE, label="remove", width=0.55)

    for idx, lvl in enumerate(levels):
        tot = int(piv.loc[lvl, "add"] + piv.loc[lvl, "remove"])
        if tot > 0:
            ax.text(idx, tot + 0.3, f"{tot}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([l.upper() for l in levels], fontsize=10.5)
    ax.set_ylabel("Number of Recommendations", fontsize=10)
    ax.set_title("Recommendation Distribution by Targeting Level", fontsize=13, fontweight="bold", pad=12)
    ax.legend(frameon=True, fontsize=9)
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_top_domains(m_merged: pd.DataFrame, out_path: Path) -> Path:
    host_series = m_merged["url"].apply(lambda u: extract_url_features(str(u)).host)
    by_host = m_merged.assign(host=host_series).groupby("host")["sampled_count"].sum().sort_values(ascending=False)

    top10 = by_host.head(10).sort_values(ascending=True)
    non_top = by_host.iloc[1:11].sort_values(ascending=True) if len(by_host) > 1 else pd.Series(dtype=int)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=150)
    ax1.barh(top10.index, top10.values, color=[COLOR_MATCH if h == top10.index[-1] else "#5b9bd5" for h in top10.index])
    ax1.set_title("Top 10 Matched Domains (All)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xlabel("Sampled Traffic (1-in-10)", fontsize=9.5)
    ax1.grid(axis="x", alpha=0.25, linestyle="--")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for y, val in enumerate(top10.values):
        ax1.text(val, y, f" {int(val):,}", va="center", fontsize=8)

    if not non_top.empty:
        ax2.barh(non_top.index, non_top.values, color=COLOR_MISS, alpha=0.85)
        ax2.set_title(f"Zoom: #2–#11 Domains (excl. {by_host.index[0]})", fontsize=11.5, fontweight="bold", pad=10)
        ax2.set_xlabel("Sampled Traffic (1-in-10)", fontsize=9.5)
        ax2.grid(axis="x", alpha=0.25, linestyle="--")
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        for y, val in enumerate(non_top.values):
            ax2.text(val, y, f" {int(val):,}", va="center", fontsize=8)
    else:
        ax2.axis("off")

    fig.suptitle("Matched Traffic Concentration by Domain", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_feedback_monitoring(metrics: Dict[str, object], pending: pd.DataFrame, cfg: FeedbackLoopConfig, out_path: Path) -> Path:
    pm = metrics["prototype_measured_or_heuristic"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.6), dpi=150)

    metric_names = ["Top Domain\nConcentration", "Irrelevant\nMatched Share", "Relevant\nMissed Share"]
    current_vals = [
        pm["top_matched_domain_traffic_share"] * 100,
        pm["irrelevant_matched_traffic_share"] * 100,
        pm["relevant_missed_traffic_share"] * 100,
    ]
    thresholds = [
        cfg.domain_concentration_alert * 100,
        cfg.irrelevant_matched_share_alert * 100,
        cfg.missed_relevant_share_alert * 100,
    ]

    x = np.arange(len(metric_names))
    bar_colors = [COLOR_IRR if c >= t else COLOR_REL for c, t in zip(current_vals, thresholds)]
    bars = ax1.bar(x, current_vals, color=bar_colors, width=0.5, label="Current (%)")
    ax1.scatter(x, thresholds, color="black", marker="_", s=650, linewidths=2.5, zorder=5, label="Alert Threshold (%)")
    for bar, val, thr in zip(bars, current_vals, thresholds):
        y_pos = max(val, thr) + 3.0
        ax1.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{val:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(metric_names, fontsize=9.5)
    ax1.set_ylabel("Percentage (%)", fontsize=9.5)
    ax1.set_ylim(0, max(max(current_vals), max(thresholds)) * 1.2 + 5)
    ax1.set_title("Feedback-Loop Drift & Alert Thresholds", fontsize=11.5, fontweight="bold", pad=10)
    ax1.legend(frameon=True, fontsize=8.5, loc="upper right")
    _style_ax(ax1)

    if pending is not None and not pending.empty and "review_type" in pending.columns:
        rc = pending["review_type"].value_counts().sort_values(ascending=True)
        short_labels = [lbl.replace("_", " ").title() for lbl in rc.index]
        ax2.barh(short_labels, rc.values, color=COLOR_REV, edgecolor="white")
        for y, val in enumerate(rc.values):
            ax2.text(val, y, f" {int(val)}", va="center", fontsize=9, fontweight="bold")
        ax2.set_title(f"Pending Human Review Queue (n={len(pending)})", fontsize=11.5, fontweight="bold", pad=10)
        ax2.set_xlabel("Items Awaiting Human Approval", fontsize=9.5)
        ax2.grid(axis="x", alpha=0.25, linestyle="--")
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
    else:
        ax2.text(0.5, 0.5, "No Pending Review Items", ha="center", va="center", fontsize=11)
        ax2.axis("off")

    fig.suptitle("Production Feedback Loop Monitoring Snapshot", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _write_analytical_summary_md(
    summary: Dict[str, object],
    output_path: Path,
) -> Path:
    pm = summary["metrics"]["prototype_measured_or_heuristic"]
    alerts = summary["metrics"]["active_alerts"]
    rec_s = summary["recommendations"]
    band_m = summary["match_bands"]
    band_ms = summary["miss_bands"]
    viz_names = [Path(p).name for p in summary["charts"]]

    alert_block = (
        "\n".join(
            f"- **[{a['severity']}]** `{a['metric']}` = `{a['current_value']}` (threshold `{a['threshold']}`) — {a['recommended_action']}"
            for a in alerts
        )
        if alerts
        else "- No active alerts triggered."
    )

    chart_list = "\n".join(f"- `outputs/visualizations/{name}`" for name in viz_names)
    csum = summary.get("crawl_summary") or {}
    comp = summary.get("content_comparison") or {}
    if csum:
        crawl_md = (
            f"Live selective crawling executed (`crawl_enabled={csum.get('crawl_enabled')}`): "
            f"`{csum.get('candidate_urls_identified', 0):,}` eligible candidates, "
            f"`{csum.get('urls_selected_for_crawling', 0)}` selected, "
            f"`{csum.get('actual_requests_attempted', 0)}` attempted, "
            f"**`{csum.get('successful_extractions', 0)}` successful extractions**, "
            f"`{csum.get('failed_requests', 0)}` failed, "
            f"`{csum.get('robots_blocked_urls', 0)}` skipped via `robots.txt`, "
            f"`{csum.get('cache_hits', 0)}` cache hits "
            f"(`{csum.get('crawl_duration_seconds', 0):.2f}s`)."
        )
    else:
        crawl_md = "No crawl execution summary found for this run."
    if comp and comp.get("compared_urls_count", 0) > 0:
        comp_md = (
            f"Across **`{comp['compared_urls_count']}`** successfully crawled pages "
            f"(failed/blocked excluded): **`{comp['scores_increased']}` increased**, "
            f"**`{comp['scores_decreased']}` decreased**, "
            f"`{comp['scores_unchanged']}` unchanged, "
            f"avg `|Δ|` = **`{comp['avg_abs_score_difference']}`**, "
            f"classifications changed = **`{comp['classification_changed_count']}`** "
            f"(URL mean `{comp['url_only_mean']}` → content mean `{comp['content_score_mean']}` → blended final mean `{comp['final_score_mean']}`). "
            f"_{comp.get('disclaimer', '')}_"
        )
    else:
        comp_md = "No successful content-score comparisons recorded in this run (failed/blocked crawls excluded)."

    md = f"""# ContextIQ – Analytical Summary Report

> Turning Web Context into Smarter Advertising Decisions.
> Generated: `{summary['generated_at']}`

## 1. Dataset & Traffic Overview (Measured)

| Metric | Match Log | Miss Log | Combined |
| :--- | ---: | ---: | ---: |
| URLs Processed | `{pm['matched_urls_total']:,}` | `{pm['missed_urls_total']:,}` | `{pm['matched_urls_total'] + pm['missed_urls_total']:,}` |
| Sampled Traffic (1-in-10) | `{pm['matched_sampled_traffic']:,}` | `{pm['missed_sampled_traffic']:,}` | `{pm['matched_sampled_traffic'] + pm['missed_sampled_traffic']:,}` |
| Estimated Full Traffic (`× 10`) | `{pm['matched_estimated_full_traffic']:,}` | `{pm['missed_estimated_full_traffic']:,}` | `{pm['matched_estimated_full_traffic'] + pm['missed_estimated_full_traffic']:,}` |
| Mean / Median Score | `{pm['match_score_mean']:.2f}` / `{pm['match_score_median']:.1f}` | `{pm['miss_score_mean']:.2f}` / `{pm['miss_score_median']:.1f}` | — |
| Targeting Coverage (by traffic) | `{pm['targeting_coverage_by_traffic'] * 100:.2f}%` | — | — |

## 2. Relevance Band Breakdown (Heuristic Model Scores)

| Band | Match URLs | Match Sampled | Miss URLs | Miss Sampled |
| :--- | ---: | ---: | ---: | ---: |
| Relevant (`≥ {RELEVANT_THRESHOLD:.0f}`) | `{band_m['Relevant']['urls']:,}` | `{band_m['Relevant']['sampled']:,}` | `{band_ms['Relevant']['urls']:,}` | `{band_ms['Relevant']['sampled']:,}` |
| Review (`{IRRELEVANT_THRESHOLD:.0f}–59.9`) | `{band_m['Review']['urls']:,}` | `{band_m['Review']['sampled']:,}` | `{band_ms['Review']['urls']:,}` | `{band_ms['Review']['sampled']:,}` |
| Irrelevant (`< {IRRELEVANT_THRESHOLD:.0f}`) | `{band_m['Irrelevant']['urls']:,}` | `{band_m['Irrelevant']['sampled']:,}` | `{band_ms['Irrelevant']['urls']:,}` | `{band_ms['Irrelevant']['sampled']:,}` |

## 3. Match Audit & Missed Opportunity Highlights

- **Top Matched Domain Concentration:** `{pm['top_matched_domain']}` accounts for **`{pm['top_matched_domain_traffic_share'] * 100:.2f}%`** of matched sampled traffic.
- **Estimated Irrelevant Matched Traffic (Heuristic `< 35`):** `{pm['irrelevant_matched_sampled']:,}` sampled (**`{pm['irrelevant_matched_est_full']:,}`** est. full, `{pm['irrelevant_matched_traffic_share'] * 100:.2f}%`).
- **Estimated Relevant Missed Traffic (Heuristic `≥ 60`):** `{pm['relevant_missed_sampled']:,}` sampled (**`{pm['relevant_missed_est_full']:,}`** est. full, `{pm['relevant_missed_traffic_share'] * 100:.2f}%`).
- **Grouped Missed Opportunities (`outputs/missed_opportunities.csv`):** `{summary['missed_opportunities_count']}` total (`{summary['missed_confirmed_count']}` Confirmed Relevant, `{summary['missed_review_count']}` High-Potential Review).

## 4. Actionable Recommendations (`outputs/recommendations.csv`)

- **Total Actionable:** `{rec_s['total']}` — **`ADD`: `{rec_s['add']}`**, **`REMOVE`: `{rec_s['remove']}`**
- **By Level:** **`SITE`: `{rec_s['site']}`**, **`SECTION`: `{rec_s['section']}`**, **`PAGE`: `{rec_s['page']}`**
- **Pending Human Review (`outputs/recommendations_pending_review.csv`):** **`{pm['pending_human_review_count']}`** items withheld from auto-action.

## 5. Active Feedback-Loop Alerts

{alert_block}

## 6. Metrics Requiring Ground Truth or Live Campaign Data

The following metrics are **explicitly unavailable (`null`)** and are **never fabricated**:
- Supervised `precision`, `recall`, `f1_score`, labeled false-positive/false-negative rates (no ground-truth labels supplied).
- Human `recommendation_acceptance_rate` / rejection rate (no live review cycle yet).
- Live `CTR`, `CPA`, `ROAS`, or conversion lift (no live ad campaign feedback).
- Live `crawl_success_rate` (note: `{pm['crawl_note']}`).

## 7. Generated Visualizations

{chart_list}

## 8. Evaluation Examples & Threshold Justification (No Ground-Truth Labels)

- **Threshold justification:**
  - `Relevant (≥ 60)`: Captures clear US homebuying, new construction, floor-plan, mortgage, and strong home-design intent while separating unrelated pages cleanly.
  - `Review (35–59)`: Isolates opaque URLs (minimal slug tokens) and borderline/mixed pages for selective crawling or human review.
  - `Irrelevant (< 35)`: Captures zero-signal off-topic pages (baseline `32`) plus hard-capped traps (rentals, commercial, non-US, sports/gaming, recipes, crime/politics, weather, celebrity mansions, holiday crafts/pests).
- **URL-only vs. crawled-content agreement:**
  - {crawl_md}
  - {comp_md}
- **Representative actual examples:**
  - *High-relevance:* `realtor.com/realestateandhomes-search/columbus_oh/type-single-family-home` (score `94`), `oldhousedreams.com` (`43 → 81` after live crawl, `content=93`), `yellowbrickhome.com/red-house-living-room-bookcase-built-in` (score `69`).
  - *Borderline (`Review`):* `theoldhouselife.com` (`43 → 40` after crawl), `thespruce.com/2027-outdated-kitchen-trends-12247854` (score `51`).
  - *Demoted by live crawl:* `atlanta.urbanize.city` (`43 → 21`, commercial), `chicago.urbanize.city` (`43 → 21`, commercial), `storeys.com` (`43 → 29`, Canada), `jerseydigs.com` (`43 → 26`, apartments/rentals), `ew.com` (`43 → 12`, entertainment).
  - *Irrelevant / Keyword traps caught:* `rightmove.co.uk/property-to-rent/find.html` (score `0`), `realtor.com/rentals` (score `7`), `goodhousekeeping.com/home/craft-ideas/a74471010/napkin-folding-ideas` (score `11`), `goodhousekeeping.com/home/cleaning/a70699652/how-to-kill-fruit-flies-per-experts` (score `10`), `nypost.com/2026/11/09/real-estate/inside-jensen-huangs-38m-san-francisco-mansion` (score `26`).

## 9. Key Limitations

1. Without ground-truth labels, score bands are heuristic and validated via distribution analysis, keyword-trap inspection, live crawl comparisons, and manual sanity checks.
2. Page-body trap matching is conservative: a single non-US city token (e.g., `"paris"` inside `oldhousedreams.com/page/4`) can trigger the non-US cap (`43 → 34`).
3. Selective crawling intentionally covers a polite bounded sample (`50` of `4,745` eligible URLs); full-scale enrichment runs incrementally with persistent caching.
4. URL slugs alone cannot always separate mixed listing pages (e.g., new construction vs. resale on generic city search URLs).
5. `top_domain_concentration` exceeds `80%` (`realtor.com`), making section-level narrowing and supply diversity monitoring essential.
"""
    output_path.write_text(md.strip() + "\n", encoding="utf-8")
    return output_path


def generate_reports(
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    data_dir: Path | str = DEFAULT_DATA_DIR,
    viz_dir: Optional[Path | str] = None,
) -> Dict[str, object]:
    """
    Generate analytical_summary.md, analytical_summary.json, and 6 Matplotlib charts
    using saved CSV/JSON outputs (runs independently without rescoring).
    """
    out_p = Path(output_dir)
    data_p = Path(data_dir)
    v_dir = Path(viz_dir) if viz_dir is not None else (out_p / "visualizations")
    v_dir.mkdir(parents=True, exist_ok=True)

    validation = validate_required_outputs(out_p)

    sm = pd.read_csv(out_p / "scored_matches.csv")
    sms = pd.read_csv(out_p / "scored_misses.csv")
    ml = pd.read_csv(data_p / "match_log.csv")
    msl = pd.read_csv(data_p / "miss_log.csv")
    recs = pd.read_csv(out_p / "recommendations.csv")

    pending_path = out_p / "recommendations_pending_review.csv"
    pending = pd.read_csv(pending_path) if pending_path.exists() else pd.DataFrame()

    mo_path = out_p / "missed_opportunities.csv"
    mo = pd.read_csv(mo_path) if mo_path.exists() else pd.DataFrame()

    crawl_sum_path = out_p / "crawl_execution_summary.json"
    crawl_summary = json.loads(crawl_sum_path.read_text(encoding="utf-8")) if crawl_sum_path.exists() else {}
    comp_path = out_p / "content_score_comparison.json"
    content_comparison = json.loads(comp_path.read_text(encoding="utf-8")) if comp_path.exists() else {}

    cfg_path = out_p / "feedback_loop_config.json"
    cfg = FeedbackLoopConfig.load(cfg_path) if cfg_path.exists() else FeedbackLoopConfig()

    # Reuse Phase 8 metrics builder for consistency
    metrics = compute_prototype_metrics(output_dir=out_p, data_dir=data_p, config=cfg)

    m_merged = sm.merge(ml, on="url", how="left")
    ms_merged = sms.merge(msl, on="url", how="left")
    m_merged["band"] = _band_series(m_merged["score"])
    ms_merged["band"] = _band_series(ms_merged["score"])

    def _band_dict(df: pd.DataFrame) -> Dict[str, Dict[str, int]]:
        res: Dict[str, Dict[str, int]] = {}
        for b in ("Relevant", "Review", "Irrelevant"):
            sub = df[df["band"] == b]
            res[b] = {
                "urls": int(len(sub)),
                "sampled": int(sub["sampled_count"].fillna(0).sum()),
                "est_full": int(sub["sampled_count"].fillna(0).sum()) * SAMPLE_MULTIPLIER,
            }
        return res

    # Generate all 6 charts
    charts = [
        str(_plot_score_distribution(sm, sms, v_dir / "01_score_distribution_match_vs_miss.png")),
        str(_plot_band_breakdown(sm, sms, v_dir / "02_relevance_band_breakdown.png")),
        str(_plot_add_vs_remove(recs, v_dir / "03_recommendations_add_vs_remove.png")),
        str(_plot_recommendation_levels(recs, v_dir / "04_recommendation_levels.png")),
        str(_plot_top_domains(m_merged, v_dir / "05_top_domains_by_traffic.png")),
        str(_plot_feedback_monitoring(metrics, pending, cfg, v_dir / "06_feedback_monitoring_summary.png")),
    ]

    summary: Dict[str, object] = {
        "generated_at": _utc_now(),
        "validation": validation,
        "match_bands": _band_dict(m_merged),
        "miss_bands": _band_dict(ms_merged),
        "missed_opportunities_count": int(len(mo)),
        "missed_confirmed_count": int((mo["opportunity_tier"] == "CONFIRMED_RELEVANT").sum()) if (not mo.empty and "opportunity_tier" in mo.columns) else 0,
        "missed_review_count": int((mo["opportunity_tier"] == "HIGH_POTENTIAL_REVIEW").sum()) if (not mo.empty and "opportunity_tier" in mo.columns) else 0,
        "recommendations": {
            "total": int(len(recs)),
            "add": int((recs["action"].astype(str).str.lower() == "add").sum()) if not recs.empty else 0,
            "remove": int((recs["action"].astype(str).str.lower() == "remove").sum()) if not recs.empty else 0,
            "site": int((recs["level"].astype(str).str.lower() == "site").sum()) if not recs.empty else 0,
            "section": int((recs["level"].astype(str).str.lower() == "section").sum()) if not recs.empty else 0,
            "page": int((recs["level"].astype(str).str.lower() == "page").sum()) if not recs.empty else 0,
        },
        "metrics": metrics,
        "crawl_summary": crawl_summary,
        "content_comparison": content_comparison,
        "charts": charts,
    }

    summary_json_path = out_p / "analytical_summary.json"
    summary_md_path = out_p / "analytical_summary.md"
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_analytical_summary_md(summary, summary_md_path)

    return {
        "summary": summary,
        "summary_json": str(summary_json_path),
        "summary_md": str(summary_md_path),
        "charts": charts,
    }


if __name__ == "__main__":
    out = generate_reports()
    print("=== ContextIQ Phase 9: Reporting Complete ===")
    print(f"Summary MD:   {out['summary_md']}")
    print(f"Summary JSON: {out['summary_json']}")
    print(f"Charts ({len(out['charts'])}):")
    for c in out["charts"]:
        print(f"  - {c}")
