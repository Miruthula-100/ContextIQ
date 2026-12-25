"""
feedback_loop.py — Phase 8 (Task 6): Production Feedback Loop for ContextIQ.

Provides a production-oriented design, configuration model, human-approval
state machine with rollback & immutable audit log, PSI/drift alerting,
honest prototype vs ground-truth metrics reporting, and a 100M-bid-request
scalability analysis.

Reuses existing ContextIQ modules (url_processor, match_auditor, data_loader)
without duplicating scoring/matching logic. Does NOT claim the laptop
prototype processes 100M real-time bid requests.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from src.data_loader import SAMPLE_MULTIPLIER
from src.match_auditor import TargetMatcher
from src.url_processor import extract_url_features, normalize_url


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

DEFAULT_CONFIG_PATH = DEFAULT_OUTPUT_DIR / "feedback_loop_config.json"
DEFAULT_METRICS_PATH = DEFAULT_OUTPUT_DIR / "feedback_metrics.json"
DEFAULT_DESIGN_DOC_PATH = DEFAULT_OUTPUT_DIR / "feedback_loop_design.md"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# 1. Configurable Operational Settings & Schedules
# ---------------------------------------------------------------------------
@dataclass
class FeedbackLoopConfig:
    """All operational thresholds, schedules, crawl policies, and safeguards."""

    # Scheduling (UTC cron expressions)
    daily_incremental_cron: str = "0 2 * * *"       # 02:00 UTC daily
    weekly_recommendations_cron: str = "0 4 * * 1"  # 04:00 UTC Mondays
    monthly_drift_review_cron: str = "0 6 1 * *"    # 06:00 UTC 1st of month

    # Scoring & eligibility thresholds (consistent with Phases 3-7)
    relevant_threshold: float = 60.0
    irrelevant_threshold: float = 35.0
    high_potential_review_floor: float = 48.0
    min_remove_urls: int = 2
    min_site_add_urls: int = 3

    # Selective crawler operational policies
    respect_robots_txt: bool = True
    rate_limit_seconds_per_domain: float = 1.0
    max_crawl_urls_per_daily_run: int = 250
    max_crawl_per_domain_per_run: int = 5
    crawl_timeout_seconds: float = 8.0
    crawl_max_retries: int = 2
    crawl_retry_backoff_seconds: float = 2.0
    recrawl_uncertain_after_days: int = 14
    recrawl_failed_after_days: int = 7
    cache_ttl_days: int = 30

    # Safety & governance controls
    require_human_approval: bool = True
    min_consecutive_bad_cycles_for_remove: int = 2
    max_target_volume_change_pct: float = 20.0
    max_single_batch_removes: int = 50
    snapshot_retention_versions: int = 12

    # Drift & health monitoring alert thresholds
    drift_mean_score_shift_alert: float = 5.0
    drift_psi_alert: float = 0.15
    irrelevant_matched_share_alert: float = 0.12
    missed_relevant_share_alert: float = 0.05
    domain_concentration_alert: float = 0.80
    crawl_failure_rate_alert: float = 0.35
    rejection_rate_alert: float = 0.40

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    def save(self, path: Path | str = DEFAULT_CONFIG_PATH) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str = DEFAULT_CONFIG_PATH) -> "FeedbackLoopConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


# ---------------------------------------------------------------------------
# 2. Approval Workflow, Safeguards, Rollback & Immutable Audit Log
# ---------------------------------------------------------------------------
@dataclass
class ChangeRecord:
    """Lifecycle record for a single proposed targeting change."""

    change_id: str
    target: str
    normalized_target: str
    action: str  # "ADD" or "REMOVE"
    level: str   # "SITE", "SECTION", or "PAGE"
    score: float
    sampled_count: int
    reason: str
    status: str = "PROPOSED"  # PROPOSED | APPROVED | REJECTED | DEFERRED | APPLIED | ROLLED_BACK
    consecutive_bad_cycles: int = 1
    reviewer: str = ""
    review_note: str = ""
    created_at: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)


@dataclass
class AuditEvent:
    """Immutable audit log entry tracking every state transition."""

    timestamp: str
    event_type: str
    change_id: str
    target: str
    actor: str
    details: str


class TargetChangeRegistry:
    """
    Governs human approval, duplicate prevention, volume-shock safeguards,
    rollback, and audit logging for targeting list changes.
    """

    def __init__(
        self,
        initial_targets: List[str],
        config: Optional[FeedbackLoopConfig] = None,
    ) -> None:
        self.config = config or FeedbackLoopConfig()
        self.current_targets: Set[str] = {
            normalize_url(t)[0] for t in initial_targets if isinstance(t, str) and t.strip()
        }
        self._snapshots: List[Tuple[str, Set[str]]] = [
            ("v0", set(self.current_targets))
        ]
        self.records: Dict[str, ChangeRecord] = {}
        self.audit_log: List[AuditEvent] = []
        self._counter = 0

    @property
    def active_target_count(self) -> int:
        return len(self.current_targets)

    def _log(self, event_type: str, change_id: str, target: str, actor: str, details: str) -> None:
        self.audit_log.append(
            AuditEvent(
                timestamp=_utc_now(),
                event_type=event_type,
                change_id=change_id,
                target=target,
                actor=actor,
                details=details,
            )
        )

    def _has_active_proposal(self, norm_target: str) -> bool:
        for rec in self.records.values():
            if rec.normalized_target == norm_target and rec.status in ("PROPOSED", "APPROVED", "DEFERRED"):
                return True
        return False

    def propose(
        self,
        target: str,
        action: str,
        level: str,
        score: float,
        sampled_count: int,
        reason: str,
        consecutive_bad_cycles: int = 1,
    ) -> Optional[ChangeRecord]:
        """Register a new recommendation while blocking duplicates and invalid actions."""
        action_u = action.strip().upper()
        if action_u not in ("ADD", "REMOVE"):
            raise ValueError(f"Unsupported action '{action}'. Must be 'ADD' or 'REMOVE'.")
        norm_t = normalize_url(target)[0]
        if not norm_t:
            return None
        if self._has_active_proposal(norm_t):
            self._log("DUPLICATE_BLOCKED", "-", target, "system", f"Active proposal already exists for {norm_t}")
            return None

        # Prevent redundant ADD of already-covered target using strict path-boundary rules
        if action_u == "ADD":
            matcher = TargetMatcher(list(self.current_targets))
            existing_match, _ = matcher.match_url(norm_t)
            if existing_match is not None:
                self._log(
                    "ALREADY_COVERED_BLOCKED", "-", target, "system",
                    f"Target already covered by existing target '{existing_match}'",
                )
                return None

        self._counter += 1
        cid = f"CHG-{self._counter:04d}"
        rec = ChangeRecord(
            change_id=cid,
            target=target.strip(),
            normalized_target=norm_t,
            action=action_u,
            level=level.strip().upper(),
            score=float(score),
            sampled_count=int(sampled_count),
            reason=reason.strip(),
            consecutive_bad_cycles=int(consecutive_bad_cycles),
        )
        self.records[cid] = rec
        self._log("PROPOSED", cid, rec.target, "system", f"{rec.action} {rec.level} (score={rec.score:.1f}, n={rec.sampled_count})")
        return rec

    def review(self, change_id: str, decision: str, reviewer: str, note: str = "") -> ChangeRecord:
        """Record human review decision: APPROVED, REJECTED, or DEFERRED."""
        if change_id not in self.records:
            raise KeyError(f"Unknown change_id: {change_id}")
        dec = decision.strip().upper()
        if dec not in ("APPROVED", "REJECTED", "DEFERRED"):
            raise ValueError(f"Invalid review decision '{decision}'.")
        rec = self.records[change_id]
        if rec.status in ("APPLIED", "ROLLED_BACK"):
            raise RuntimeError(f"Cannot review change {change_id} in terminal status '{rec.status}'.")

        rec.status = dec
        rec.reviewer = reviewer
        rec.review_note = note
        rec.updated_at = _utc_now()
        self._log(dec, change_id, rec.target, reviewer, note or f"Marked {dec}")
        return rec

    def apply_approved(
        self,
        total_matched_sampled_traffic: int = 0,
        volume_override: bool = False,
        actor: str = "publisher",
    ) -> Tuple[List[str], List[str]]:
        """
        Apply eligible APPROVED changes atomically with safety guards.

        Returns (applied_ids, blocked_ids_with_reason).
        """
        approved = [r for r in self.records.values() if r.status == "APPROVED"]
        if not approved:
            return [], []

        applied: List[str] = []
        blocked: List[str] = []

        # Batch safeguard 1: max single-batch removals
        remove_reqs = [r for r in approved if r.action == "REMOVE"]
        if len(remove_reqs) > self.config.max_single_batch_removes and not volume_override:
            for r in remove_reqs:
                msg = f"Batch remove count {len(remove_reqs)} exceeds limit {self.config.max_single_batch_removes}"
                blocked.append(f"{r.change_id}: {msg}")
                self._log("APPLY_BLOCKED", r.change_id, r.target, actor, msg)
            approved = [r for r in approved if r.action != "REMOVE"]

        # Batch safeguard 2: sudden targeting-volume change guard
        if total_matched_sampled_traffic > 0 and not volume_override:
            est_remove_vol = sum(r.sampled_count for r in approved if r.action == "REMOVE")
            # Account for paired ADD replacements inside the same approved batch
            est_add_vol = sum(r.sampled_count for r in approved if r.action == "ADD")
            net_pct = abs(est_remove_vol - est_add_vol) / max(1, total_matched_sampled_traffic) * 100.0
            if net_pct > self.config.max_target_volume_change_pct:
                msg = (
                    f"Net volume shift {net_pct:.1f}% exceeds safeguard threshold "
                    f"{self.config.max_target_volume_change_pct:.1f}%"
                )
                for r in approved:
                    blocked.append(f"{r.change_id}: {msg}")
                    self._log("APPLY_BLOCKED", r.change_id, r.target, actor, msg)
                return applied, blocked

        # Create snapshot prior to mutation for instant rollback
        pre_snapshot = set(self.current_targets)
        for rec in approved:
            # Safeguard 3: never remove on a single temporary score fluctuation
            if (
                rec.action == "REMOVE"
                and rec.consecutive_bad_cycles < self.config.min_consecutive_bad_cycles_for_remove
                and not volume_override
            ):
                msg = (
                    f"Requires >= {self.config.min_consecutive_bad_cycles_for_remove} consecutive "
                    f"low-score cycles before removal (observed {rec.consecutive_bad_cycles})"
                )
                blocked.append(f"{rec.change_id}: {msg}")
                self._log("APPLY_BLOCKED", rec.change_id, rec.target, actor, msg)
                continue

            if rec.action == "ADD":
                self.current_targets.add(rec.normalized_target)
            elif rec.action == "REMOVE":
                self.current_targets.discard(rec.normalized_target)

            rec.status = "APPLIED"
            rec.updated_at = _utc_now()
            applied.append(rec.change_id)
            self._log("APPLIED", rec.change_id, rec.target, actor, f"Applied {rec.action}")

        if applied:
            ver_id = f"v{len(self._snapshots)}"
            self._snapshots.append((ver_id, set(self.current_targets)))
            # Trim old snapshots while keeping retention cap (never drop v0)
            if len(self._snapshots) > self.config.snapshot_retention_versions + 1:
                self._snapshots = [self._snapshots[0]] + self._snapshots[-self.config.snapshot_retention_versions :]
            self._log("SNAPSHOT", "-", ver_id, actor, f"Saved snapshot {ver_id} ({len(self.current_targets)} targets)")
        else:
            self.current_targets = pre_snapshot

        return applied, blocked

    def rollback_change(self, change_id: str, actor: str, reason: str) -> ChangeRecord:
        """Reverse a single previously APPLIED change and log the rollback."""
        if change_id not in self.records:
            raise KeyError(f"Unknown change_id: {change_id}")
        rec = self.records[change_id]
        if rec.status != "APPLIED":
            raise RuntimeError(f"Only APPLIED changes can be rolled back (status='{rec.status}').")

        if rec.action == "ADD":
            self.current_targets.discard(rec.normalized_target)
        elif rec.action == "REMOVE":
            self.current_targets.add(rec.normalized_target)

        rec.status = "ROLLED_BACK"
        rec.updated_at = _utc_now()
        self._log("ROLLED_BACK", change_id, rec.target, actor, reason)
        return rec

    def acceptance_rates(self) -> Dict[str, Optional[float]]:
        """Compute recommendation acceptance and rejection rates over reviewed items."""
        reviewed = [
            r for r in self.records.values()
            if r.status in ("APPROVED", "REJECTED", "DEFERRED", "APPLIED", "ROLLED_BACK")
        ]
        if not reviewed:
            return {"reviewed_count": 0, "acceptance_rate": None, "rejection_rate": None}
        accepted = sum(1 for r in reviewed if r.status in ("APPROVED", "APPLIED", "ROLLED_BACK"))
        rejected = sum(1 for r in reviewed if r.status == "REJECTED")
        return {
            "reviewed_count": len(reviewed),
            "acceptance_rate": round(accepted / len(reviewed), 4),
            "rejection_rate": round(rejected / len(reviewed), 4),
        }


# ---------------------------------------------------------------------------
# 3. Topic & Score Drift Monitoring (PSI + Operational Alerts)
# ---------------------------------------------------------------------------
@dataclass
class DriftAlert:
    metric: str
    severity: str  # "WARNING" or "CRITICAL"
    current_value: float
    threshold: float
    recommended_action: str


def compute_psi(baseline_scores: np.ndarray, current_scores: np.ndarray, bins: int = 10) -> float:
    """
    Compute Population Stability Index (PSI) between baseline and current 0-100 scores.

    Standard interpretation:
      - PSI < 0.10:  Stable
      - 0.10-0.25:   Moderate shift (monitor)
      - PSI >= 0.25: Significant shift (investigate drift)
    """
    if len(baseline_scores) == 0 or len(current_scores) == 0:
        return 0.0
    edges = np.linspace(0.0, 100.0, bins + 1)
    base_hist, _ = np.histogram(baseline_scores, bins=edges)
    curr_hist, _ = np.histogram(current_scores, bins=edges)
    eps = 1e-6
    base_pct = (base_hist / max(1, len(baseline_scores))) + eps
    curr_pct = (curr_hist / max(1, len(current_scores))) + eps
    return float(np.sum((curr_pct - base_pct) * np.log(curr_pct / base_pct)))


def detect_drift_alerts(
    baseline_match_scores: Optional[np.ndarray],
    current_match_scores: np.ndarray,
    irrelevant_matched_share: float,
    missed_relevant_share: float,
    top_domain_share: float,
    crawl_failure_rate: Optional[float] = None,
    rejection_rate: Optional[float] = None,
    config: Optional[FeedbackLoopConfig] = None,
) -> List[DriftAlert]:
    """Evaluate monitoring metrics against configurable thresholds and emit alerts."""
    cfg = config or FeedbackLoopConfig()
    alerts: List[DriftAlert] = []

    if baseline_match_scores is not None and len(baseline_match_scores) > 0 and len(current_match_scores) > 0:
        mean_shift = abs(float(current_match_scores.mean()) - float(baseline_match_scores.mean()))
        if mean_shift >= cfg.drift_mean_score_shift_alert:
            alerts.append(DriftAlert(
                metric="mean_score_shift",
                severity="WARNING",
                current_value=round(mean_shift, 2),
                threshold=cfg.drift_mean_score_shift_alert,
                recommended_action="Inspect newly appearing domains/topics and verify scoring prototypes.",
            ))
        psi = compute_psi(baseline_match_scores, current_match_scores)
        if psi >= cfg.drift_psi_alert:
            sev = "CRITICAL" if psi >= 0.25 else "WARNING"
            alerts.append(DriftAlert(
                metric="score_distribution_psi",
                severity=sev,
                current_value=round(psi, 4),
                threshold=cfg.drift_psi_alert,
                recommended_action="Audit score shift for publisher format changes or seasonal topic drift (e.g., holiday decor).",
            ))

    if irrelevant_matched_share >= cfg.irrelevant_matched_share_alert:
        alerts.append(DriftAlert(
            metric="irrelevant_matched_share",
            severity="CRITICAL" if irrelevant_matched_share >= 0.20 else "WARNING",
            current_value=round(irrelevant_matched_share, 4),
            threshold=cfg.irrelevant_matched_share_alert,
            recommended_action="Prioritize top-waste targets for narrowing/removal review.",
        ))

    if missed_relevant_share >= cfg.missed_relevant_share_alert:
        alerts.append(DriftAlert(
            metric="missed_relevant_share",
            severity="WARNING",
            current_value=round(missed_relevant_share, 4),
            threshold=cfg.missed_relevant_share_alert,
            recommended_action="Run missed-opportunity grouping and queue new high-intent sections for approval.",
        ))

    if top_domain_share >= cfg.domain_concentration_alert:
        alerts.append(DriftAlert(
            metric="top_domain_concentration",
            severity="WARNING",
            current_value=round(top_domain_share, 4),
            threshold=cfg.domain_concentration_alert,
            recommended_action="Single domain dominates matched volume; monitor supply diversity and section-level quality.",
        ))

    if crawl_failure_rate is not None and crawl_failure_rate >= cfg.crawl_failure_rate_alert:
        alerts.append(DriftAlert(
            metric="crawl_failure_rate",
            severity="WARNING",
            current_value=round(crawl_failure_rate, 4),
            threshold=cfg.crawl_failure_rate_alert,
            recommended_action="Check robots.txt blocks, rate limits, paywalls, or dead-link spikes; consider backoff.",
        ))

    if rejection_rate is not None and rejection_rate >= cfg.rejection_rate_alert:
        alerts.append(DriftAlert(
            metric="recommendation_rejection_rate",
            severity="WARNING",
            current_value=round(rejection_rate, 4),
            threshold=cfg.rejection_rate_alert,
            recommended_action="Recalibrate lexicons/thresholds with reviewer feedback before issuing next batch.",
        ))

    return alerts


# ---------------------------------------------------------------------------
# 4. 100M Bid Request Scale Analysis (Explicitly Estimated Production Design)
# ---------------------------------------------------------------------------
def compute_scale_analysis(
    total_bid_requests: int = 100_000_000,
    matched_share: float = 0.20,
    missed_share: float = 0.80,
    dedup_ratio_matched: int = 100,
    dedup_ratio_missed: int = 80,
    crawl_fraction_of_unique_missed: float = 0.02,
    scoring_throughput_urls_per_sec_per_core: int = 2000,
) -> Dict[str, object]:
    """
    Calculate defensible production sizing for 100M bid requests/period.

    Clearly distinguished from the local laptop prototype (20k URLs).
    """
    matched_reqs = int(total_bid_requests * matched_share)
    missed_reqs = int(total_bid_requests * missed_share)

    unique_matched_urls = math.ceil(matched_reqs / dedup_ratio_matched)
    unique_missed_urls = math.ceil(missed_reqs / dedup_ratio_missed)
    total_unique_urls = unique_matched_urls + unique_missed_urls

    # Offline URL scoring compute time on 1 CPU core vs 4 worker cores
    cpu_sec_1core = total_unique_urls / scoring_throughput_urls_per_sec_per_core
    cpu_min_4cores = (cpu_sec_1core / 4.0) / 60.0

    # Selective crawling budget (never crawl every bid request!)
    selective_crawl_urls = math.ceil(unique_missed_urls * crawl_fraction_of_unique_missed)
    # Distributed across e.g. 5,000 domains at 1 req/sec/domain, or 20 concurrent async workers
    crawl_wall_hours_20workers = (selective_crawl_urls * 1.5) / 20.0 / 3600.0

    # Rough storage estimates (gzipped logs vs hot lookup index)
    raw_log_gb = round(total_bid_requests * 220 / (1024 ** 3), 1)       # ~220 bytes/event uncompressed JSON
    compressed_log_gb = round(raw_log_gb * 0.18, 1)                     # ~5.5:1 gzip/Parquet ratio
    url_score_store_mb = round(total_unique_urls * 256 / (1024 ** 2), 1)  # ~256 bytes/row in Postgres/Redis

    return {
        "disclaimer": (
            "ESTIMATED PRODUCTION ARCHITECTURE SIZING ONLY — "
            "the current local Python prototype processes 20,000 deduplicated URLs offline."
        ),
        "bid_requests": {
            "total": total_bid_requests,
            "matched_requests_20pct": matched_reqs,
            "missed_requests_80pct": missed_reqs,
            "avg_qps_if_daily": round(total_bid_requests / 86400.0, 1),
            "estimated_peak_qps_3x": round((total_bid_requests / 86400.0) * 3.0, 1),
        },
        "deduplication_assumptions": {
            "matched_dedup_ratio": f"{dedup_ratio_matched}:1",
            "missed_dedup_ratio": f"{dedup_ratio_missed}:1",
            "unique_matched_urls": unique_matched_urls,
            "unique_missed_urls": unique_missed_urls,
            "total_unique_urls": total_unique_urls,
        },
        "offline_scoring": {
            "throughput_urls_per_sec_per_core": scoring_throughput_urls_per_sec_per_core,
            "single_core_seconds": round(cpu_sec_1core, 1),
            "four_core_minutes": round(cpu_min_4cores, 2),
        },
        "selective_crawling": {
            "fraction_of_unique_missed_crawled": crawl_fraction_of_unique_missed,
            "selective_crawl_url_count": selective_crawl_urls,
            "approx_hours_20_polite_workers": round(crawl_wall_hours_20workers, 2),
            "note": "Enforces 1 req/sec/domain + cache TTL; 98%+ of URLs never crawled live.",
        },
        "online_bid_path": {
            "design": "In-memory prefix trie / Redis hash of approved targets (NO live ML or crawling)",
            "target_p99_latency_ms": "< 1.0 ms",
        },
        "storage_estimates": {
            "raw_uncompressed_logs_gb": raw_log_gb,
            "parquet_compressed_logs_gb": compressed_log_gb,
            "url_score_cache_mb": url_score_store_mb,
        },
        "sensitivity_total_unique_urls": {
            "low_dedup_20_to_1": math.ceil(total_bid_requests / 20),
            "mid_dedup_50_to_1": math.ceil(total_bid_requests / 50),
            "base_case": total_unique_urls,
        },
    }


# ---------------------------------------------------------------------------
# 5. Prototype Metrics Builder (Real Outputs Only — Honest Nulls!)
# ---------------------------------------------------------------------------
def compute_prototype_metrics(
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    data_dir: Path | str = DEFAULT_DATA_DIR,
    config: Optional[FeedbackLoopConfig] = None,
) -> Dict[str, object]:
    """Compute exact measured prototype metrics from saved CSVs and flag drift alerts."""
    cfg = config or FeedbackLoopConfig()
    out_p = Path(output_dir)
    data_p = Path(data_dir)

    sm = pd.read_csv(out_p / "scored_matches.csv")
    sms = pd.read_csv(out_p / "scored_misses.csv")
    ml = pd.read_csv(data_p / "match_log.csv")
    msl = pd.read_csv(data_p / "miss_log.csv")
    recs = pd.read_csv(out_p / "recommendations.csv")
    pending = pd.read_csv(out_p / "recommendations_pending_review.csv")

    m = sm.merge(ml, on="url", how="left")
    ms = sms.merge(msl, on="url", how="left")
    m["host"] = m["url"].apply(lambda u: extract_url_features(str(u)).host)

    total_m_samp = int(m["sampled_count"].sum())
    rel_m_samp = int(m.loc[m["score"] >= cfg.relevant_threshold, "sampled_count"].sum())
    rev_m_samp = int(m.loc[(m["score"] >= cfg.irrelevant_threshold) & (m["score"] < cfg.relevant_threshold), "sampled_count"].sum())
    irr_m_samp = int(m.loc[m["score"] < cfg.irrelevant_threshold, "sampled_count"].sum())

    total_ms_samp = int(ms["sampled_count"].sum())
    rel_ms_samp = int(ms.loc[ms["score"] >= cfg.relevant_threshold, "sampled_count"].sum())

    top_host = m.groupby("host")["sampled_count"].sum().sort_values(ascending=False)
    top_domain_name = str(top_host.index[0]) if len(top_host) > 0 else ""
    top_domain_share = float(top_host.iloc[0] / max(1, total_m_samp)) if len(top_host) > 0 else 0.0

    # Optional real crawl log / results
    crawl_path = out_p / "crawl_results.csv"
    if not crawl_path.exists():
        crawl_path = out_p / "crawl_log.csv"
    if crawl_path.exists():
        crawl_df = pd.read_csv(crawl_path)
        n_crawl = len(crawl_df)
        crawl_success = int((crawl_df["crawl_status"] == "SUCCESS").sum()) if n_crawl else 0
        crawl_success_rate = round(crawl_success / n_crawl, 4) if n_crawl else None
        crawl_fail_rate = round(1.0 - (crawl_success / n_crawl), 4) if n_crawl else None
        crawl_status = f"live_log_present ({n_crawl} attempts, {crawl_success} extracted)"
    else:
        n_crawl, crawl_success_rate, crawl_fail_rate = 0, None, None
        crawl_status = "no_crawl_results_recorded_yet"

    irr_matched_share = irr_m_samp / max(1, total_m_samp)
    missed_rel_share = rel_ms_samp / max(1, total_ms_samp)
    targeting_coverage_sampled = total_m_samp / max(1, total_m_samp + total_ms_samp)

    alerts = detect_drift_alerts(
        baseline_match_scores=None,
        current_match_scores=m["score"].to_numpy(dtype=float),
        irrelevant_matched_share=irr_matched_share,
        missed_relevant_share=missed_rel_share,
        top_domain_share=top_domain_share,
        crawl_failure_rate=crawl_fail_rate,
        rejection_rate=None,
        config=cfg,
    )

    return {
        "generated_at": _utc_now(),
        "data_provenance": "Actual ContextIQ CSV outputs (20,000 log URLs; sampled_count = 1-in-10 sample)",
        "prototype_measured_or_heuristic": {
            "matched_urls_total": int(len(m)),
            "missed_urls_total": int(len(ms)),
            "matched_sampled_traffic": total_m_samp,
            "matched_estimated_full_traffic": total_m_samp * SAMPLE_MULTIPLIER,
            "missed_sampled_traffic": total_ms_samp,
            "missed_estimated_full_traffic": total_ms_samp * SAMPLE_MULTIPLIER,
            "targeting_coverage_by_traffic": round(targeting_coverage_sampled, 4),
            "relevant_matched_sampled": rel_m_samp,
            "relevant_matched_est_full": rel_m_samp * SAMPLE_MULTIPLIER,
            "review_matched_sampled": rev_m_samp,
            "irrelevant_matched_sampled": irr_m_samp,
            "irrelevant_matched_est_full": irr_m_samp * SAMPLE_MULTIPLIER,
            "irrelevant_matched_traffic_share": round(irr_matched_share, 4),
            "relevant_missed_sampled": rel_ms_samp,
            "relevant_missed_est_full": rel_ms_samp * SAMPLE_MULTIPLIER,
            "relevant_missed_traffic_share": round(missed_rel_share, 4),
            "top_matched_domain": top_domain_name,
            "top_matched_domain_traffic_share": round(top_domain_share, 4),
            "match_score_mean": round(float(m["score"].mean()), 2),
            "match_score_median": round(float(m["score"].median()), 2),
            "miss_score_mean": round(float(ms["score"].mean()), 2),
            "miss_score_median": round(float(ms["score"].median()), 2),
            "actionable_recommendations_total": int(len(recs)),
            "actionable_add_count": int((recs["action"].astype(str).str.lower() == "add").sum()),
            "actionable_remove_count": int((recs["action"].astype(str).str.lower() == "remove").sum()),
            "pending_human_review_count": int(len(pending)),
            "crawl_attempts_recorded": n_crawl,
            "crawl_success_rate": crawl_success_rate,
            "crawl_failure_rate": crawl_fail_rate,
            "crawl_note": crawl_status,
        },
        "requires_ground_truth_or_live_campaign": {
            "precision": None,
            "recall": None,
            "f1_score": None,
            "false_positive_rate_labeled": None,
            "false_negative_rate_labeled": None,
            "recommendation_acceptance_rate": None,
            "live_ctr_or_cpa_lift": None,
            "reason": "No ground-truth relevance labels, human review decisions, or live ad-campaign outcomes exist in this assignment.",
        },
        "active_alerts": [asdict(a) for a in alerts],
        "scale_analysis_100m_estimate": compute_scale_analysis(),
    }


# ---------------------------------------------------------------------------
# 6. Design Document Generator (outputs/feedback_loop_design.md)
# ---------------------------------------------------------------------------
def generate_design_markdown(
    config: FeedbackLoopConfig,
    metrics: Dict[str, object],
    output_path: Path | str = DEFAULT_DESIGN_DOC_PATH,
) -> None:
    """Write comprehensive architecture, safeguards, monitoring & 100M-scale markdown."""
    scale = metrics["scale_analysis_100m_estimate"]
    pm = metrics["prototype_measured_or_heuristic"]
    alerts = metrics["active_alerts"]

    alert_lines = (
        "\n".join(
            f"- **{a['severity']}** `{a['metric']}` = `{a['current_value']}` (threshold `{a['threshold']}`) → {a['recommended_action']}"
            for a in alerts
        )
        if alerts
        else "- No alerts triggered on current baseline."
    )

    doc = f"""# ContextIQ – Production Feedback Loop Design

> Turning Web Context into Smarter Advertising Decisions.

## 1. End-to-End Architecture

```text
[Ad Server Logs (Match / Miss)]
        │  (Daily 02:00 UTC incremental batch)
        ▼
[1. Ingestion & Validation]  ── src/data_loader.py
        │
        ▼
[2. URL Normalization & Dedup] ── src/url_processor.py
        │
        ▼
[3. Hybrid Relevance Scoring] ── src/relevance_scorer.py (CPU / TF-IDF + Lexical + URL + optional embeddings)
        │
        ├── Clear High/Low Confidence ──────────────────────────┐
        └── Opaque / Borderline / LOW Confidence                │
                  ▼                                             │
        [4. Selective Crawler Queue] ── src/crawler.py          │
            (robots.txt, 1 req/s/domain, cache TTL=30d)         │
                  │  (Content Rescoring)                        │
                  ▼                                             ▼
        [5. Match Audit & Miss Discovery] ── src/match_auditor.py + src/miss_analyzer.py
                  │  (Weekly Mon 04:00 UTC)
                  ▼
        [6. Recommendation Engine] ── src/recommendation_engine.py
            (dedup, no contradictions, paired NARROW REMOVE+ADD)
                  │
                  ▼
        [7. Human Approval Gate & Audit Registry] ── src/feedback_loop.py
            (APPROVED / REJECTED / DEFERRED -> snapshot -> APPLY / ROLLBACK)
                  │
                  ▼
        [8. Live Target Prefix Trie / Redis] ── < 1 ms online bid lookup
                  │
                  ▼
        [9. Drift & Performance Monitoring] ── Monthly 1st 06:00 UTC + continuous alerts
```

*No crawling or expensive ML inference runs on the live RTB bid path.*

## 2. Configurable Schedules & Thresholds

Settings are stored externally in `outputs/feedback_loop_config.json` (no scattered hardcoded assumptions):

| Category | Setting | Value |
| :--- | :--- | :--- |
| Daily incremental processing | `daily_incremental_cron` | `{config.daily_incremental_cron}` |
| Weekly recommendation batch | `weekly_recommendations_cron` | `{config.weekly_recommendations_cron}` |
| Monthly drift & KPI review | `monthly_drift_review_cron` | `{config.monthly_drift_review_cron}` |
| Relevance bands | `relevant_threshold` / `irrelevant_threshold` | `{config.relevant_threshold}` / `{config.irrelevant_threshold}` |
| High-potential review floor | `high_potential_review_floor` | `{config.high_potential_review_floor}` |
| Crawl politeness | `rate_limit_seconds_per_domain` / `respect_robots_txt` | `{config.rate_limit_seconds_per_domain}s` / `{config.respect_robots_txt}` |
| Daily crawl budget | `max_crawl_urls_per_daily_run` / `max_crawl_per_domain_per_run` | `{config.max_crawl_urls_per_daily_run}` / `{config.max_crawl_per_domain_per_run}` |
| Re-crawl policy | uncertain / failed / cache TTL | `{config.recrawl_uncertain_after_days}d` / `{config.recrawl_failed_after_days}d` / `{config.cache_ttl_days}d` |
| Retry policy | `crawl_max_retries` / `crawl_retry_backoff_seconds` | `{config.crawl_max_retries}` / `{config.crawl_retry_backoff_seconds}s` |

## 3. Production Safeguards

1. **Human-in-the-loop approval:** `require_human_approval = {config.require_human_approval}` — every `ADD` and `REMOVE` must pass `APPROVED` status before publishing.
2. **No knee-jerk removals:** Removing an existing target requires `{config.min_consecutive_bad_cycles_for_remove}` consecutive low-score cycles (`min_consecutive_bad_cycles_for_remove`), preventing removal from temporary seasonal articles or score noise.
3. **Traffic-shock protection:** Single publish batches exceeding `{config.max_target_volume_change_pct}%` net volume shift or `{config.max_single_batch_removes}` removals are blocked automatically unless explicitly overridden.
4. **Versioned snapshots & rollback:** Every applied batch stores a target-set snapshot (retaining `{config.snapshot_retention_versions}` versions) and supports instant single-change rollback via `TargetChangeRegistry.rollback_change()`.
5. **Immutable audit log:** Every `PROPOSED`, `DUPLICATE_BLOCKED`, `ALREADY_COVERED_BLOCKED`, `APPROVED`, `REJECTED`, `DEFERRED`, `APPLY_BLOCKED`, `APPLIED`, `SNAPSHOT`, and `ROLLED_BACK` event is timestamped with actor and reason.
6. **Crawler safety:** `robots.txt` compliance, `1 req/sec/domain`, descriptive User-Agent, persistent cache, bounded retries on transient 5xx/timeouts only, and transparent failure logging.
7. **Strict matching rules:** Subdomain separation, path-boundary prefix matching, longest-prefix selection, duplicate suppression, and paired `NARROW` recommendations.

## 4. Topic Drift & Health Monitoring

Alert thresholds configured in `outputs/feedback_loop_config.json`:
- **Mean score shift** `>= {config.drift_mean_score_shift_alert}` points → inspect new domains/templates & prototype drift.
- **Population Stability Index (PSI)** `>= {config.drift_psi_alert}` (`>= 0.25` critical) → audit publisher changes / seasonality (e.g., holiday decor surges).
- **Irrelevant matched traffic share** `>= {config.irrelevant_matched_share_alert * 100:.0f}%` → prioritize narrowing/removals.
- **Relevant missed traffic share** `>= {config.missed_relevant_share_alert * 100:.0f}%` → queue new section additions.
- **Single-domain concentration** `>= {config.domain_concentration_alert * 100:.0f}%` → track supply diversity & section health.
- **Crawl failure rate** `>= {config.crawl_failure_rate_alert * 100:.0f}%` → check `robots.txt`, paywalls, or dead-link spikes.
- **Reviewer rejection rate** `>= {config.rejection_rate_alert * 100:.0f}%` → recalibrate lexicons/weights with labeled rejections.

**Alerts triggered on current ContextIQ prototype baseline:**
{alert_lines}

## 5. Measurement Framework (Measured vs Requires Labels/Live Data)

| Metric | Current Prototype Value | Status |
| :--- | :--- | :--- |
| Matched sampled / est. full traffic | `{pm['matched_sampled_traffic']:,}` / `{pm['matched_estimated_full_traffic']:,}` | Measured (1-in-10 × 10) |
| Irrelevant matched sampled / est. full | `{pm['irrelevant_matched_sampled']:,}` / `{pm['irrelevant_matched_est_full']:,}` (`{pm['irrelevant_matched_traffic_share']*100:.2f}%`) | Heuristic (model score `< 35`) |
| Relevant missed sampled / est. full | `{pm['relevant_missed_sampled']:,}` / `{pm['relevant_missed_est_full']:,}` (`{pm['relevant_missed_traffic_share']*100:.2f}%`) | Heuristic (model score `>= 60`) |
| Targeting coverage (by traffic) | `{pm['targeting_coverage_by_traffic']*100:.2f}%` | Measured |
| Top domain concentration (`{pm['top_matched_domain']}`) | `{pm['top_matched_domain_traffic_share']*100:.2f}%` | Measured |
| Precision / Recall / F1 | `null` | **Requires human-labelled ground truth** |
| Acceptance / rejection rate | `null` | **Requires reviewer decisions** |
| Live crawl success / failure rate | `null` | **Requires internet-enabled crawl run** |
| CTR / CPA / ROAS lift | `null` | **Requires live ad-campaign A/B test** |

## 6. Scalability Analysis: 100 Million Bid Requests (20% Matched / 80% Missed)

> **Important:** {scale['disclaimer']}

| Dimension | Estimate / Assumption |
| :--- | :--- |
| Total bid requests | `{scale['bid_requests']['total']:,}` (`{scale['bid_requests']['avg_qps_if_daily']:,}` avg QPS / `{scale['bid_requests']['estimated_peak_qps_3x']:,}` est. 3× peak if daily) |
| Matched requests (`20%`) | `{scale['bid_requests']['matched_requests_20pct']:,}` |
| Missed requests (`80%`) | `{scale['bid_requests']['missed_requests_80pct']:,}` |
| Deduplicated unique URLs (base: `100:1` matched, `80:1` missed) | `{scale['deduplication_assumptions']['unique_matched_urls']:,}` matched + `{scale['deduplication_assumptions']['unique_missed_urls']:,}` missed = **`{scale['deduplication_assumptions']['total_unique_urls']:,}` unique URLs** |
| Sensitivity (total unique URLs) | `20:1`: `{scale['sensitivity_total_unique_urls']['low_dedup_20_to_1']:,}` | `50:1`: `{scale['sensitivity_total_unique_urls']['mid_dedup_50_to_1']:,}` |
| Offline scoring compute (`2,000` URLs/s/core CPU) | `{scale['offline_scoring']['single_core_seconds']:,}s` (1 core) ≈ **`{scale['offline_scoring']['four_core_minutes']}` min** on 4 worker cores |
| Selective crawling (`2%` of unique missed = opaque/borderline) | **`{scale['selective_crawling']['selective_crawl_url_count']:,}` URLs** (~`{scale['selective_crawling']['approx_hours_20_polite_workers']}` hrs across 20 polite async workers @ `1 req/s/domain`) |
| Online ad-request matching | {scale['online_bid_path']['design']} — target **`{scale['online_bid_path']['target_p99_latency_ms']}`** |
| Log & score storage | `{scale['storage_estimates']['raw_uncompressed_logs_gb']} GB` raw → **`{scale['storage_estimates']['parquet_compressed_logs_gb']} GB`** Parquet; **`{scale['storage_estimates']['url_score_cache_mb']} MB`** hot URL-score cache |

### Cost & Architecture Principles at 100M Scale
- **Decouple online vs offline:** Live bidder performs zero ML inference and zero crawling — only in-memory prefix-trie matching against approved targets synced hourly.
- **Aggregate before scoring:** Stream events into Kafka/PubSub → aggregate `(normalized_url, count)` in micro-batches (Parquet on object storage), collapsing `100M` bid requests by `50×–100×` before touching Python/ML workers.
- **Incremental scoring + caching:** Score only *new* URLs or URLs past their `30`-day TTL; reuse cached crawl text across runs.
- **Horizontal scaling:** Shard URL scoring across stateless containerized CPU workers (auto-scaled on queue depth) and keep selective crawling strictly bounded by per-domain token buckets in Redis.
- **Optional embeddings:** Run lightweight `sentence-transformers` asynchronously *only* on the `Review` band (~5–15% of unique URLs), cutting GPU/CPU cost by ~85–95% vs embedding everything.
"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc.strip() + "\n", encoding="utf-8")


def run_phase8_artifacts(
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    data_dir: Path | str = DEFAULT_DATA_DIR,
) -> Dict[str, object]:
    """Generate feedback_loop_config.json, feedback_metrics.json, and feedback_loop_design.md."""
    out_p = Path(output_dir)
    cfg = FeedbackLoopConfig()
    cfg.save(out_p / "feedback_loop_config.json")

    metrics = compute_prototype_metrics(output_dir=out_p, data_dir=data_dir, config=cfg)
    (out_p / "feedback_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    generate_design_markdown(cfg, metrics, output_path=out_p / "feedback_loop_design.md")
    return {"config": cfg, "metrics": metrics}


if __name__ == "__main__":
    res = run_phase8_artifacts()
    pm = res["metrics"]["prototype_measured_or_heuristic"]
    sc = res["metrics"]["scale_analysis_100m_estimate"]
    print("=== ContextIQ Phase 8: Production Feedback Loop Summary ===")
    print(f"Saved config:  {DEFAULT_CONFIG_PATH}")
    print(f"Saved metrics: {DEFAULT_METRICS_PATH}")
    print(f"Saved design:  {DEFAULT_DESIGN_DOC_PATH}")
    print(f"Active drift alerts ({len(res['metrics']['active_alerts'])}):")
    for a in res["metrics"]["active_alerts"]:
        print(f"  [{a['severity']}] {a['metric']} = {a['current_value']} (threshold {a['threshold']})")
    print(
        f"100M scale estimate: {sc['deduplication_assumptions']['total_unique_urls']:,} unique URLs, "
        f"{sc['offline_scoring']['four_core_minutes']} min (4 cores), "
        f"{sc['selective_crawling']['selective_crawl_url_count']:,} selective crawls"
    )
    print(
        f"Prototype traffic coverage: {pm['targeting_coverage_by_traffic']*100:.2f}% | "
        f"irrelevant matched share: {pm['irrelevant_matched_traffic_share']*100:.2f}% | "
        f"top domain ({pm['top_matched_domain']}): {pm['top_matched_domain_traffic_share']*100:.2f}%"
    )
