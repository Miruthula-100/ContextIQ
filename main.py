"""
main.py — End-to-End Pipeline Orchestrator for ContextIQ.

Reads operational settings from central `config.json` (crawl_enabled=true,
max_crawl_urls=50, rate limits, timeouts, thresholds, blend weights).

Normal full run executes ALL stages automatically:
  1. Input loading & validation
  2. URL normalization
  3. URL-first relevance scoring
  4. Selective crawl candidate identification
  5. Polite selective webpage crawling (robots.txt, 1 req/s/domain, cached)
  6. Content-based scoring & transparent URL/content blending
  7. Final integer score generation (scored_from: url | crawl | crawl_failed)
  8. Existing match audit
  9. Missed opportunity discovery
 10. Targeting recommendation generation
 11. Feedback-loop metrics, drift alerts & score comparison
 12. Analytical reporting, charts & validation

CLI examples:
  python main.py                        # full pipeline using config.json (crawling ENABLED)
  python main.py --no-crawl             # skip live crawling for offline runs
  python main.py --max-crawl-urls 25    # override crawl budget
  python main.py --mode score-only      # validate + score URLs only
  python main.py --mode report-only     # regenerate charts & summary from saved outputs
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional

import pandas as pd

from src.crawler import (
    DEFAULT_CACHE_PATH,
    SelectiveCrawler,
    build_content_score_comparison,
    build_crawl_execution_summary,
    select_crawl_candidates,
)
from src.data_loader import DEFAULT_DATA_DIR, load_all_datasets
from src.feedback_loop import run_phase8_artifacts
from src.match_auditor import (
    REQUIRED_SCORED_MATCHES_COLUMNS,
    audit_matches,
)
from src.miss_analyzer import (
    REQUIRED_SCORED_MISSES_COLUMNS,
    analyze_misses,
)
from src.recommendation_engine import (
    REQUIRED_RECOMMENDATION_COLUMNS,
    generate_recommendations,
)
from src.relevance_scorer import HybridRelevanceScorer
from src.reporting import DEFAULT_OUTPUT_DIR, generate_reports


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_pipeline_config(config_path: Path | str = DEFAULT_CONFIG_PATH) -> Dict[str, object]:
    """Load central config.json with safe production defaults."""
    defaults: Dict[str, object] = {
        "crawl_enabled": True,
        "max_crawl_urls": 50,
        "max_crawl_per_domain": 3,
        "rate_limit_seconds_per_domain": 1.0,
        "connect_timeout_seconds": 5.0,
        "read_timeout_seconds": 8.0,
        "max_retries": 2,
        "respect_robots_txt": True,
        "user_agent": "ContextIQ-Bot/1.0 (+contextual-targeting-audit; educational-assignment)",
        "relevant_threshold": 60.0,
        "irrelevant_threshold": 35.0,
        "content_blend_weight": 0.75,
        "url_blend_weight": 0.25,
        "enable_semantic": False,
    }
    p = Path(config_path)
    if p.exists():
        loaded = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            defaults.update(loaded)
    return defaults


def _atomic_write_csv(df: pd.DataFrame, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, target_path)


def _atomic_write_json(data: Dict[str, object], target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp_path, target_path)


def _record_stage(log: List[Dict[str, object]], name: str, status: str, started: float, detail: str = "") -> None:
    elapsed = round(time.monotonic() - started, 3)
    log.append({"stage": name, "status": status, "elapsed_seconds": elapsed, "detail": detail})
    print(f"[{status:7s}] {name} ({elapsed:.2f}s){' — ' + detail if detail else ''}")


def run_pipeline(
    mode: str = "full",
    data_dir: Path | str = DEFAULT_DATA_DIR,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    enable_crawl: Optional[bool] = None,
    max_crawl_urls: Optional[int] = None,
    max_crawl_per_domain: Optional[int] = None,
    enable_semantic: Optional[bool] = None,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    crawler_instance: Optional[SelectiveCrawler] = None,
) -> Dict[str, object]:
    """
    Execute the full ContextIQ pipeline reading defaults from config.json.

    `crawler_instance` may be injected by automated unit tests to mock HTTP calls.
    """
    valid_modes = {"full", "score-only", "analyze", "report-only"}
    if mode not in valid_modes:
        raise ValueError(f"Invalid mode '{mode}'. Choose from {sorted(valid_modes)}.")

    cfg = load_pipeline_config(config_path)
    crawl_on = bool(cfg["crawl_enabled"]) if enable_crawl is None else bool(enable_crawl)
    crawl_limit = int(cfg["max_crawl_urls"]) if max_crawl_urls is None else int(max_crawl_urls)
    per_domain_limit = int(cfg["max_crawl_per_domain"]) if max_crawl_per_domain is None else int(max_crawl_per_domain)
    sem_on = bool(cfg["enable_semantic"]) if enable_semantic is None else bool(enable_semantic)
    c_weight = float(cfg["content_blend_weight"])
    u_weight = float(cfg["url_blend_weight"])

    data_p = Path(data_dir)
    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    run_started = time.monotonic()
    stage_log: List[Dict[str, object]] = []

    print(f"=== ContextIQ Pipeline | mode={mode} | crawl={'ON' if crawl_on else 'OFF'} (budget={crawl_limit}) ===")

    # Report-only mode
    if mode == "report-only":
        t0 = time.monotonic()
        rep = generate_reports(output_dir=out_p, data_dir=data_p)
        _record_stage(stage_log, "Reporting & Visualizations", "OK", t0, f"Generated summary + {len(rep['charts'])} charts")
        run_info = {
            "completed_at": _utc_now(),
            "mode": mode,
            "crawl_enabled": False,
            "total_elapsed_seconds": round(time.monotonic() - run_started, 3),
            "stages": stage_log,
        }
        _atomic_write_json(run_info, out_p / "report_only_run_log.json")
        return run_info

    # Stage 1: Load & validate inputs
    t0 = time.monotonic()
    bundle = load_all_datasets(data_dir=data_p)
    match_df: pd.DataFrame = bundle["match_df"]
    miss_df: pd.DataFrame = bundle["miss_df"]
    target_df: pd.DataFrame = bundle["target_df"]
    _record_stage(
        stage_log,
        "Data Ingestion & Validation",
        "OK",
        t0,
        f"match={len(match_df):,}, miss={len(miss_df):,}, targets={len(target_df):,}",
    )

    # Stage 2: URL processor & Hybrid Scorer init
    t0 = time.monotonic()
    scorer = HybridRelevanceScorer(enable_semantic=sem_on)
    _record_stage(
        stage_log,
        "URL Processing & Scorer Init",
        "OK",
        t0,
        f"weights={scorer.weights}, semantic={scorer.semantic_available}",
    )

    # Mode: score-only
    if mode == "score-only":
        t0 = time.monotonic()
        sms_scored = scorer.score_dataframe(miss_df, url_col="url")
        audit_res = audit_matches(match_df, target_df, scorer=scorer)
        _atomic_write_csv(audit_res["scored_matches_csv"], out_p / "scored_matches.csv")
        sms_csv = sms_scored[REQUIRED_SCORED_MISSES_COLUMNS].copy()
        sms_csv["score"] = sms_csv["score"].round().clip(0, 100).astype("int64")
        _atomic_write_csv(sms_csv, out_p / "scored_misses.csv")
        _record_stage(stage_log, "Score Match & Miss URLs", "OK", t0, "scored_matches.csv + scored_misses.csv")
        run_info = {
            "completed_at": _utc_now(),
            "mode": mode,
            "crawl_enabled": False,
            "total_elapsed_seconds": round(time.monotonic() - run_started, 3),
            "stages": stage_log,
        }
        _atomic_write_json(run_info, out_p / "score_only_run_log.json")
        return run_info

    # Stage 3: URL-first scoring + Selective Crawling + Content Scoring + Comparison
    crawl_log_df: Optional[pd.DataFrame] = None
    exec_summary: Optional[Dict[str, object]] = None
    comp_summary: Optional[Dict[str, object]] = None

    if crawl_on:
        t0_sel = time.monotonic()
        sm_pre = scorer.score_dataframe(match_df, url_col="url")
        sms_pre = scorer.score_dataframe(miss_df, url_col="url")
        full_pool = select_crawl_candidates(
            sm_pre, sms_pre, max_urls=len(match_df) + len(miss_df), max_per_domain=len(match_df) + len(miss_df)
        )
        candidates = select_crawl_candidates(
            sm_pre, sms_pre, max_urls=crawl_limit, max_per_domain=per_domain_limit
        )
        _record_stage(
            stage_log,
            "Crawl Candidate Selection",
            "OK",
            t0_sel,
            f"eligible={len(full_pool):,}, selected={len(candidates)}",
        )

        t0_crawl = time.monotonic()
        active_crawler = crawler_instance or SelectiveCrawler(
            scorer=scorer,
            cache_path=DEFAULT_CACHE_PATH,
            rate_limit_seconds=float(cfg["rate_limit_seconds_per_domain"]),
            connect_timeout_seconds=float(cfg["connect_timeout_seconds"]),
            timeout_seconds=float(cfg["read_timeout_seconds"]),
            max_retries=int(cfg["max_retries"]),
            respect_robots_txt=bool(cfg["respect_robots_txt"]),
            user_agent=str(cfg["user_agent"]),
            content_blend_weight=c_weight,
            url_blend_weight=u_weight,
        )
        crawl_log_df = active_crawler.crawl_batch(candidates, save_log_path=out_p / "crawl_results.csv")
        crawl_duration = time.monotonic() - t0_crawl
        # Keep crawl_log.csv synced for backward compatibility
        _atomic_write_csv(crawl_log_df, out_p / "crawl_log.csv")

        comp_df, comp_summary = build_content_score_comparison(
            crawl_log_df, content_weight=c_weight, url_weight=u_weight
        )
        _atomic_write_csv(comp_df, out_p / "content_score_comparison.csv")
        _atomic_write_json(comp_summary, out_p / "content_score_comparison.json")

        exec_summary = build_crawl_execution_summary(
            crawl_df=crawl_log_df,
            candidate_pool_count=len(full_pool),
            selected_count=len(candidates),
            duration_seconds=crawl_duration,
            crawl_enabled=True,
            max_crawl_urls=crawl_limit,
            max_crawl_per_domain=per_domain_limit,
            rate_limit_seconds=float(cfg["rate_limit_seconds_per_domain"]),
            user_agent=str(cfg["user_agent"]),
        )
        _atomic_write_json(exec_summary, out_p / "crawl_execution_summary.json")

        _record_stage(
            stage_log,
            "Selective Webpage Crawling",
            "OK",
            t0_crawl,
            f"attempted={exec_summary['actual_requests_attempted']}, "
            f"success={exec_summary['successful_extractions']}, "
            f"failed={exec_summary['failed_requests']}, "
            f"robots={exec_summary['robots_blocked_urls']}, "
            f"cache_hits={exec_summary['cache_hits']}",
        )
    else:
        _record_stage(
            stage_log,
            "Selective Webpage Crawling",
            "SKIPPED",
            time.monotonic(),
            "disabled via --no-crawl or config.json",
        )

    # Stage 4: Match Audit
    t0 = time.monotonic()
    audit_res = audit_matches(match_df, target_df, scorer=scorer, crawl_log_df=crawl_log_df)
    if list(audit_res["scored_matches_csv"].columns) != REQUIRED_SCORED_MATCHES_COLUMNS:
        raise ValueError("scored_matches.csv schema verification failed.")
    _record_stage(
        stage_log,
        "Existing Match Audit",
        "OK",
        t0,
        f"rel={audit_res['summary']['relevant_urls']:,}, rev={audit_res['summary']['review_urls']:,}, irr={audit_res['summary']['irrelevant_urls']:,}",
    )

    # Stage 5: Missed Opportunity Discovery
    t0 = time.monotonic()
    miss_res = analyze_misses(miss_df, target_df, scorer=scorer, crawl_log_df=crawl_log_df)
    if list(miss_res["scored_misses_csv"].columns) != REQUIRED_SCORED_MISSES_COLUMNS:
        raise ValueError("scored_misses.csv schema verification failed.")
    _record_stage(
        stage_log,
        "Missed Opportunity Discovery",
        "OK",
        t0,
        f"opps={miss_res['summary']['total_opportunities']} (site={miss_res['summary']['site_opportunities']}, section={miss_res['summary']['section_opportunities']}, page={miss_res['summary']['page_opportunities']})",
    )

    # Stage 6: Recommendation Engine
    t0 = time.monotonic()
    rec_res = generate_recommendations(
        target_audit_df=audit_res["target_audit_df"],
        missed_opportunities_df=miss_res["opportunities_df"],
        scored_matches_df=audit_res["scored_matches_csv"],
        match_log_df=match_df,
        target_df=target_df,
    )
    if list(rec_res["recommendations_df"].columns) != REQUIRED_RECOMMENDATION_COLUMNS:
        raise ValueError("recommendations.csv schema verification failed.")
    _record_stage(
        stage_log,
        "Recommendation Engine",
        "OK",
        t0,
        f"actionable={rec_res['summary']['total_recommendations']} (add={rec_res['summary']['add_count']}, remove={rec_res['summary']['remove_count']}), pending_review={rec_res['summary']['pending_review_count']}",
    )

    # Stage 7: Atomic CSV Export
    t0 = time.monotonic()
    _atomic_write_csv(audit_res["scored_matches_csv"], out_p / "scored_matches.csv")
    _atomic_write_csv(audit_res["target_audit_df"], out_p / "match_audit_targets.csv")
    _atomic_write_csv(miss_res["scored_misses_csv"], out_p / "scored_misses.csv")
    _atomic_write_csv(miss_res["opportunities_df"], out_p / "missed_opportunities.csv")
    _atomic_write_csv(rec_res["recommendations_df"], out_p / "recommendations.csv")
    _atomic_write_csv(rec_res["pending_review_df"], out_p / "recommendations_pending_review.csv")
    _record_stage(stage_log, "Atomic CSV Export", "OK", t0, "6 verified CSVs written")

    # Stage 8: Feedback Loop Metrics & Alerts
    t0 = time.monotonic()
    fb_res = run_phase8_artifacts(output_dir=out_p, data_dir=data_p)
    _record_stage(stage_log, "Feedback Loop Metrics & Alerts", "OK", t0, f"alerts={len(fb_res['metrics']['active_alerts'])}")

    # Stage 9: Reporting & Visualizations
    t0 = time.monotonic()
    rep_res = generate_reports(output_dir=out_p, data_dir=data_p)
    _record_stage(stage_log, "Reporting & Visualizations", "OK", t0, f"summary + {len(rep_res['charts'])} charts")

    run_info = {
        "completed_at": _utc_now(),
        "mode": mode,
        "crawl_enabled": crawl_on,
        "crawl_attempts_recorded": int(exec_summary["actual_requests_attempted"]) if exec_summary else 0,
        "crawl_successful_extractions": int(exec_summary["successful_extractions"]) if exec_summary else 0,
        "total_elapsed_seconds": round(time.monotonic() - run_started, 3),
        "stages": stage_log,
        "validation": rep_res["summary"]["validation"],
    }
    _atomic_write_json(run_info, out_p / "pipeline_run_log.json")
    print(f"=== Pipeline COMPLETE in {run_info['total_elapsed_seconds']:.2f}s ===")
    return run_info


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ContextIQ – AI-Powered Advertising Intelligence & Targeting Optimization Pipeline"
    )
    parser.add_argument(
        "--mode",
        choices=["full", "score-only", "analyze", "report-only"],
        default="full",
        help="Execution mode (default: full using config.json).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to central pipeline config.json.",
    )
    parser.add_argument(
        "--enable-crawl",
        action="store_true",
        help="Force selective crawling ON (already ON by default in config.json).",
    )
    parser.add_argument(
        "--no-crawl",
        action="store_true",
        help="Skip live selective crawling (offline/fast mode).",
    )
    parser.add_argument(
        "--max-crawl-urls",
        type=int,
        default=None,
        help="Override max candidate URLs to crawl (default from config.json: 50).",
    )
    parser.add_argument(
        "--max-crawl-per-domain",
        type=int,
        default=None,
        help="Override max URLs per domain (default from config.json: 3).",
    )
    parser.add_argument(
        "--enable-semantic",
        action="store_true",
        help="Enable optional local sentence-transformers embeddings if installed.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(DEFAULT_DATA_DIR),
        help="Input directory containing match_log.csv, miss_log.csv, target_list.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Output directory for CSVs, reports, and visualizations.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.enable_crawl and args.no_crawl:
        print("Cannot specify both --enable-crawl and --no-crawl.", file=sys.stderr)
        return 1
    crawl_override: Optional[bool] = None
    if args.enable_crawl:
        crawl_override = True
    elif args.no_crawl:
        crawl_override = False

    try:
        run_pipeline(
            mode=args.mode,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            enable_crawl=crawl_override,
            max_crawl_urls=args.max_crawl_urls,
            max_crawl_per_domain=args.max_crawl_per_domain,
            enable_semantic=True if args.enable_semantic else None,
            config_path=args.config,
        )
        return 0
    except Exception as exc:
        print(f"\n[FAILED] ContextIQ pipeline aborted safely: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
