# ContextIQ – Production Feedback Loop Design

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
| Daily incremental processing | `daily_incremental_cron` | `0 2 * * *` |
| Weekly recommendation batch | `weekly_recommendations_cron` | `0 4 * * 1` |
| Monthly drift & KPI review | `monthly_drift_review_cron` | `0 6 1 * *` |
| Relevance bands | `relevant_threshold` / `irrelevant_threshold` | `60.0` / `35.0` |
| High-potential review floor | `high_potential_review_floor` | `48.0` |
| Crawl politeness | `rate_limit_seconds_per_domain` / `respect_robots_txt` | `1.0s` / `True` |
| Daily crawl budget | `max_crawl_urls_per_daily_run` / `max_crawl_per_domain_per_run` | `250` / `5` |
| Re-crawl policy | uncertain / failed / cache TTL | `14d` / `7d` / `30d` |
| Retry policy | `crawl_max_retries` / `crawl_retry_backoff_seconds` | `2` / `2.0s` |

## 3. Production Safeguards

1. **Human-in-the-loop approval:** `require_human_approval = True` — every `ADD` and `REMOVE` must pass `APPROVED` status before publishing.
2. **No knee-jerk removals:** Removing an existing target requires `2` consecutive low-score cycles (`min_consecutive_bad_cycles_for_remove`), preventing removal from temporary seasonal articles or score noise.
3. **Traffic-shock protection:** Single publish batches exceeding `20.0%` net volume shift or `50` removals are blocked automatically unless explicitly overridden.
4. **Versioned snapshots & rollback:** Every applied batch stores a target-set snapshot (retaining `12` versions) and supports instant single-change rollback via `TargetChangeRegistry.rollback_change()`.
5. **Immutable audit log:** Every `PROPOSED`, `DUPLICATE_BLOCKED`, `ALREADY_COVERED_BLOCKED`, `APPROVED`, `REJECTED`, `DEFERRED`, `APPLY_BLOCKED`, `APPLIED`, `SNAPSHOT`, and `ROLLED_BACK` event is timestamped with actor and reason.
6. **Crawler safety:** `robots.txt` compliance, `1 req/sec/domain`, descriptive User-Agent, persistent cache, bounded retries on transient 5xx/timeouts only, and transparent failure logging.
7. **Strict matching rules:** Subdomain separation, path-boundary prefix matching, longest-prefix selection, duplicate suppression, and paired `NARROW` recommendations.

## 4. Topic Drift & Health Monitoring

Alert thresholds configured in `outputs/feedback_loop_config.json`:
- **Mean score shift** `>= 5.0` points → inspect new domains/templates & prototype drift.
- **Population Stability Index (PSI)** `>= 0.15` (`>= 0.25` critical) → audit publisher changes / seasonality (e.g., holiday decor surges).
- **Irrelevant matched traffic share** `>= 12%` → prioritize narrowing/removals.
- **Relevant missed traffic share** `>= 5%` → queue new section additions.
- **Single-domain concentration** `>= 80%` → track supply diversity & section health.
- **Crawl failure rate** `>= 35%` → check `robots.txt`, paywalls, or dead-link spikes.
- **Reviewer rejection rate** `>= 40%` → recalibrate lexicons/weights with labeled rejections.

**Alerts triggered on current ContextIQ prototype baseline:**
- **WARNING** `top_domain_concentration` = `0.8342` (threshold `0.8`) → Single domain dominates matched volume; monitor supply diversity and section-level quality.

## 5. Measurement Framework (Measured vs Requires Labels/Live Data)

| Metric | Current Prototype Value | Status |
| :--- | :--- | :--- |
| Matched sampled / est. full traffic | `193,125` / `1,931,250` | Measured (1-in-10 × 10) |
| Irrelevant matched sampled / est. full | `16,187` / `161,870` (`8.38%`) | Heuristic (model score `< 35`) |
| Relevant missed sampled / est. full | `63` / `630` (`0.06%`) | Heuristic (model score `>= 60`) |
| Targeting coverage (by traffic) | `64.05%` | Measured |
| Top domain concentration (`realtor.com`) | `83.42%` | Measured |
| Precision / Recall / F1 | `null` | **Requires human-labelled ground truth** |
| Acceptance / rejection rate | `null` | **Requires reviewer decisions** |
| Live crawl success / failure rate | `null` | **Requires internet-enabled crawl run** |
| CTR / CPA / ROAS lift | `null` | **Requires live ad-campaign A/B test** |

## 6. Scalability Analysis: 100 Million Bid Requests (20% Matched / 80% Missed)

> **Important:** ESTIMATED PRODUCTION ARCHITECTURE SIZING ONLY — the current local Python prototype processes 20,000 deduplicated URLs offline.

| Dimension | Estimate / Assumption |
| :--- | :--- |
| Total bid requests | `100,000,000` (`1,157.4` avg QPS / `3,472.2` est. 3× peak if daily) |
| Matched requests (`20%`) | `20,000,000` |
| Missed requests (`80%`) | `80,000,000` |
| Deduplicated unique URLs (base: `100:1` matched, `80:1` missed) | `200,000` matched + `1,000,000` missed = **`1,200,000` unique URLs** |
| Sensitivity (total unique URLs) | `20:1`: `5,000,000` | `50:1`: `2,000,000` |
| Offline scoring compute (`2,000` URLs/s/core CPU) | `600.0s` (1 core) ≈ **`2.5` min** on 4 worker cores |
| Selective crawling (`2%` of unique missed = opaque/borderline) | **`20,000` URLs** (~`0.42` hrs across 20 polite async workers @ `1 req/s/domain`) |
| Online ad-request matching | In-memory prefix trie / Redis hash of approved targets (NO live ML or crawling) — target **`< 1.0 ms`** |
| Log & score storage | `20.5 GB` raw → **`3.7 GB`** Parquet; **`293.0 MB`** hot URL-score cache |

### Cost & Architecture Principles at 100M Scale
- **Decouple online vs offline:** Live bidder performs zero ML inference and zero crawling — only in-memory prefix-trie matching against approved targets synced hourly.
- **Aggregate before scoring:** Stream events into Kafka/PubSub → aggregate `(normalized_url, count)` in micro-batches (Parquet on object storage), collapsing `100M` bid requests by `50×–100×` before touching Python/ML workers.
- **Incremental scoring + caching:** Score only *new* URLs or URLs past their `30`-day TTL; reuse cached crawl text across runs.
- **Horizontal scaling:** Shard URL scoring across stateless containerized CPU workers (auto-scaled on queue depth) and keep selective crawling strictly bounded by per-domain token buckets in Redis.
- **Optional embeddings:** Run lightweight `sentence-transformers` asynchronously *only* on the `Review` band (~5–15% of unique URLs), cutting GPU/CPU cost by ~85–95% vs embedding everything.
