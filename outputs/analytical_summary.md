# ContextIQ – Analytical Summary Report

> Turning Web Context into Smarter Advertising Decisions.
> Generated: `2026-12-25T08:28:39+00:00`

## 1. Dataset & Traffic Overview (Measured)

| Metric | Match Log | Miss Log | Combined |
| :--- | ---: | ---: | ---: |
| URLs Processed | `10,000` | `10,000` | `20,000` |
| Sampled Traffic (1-in-10) | `193,125` | `108,392` | `301,517` |
| Estimated Full Traffic (`× 10`) | `1,931,250` | `1,083,920` | `3,015,170` |
| Mean / Median Score | `64.88` / `71.0` | `21.43` / `19.0` | — |
| Targeting Coverage (by traffic) | `64.05%` | — | — |

## 2. Relevance Band Breakdown (Heuristic Model Scores)

| Band | Match URLs | Match Sampled | Miss URLs | Miss Sampled |
| :--- | ---: | ---: | ---: | ---: |
| Relevant (`≥ 60`) | `8,553` | `160,576` | `6` | `63` |
| Review (`35–59.9`) | `732` | `16,362` | `1,221` | `13,343` |
| Irrelevant (`< 35`) | `715` | `16,187` | `8,773` | `94,986` |

## 3. Match Audit & Missed Opportunity Highlights

- **Top Matched Domain Concentration:** `realtor.com` accounts for **`83.42%`** of matched sampled traffic.
- **Estimated Irrelevant Matched Traffic (Heuristic `< 35`):** `16,187` sampled (**`161,870`** est. full, `8.38%`).
- **Estimated Relevant Missed Traffic (Heuristic `≥ 60`):** `63` sampled (**`630`** est. full, `0.06%`).
- **Grouped Missed Opportunities (`outputs/missed_opportunities.csv`):** `15` total (`5` Confirmed Relevant, `10` High-Potential Review).

## 4. Actionable Recommendations (`outputs/recommendations.csv`)

- **Total Actionable:** `30` — **`ADD`: `10`**, **`REMOVE`: `20`**
- **By Level:** **`SITE`: `10`**, **`SECTION`: `16`**, **`PAGE`: `4`**
- **Pending Human Review (`outputs/recommendations_pending_review.csv`):** **`80`** items withheld from auto-action.

## 5. Active Feedback-Loop Alerts

- **[WARNING]** `top_domain_concentration` = `0.8342` (threshold `0.8`) — Single domain dominates matched volume; monitor supply diversity and section-level quality.

## 6. Metrics Requiring Ground Truth or Live Campaign Data

The following metrics are **explicitly unavailable (`null`)** and are **never fabricated**:
- Supervised `precision`, `recall`, `f1_score`, labeled false-positive/false-negative rates (no ground-truth labels supplied).
- Human `recommendation_acceptance_rate` / rejection rate (no live review cycle yet).
- Live `CTR`, `CPA`, `ROAS`, or conversion lift (no live ad campaign feedback).
- Live `crawl_success_rate` (note: `live_log_present (50 attempts, 40 extracted)`).

## 7. Generated Visualizations

- `outputs/visualizations/01_score_distribution_match_vs_miss.png`
- `outputs/visualizations/02_relevance_band_breakdown.png`
- `outputs/visualizations/03_recommendations_add_vs_remove.png`
- `outputs/visualizations/04_recommendation_levels.png`
- `outputs/visualizations/05_top_domains_by_traffic.png`
- `outputs/visualizations/06_feedback_monitoring_summary.png`

## 8. Evaluation Examples & Threshold Justification (No Ground-Truth Labels)

- **Threshold justification:**
  - `Relevant (≥ 60)`: Captures clear US homebuying, new construction, floor-plan, mortgage, and strong home-design intent while separating unrelated pages cleanly.
  - `Review (35–59)`: Isolates opaque URLs (minimal slug tokens) and borderline/mixed pages for selective crawling or human review.
  - `Irrelevant (< 35)`: Captures zero-signal off-topic pages (baseline `32`) plus hard-capped traps (rentals, commercial, non-US, sports/gaming, recipes, crime/politics, weather, celebrity mansions, holiday crafts/pests).
- **URL-only vs. crawled-content agreement:**
  - Live selective crawling executed (`crawl_enabled=True`): `4,745` eligible candidates, `50` selected, `50` attempted, **`40` successful extractions**, `9` failed, `1` skipped via `robots.txt`, `50` cache hits (`0.34s`).
  - Across **`40`** successfully crawled pages (failed/blocked excluded): **`1` increased**, **`39` decreased**, `0` unchanged, avg `|Δ|` = **`18.4`**, classifications changed = **`38`** (URL mean `43.23` → content mean `21.32` → blended final mean `26.73`). _URL-only vs. content-score comparisons measure signal agreement and decision shifts on successfully crawled pages ONLY — NOT supervised ground-truth accuracy._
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
