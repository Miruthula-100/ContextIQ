# ContextIQ – Two-Page Technical Report

> **AI-Powered Advertising Intelligence & Targeting Optimization**
> *Turning Web Context into Smarter Advertising Decisions.*

---

## Page 1 – Problem & Methodology

### 1. Problem Statement & Campaign Context
Contextual advertising selects placements from webpage context without third-party user tracking, but static targeting lists degrade over time through **false positives** (wasted impressions on irrelevant pages) and **missed inventory** (untapped relevant reach). ContextIQ implements an explainable, end-to-end contextual targeting feedback loop for a **large US homebuilder selling newly constructed single-family homes and townhomes**, targeting US adults 25+ (first-time buyers, move-up families, downsizers) planning to purchase within 6–18 months.

- **Relevant topics:** Home buying/selling, new construction, floor plans, mortgages/financing, housing market & US real estate news, interior design, kitchens/renovation, outdoor living, neighborhoods/relocation.
- **Irrelevant topics:** Recipes/cooking, gift guides/deals, celebrity/entertainment, sports/gaming, politics/crime, weather, commercial real estate, rentals, and non-US real estate.
- **Input data (unchanged):** `match_log.csv` (`10,000` URLs, `193,125` sampled traffic), `miss_log.csv` (`10,000` URLs, `108,392` sampled traffic), `target_list.csv` (`1,000` targets). `sampled_count` is a 1-in-10 sample (**estimated full traffic = `sampled_count × 10`**).

### 2. System Architecture
```text
CSV Validation → URL Normalization → URL-First Hybrid Scoring (0–100)
→ Selective Crawling (config.json: budget 50, robots.txt, 1 req/s/domain) → Content Blending
→ Strict Match Audit + Missed Opportunity Discovery → Deduplicated Recommendations
→ Human Approval Gate / Rollback / Drift Monitoring → Reporting & Streamlit Dashboard
```
All core modules reside in `src/`, orchestrated atomically by `main.py` using `config.json` (never overwriting verified outputs on failure).

### 3. Hybrid URL Relevance Scoring (`src/relevance_scorer.py`)
To avoid naive keyword-matching traps (e.g., `"home"` inside `goodhousekeeping.com/home/craft-ideas/napkin-folding-ideas` or `"real estate"` inside celebrity mansion stories), ContextIQ combines three transparent CPU signals (with optional non-blocking local `sentence-transformers` hook reweighted to `0.25` when enabled):

| Component | Weight | Role |
| :--- | :---: | :--- |
| Lexical Topic & Trap Detector | `0.40` | Longest-first word-boundary regexes across tiered positive phrases and negative trap categories (rentals, commercial, non-US, celebrity, crime, sports, recipes, weather, crafts/pests, tiny homes/land). |
| TF-IDF Cosine Similarity | `0.30` | `(1, 2)`-gram cosine similarity against campaign positive and negative intent prototypes. |
| URL Structural & Geo Prior | `0.30` | Compound slug splitting (`realestateandhomes`), US state/listing patterns, subdomain awareness, non-US TLDs (`.co.uk`, `.ca`, `.ie`), and opacity uncertainty pull. |

**Score bands:** `Relevant (≥ 60.0)` | `Review (35.0–59.9)` | `Irrelevant (< 35.0)`. Every URL stores `score`, `scored_from`, `confidence`, and a human-readable `reason`.

### 4. Selective Crawling & Content Rescoring (`src/crawler.py`)
Rather than crawling all `20,000` URLs, `main.py` reads `config.json` (`crawl_enabled=true`, `max_crawl_urls=50`, `max_crawl_per_domain=3`) and prioritizes opaque paths, borderline scores (`35–59`), `LOW`-confidence items, and high-traffic URLs. Safety controls enforce `robots.txt` compliance, **`1 req/sec/domain`**, descriptive User-Agent, persistent disk caching (`cache/crawl_cache.json`), `(5s connect, 8s read)` timeouts, bounded transient retries, BeautifulSoup boilerplate removal (`title`, meta description, `h1–h3`, body text), and honest status logging (`SUCCESS` → `scored_from="crawl"`, failures/robots → `scored_from="crawl_failed"` retaining URL-only score). Successful extractions blend **`75%` content score + `25%` URL-only score**.

---

## Page 2 – Results & Production Design

### 5. Actual Project Results (All 20,000 URLs Processed)

| Dataset | Relevant (`≥ 60`) | Review (`35–59`) | Irrelevant (`< 35`) | Score Mean / Median | `scored_from` (`url` / `crawl` / `failed`) | Est. Full Traffic (`× 10`) |
| :--- | ---: | ---: | ---: | :---: | :---: | ---: |
| `match_log.csv` (`10,000`) | `8,553` (`85.5%`) | `732` (`7.3%`) | `715` (`7.2%`) | `64.88` / `71.0` | `9,991 / 7 / 2` | `1,931,250` |
| `miss_log.csv` (`10,000`) | `6` (`0.06%`) | `1,221` (`12.2%`) | `8,773` (`87.7%`) | `21.43` / `19.0` | `9,959 / 33 / 8` | `1,083,920` |

*(Counts above use final integer CSV scores; internal float pre-export bands: `match_auditor` `8,546 / 737 / 717`, `miss_analyzer` `5 / 1,238 / 8,757`.)*

### 6. Live Selective Crawling & URL-Only vs. Content-Score Comparison
Executed automatically via **`python main.py`** (`outputs/crawl_execution_summary.json`, `outputs/content_score_comparison.json`, `outputs/content_score_comparison.csv`):
- **Crawl execution (`138.89s`):** **`4,745`** eligible uncertain URLs → **`50`** selected & attempted → **`40` `SUCCESS` extractions (`80%`)**, **`9` `BLOCKED_OR_PAYWALL`** (`6×` HTTP `403`, `2×` HTTP `402`, `1×` Cloudflare marker), **`1` `SKIPPED_ROBOTS`** (`realtor.com` disallowed by `robots.txt`), `0` cache hits.
- **URL-only vs. content comparison (`40` `SUCCESS` pages only; failed/blocked excluded):** **`1` increased**, **`39` decreased**, `0` unchanged; avg `|Δ| = 18.4`; **`38` classifications changed** (URL mean `43.23` → content mean `21.32` → blended final mean `26.73`). *Note: measures signal agreement/shift, NOT ground-truth accuracy.*
- **Content decision shifts (real extracted HTML):**
  - *Promoted:* `oldhousedreams.com` (`43 → 81`, `content=93`, *"Old House Dreams - A collection of historic homes..."*).
  - *Demoted:* `atlanta.urbanize.city` (`43 → 21`, `content=14`, *"Commercial Real Estate Development News"*), `chicago.urbanize.city` (`43 → 21`, `content=13`, commercial), `storeys.com` (`43 → 29`, `content=24`, *"Real Estate News in Canada"*), `jerseydigs.com` (`43 → 26`, `content=20`, apartments/rentals), `ew.com` (`43 → 12`, entertainment), `atlas.taboolanews.com` (3 opaque URLs, `46 → 33`, generic Taboola News).

### 7. Match Audit, Missed Opportunities & Recommendations
- **Irrelevant matched inventory (integer `< 35`):** `715` URLs = `16,187` sampled (**`161,870`** est. full, **`8.38%`** of matched traffic). `realtor.com` accounts for `86.2%` of matched URLs (`83.42%` of traffic), `96.4%` genuine US home searches.
- **Overbroad target handling:** `TargetMatcher` enforces exact > longest path-boundary prefix > domain matching while keeping subdomains distinct. Paired narrowing: `REMOVE realtor.com` + `ADD /realestateandhomes-search` & `/realestateandhomes-detail`; `REMOVE zillow.com` + `ADD /homes/for_sale`; `REMOVE goodhousekeeping.com/home` (`38,470` est. waste). **Live crawling directly added 3 new `REMOVE` targets:** `jerseydigs.com`, `chicago.urbanize.city`, and `storeys.com`.
- **Missed opportunities (`15` grouped):** `5` **Confirmed Relevant** (`elledecor.com/design-decorate` `SECTION`, `yellowbrickhome.com/...`, `yahoo.com/finance/real-estate/.../buy-400-000-house-vs-...`, `hometalk.com/...`, `financialsamurai.com/...`) + `10` **High-Potential Review** (`LOW` confidence — withheld for human review).
- **Final `outputs/recommendations.csv`:** **`30` actionable proposals** (**`10 add`** / **`20 remove`**; **`site=10, section=16, page=4`**; integer `score` `0–100`, `0` duplicates). Pure `REMOVE` est. `79,790` traffic; narrowed parents `1,656,030`; retained narrow `ADD` `1,579,370`; net-new missed `ADD` `610`. **`80` uncertain items** isolated in `outputs/recommendations_pending_review.csv`.

### 8. Feedback Loop & 100M Bid Request Scalability
- **Governance:** Daily incremental ingestion (`02:00 UTC`), weekly recommendations (`Mon 04:00 UTC`), monthly PSI/drift review; mandatory human approval, `≥ 2` consecutive bad cycles before removal, `20%` net volume-shift guard, versioned snapshots + rollback, immutable audit log. Active alert: **`WARNING` `top_domain_concentration = 83.42%`** (`realtor.com` > `80%` threshold).
- **100M Bid Requests (20% matched / 80% missed — *estimated production design*):** Deduplicate to `~1.2M` unique URLs (`100:1` matched, `80:1` missed); offline CPU scoring ≈ **`2.5 min`** (4 cores); selective crawling (`2%` of unique missed) ≈ **`20,000` URLs**; online bidder uses an **in-memory prefix trie / Redis hash (`< 1 ms` p99)** — zero live ML/crawling; storage `20.5 GB` raw → **`3.7 GB`** Parquet, **`293 MB`** cache.

### 9. Limitations & Conclusion
No ground-truth labels or live campaign outcomes were supplied; `precision`, `recall`, `F1`, `CTR`, `CPA`, and conversion lift are intentionally reported as **`null`** (never fabricated). On the live crawl, one single-city token (`"paris"` in `oldhousedreams.com/page/4`) triggered the non-US cap (`43 → 34`), highlighting an opportunity for density-weighted geo scoring. ContextIQ delivers a reproducible, tested (**`64` passing tests**), explainable system with live selective crawling, genuine URL-vs-content comparisons, exact required CSV schemas, `6` charts, an authenticated Streamlit dashboard (Login + SQLite Sign Up), and a safe production blueprint.
