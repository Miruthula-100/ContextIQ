# ContextIQ – AI-Powered Advertising Intelligence & Targeting Optimization

> *Turning Web Context into Smarter Advertising Decisions.*

ContextIQ is a modular, explainable, and reproducible contextual targeting feedback-loop system built for the **AtomicAds.ai AI/ML Internship Assignment**.

---

## 1. Project Overview & Problem Statement
Contextual ad targeting matches ads to webpages using URL/content signals without relying on invasive user tracking. However, static targeting lists accumulate **false positives** (wasted spend on irrelevant pages) and miss **relevant inventory** (lost reach). ContextIQ scores URLs transparently, selectively crawls only uncertain/opaque pages, audits existing targets using strict path-boundary rules, discovers missed opportunities, proposes deduplicated `ADD`/`REMOVE` recommendations, and models a production feedback loop built to scale to **100 million bid requests**.

## 2. Campaign Context & Objective
- **Advertiser:** Large US homebuilder selling newly constructed single-family homes and townhomes.
- **Objective:** Reach US adults 25+ (first-time homebuyers, move-up families, downsizers) planning to buy within 6–18 months and build consideration for new construction over resale.
- **Relevant Topics:** Home buying/selling, new construction, floor plans, mortgages/financing, housing market & US real estate news, home design/interior décor, kitchens & renovation, outdoor living/landscaping, relocation & neighborhoods.
- **Irrelevant Topics:** Recipes/cooking, gift guides/shopping deals, celebrity/entertainment, sports/gaming, politics/crime, weather, commercial real estate, rental-only content, and non-US real estate.

## 3. System Architecture
```text
data/ (match_log.csv, miss_log.csv, target_list.csv)
   │
   ▼
[1] src/data_loader.py           ── Schema validation, quality checks, cross-dataset checks
   ▼
[2] src/url_processor.py         ── Normalization, subdomains, multi-part TLDs, opaque flags
   ▼
[3] src/relevance_scorer.py      ── Hybrid 0–100 scorer (Lexical + TF-IDF + URL + optional embeddings)
   ▼
[4] src/crawler.py (opt-in)      ── Selective polite crawling (robots.txt, 1 req/s/domain, cache)
   ├── [5] src/match_auditor.py  ── Strict longest-prefix matching, false-positive & overbroad audit
   └── [6] src/miss_analyzer.py  ── SITE / SECTION / PAGE missed opportunity grouping
   ▼
[7] src/recommendation_engine.py ── Deduplicated ADD/REMOVE + paired NARROW + human-review queue
   ▼
[8] src/feedback_loop.py         ── Approval gate, rollback, PSI drift alerts, 100M scale model
   ▼
[9] src/reporting.py & main.py   ── Atomic CSV export, summary reports, 6 Matplotlib charts
   ▼
[10] dashboard/app.py            ── Interactive Streamlit dashboard (reads saved outputs only)
```

## 4. Technology Stack
- **Core Python 3.10+**, `pandas`, `numpy`, `scikit-learn`
- **Crawling & Parsing:** `requests`, `beautifulsoup4`
- **Visualization, PDF & Dashboard:** `matplotlib`, `streamlit`
- **Optional (non-blocking):** `sentence-transformers` (local-only fallback if not installed)
- **Testing:** Python built-in `unittest`

## 5. Project Folder Structure
```text
ContextIQ/
├── data/                         # Unchanged original assignment CSVs
│   ├── match_log.csv             # 10,000 matched URLs (url, sampled_count)
│   ├── miss_log.csv              # 10,000 missed URLs (url, sampled_count)
│   └── target_list.csv           # 1,000 targeting rules (target)
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── url_processor.py
│   ├── relevance_scorer.py
│   ├── crawler.py
│   ├── match_auditor.py
│   ├── miss_analyzer.py
│   ├── recommendation_engine.py
│   ├── feedback_loop.py
│   └── reporting.py
├── dashboard/
│   ├── __init__.py
│   ├── data_utils.py             # Pure-Python loading & filtering helpers
│   └── app.py                    # Streamlit UI
├── outputs/
│   ├── scored_matches.csv        # Required deliverable (10,000 rows)
│   ├── scored_misses.csv         # Required deliverable (10,000 rows)
│   ├── recommendations.csv       # Required deliverable (30 rows)
│   ├── crawl_results.csv         # Per-URL crawl outcomes & scores (50 rows)
│   ├── content_score_comparison.csv  # SUCCESS-only URL vs content scores (40 rows)
│   ├── content_score_comparison.json # Summary comparison metrics
│   ├── crawl_execution_summary.json  # Actual crawl statistics
│   ├── match_audit_targets.csv
│   ├── missed_opportunities.csv
│   ├── recommendations_pending_review.csv
│   ├── feedback_loop_config.json
│   ├── feedback_metrics.json
│   ├── feedback_loop_design.md
│   ├── analytical_summary.md
│   ├── analytical_summary.json
│   ├── final_technical_report.md
│   ├── final_technical_report.pdf
│   ├── pipeline_run_log.json
│   └── visualizations/           # 6 publication-quality PNG charts
├── cache/                        # Persistent crawl cache (ignored by git)
├── tests/                        # 64 unit, integration, auth & compliance tests
├── config.json                   # Central crawl & threshold configuration
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 6. Input Data Summary
- **`match_log.csv`**: `10,000` rows, `193,125` sampled traffic (`1,931,250` est. full × 10), `100` unique hosts (`realtor.com` = `8,624` URLs / `83.42%` of matched traffic).
- **`miss_log.csv`**: `10,000` rows, `108,392` sampled traffic (`1,083,920` est. full × 10), `1,958` unique hosts.
- **`target_list.csv`**: `1,000` rows, `381` unique hosts (mix of domain, section, and article targets).
- `0` missing values, `0` duplicates, `0` exact match/miss overlaps. Input files remain untouched.
- Note: `sampled_count` represents a **1-in-10 sample**, so estimated full traffic is `sampled_count × 10`.

## 7. Relevance Scoring Methodology
Every URL receives a deterministic **0–100** score, band, confidence (`HIGH`/`MEDIUM`/`LOW`), and human-readable `reason`:
- **Lexical Topic & Trap Score (`0.40`):** Longest-first word-boundary regexes across multi-tier positive topics and strong negative/trap groups (rentals, commercial, non-US TLDs/geos, celebrity mansions, crime/politics, sports/gaming, recipes/food, weather, holiday crafts/pests, tiny homes/raw land).
- **TF-IDF Cosine Similarity (`0.30`):** N-gram `(1, 2)` similarity against positive and negative campaign intent prototypes.
- **URL Structural & Geo Prior (`0.30`):** US state/listing patterns, subdomain signals, domain priors, and neutral uncertainty pull for opaque URLs.
- **Optional Semantic Similarity (`0.25` when enabled & locally cached):** Non-blocking `sentence-transformers` (`all-MiniLM-L6-v2`) integration; cleanly reweights to `0.00` when unavailable.
- **Bands:** `Relevant (≥ 60.0)` | `Review (35.0–59.9)` | `Irrelevant (< 35.0)`.

## 8. Selective Crawling Strategy & Safeguards
`src/crawler.py` crawls **only** high-value uncertain URLs (opaque paths, meaningless IDs, borderline scores, `LOW` confidence, high traffic impact), never all `20,000` URLs:
- `robots.txt` compliance (cached per domain), **`1 req/sec/domain`** rate limit, descriptive User-Agent.
- Persistent JSON disk cache (`cache/crawl_cache.json`), duplicate prevention, `8s` timeout, bounded retries on transient 5xx/timeouts.
- Honest status logging: `SUCCESS`, `SKIPPED_ROBOTS`, `DEAD_LINK`, `BLOCKED_OR_PAYWALL`, `JS_ONLY_PAGE`, `NON_HTML`, `HTTP_ERROR`, `NETWORK_ERROR`.
- HTML boilerplate removal via BeautifulSoup (`title`, meta description, `h1–h3`, body text), separate content score, and `75%` content / `25%` URL blending (`scored_from="crawl"` on success, `scored_from="crawl_failed"` on failure/robots block while retaining the URL-only score).
- Latest verified run (`config.json` default budget `50`): **`4,745`** eligible → **`50`** attempted → **`40` `SUCCESS`**, **`9` `BLOCKED_OR_PAYWALL`**, **`1` `SKIPPED_ROBOTS`** (`realtor.com`), generating genuine URL-only vs. content-score comparisons (`1` increased, `39` decreased, avg `|Δ| = 18.4`, `38` classifications changed).

## 9. Match Auditing & Missed Opportunity Discovery
- **Strict matching (`TargetMatcher`):** Exact URL > longest path-boundary prefix > domain match; leading `www.` stripped while **all other subdomains remain distinct** (`finance.yahoo.com` ≠ `yahoo.com`, `/home` ≠ `/homes`).
- **Match Audit (`src/match_auditor.py`):** Identifies irrelevant matched inventory (`715` URLs at integer `< 35`, `161,870` est. full traffic) and flags overly broad targets for narrowing instead of blind domain removal.
- **Missed Opportunities (`src/miss_analyzer.py`):** Groups genuinely untargeted URLs into `SITE` (`≥ 3` URLs, broad relevance, non-portal), `SECTION` (`≥ 2` URLs, non-generic path), or `PAGE` (isolated evidence). Found **`15`** opportunities (`5` Confirmed Relevant, `10` High-Potential Review).

## 10. Recommendation Engine
`src/recommendation_engine.py` combines audit + miss evidence into **`30`** deduplicated, contradiction-free recommendations (`add = 10`, `remove = 20`; `site = 10`, `section = 16`, `page = 4`), while routing **`80`** uncertain items to `outputs/recommendations_pending_review.csv`. Live selective crawling directly identified 3 additional `remove` targets (`jerseydigs.com`, `chicago.urbanize.city`, `storeys.com`).
- **Action meanings:** `add` = propose targeting this target; `remove` = propose removing this target.
- **Level meanings:** `site` = whole hostname; `section` = path prefix (e.g., `realtor.com/realestateandhomes-search`); `page` = single URL.
- **Narrowing:** Overbroad parents with clean multi-URL child sections produce paired `[NARROW-PARENT]` `REMOVE` + `[NARROW-REPLACEMENT]` `ADD` rows.

## 11. Production Feedback-Loop Design
Documented in full in [outputs/feedback_loop_design.md](outputs/feedback_loop_design.md):
- **Schedules:** Daily incremental ingestion (`02:00 UTC`), weekly recommendations (`Mon 04:00 UTC`), monthly drift review (`1st 06:00 UTC`).
- **Safeguards:** Mandatory human approval, `≥ 2` consecutive bad cycles before removal, `20%` net volume-shift guard, versioned snapshots + rollback, immutable audit log.
- **100M Bid Requests (20% matched / 80% missed) Estimate:** Deduplicating to `~1.2M` unique URLs → `~2.5 min` offline CPU scoring (4 cores), `~20K` selective crawls (`2%` of unique missed), `< 1 ms` online prefix-trie lookup (zero live ML/crawling).

## 12. Windows PowerShell Installation
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 13. Running the Pipeline
```powershell
# Full pipeline (reads config.json: selective crawling ON, budget 50, robots.txt + 1 req/s/domain)
python main.py

# Fast offline run (skip crawling)
python main.py --no-crawl

# Other execution modes
python main.py --mode score-only
python main.py --mode analyze
python main.py --mode report-only

# Override crawl budget
python main.py --enable-crawl --max-crawl-urls 25 --max-crawl-per-domain 3
```

## 14. Configuring Authentication (Sign Up & Admin Login) & Launching the Dashboard

The ContextIQ dashboard supports **both**:
1. **Public User Registration (Sign Up)** stored locally in SQLite (`data/users.db`, automatically created and excluded from GitHub via `.gitignore`).
2. **Preconfigured Administrator Accounts** via `.streamlit/secrets.toml` or environment variables.

Both flows use **Argon2id** hashed passwords (`auth.py` + `dashboard/login.py`), parameterized SQL queries, and constant-time password verification. No plain-text passwords are ever stored.

### Option A — Register a New Account Directly in the UI (Sign Up)
1. Launch `streamlit run dashboard/app.py`.
2. Click **`Don't have an account? Sign Up`**.
3. Enter your **Full name**, **Email address**, **Password**, and **Confirm password**.
   - Password rules: `≥ 8` characters with **uppercase**, **lowercase**, **number**, and **special character**.
4. Click **`Create Account`** — you are redirected back to Login to sign in with your email and password.

### Option B — Configure an Administrator Account (Windows PowerShell)
```powershell
# Generate an Argon2id hash (hidden prompt — nothing echoed)
python auth.py --hash

# Copy template (already gitignored) and paste your generated $argon2id$... hash
Copy-Item .streamlit/secrets.toml.example .streamlit/secrets.toml
```
Or set environment variables for the current PowerShell session:
```powershell
$env:CONTEXTIQ_AUTH_USERNAME = "analyst"
$env:CONTEXTIQ_AUTH_PASSWORD_HASH = '$argon2id$v=19$m=65536,t=3,p=4$YOUR_GENERATED_HASH'
$env:CONTEXTIQ_AUTH_DISPLAY_NAME = "ContextIQ Analyst"
```
*(Use single quotes around `$argon2id$...` in PowerShell so `$` characters are not expanded as variables.)*

### Launch the Authenticated Dashboard
```powershell
streamlit run dashboard/app.py
```
Reads exclusively from `outputs/` and `data/` generated by `python main.py`. Unauthenticated users only see the Login / Sign Up screen; all 6 sections (`Overview`, `Relevance Intelligence`, `Match Audit`, `Missed Opportunities`, `Recommendations`, and `Production Feedback Loop`) are gated behind authentication.

> **Security Scope Note:** This authentication layer is built for a **local internship demonstration**, not a certified production identity system. Streamlit session-state authentication alone does not provide enterprise SSO/OAuth, MFA, HTTPS termination, hardened cookie/session management, rate limiting against distributed brute-force attacks, or multi-user RBAC.

## 15. Output Files
| File | Description |
| :--- | :--- |
| `outputs/scored_matches.csv` | Required: `url, score, scored_from, reason, matched_target` (`10,000` rows; integer `score` `0–100`; `scored_from` in `url`/`crawl`/`crawl_failed`) |
| `outputs/scored_misses.csv` | Required: `url, score, scored_from, reason` (`10,000` rows; integer `score` `0–100`; `scored_from` in `url`/`crawl`/`crawl_failed`) |
| `outputs/recommendations.csv` | Required: `target, action, level, score, url_count, sampled_count, reason` (`30` rows; integer `score` `0–100`; lowercase `action`: `add`/`remove`; lowercase `level`: `site`/`section`/`page`) |
| `outputs/crawl_results.csv` | Per-URL crawl outcomes, extracted title, URL/content/final scores, `scored_from` (`50` rows) |
| `outputs/content_score_comparison.csv` | `SUCCESS`-only URL vs. content-score comparison (`40` rows; failed/blocked excluded) |
| `outputs/content_score_comparison.json` | Aggregate comparison stats (`compared_urls_count`, shifts, avg `|Δ|`, examples) |
| `outputs/crawl_execution_summary.json` | Actual crawl run counts, status breakdown, duration, and active config |
| `outputs/match_audit_targets.csv` | Per-target audit stats, overbroad flags, and waste breakdown (`298` matched targets) |
| `outputs/missed_opportunities.csv` | Grouped missed opportunities with supporting URLs & tiers (`15` rows) |
| `outputs/recommendations_pending_review.csv` | Human-review queue withheld from auto-recommendations (`80` rows) |
| `outputs/feedback_loop_config.json` | Externalized thresholds, schedules, crawl policies, safeguards |
| `outputs/feedback_metrics.json` | Measured prototype metrics, drift alerts, `null` label-dependent fields, 100M estimates |
| `outputs/feedback_loop_design.md` | Detailed production architecture & scalability report |
| `outputs/analytical_summary.md` / `.json` | Executive analytical summary generated by `src/reporting.py` |
| `outputs/final_technical_report.md` / `.pdf` | Concise 2-page technical report |
| `outputs/visualizations/*.png` | 6 Matplotlib charts summarizing scores, bands, recommendations, domains, monitoring |

## 16. Testing
```powershell
python -m unittest discover -s tests -v
```
Tests cover data ingestion, URL normalization, hybrid scoring, mocked crawling/caching/`robots.txt`, strict path-boundary matching, missed-opportunity grouping, recommendation safeguards, feedback-loop approval/rollback/PSI drift, pipeline fault isolation, and dashboard utilities.

## 17. Limitations & Future Improvements
- **No ground-truth labels:** Supervised `precision`, `recall`, `F1`, and live `CTR`/`CPA`/`ROAS` lift are intentionally reported as `null` until real labels/campaign outcomes exist.
- **Bounded selective crawling & geo trap sensitivity:** Each run politely crawls up to `50` of `4,745` eligible URLs (`robots.txt` + `1 req/sec/domain`). During content scoring, a single non-US city token (`"paris"` inside `oldhousedreams.com/page/4`) triggered the non-US trap cap (`43 → 34`). Future work can weight geo traps by token density.
- **Mixed listing pages:** Generic US city search URLs (`realtor.com/realestateandhomes-search/<city>_<state>`) cannot distinguish new construction vs. resale from URL text alone.
- **Future upgrades:** Persist `TargetChangeRegistry` to PostgreSQL/SQLite, enable local `sentence-transformers` on `Review`-band URLs, add human-labeled calibration sets, and automate daily Airflow/Prefect DAG scheduling.
