"""
crawler.py — Phase 4 (Task 2): Selective Webpage Crawling Engine for ContextIQ.

Prioritizes only high-value uncertain URLs (opaque paths, meaningless IDs,
borderline scores, LOW confidence, high traffic impact) instead of crawling
all 20,000 URLs.

Built-in safety & politeness:
  - robots.txt compliance (cached per domain, never bypassed)
  - Strict rate limit: max 1 request/second per domain
  - Descriptive User-Agent
  - Persistent disk cache (cache/crawl_cache.json) to prevent repeat crawls
  - Duplicate crawl prevention
  - Separate connect/read timeouts and bounded retries for transient errors only
  - Honest status recording: SUCCESS, SKIPPED_ROBOTS, DEAD_LINK,
    BLOCKED_OR_PAYWALL, JS_ONLY_PAGE, NON_HTML, HTTP_ERROR, NETWORK_ERROR
  - HTML boilerplate removal & structured extraction (title, meta, headings, body)
  - Separate content_score + transparent blended final_score (75% content / 25% URL)
  - Required scored_from values strictly: "url", "crawl", or "crawl_failed"

Never fabricates webpage content or silently hides crawl failures.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from typing import Callable, Dict, List, Optional, Set, Tuple
from urllib import robotparser

from bs4 import BeautifulSoup
import pandas as pd
import requests

from src.relevance_scorer import (
    HybridRelevanceScorer,
    IRRELEVANT_THRESHOLD,
    RELEVANT_THRESHOLD,
    classify_band,
)
from src.url_processor import extract_url_features


USER_AGENT = "ContextIQ-Bot/1.0 (+contextual-targeting-audit; educational-assignment)"
DEFAULT_CACHE_PATH = Path(__file__).resolve().parent.parent / "cache" / "crawl_cache.json"
DEFAULT_LOG_PATH = Path(__file__).resolve().parent.parent / "outputs" / "crawl_log.csv"
DEFAULT_RESULTS_PATH = Path(__file__).resolve().parent.parent / "outputs" / "crawl_results.csv"
DEFAULT_COMPARISON_CSV_PATH = Path(__file__).resolve().parent.parent / "outputs" / "content_score_comparison.csv"
DEFAULT_COMPARISON_JSON_PATH = Path(__file__).resolve().parent.parent / "outputs" / "content_score_comparison.json"
DEFAULT_SUMMARY_JSON_PATH = Path(__file__).resolve().parent.parent / "outputs" / "crawl_execution_summary.json"

MIN_CONTENT_CHARS = 150
RATE_LIMIT_SECONDS = 1.0  # Max 1 request per second per domain
CONNECT_TIMEOUT_SECONDS = 5.0
READ_TIMEOUT_SECONDS = 8.0
MAX_RETRIES = 2
MAX_BODY_CHARS = 5000
CONTENT_BLEND_WEIGHT = 0.75
URL_BLEND_WEIGHT = 0.25

REQUIRED_COMPARISON_COLUMNS = [
    "url",
    "url_only_score",
    "content_score",
    "final_score",
    "score_difference",
    "classification_changed",
]

_PAYWALL_MARKERS = (
    "subscribe to continue reading",
    "subscribe to read",
    "already a subscriber",
    "sign in to continue reading",
    "create a free account to continue",
    "access denied",
    "just a moment",
    "enable cookies",
    "verify you are human",
    "unusual traffic from your computer",
    "bot detection",
    "cloudflare",
    "paywall",
)

_JS_ONLY_MARKERS = (
    "enable javascript",
    "javascript is required",
    "you need to enable javascript",
    "please turn on javascript",
    "browser does not support javascript",
)

_BOILERPLATE_TAGS = (
    "script", "style", "noscript", "header", "footer", "nav", "aside",
    "form", "svg", "iframe", "button", "figure", "figcaption",
)


@dataclass
class CrawlCandidate:
    """A URL selected for selective crawling along with priority metadata."""

    url: str
    normalized_url: str
    host: str
    dataset_source: str  # "match_log" or "miss_log"
    url_score: float
    confidence: str
    sampled_count: int
    is_opaque: bool
    priority_score: float
    crawl_reason: str


@dataclass
class CrawlResult:
    """Structured audit record for a single crawled URL."""

    url: str
    normalized_url: str
    host: str
    dataset_source: str
    crawl_reason: str
    crawl_status: str
    http_status: Optional[int]
    content_available: bool
    title: str
    extracted_chars: int
    url_score: float
    url_only_score: float
    content_score: Optional[float]
    final_score: float
    score_difference: float
    url_band: str
    final_band: str
    classification_changed: bool
    scored_from: str  # strictly "crawl" or "crawl_failed"
    final_reason: str
    failure_reason: str
    from_cache: bool
    crawled_at: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def select_crawl_candidates(
    scored_matches: pd.DataFrame,
    scored_misses: pd.DataFrame,
    max_urls: int = 50,
    max_per_domain: int = 3,
) -> List[CrawlCandidate]:
    """
    Identify and rank URLs where URL-only scoring is insufficient.

    Prioritizes:
      - Opaque URLs / meaningless IDs / root-only pages
      - Borderline scores (IRRELEVANT_THRESHOLD <= score < RELEVANT_THRESHOLD, i.e. 35–59) or LOW confidence
      - High-volume URLs (sampled_count impact)

    Excludes sufficiently confident non-opaque URLs and deduplicates by normalized URL.
    """
    combined_frames = []
    for label, df in (("match_log", scored_matches), ("miss_log", scored_misses)):
        tmp = df[["url", "sampled_count", "score", "confidence", "band"]].copy()
        tmp["dataset_source"] = label
        combined_frames.append(tmp)
    all_df = pd.concat(combined_frames, ignore_index=True)

    candidates: List[CrawlCandidate] = []
    seen_norm: Set[str] = set()

    for row in all_df.itertuples(index=False):
        feat = extract_url_features(row.url)
        if feat.normalized_url in seen_norm or not feat.host:
            continue

        is_borderline = IRRELEVANT_THRESHOLD <= row.score < RELEVANT_THRESHOLD
        is_low_conf = row.confidence == "LOW"
        is_high_volume = row.sampled_count >= 20

        # Skip URLs that are already clear and non-opaque
        if not feat.is_opaque and not is_borderline and not is_low_conf:
            continue
        # Skip HIGH-confidence non-opaque pages completely
        if row.confidence == "HIGH" and not feat.is_opaque:
            continue

        seen_norm.add(feat.normalized_url)

        priority = 0.0
        reasons: List[str] = []
        if feat.is_opaque:
            priority += 45.0
            reasons.append(f"Opaque URL ({'; '.join(feat.opaque_reasons[:2])})")
        if is_borderline:
            closeness = max(0.0, 15.0 - abs(row.score - 47.5))
            priority += 20.0 + closeness
            reasons.append(f"Borderline score ({row.score:.1f})")
        if is_low_conf:
            priority += 15.0
            reasons.append("LOW confidence")
        if is_high_volume:
            priority += min(30.0, row.sampled_count * 0.4)
            reasons.append(f"High traffic (n={row.sampled_count})")
        else:
            priority += min(15.0, row.sampled_count * 0.5)

        if row.dataset_source == "match_log" and row.score < RELEVANT_THRESHOLD:
            priority += 8.0

        candidates.append(
            CrawlCandidate(
                url=row.url,
                normalized_url=feat.normalized_url,
                host=feat.host,
                dataset_source=row.dataset_source,
                url_score=float(row.score),
                confidence=str(row.confidence),
                sampled_count=int(row.sampled_count),
                is_opaque=bool(feat.is_opaque),
                priority_score=round(priority, 2),
                crawl_reason="; ".join(reasons),
            )
        )

    candidates.sort(key=lambda c: (c.priority_score, c.sampled_count), reverse=True)

    selected: List[CrawlCandidate] = []
    domain_counts: Dict[str, int] = {}
    for cand in candidates:
        cnt = domain_counts.get(cand.host, 0)
        if cnt >= max_per_domain:
            continue
        selected.append(cand)
        domain_counts[cand.host] = cnt + 1
        if len(selected) >= max_urls:
            break

    return selected


def extract_structured_content(html: str) -> Dict[str, str]:
    """
    Strip HTML boilerplate and extract title, meta_description, headings, and body_text.

    Never fabricates webpage content.
    """
    if not html:
        return {"title": "", "meta_description": "", "headings": "", "body_text": ""}

    soup = BeautifulSoup(html, "html.parser")

    title = ""
    if soup.title and soup.title.string:
        title = re.sub(r"\s+", " ", soup.title.string).strip()

    meta_desc = ""
    meta_tag = soup.find("meta", attrs={"name": re.compile(r"^description$", re.I)})
    if meta_tag and meta_tag.get("content"):
        meta_desc = re.sub(r"\s+", " ", str(meta_tag["content"])).strip()

    for tag_name in _BOILERPLATE_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()

    container = soup.find("article") or soup.find("main") or soup.body or soup
    heading_chunks: List[str] = []
    for h_tag in container.find_all(["h1", "h2", "h3"]):
        htxt = re.sub(r"\s+", " ", h_tag.get_text(" ", strip=True))
        if len(htxt) >= 8:
            heading_chunks.append(htxt)

    body_chunks: List[str] = []
    for elem in container.find_all(["p", "li"]):
        txt = re.sub(r"\s+", " ", elem.get_text(" ", strip=True))
        if len(txt) >= 25:
            body_chunks.append(txt)

    if not body_chunks:
        raw_text = re.sub(r"\s+", " ", container.get_text(" ", strip=True))
        body_text = raw_text
    else:
        body_text = " ".join(body_chunks)

    headings = " ".join(heading_chunks)[:1000]
    combined_body = f"{meta_desc} {headings} {body_text}".strip()[:MAX_BODY_CHARS]
    return {
        "title": title[:300],
        "meta_description": meta_desc[:400],
        "headings": headings,
        "body_text": combined_body,
    }


def extract_main_content(html: str) -> Tuple[str, str, str]:
    """Backward-compatible helper returning (title, meta_description, main_text)."""
    s = extract_structured_content(html)
    return s["title"], s["meta_description"], s["body_text"]


def _classify_html_page(html: str, title: str, body_text: str) -> Tuple[str, str]:
    """Detect paywall/blocked pages and JS-only empty shells honestly."""
    low_html = html.lower()
    low_combined = f"{title} {body_text}".lower()

    if len(body_text) < 400:
        for marker in _PAYWALL_MARKERS:
            if marker in low_combined or (len(body_text) < 150 and marker in low_html):
                return "BLOCKED_OR_PAYWALL", f"Detected paywall/block marker: '{marker}'"

    if len(body_text) < MIN_CONTENT_CHARS:
        for marker in _JS_ONLY_MARKERS:
            if marker in low_html:
                return "JS_ONLY_PAGE", f"JavaScript-only page shell ('{marker}')"
        if "<script" in low_html and (
            'id="root"' in low_html or 'id="__next"' in low_html or 'id="app"' in low_html
        ):
            return "JS_ONLY_PAGE", "JavaScript SPA shell with minimal rendered HTML"
        return "JS_ONLY_PAGE", f"Insufficient extracted body text ({len(body_text)} chars)"

    return "SUCCESS", ""


class SelectiveCrawler:
    """Polite, cached, robots.txt-compliant selective crawler with content rescoring."""

    def __init__(
        self,
        scorer: Optional[HybridRelevanceScorer] = None,
        cache_path: Path | str = DEFAULT_CACHE_PATH,
        rate_limit_seconds: float = RATE_LIMIT_SECONDS,
        timeout_seconds: float = READ_TIMEOUT_SECONDS,
        connect_timeout_seconds: float = CONNECT_TIMEOUT_SECONDS,
        max_retries: int = MAX_RETRIES,
        respect_robots_txt: bool = True,
        user_agent: str = USER_AGENT,
        content_blend_weight: float = CONTENT_BLEND_WEIGHT,
        url_blend_weight: float = URL_BLEND_WEIGHT,
        http_get: Optional[Callable[..., requests.Response]] = None,
        robots_fetcher: Optional[Callable[[str], Optional[robotparser.RobotFileParser]]] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.scorer = scorer or HybridRelevanceScorer(enable_semantic=False)
        self.cache_path = Path(cache_path)
        self.rate_limit_seconds = rate_limit_seconds
        self.connect_timeout_seconds = connect_timeout_seconds
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.respect_robots_txt = respect_robots_txt
        self.user_agent = user_agent
        self.content_blend_weight = content_blend_weight
        self.url_blend_weight = url_blend_weight
        self._sleep = sleep_fn
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": user_agent, "Accept-Language": "en-US,en;q=0.9"})
        self._http_get = http_get or self._session.get
        self._robots_fetcher = robots_fetcher or self._fetch_robots

        self._last_req_ts: Dict[str, float] = {}
        self._robots_cache: Dict[str, Optional[robotparser.RobotFileParser]] = {}
        self._cache: Dict[str, Dict[str, object]] = self._load_cache()

    def _timeout_arg(self) -> Tuple[float, float]:
        return (self.connect_timeout_seconds, self.timeout_seconds)

    def _load_cache(self) -> Dict[str, Dict[str, object]]:
        if not self.cache_path.exists():
            return {}
        try:
            return json.loads(self.cache_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self._cache, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _rate_limit(self, host: str) -> None:
        now = time.monotonic()
        last = self._last_req_ts.get(host)
        if last is not None:
            wait = self.rate_limit_seconds - (now - last)
            if wait > 0:
                self._sleep(wait)
        self._last_req_ts[host] = time.monotonic()

    def _fetch_robots(self, host: str) -> Optional[robotparser.RobotFileParser]:
        rp = robotparser.RobotFileParser()
        robots_url = f"https://{host}/robots.txt"
        try:
            self._rate_limit(host)
            resp = self._http_get(robots_url, timeout=self._timeout_arg(), allow_redirects=True)
            if resp.status_code == 200:
                rp.parse(resp.text.splitlines())
                return rp
            if resp.status_code in (404, 410):
                rp.allow_all = True
                return rp
            return None
        except Exception:
            return None

    def _is_allowed_by_robots(self, host: str, target_url: str) -> Tuple[bool, str]:
        if not self.respect_robots_txt:
            return True, ""
        if host not in self._robots_cache:
            self._robots_cache[host] = self._robots_fetcher(host)
        rp = self._robots_cache[host]
        if rp is None:
            return True, "robots.txt unavailable"
        allowed = rp.can_fetch(self.user_agent, target_url)
        return allowed, "" if allowed else "Disallowed by robots.txt"

    def _fetch_with_retries(self, url: str, host: str) -> Tuple[Optional[requests.Response], str]:
        last_err = ""
        for attempt in range(self.max_retries + 1):
            try:
                self._rate_limit(host)
                resp = self._http_get(url, timeout=self._timeout_arg(), allow_redirects=True)
                if resp.status_code in (500, 502, 503, 504) and attempt < self.max_retries:
                    self._sleep(0.5 * (attempt + 1))
                    continue
                return resp, ""
            except requests.exceptions.Timeout:
                last_err = f"Request timed out (connect={self.connect_timeout_seconds}s, read={self.timeout_seconds}s)"
            except requests.exceptions.SSLError as exc:
                return None, f"SSL error: {exc}"
            except requests.exceptions.ConnectionError as exc:
                last_err = f"Connection error: {exc.__class__.__name__}"
            except requests.exceptions.RequestException as exc:
                last_err = f"Request error: {exc}"
            if attempt < self.max_retries:
                self._sleep(0.3 * (attempt + 1))
        return None, last_err

    def _score_from_extracted(
        self,
        url: str,
        url_res,
        title: str,
        meta_desc: str,
        headings: str,
        body: str,
    ) -> Tuple[float, float, str, str, str, bool]:
        c_score, blended_res = self.scorer.blend_url_and_content(
            url=url,
            url_result=url_res,
            title=title,
            meta_description=meta_desc,
            headings=headings,
            body_text=body,
            content_weight=self.content_blend_weight,
            url_weight=self.url_blend_weight,
        )
        url_band = classify_band(url_res.score)
        final_band = blended_res.band
        return (
            c_score,
            blended_res.score,
            blended_res.reason,
            url_band,
            final_band,
            url_band != final_band,
        )

    def crawl_one(self, candidate: CrawlCandidate) -> CrawlResult:
        """Crawl (or reuse cache for) a single candidate URL and rescore if extracted."""
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        key = candidate.normalized_url
        url_res = self.scorer.score_url(candidate.url)
        url_band = classify_band(url_res.score)

        # Reuse persistent cache cleanly (never re-fetch!)
        if key in self._cache:
            cached = self._cache[key]
            status = str(cached.get("crawl_status", "NETWORK_ERROR"))
            title = str(cached.get("title", ""))
            meta_desc = str(cached.get("meta_description", ""))
            headings = str(cached.get("headings", ""))
            body = str(cached.get("body_text", ""))
            if status == "SUCCESS" and body:
                c_score, f_score, f_reason, _, f_band, changed = self._score_from_extracted(
                    candidate.url, url_res, title, meta_desc, headings, body
                )
                return CrawlResult(
                    url=candidate.url,
                    normalized_url=key,
                    host=candidate.host,
                    dataset_source=candidate.dataset_source,
                    crawl_reason=candidate.crawl_reason,
                    crawl_status=status,
                    http_status=cached.get("http_status"),
                    content_available=True,
                    title=title,
                    extracted_chars=len(body),
                    url_score=url_res.score,
                    url_only_score=url_res.score,
                    content_score=c_score,
                    final_score=f_score,
                    score_difference=round(f_score - url_res.score, 1),
                    url_band=url_band,
                    final_band=f_band,
                    classification_changed=changed,
                    scored_from="crawl",
                    final_reason=f_reason,
                    failure_reason="",
                    from_cache=True,
                    crawled_at=str(cached.get("crawled_at", now_iso)),
                )
            return CrawlResult(
                url=candidate.url,
                normalized_url=key,
                host=candidate.host,
                dataset_source=candidate.dataset_source,
                crawl_reason=candidate.crawl_reason,
                crawl_status=status,
                http_status=cached.get("http_status"),
                content_available=False,
                title=title,
                extracted_chars=0,
                url_score=url_res.score,
                url_only_score=url_res.score,
                content_score=None,
                final_score=url_res.score,
                score_difference=0.0,
                url_band=url_band,
                final_band=url_band,
                classification_changed=False,
                scored_from="crawl_failed",
                final_reason=url_res.reason,
                failure_reason=str(cached.get("failure_reason", "")),
                from_cache=True,
                crawled_at=str(cached.get("crawled_at", now_iso)),
            )

        fetch_url = f"https://{key}"
        allowed, robots_note = self._is_allowed_by_robots(candidate.host, fetch_url)
        if not allowed:
            self._cache[key] = {
                "crawl_status": "SKIPPED_ROBOTS",
                "http_status": None,
                "title": "",
                "meta_description": "",
                "headings": "",
                "body_text": "",
                "failure_reason": robots_note,
                "crawled_at": now_iso,
            }
            return CrawlResult(
                url=candidate.url,
                normalized_url=key,
                host=candidate.host,
                dataset_source=candidate.dataset_source,
                crawl_reason=candidate.crawl_reason,
                crawl_status="SKIPPED_ROBOTS",
                http_status=None,
                content_available=False,
                title="",
                extracted_chars=0,
                url_score=url_res.score,
                url_only_score=url_res.score,
                content_score=None,
                final_score=url_res.score,
                score_difference=0.0,
                url_band=url_band,
                final_band=url_band,
                classification_changed=False,
                scored_from="crawl_failed",
                final_reason=url_res.reason,
                failure_reason=robots_note,
                from_cache=False,
                crawled_at=now_iso,
            )

        resp, err = self._fetch_with_retries(fetch_url, candidate.host)
        meta_desc = ""
        headings = ""
        if resp is None:
            status, fail_reason, http_code, title, body = "NETWORK_ERROR", err, None, "", ""
        else:
            http_code = resp.status_code
            ctype = resp.headers.get("Content-Type", "").lower()
            if http_code in (404, 410):
                status, fail_reason, title, body = "DEAD_LINK", f"HTTP {http_code}", "", ""
            elif http_code in (401, 402, 403, 429):
                status, fail_reason, title, body = "BLOCKED_OR_PAYWALL", f"HTTP {http_code}", "", ""
            elif http_code >= 400:
                status, fail_reason, title, body = "HTTP_ERROR", f"HTTP {http_code}", "", ""
            elif "html" not in ctype and ctype != "":
                status, fail_reason, title, body = "NON_HTML", f"Content-Type: {ctype[:60]}", "", ""
            else:
                ext = extract_structured_content(resp.text)
                title = ext["title"]
                meta_desc = ext["meta_description"]
                headings = ext["headings"]
                body = ext["body_text"]
                status, fail_reason = _classify_html_page(resp.text, title, body)
                if status != "SUCCESS":
                    body = ""

        self._cache[key] = {
            "crawl_status": status,
            "http_status": http_code,
            "title": title,
            "meta_description": meta_desc,
            "headings": headings,
            "body_text": body,
            "failure_reason": fail_reason,
            "crawled_at": now_iso,
        }

        if status == "SUCCESS" and body:
            c_score, f_score, f_reason, _, f_band, changed = self._score_from_extracted(
                candidate.url, url_res, title, meta_desc, headings, body
            )
            return CrawlResult(
                url=candidate.url,
                normalized_url=key,
                host=candidate.host,
                dataset_source=candidate.dataset_source,
                crawl_reason=candidate.crawl_reason,
                crawl_status=status,
                http_status=http_code,
                content_available=True,
                title=title,
                extracted_chars=len(body),
                url_score=url_res.score,
                url_only_score=url_res.score,
                content_score=c_score,
                final_score=f_score,
                score_difference=round(f_score - url_res.score, 1),
                url_band=url_band,
                final_band=f_band,
                classification_changed=changed,
                scored_from="crawl",
                final_reason=f_reason,
                failure_reason="",
                from_cache=False,
                crawled_at=now_iso,
            )

        return CrawlResult(
            url=candidate.url,
            normalized_url=key,
            host=candidate.host,
            dataset_source=candidate.dataset_source,
            crawl_reason=candidate.crawl_reason,
            crawl_status=status,
            http_status=http_code,
            content_available=False,
            title=title,
            extracted_chars=0,
            url_score=url_res.score,
            url_only_score=url_res.score,
            content_score=None,
            final_score=url_res.score,
            score_difference=0.0,
            url_band=url_band,
            final_band=url_band,
            classification_changed=False,
            scored_from="crawl_failed",
            final_reason=url_res.reason,
            failure_reason=fail_reason,
            from_cache=False,
            crawled_at=now_iso,
        )

    def crawl_batch(
        self,
        candidates: List[CrawlCandidate],
        save_log_path: Optional[Path | str] = DEFAULT_LOG_PATH,
    ) -> pd.DataFrame:
        """Crawl a batch of deduplicated candidates, persist cache, and save crawl CSV."""
        results: List[CrawlResult] = []
        seen_in_batch: Set[str] = set()
        for cand in candidates:
            if cand.normalized_url in seen_in_batch:
                continue
            seen_in_batch.add(cand.normalized_url)
            results.append(self.crawl_one(cand))

        self._save_cache()
        df = pd.DataFrame([r.to_dict() for r in results])
        if save_log_path is not None:
            out_path = Path(save_log_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if df.empty:
                pd.DataFrame(columns=list(CrawlResult.__dataclass_fields__.keys())).to_csv(out_path, index=False)
            else:
                df.to_csv(out_path, index=False)
        return df


def build_content_score_comparison(
    crawl_df: pd.DataFrame,
    content_weight: float = CONTENT_BLEND_WEIGHT,
    url_weight: float = URL_BLEND_WEIGHT,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Build honest URL-only vs content-score comparison using SUCCESS crawls ONLY.

    Failed crawls are strictly excluded from the comparison dataset.
    """
    if crawl_df is None or crawl_df.empty:
        empty_df = pd.DataFrame(columns=REQUIRED_COMPARISON_COLUMNS)
        return empty_df, {
            "compared_urls_count": 0,
            "scores_increased": 0,
            "scores_decreased": 0,
            "scores_unchanged": 0,
            "avg_abs_score_difference": None,
            "classification_changed_count": 0,
            "url_only_mean": None,
            "content_score_mean": None,
            "final_score_mean": None,
            "blend_weights": {"content": content_weight, "url": url_weight},
            "thresholds": {"relevant": int(RELEVANT_THRESHOLD), "irrelevant": int(IRRELEVANT_THRESHOLD)},
            "examples_changed": [],
            "disclaimer": (
                "URL-only vs. content-score comparisons measure signal agreement and decision shifts, "
                "NOT supervised ground-truth accuracy."
            ),
        }

    ok = crawl_df[
        (crawl_df["crawl_status"] == "SUCCESS")
        & (crawl_df["content_available"].astype(bool))
        & (crawl_df["content_score"].notna())
    ].copy()

    if ok.empty:
        empty_df = pd.DataFrame(columns=REQUIRED_COMPARISON_COLUMNS)
        return empty_df, {
            "compared_urls_count": 0,
            "scores_increased": 0,
            "scores_decreased": 0,
            "scores_unchanged": 0,
            "avg_abs_score_difference": None,
            "classification_changed_count": 0,
            "url_only_mean": None,
            "content_score_mean": None,
            "final_score_mean": None,
            "blend_weights": {"content": content_weight, "url": url_weight},
            "thresholds": {"relevant": int(RELEVANT_THRESHOLD), "irrelevant": int(IRRELEVANT_THRESHOLD)},
            "examples_changed": [],
            "disclaimer": (
                "No successful content extractions occurred in this run; failed/blocked crawls are "
                "strictly excluded. Comparisons are NOT ground-truth accuracy metrics."
            ),
        }

    url_int = ok["url_only_score"].astype(float).round().clip(0, 100).astype("int64")
    content_int = ok["content_score"].astype(float).round().clip(0, 100).astype("int64")
    final_int = ok["final_score"].astype(float).round().clip(0, 100).astype("int64")
    diff_int = (final_int - url_int).astype("int64")
    changed = (ok["url_band"] != ok["final_band"]).astype(bool)

    comp_df = pd.DataFrame({
        "url": ok["url"].astype(str),
        "url_only_score": url_int,
        "content_score": content_int,
        "final_score": final_int,
        "score_difference": diff_int,
        "classification_changed": changed,
    }).reset_index(drop=True)

    changed_examples = [
        {
            "url": str(r.url),
            "url_only_score": int(r.url_only_score),
            "content_score": int(r.content_score),
            "final_score": int(r.final_score),
            "score_difference": int(r.score_difference),
            "title": str(ok.iloc[idx]["title"])[:140],
        }
        for idx, r in enumerate(comp_df.itertuples(index=False))
        if r.classification_changed
    ][:10]

    summary = {
        "compared_urls_count": int(len(comp_df)),
        "scores_increased": int((comp_df["score_difference"] > 0).sum()),
        "scores_decreased": int((comp_df["score_difference"] < 0).sum()),
        "scores_unchanged": int((comp_df["score_difference"] == 0).sum()),
        "avg_abs_score_difference": round(float(comp_df["score_difference"].abs().mean()), 2),
        "classification_changed_count": int(comp_df["classification_changed"].sum()),
        "url_only_mean": round(float(comp_df["url_only_score"].mean()), 2),
        "content_score_mean": round(float(comp_df["content_score"].mean()), 2),
        "final_score_mean": round(float(comp_df["final_score"].mean()), 2),
        "blend_weights": {"content": content_weight, "url": url_weight},
        "thresholds": {"relevant": int(RELEVANT_THRESHOLD), "irrelevant": int(IRRELEVANT_THRESHOLD)},
        "examples_changed": changed_examples,
        "disclaimer": (
            "URL-only vs. content-score comparisons measure signal agreement and decision shifts "
            "on successfully crawled pages ONLY — NOT supervised ground-truth accuracy."
        ),
    }
    return comp_df, summary


def build_crawl_execution_summary(
    crawl_df: pd.DataFrame,
    candidate_pool_count: int,
    selected_count: int,
    duration_seconds: float,
    crawl_enabled: bool = True,
    max_crawl_urls: int = 50,
    max_crawl_per_domain: int = 3,
    rate_limit_seconds: float = RATE_LIMIT_SECONDS,
    user_agent: str = USER_AGENT,
) -> Dict[str, object]:
    """Generate exact execution summary JSON from actual crawl_results records."""
    if crawl_df is None or crawl_df.empty:
        attempted = success = failed = robots_blocked = cache_hits = 0
        status_counts: Dict[str, int] = {}
    else:
        attempted = int(len(crawl_df))
        success = int((crawl_df["crawl_status"] == "SUCCESS").sum())
        robots_blocked = int((crawl_df["crawl_status"] == "SKIPPED_ROBOTS").sum())
        failed = int(attempted - success - robots_blocked)
        cache_hits = int(crawl_df["from_cache"].astype(bool).sum())
        status_counts = {k: int(v) for k, v in crawl_df["crawl_status"].value_counts().items()}

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "crawl_enabled": bool(crawl_enabled),
        "candidate_urls_identified": int(candidate_pool_count),
        "urls_selected_for_crawling": int(selected_count),
        "actual_requests_attempted": attempted,
        "successful_extractions": success,
        "failed_requests": failed,
        "robots_blocked_urls": robots_blocked,
        "cache_hits": cache_hits,
        "status_counts": status_counts,
        "crawl_duration_seconds": round(float(duration_seconds), 2),
        "max_crawl_urls": int(max_crawl_urls),
        "max_crawl_per_domain": int(max_crawl_per_domain),
        "rate_limit_seconds_per_domain": float(rate_limit_seconds),
        "user_agent": user_agent,
    }


def summarize_crawl_results(crawl_df: pd.DataFrame) -> Dict[str, object]:
    """Return honest aggregate crawl statistics (backward-compatible helper)."""
    if crawl_df is None or crawl_df.empty:
        return {
            "total_attempted": 0,
            "content_extracted": 0,
            "status_counts": {},
            "from_cache_count": 0,
            "avg_score_delta_on_success": None,
        }
    success_df = crawl_df[crawl_df["crawl_status"] == "SUCCESS"]
    avg_delta = (
        round(float((success_df["final_score"] - success_df["url_score"]).mean()), 2)
        if len(success_df) > 0
        else None
    )
    return {
        "total_attempted": int(len(crawl_df)),
        "content_extracted": int(crawl_df["content_available"].sum()),
        "status_counts": {k: int(v) for k, v in crawl_df["crawl_status"].value_counts().items()},
        "from_cache_count": int(crawl_df["from_cache"].sum()),
        "avg_score_delta_on_success": avg_delta,
    }


if __name__ == "__main__":
    import argparse
    from src.data_loader import load_all_datasets

    parser = argparse.ArgumentParser(description="ContextIQ Phase 4 Selective Crawler")
    parser.add_argument("--max-urls", type=int, default=50, help="Max candidate URLs to crawl")
    parser.add_argument("--max-per-domain", type=int, default=3, help="Max URLs per domain")
    parser.add_argument("--dry-run", action="store_true", help="Only select & print candidates (no HTTP)")
    args = parser.parse_args()

    bundle = load_all_datasets()
    scorer = HybridRelevanceScorer(enable_semantic=False)
    sm = scorer.score_dataframe(bundle["match_df"])
    sms = scorer.score_dataframe(bundle["miss_df"])

    pool = select_crawl_candidates(sm, sms, max_urls=20000, max_per_domain=20000)
    candidates = select_crawl_candidates(sm, sms, max_urls=args.max_urls, max_per_domain=args.max_per_domain)
    print(f"Identified {len(pool):,} eligible uncertain URLs; selected {len(candidates)} for crawling:")
    for i, c in enumerate(candidates[:15], 1):
        print(f"  {i:2d}. [P={c.priority_score:5.1f} | {c.dataset_source:9s} | score={c.url_score:4.1f}] {c.url}")

    if not args.dry_run:
        t0 = time.monotonic()
        crawler = SelectiveCrawler(scorer=scorer)
        crawl_df = crawler.crawl_batch(candidates, save_log_path=DEFAULT_RESULTS_PATH)
        crawl_df.to_csv(DEFAULT_LOG_PATH, index=False)
        comp_df, comp_json = build_content_score_comparison(crawl_df)
        comp_df.to_csv(DEFAULT_COMPARISON_CSV_PATH, index=False)
        DEFAULT_COMPARISON_JSON_PATH.write_text(json.dumps(comp_json, indent=2), encoding="utf-8")
        exec_sum = build_crawl_execution_summary(
            crawl_df, len(pool), len(candidates), time.monotonic() - t0,
            crawl_enabled=True, max_crawl_urls=args.max_urls, max_crawl_per_domain=args.max_per_domain,
        )
        DEFAULT_SUMMARY_JSON_PATH.write_text(json.dumps(exec_sum, indent=2), encoding="utf-8")
        print("\n=== Crawl Execution Summary ===")
        print(json.dumps(exec_sum, indent=2))
        print("\n=== Content Score Comparison ===")
        print(json.dumps(comp_json, indent=2))
