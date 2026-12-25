"""
url_processor.py — Phase 2: URL Normalization & Feature Extraction for ContextIQ.

Handles real-world URL quirks observed in the datasets:
  - Missing http(s):// schemes (e.g., "realtor.com/realestateforsale")
  - Commas, pipes, quotes, percent-encoding, Unicode characters
  - Unmatched trailing punctuation (e.g., "archives/477754]")
  - Multi-part TLDs (.co.uk, .com.au, .co.za, etc.) while keeping subdomains distinct
  - Concatenated real-estate path slugs (e.g., "realestateandhomes-search")
  - Dates, numeric IDs, hex hashes, pagination markers, and opaque URL detection
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Dict, Iterable, List, Tuple
from urllib.parse import unquote, urlsplit

import pandas as pd


# Common multi-part public suffixes seen in web advertising logs
MULTI_PART_TLDS = {
    "co.uk", "org.uk", "gov.uk", "ac.uk", "me.uk",
    "com.au", "net.au", "org.au",
    "co.nz", "co.za", "co.in", "co.jp", "co.kr", "co.il", "co.id",
    "com.br", "com.mx", "com.ar", "com.co", "com.pe", "com.tr", "com.sg",
    "com.ph", "com.hk", "com.tw", "com.my", "com.eg", "com.ng",
    "qc.ca", "on.ca", "bc.ca",
}

# Non-US country-code TLDs relevant for flagging international real-estate/content
NON_US_TLDS = {
    "uk", "co.uk", "org.uk", "ac.uk", "me.uk",
    "ca", "qc.ca", "on.ca", "bc.ca",
    "au", "com.au", "net.au", "org.au",
    "ie", "nz", "co.nz", "za", "co.za", "in", "co.in",
    "de", "fr", "es", "it", "nl", "pl", "pt", "be", "ch", "at", "se", "no", "dk", "fi",
    "mx", "com.mx", "br", "com.br", "ar", "com.ar", "co", "com.co", "pe", "com.pe",
    "jp", "co.jp", "kr", "co.kr", "sg", "com.sg", "ph", "com.ph", "hk", "com.hk",
    "tw", "com.tw", "my", "com.my", "id", "co.id", "tr", "com.tr", "ru", "cn",
}

# Light splitting of high-frequency concatenated real-estate URL tokens
COMPOUND_SPLITS: Dict[str, str] = {
    "realestateandhomes": "real estate homes",
    "realestateforsale": "real estate for sale",
    "realestate": "real estate",
    "homebuying": "home buying",
    "homebuyer": "home buyer",
    "homebuyers": "home buyers",
    "homebuilder": "home builder",
    "homebuilders": "home builders",
    "homeownership": "home ownership",
    "homeowner": "home owner",
    "homeowners": "home owners",
    "homedecor": "home decor",
    "homedesign": "home design",
    "homeimprovement": "home improvement",
    "homesale": "home sale",
    "homesearch": "home search",
    "houseplans": "house plans",
    "houseplan": "house plan",
    "floorplans": "floor plans",
    "floorplan": "floor plan",
    "barndominium": "barndominium",
    "newconstruction": "new construction",
    "firsttime": "first time",
    "movein": "move in",
    "openhouse": "open house",
    "forsale": "for sale",
    "forrent": "for rent",
    "tobuy": "to buy",
    "torent": "to rent",
    "oldhouse": "old house",
    "tinyhouse": "tiny house",
    "interiordesign": "interior design",
    "kitchenremodel": "kitchen remodel",
    "bathroomremodel": "bathroom remodel",
    "sellingsa": "selling san antonio",
    "singlefamily": "single family",
    "multifamily": "multi family",
}

# Low-information URL tokens excluded from meaningful slug counts
BOILERPLATE_TOKENS = {
    "www", "http", "https", "com", "net", "org", "co", "html", "htm", "shtml",
    "php", "asp", "aspx", "jsp", "cms", "fcgi", "pvt", "index", "default",
    "article", "articles", "story", "stories", "post", "posts", "entry", "page",
    "pages", "content", "en", "us", "amp", "m", "p", "a", "g", "s", "id", "pg",
    "sby", "src", "ref", "utm", "web", "webview", "app", "find",
}

# Known file extensions that actually mark page templates (excludes numeric noise like .400)
VALID_EXTENSIONS = {
    "html", "htm", "shtml", "xhtml", "php", "asp", "aspx", "jsp", "cms", "fcgi", "xml", "json", "pdf"
}

# Regex patterns compiled once for speed across 20,000+ URLs
_SCHEME_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.\-]*)://")
_DATE_PATH_RE = re.compile(r"/(20\d{2}|19\d{2})/(0?[1-9]|1[0-2])(/(0?[1-9]|[12]\d|3[01]))?(?=/|$)")
_DATE_COMPACT_RE = re.compile(r"\b(20\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01]))\b")
_LONG_NUM_ID_RE = re.compile(r"(?<![a-zA-Z])(\d{5,})(?![a-zA-Z])")
_PREFIXED_ID_RE = re.compile(r"^[agmp]\d{3,}$", re.IGNORECASE)
_MLS_ID_RE = re.compile(r"^m\d{4,}-?\d*$", re.IGNORECASE)
_HEX_HASH_RE = re.compile(r"^[0-9a-f]{16,}$", re.IGNORECASE)
_HEX_SEGMENT_RE = re.compile(r"(?:^|[-_])([0-9a-f]{16,})(?:$|[-_])", re.IGNORECASE)
_PAGINATION_RE = re.compile(r"^(pg|page|p|sby)-\d+$", re.IGNORECASE)
_SPLIT_RE = re.compile(r"[/_\-\.,:;=+&|()\[\]{}\"'!?\s]+")
_OPAQUE_PATH_RE = re.compile(r"/(video-page|new-summary-page|video|watch|embed|play|redirect|click)(?:/|$)", re.IGNORECASE)


@dataclass(frozen=True)
class URLFeatures:
    """Normalized representation and extracted structural features of one URL."""

    raw_url: str
    normalized_url: str
    host: str
    subdomain: str
    root_domain: str
    tld: str
    is_non_us_tld: bool
    path: str
    path_depth: int
    section_l1: str
    section_l2: str
    is_root_only: bool
    file_extension: str
    has_date: bool
    date_str: str
    has_numeric_id: bool
    numeric_id_count: int
    has_hex_id: bool
    has_non_ascii: bool
    has_special_chars: bool
    has_pagination: bool
    meaningful_tokens: Tuple[str, ...]
    meaningful_token_count: int
    slug_text: str
    url_text: str
    is_opaque: bool
    opaque_reasons: Tuple[str, ...]

    def to_dict(self) -> Dict[str, object]:
        data = asdict(self)
        data["meaningful_tokens"] = " ".join(self.meaningful_tokens)
        data["opaque_reasons"] = "; ".join(self.opaque_reasons)
        return data


def _strip_unmatched_trailing_punct(text: str) -> str:
    """Trim stray trailing ], ), ., ,, ; only when unbalanced or garbage."""
    while text:
        ch = text[-1]
        if ch in ".,;":
            text = text[:-1]
        elif ch == "]" and text.count("[") < text.count("]"):
            text = text[:-1]
        elif ch == ")" and text.count("(") < text.count(")"):
            text = text[:-1]
        else:
            break
    return text


def normalize_url(raw_url: str) -> Tuple[str, str, str, bool]:
    """
    Normalize a raw URL string while keeping subdomains distinct.

    Returns
    -------
    (normalized_url, host, path, has_special_chars)
      - normalized_url: lowercase "host/path" with no scheme, no leading www.,
        decoded percent-escapes, collapsed slashes, no trailing slash (except root).
      - host: lowercase hostname with leading "www." removed (other subdomains kept!).
      - path: lowercase path starting with "/" (or "" for root-only URLs).
      - has_special_chars: True if raw URL contained comma, pipe, quote, or brackets.
    """
    if not isinstance(raw_url, str):
        raw_url = "" if raw_url is None else str(raw_url)

    s = raw_url.strip()
    has_special = any(ch in s for ch in ',|"[]')

    # Unwrap outer stray quotes if present
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1].strip()

    # Decode percent-encoding safely (e.g., %20 -> space)
    decoded = unquote(s)
    decoded = _strip_unmatched_trailing_punct(decoded)

    # Prepend http:// solely so urlsplit parses host and path correctly
    if not _SCHEME_RE.match(decoded):
        parse_target = "http://" + decoded.lstrip("/")
    else:
        parse_target = decoded

    parts = urlsplit(parse_target)
    host = (parts.hostname or "").lower().strip(".")
    if host.startswith("www."):
        host = host[4:]

    # Normalize path: collapse repeated slashes, remove trailing slash
    raw_path = re.sub(r"/{2,}", "/", parts.path or "")
    path = raw_path.lower().rstrip("/")
    if path and not path.startswith("/"):
        path = "/" + path

    # Remove trailing unmatched punctuation left on the path
    path = _strip_unmatched_trailing_punct(path)

    # Ignore root-only "/" so "realtor.com/" matches "realtor.com"
    if path == "/":
        path = ""

    normalized = f"{host}{path}"
    return normalized, host, path, has_special


def split_host(host: str) -> Tuple[str, str, str]:
    """
    Split hostname into (subdomain, root_domain, tld).

    Examples
    --------
    "realtor.com"          -> ("", "realtor.com", "com")
    "finance.yahoo.com"    -> ("finance", "yahoo.com", "com")
    "ca.finance.yahoo.com" -> ("ca.finance", "yahoo.com", "com")
    "rightmove.co.uk"      -> ("", "rightmove.co.uk", "co.uk")
    """
    if not host:
        return "", "", ""
    labels = [lbl for lbl in host.lower().split(".") if lbl]
    if len(labels) < 2:
        return "", host.lower(), ""

    last_two = ".".join(labels[-2:])
    if last_two in MULTI_PART_TLDS and len(labels) >= 3:
        tld = last_two
        root_domain = ".".join(labels[-3:])
        subdomain = ".".join(labels[:-3])
    else:
        tld = labels[-1]
        root_domain = ".".join(labels[-2:])
        subdomain = ".".join(labels[:-2])
    return subdomain, root_domain, tld


def _expand_token(tok: str) -> List[str]:
    """Expand known concatenated real-estate tokens without hurting normal words."""
    if tok in COMPOUND_SPLITS:
        return COMPOUND_SPLITS[tok].split()
    return [tok]


def _extract_tokens(text: str, strip_extension: bool = False) -> List[str]:
    """Extract clean, lowercase, human-meaningful tokens from a host or path string."""
    if not text:
        return []

    raw_parts = _SPLIT_RE.split(text.lower())
    tokens: List[str] = []
    for part in raw_parts:
        if not part:
            continue
        if _PREFIXED_ID_RE.match(part) or _MLS_ID_RE.match(part) or _HEX_HASH_RE.match(part):
            continue
        if _PAGINATION_RE.match(part):
            continue
        if part.isdigit():
            continue
        if strip_extension and part in VALID_EXTENSIONS:
            continue
        # Skip short alphanumeric ID fragments (e.g., "c1a2") or 1-char noise
        if len(part) <= 1:
            continue
        if part in BOILERPLATE_TOKENS:
            continue
        # Keep words containing letters (allow tokens like "3br", "2027" if meaningful? drop pure years? keep 202x? actually skip 4-digit years)
        if re.match(r"^(19|20)\d{2}$", part):
            continue
        # Drop mixed random tokens like "v1a2b3" with >= 3 digits inside short hash
        if re.search(r"\d", part) and len(part) >= 6 and sum(c.isdigit() for c in part) >= 3:
            continue
        for expanded in _expand_token(part):
            if len(expanded) > 1 and expanded not in BOILERPLATE_TOKENS:
                tokens.append(expanded)
    return tokens


def extract_url_features(raw_url: str) -> URLFeatures:
    """Parse a raw URL string and extract normalized fields and structural features."""
    normalized_url, host, path, has_special = normalize_url(raw_url)
    subdomain, root_domain, tld = split_host(host)
    is_non_us_tld = tld in NON_US_TLDS

    segments = [seg for seg in path.split("/") if seg]
    path_depth = len(segments)
    is_root_only = path_depth == 0

    section_l1 = f"{host}/{segments[0]}" if path_depth >= 1 else host
    section_l2 = f"{host}/{segments[0]}/{segments[1]}" if path_depth >= 2 else section_l1

    # File extension detection on last segment
    file_ext = ""
    if segments:
        last_seg = segments[-1]
        m_ext = re.search(r"\.([a-z0-9]{2,5})$", last_seg)
        if m_ext and m_ext.group(1) in VALID_EXTENSIONS:
            file_ext = m_ext.group(1)

    # Date detection
    date_match = _DATE_PATH_RE.search(path) or _DATE_COMPACT_RE.search(path)
    has_date = date_match is not None
    date_str = date_match.group(0).strip("/") if date_match else ""

    # Numeric ID & hex hash detection
    numeric_ids = _LONG_NUM_ID_RE.findall(path)
    has_numeric_id = len(numeric_ids) > 0
    numeric_id_count = len(numeric_ids)

    hex_match = _HEX_SEGMENT_RE.search(path)
    has_hex_id = hex_match is not None

    # Pagination detection (e.g., /pg-2, /sby-6)
    has_pagination = any(_PAGINATION_RE.match(seg) for seg in segments)

    has_non_ascii = any(ord(c) > 127 for c in (raw_url if isinstance(raw_url, str) else ""))

    # Extract meaningful tokens from path and from domain/subdomain
    path_no_ext = re.sub(rf"\.{re.escape(file_ext)}$", "", path) if file_ext else path
    path_tokens = _extract_tokens(path_no_ext, strip_extension=True)

    # Host label without TLD (e.g., "homesandgardens.com" -> "homesandgardens")
    host_body = root_domain[: -(len(tld) + 1)] if tld and root_domain.endswith("." + tld) else root_domain
    host_tokens = _extract_tokens(f"{subdomain} {host_body}")

    meaningful_tokens = tuple(path_tokens)
    meaningful_count = len(meaningful_tokens)
    slug_text = " ".join(meaningful_tokens)
    url_text = " ".join(host_tokens + path_tokens)

    # Opaque URL detection (drives Phase 4 selective crawling prioritization)
    opaque_reasons: List[str] = []
    if is_root_only:
        opaque_reasons.append("root_only")
    if _OPAQUE_PATH_RE.search(path) and meaningful_count <= 2:
        opaque_reasons.append("opaque_video_or_summary_id")
    if not is_root_only and meaningful_count == 0:
        opaque_reasons.append("no_meaningful_slug_tokens")
    elif not is_root_only and meaningful_count <= 2 and (has_numeric_id or has_hex_id):
        opaque_reasons.append("very_short_slug_with_id")
    if has_hex_id and meaningful_count <= 5:
        opaque_reasons.append("hex_hash_id")
    # Numeric-only last segment with sparse context (e.g. /video-page/2220350646723528326, /archives/477754)
    if segments and meaningful_count <= 3:
        last_clean = re.sub(rf"\.{re.escape(file_ext)}$", "", segments[-1])
        if last_clean.isdigit() and len(last_clean) >= 4:
            opaque_reasons.append("numeric_only_slug")

    # Truncated news slug ending with 8-10 digit numeric ID with very few tokens (<= 2)
    if segments and has_numeric_id and meaningful_count <= 2 and re.search(r"-\d{8,11}(\.html)?$", segments[-1]):
        opaque_reasons.append("short_id_suffixed_slug")

    # High ratio of non-date ID segments relative to total path segments when slug is sparse
    if path_depth >= 2 and meaningful_count <= 3:
        id_seg_count = sum(
            1 for seg in segments
            if (seg.isdigit() and len(seg) >= 5) or _PREFIXED_ID_RE.match(seg) or _HEX_HASH_RE.match(seg)
        )
        if id_seg_count / path_depth >= 0.5:
            opaque_reasons.append("high_id_segment_ratio")

    is_opaque = len(opaque_reasons) > 0

    return URLFeatures(
        raw_url=raw_url,
        normalized_url=normalized_url,
        host=host,
        subdomain=subdomain,
        root_domain=root_domain,
        tld=tld,
        is_non_us_tld=is_non_us_tld,
        path=path,
        path_depth=path_depth,
        section_l1=section_l1,
        section_l2=section_l2,
        is_root_only=is_root_only,
        file_extension=file_ext,
        has_date=has_date,
        date_str=date_str,
        has_numeric_id=has_numeric_id,
        numeric_id_count=numeric_id_count,
        has_hex_id=has_hex_id,
        has_non_ascii=has_non_ascii,
        has_special_chars=has_special,
        has_pagination=has_pagination,
        meaningful_tokens=meaningful_tokens,
        meaningful_token_count=meaningful_count,
        slug_text=slug_text,
        url_text=url_text,
        is_opaque=is_opaque,
        opaque_reasons=tuple(opaque_reasons),
    )


def extract_features_df(urls: Iterable[str]) -> pd.DataFrame:
    """Batch-extract URLFeatures for an iterable of URL strings into a DataFrame."""
    return pd.DataFrame([extract_url_features(u).to_dict() for u in urls])


if __name__ == "__main__":
    from src.data_loader import load_all_datasets

    bundle = load_all_datasets()
    for key in ("match_df", "miss_df"):
        df = bundle[key]
        feats = extract_features_df(df["url"])
        print(f"\n=== {key} URL Feature Summary ({len(feats):,} URLs) ===")
        print(f"  Unique hosts:       {feats['host'].nunique():,}")
        print(f"  Unique root domains:{feats['root_domain'].nunique():,}")
        print(f"  Non-US TLD URLs:    {int(feats['is_non_us_tld'].sum()):,}")
        print(f"  Root-only URLs:     {int(feats['is_root_only'].sum()):,}")
        print(f"  With date:          {int(feats['has_date'].sum()):,}")
        print(f"  With 5+ digit ID:   {int(feats['has_numeric_id'].sum()):,}")
        print(f"  With hex hash ID:   {int(feats['has_hex_id'].sum()):,}")
        print(f"  With pagination:    {int(feats['has_pagination'].sum()):,}")
        print(f"  Opaque URLs:        {int(feats['is_opaque'].sum()):,} ({feats['is_opaque'].mean()*100:.1f}%)")
        print(f"  Median tokens/slug: {feats['meaningful_token_count'].median():.1f}")
        print("\n  Sample normalized + tokenized examples:")
        sample_rows = feats.iloc[[0, 3, 4, 9, len(feats) // 2]]
        for _, row in sample_rows.iterrows():
            print(
                f"    {row['raw_url']}\n"
                f"      -> host={row['host']} | sub={row['subdomain'] or '-'} | "
                f"root={row['root_domain']} | opaque={row['is_opaque']} ({row['opaque_reasons'] or '-'})\n"
                f"      -> slug_text='{row['slug_text']}'"
            )
