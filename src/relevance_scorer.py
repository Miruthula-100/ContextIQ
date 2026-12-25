"""
relevance_scorer.py — Phase 3 (Task 1): Hybrid URL Relevance Scoring Engine.

Scores every webpage URL (0-100) for a large US homebuilder selling newly
constructed single-family homes and townhomes.

Scoring Architecture (transparent, justified weights):
  When optional sentence-transformers embeddings are unavailable (default CPU mode):
    - Lexical Topic & Trap Score:  0.40  (multi-tier positive/negative phrases)
    - TF-IDF Cosine Similarity:    0.30  (n-gram similarity to campaign intent corpus)
    - URL Structural & Geo Prior:  0.30  (domain/path patterns, US vs non-US, opacity)

  When sentence-transformers is installed AND enable_semantic=True:
    - Lexical Topic & Trap Score:  0.30
    - TF-IDF Cosine Similarity:    0.20
    - URL Structural & Geo Prior:  0.25
    - Semantic Embedding Cosine:   0.25

Score Bands (justified on actual 20,000-URL distribution):
  - Relevant:     score >= 60  (integer 60-100 on CSV export)
  - Review:       35 <= score < 60 (integer 35-59 on CSV export)
  - Not relevant: score < 35   (integer 0-34 on CSV export)

Also exposes score_content() so Phase 4 (crawler.py) can rescore extracted
HTML title/text using the same explainable pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.url_processor import URLFeatures, extract_url_features


# ---------------------------------------------------------------------------
# Score band thresholds (justified on real 20,000-URL distribution)
# ---------------------------------------------------------------------------
RELEVANT_THRESHOLD = 60.0
IRRELEVANT_THRESHOLD = 35.0

DEFAULT_WEIGHTS_NO_SEMANTIC = {
    "lexical": 0.40,
    "tfidf": 0.30,
    "url_structure": 0.30,
    "semantic": 0.00,
}

DEFAULT_WEIGHTS_WITH_SEMANTIC = {
    "lexical": 0.30,
    "tfidf": 0.20,
    "url_structure": 0.25,
    "semantic": 0.25,
}

# US 2-letter state abbreviations (used for Realtor.com/Zillow city_state slugs)
US_STATES = {
    "al", "ak", "az", "ar", "ca", "co", "ct", "de", "fl", "ga", "hi", "id",
    "il", "in", "ia", "ks", "ky", "la", "me", "md", "ma", "mi", "mn", "ms",
    "mo", "mt", "ne", "nv", "nh", "nj", "nm", "ny", "nc", "nd", "oh", "ok",
    "or", "pa", "ri", "sc", "sd", "tn", "tx", "ut", "vt", "va", "wa", "wv",
    "wi", "wy", "dc",
}

# ---------------------------------------------------------------------------
# Campaign intent prototype documents (derived strictly from business brief)
# ---------------------------------------------------------------------------
POSITIVE_PROTOTYPES: List[str] = [
    "buy new construction single family home townhome homebuilder new homes for sale move in ready",
    "house floor plans blueprints 3 bedroom 4 bedroom barndominium home layout custom home builder",
    "mortgage rates home loan financing down payment closing costs first time homebuyer refinance affordability",
    "us housing market local real estate news home prices inventory buyers market city neighborhood guide relocation",
    "real estate homes search property detail listings single family townhome condo buy house",
    "home design interior design decor paint colors living room bedroom dining room lighting flooring built in",
    "kitchen remodel renovation bathroom remodel cabinets countertops appliances upgrade home improvement",
    "outdoor living landscaping patio deck porch backyard curb appeal garden fence shed driveway",
]

NEGATIVE_PROTOTYPES: List[str] = [
    "recipes cooking baking food dinner breakfast dessert meal prep soup salad chicken pasta cookies",
    "gift guides shopping roundup deals amazon sale black friday coupons white elephant best gifts under",
    "celebrity news mansion scandal royal family prince harry movie tv show music gossip entertainment",
    "sports nfl nba mlb nhl soccer baseball football basketball game playbyplay score draft playoffs wwe",
    "video games gaming pokemon gta minecraft zelda anime manga wiki fandom esports walkthrough",
    "politics election president congress trump crime arrest fraud murder lawsuit court war military news",
    "weather forecast hurricane storm tornado snow rain temperature radar climate almanac",
    "commercial real estate industrial warehouse office space lease hotel retail store tea shop tenant",
    "rentals apartment for rent rooms for rent property to rent landlord evict lease rent increase",
    "cleaning hacks stains fruit flies mice gnats pests ants dog breeds cats pets crafts napkin folding christmas ornaments",
]

# ---------------------------------------------------------------------------
# Multi-tier weighted lexicons (matched on word/phrase boundaries)
# ---------------------------------------------------------------------------
POSITIVE_TIER1: Dict[str, float] = {
    # High-intent home buying / new construction / financing
    "new construction": 34.0,
    "home builder": 32.0,
    "homebuilder": 32.0,
    "home builders": 32.0,
    "homebuilders": 32.0,
    "floor plan": 32.0,
    "floor plans": 32.0,
    "house plan": 30.0,
    "house plans": 30.0,
    "single family": 30.0,
    "townhome": 28.0,
    "townhomes": 28.0,
    "townhouse": 26.0,
    "first time home buyer": 32.0,
    "first time homebuyer": 32.0,
    "home buyer": 28.0,
    "home buyers": 28.0,
    "home buying": 28.0,
    "buying a home": 28.0,
    "buy house": 26.0,
    "buy home": 26.0,
    "homes for sale": 30.0,
    "houses for sale": 30.0,
    "real estate for sale": 30.0,
    "real estate homes search": 28.0,
    "real estate homes detail": 28.0,
    "mortgage": 28.0,
    "mortgages": 28.0,
    "home loan": 28.0,
    "down payment": 28.0,
    "closing cost": 26.0,
    "closing costs": 26.0,
    "refinance": 22.0,
    "barndominium": 24.0,
    "barndominiums": 24.0,
    "kitchen remodel": 28.0,
    "bathroom remodel": 26.0,
    "home remodel": 26.0,
    "home renovation": 26.0,
    "housing market": 26.0,
    "housing crisis": 20.0,
    "homeownership": 26.0,
    "home equity": 24.0,
    "new home": 26.0,
    "open house": 24.0,
    "move in ready": 26.0,
    "home value": 22.0,
    "property tax": 22.0,
    "relocation": 22.0,
    "best places to live": 24.0,
    "cost of living": 18.0,
    "affordability": 18.0,
    "starter home": 26.0,
    "foreclosure": 18.0,
    "foreclosures": 18.0,
}

POSITIVE_TIER2: Dict[str, float] = {
    # Strong supporting topics (design, renovation, outdoor, local real estate)
    "real estate": 20.0,
    "realestate": 20.0,
    "home design": 20.0,
    "interior design": 20.0,
    "interiors": 14.0,
    "remodel": 18.0,
    "remodeling": 18.0,
    "renovation": 18.0,
    "renovate": 16.0,
    "kitchen": 14.0,
    "kitchens": 14.0,
    "bathroom": 14.0,
    "bathrooms": 14.0,
    "bedroom": 12.0,
    "bedrooms": 12.0,
    "living room": 14.0,
    "dining room": 12.0,
    "laundry room": 12.0,
    "mudroom": 14.0,
    "countertop": 14.0,
    "countertops": 14.0,
    "cabinet": 12.0,
    "cabinets": 14.0,
    "cabinetry": 14.0,
    "backsplash": 14.0,
    "flooring": 14.0,
    "hardwood": 12.0,
    "paint color": 14.0,
    "paint colors": 14.0,
    "painting ceiling": 12.0,
    "wallpaper": 12.0,
    "lighting": 10.0,
    "closet": 10.0,
    "closets": 10.0,
    "bookcase": 10.0,
    "built in": 12.0,
    "curb appeal": 18.0,
    "landscaping": 18.0,
    "landscape": 14.0,
    "patio": 16.0,
    "deck": 14.0,
    "porch": 14.0,
    "backyard": 14.0,
    "outdoor living": 20.0,
    "front yard": 14.0,
    "garden design": 14.0,
    "hot tub": 10.0,
    "pergola": 14.0,
    "fence": 10.0,
    "shed": 10.0,
    "garage": 10.0,
    "roof": 10.0,
    "roofing": 12.0,
    "hvac": 14.0,
    "insulation": 12.0,
    "soundproof": 12.0,
    "home generator": 14.0,
    "solar panel": 12.0,
    "architecture": 14.0,
    "neighborhood": 14.0,
    "neighborhoods": 14.0,
    "suburb": 14.0,
    "suburbs": 14.0,
    "homeowner": 14.0,
    "homeowners": 14.0,
    "blueprint": 18.0,
    "house": 8.0,
    "homes": 10.0,
    "home upgrade": 16.0,
    "home upgrades": 16.0,
    "home improvement": 18.0,
    "decorating": 10.0,
    "home decor": 14.0,
}

POSITIVE_TIER3: Dict[str, float] = {
    "home": 5.0,
    "decor": 7.0,
    "garden": 6.0,
    "gardens": 6.0,
    "yard": 6.0,
    "diy": 5.0,
    "design": 4.0,
    "property": 6.0,
    "properties": 6.0,
    "housing": 10.0,
    "condo": 8.0,
    "condos": 8.0,
    "listing": 8.0,
    "listings": 8.0,
    "couch": 6.0,
    "sofa": 6.0,
    "rug": 5.0,
    "curtains": 5.0,
    "furniture": 7.0,
    "appliances": 8.0,
    "window": 4.0,
    "windows": 5.0,
    "room": 4.0,
}

# Negative categories: (penalty_score, keywords/phrases)
NEGATIVE_GROUPS: List[Tuple[str, float, Tuple[str, ...]]] = [
    ("rental", 48.0, (
        "for rent", "rentals", "rental", "property to rent", "rooms for rent",
        "apartment", "apartments", "renting", "to rent", "evict", "tenant",
        "tenants", "landlord", "rents are up", "rent increase", "rent prices",
        "lease agreement", "sublet", "roommate",
    )),
    ("commercial", 48.0, (
        "commercial", "industrial", "warehouse", "office space", "office building",
        "office lease", "retail space", "shopping center", "coworking", "hotel opens",
        "ac hotel", "business park", "campus", "tea shop", "restaurant opens",
        "strip mall", "mixed use", "nycha", "hospital", "data center",
    )),
    ("non_us_geo", 44.0, (
        "international", "canada", "canadian", "toronto", "vancouver", "ontario",
        "montreal", "calgary", "alberta", "costa rica", "mexico", "jamaica",
        "belize", "dubai", "dominican republic", "panama", "bahamas", "honduras",
        "nicaragua", "colombia", "brazil", "south africa", "portugal", "spain",
        "france", "paris", "italy", "germany", "surrey", "london", "scotland",
        "ireland", "dublin", "australia", "sydney", "melbourne", "uk", "britain",
        "british", "europe", "asia", "japan", "tokyo", "thailand", "bali",
        "barbados", "cayman", "st lucia", "puertorico", "puerto rico",
    )),
    ("celebrity_ent", 42.0, (
        "celebrity", "celebrities", "jensen huang", "aaron rodgers", "taylor swift",
        "kardashian", "prince harry", "meghan markle", "royal family", "billionaire",
        "actor", "actress", "singer", "rapper", "nba star", "nfl star", "hollywood",
        "mansion", "penthouse", "movie", "movies", "netflix", "disney", "album",
        "grammy", "oscar", "gossip", "kylie", "beyonce", "drake", "lebron",
        "tom brady", "elon musk", "jeff bezos", "oprah", "celebrity real estate",
    )),
    ("crime_politics", 45.0, (
        "crime", "crimes", "crime risk", "arrest", "arrested", "fraud", "scam",
        "murder", "suicide", "assault", "shooting", "police", "prison", "jail",
        "spy", "lawsuit", "indicted", "politics", "political", "trump", "biden",
        "election", "senate", "congress", "democrat", "republican", "nato", "putin",
        "missile", "war", "north korea", "immigration", "tariff", "tariffs",
        "overtime pay", "abandoned cities", "abandoned city", "homeless",
    )),
    ("sports_gaming", 46.0, (
        "sports", "nfl", "nba", "mlb", "nhl", "ncaa", "soccer", "football",
        "basketball", "baseball", "tennis", "golf", "hockey", "wwe", "ufc",
        "playbyplay", "gameid", "playoffs", "draft", "cowboys", "lakers",
        "yankees", "chiefs", "quarterback", "coach", "video game", "gaming",
        "pokemon", "gta", "minecraft", "zelda", "fandom", "wiki", "esports",
        "wowhead", "xbox", "playstation", "nintendo", "steam", "mahjong",
        "crossword", "puzzle", "wordle", "board game", "anime",
    )),
    ("recipes_food", 46.0, (
        "recipe", "recipes", "cooking", "baking", "bake", "dinner", "breakfast",
        "lunch", "dessert", "meal", "soup", "salad", "pasta", "chicken", "beef",
        "pork", "salmon", "shrimp", "cookie", "cookies", "cake", "pie", "bread",
        "muffin", "muffins", "cocktail", "smoothie", "sauce", "appetizer", "lumpia",
        "sausage", "thanksgiving menu", "air fryer", "slow cooker", "instant pot",
        "curry", "thai kitchen", "chia pudding", "costco foods", "food", "foods",
    )),
    ("gifts_shopping", 42.0, (
        "gift", "gifts", "gift guide", "white elephant", "amazon", "deal", "deals",
        "sale deal", "prime day", "black friday", "cyber monday", "coupon",
        "coupons", "discount", "clearance", "shopping", "best buys", "bedding gifts",
        "stocking stuffer", "holiday shopping", "promo code", "review", "unboxing",
    )),
    ("weather", 44.0, (
        "weather", "forecast", "hurricane", "tornado", "storm", "snowstorm",
        "blizzard", "heatwave", "rainfall", "flooding", "temperature", "radar",
        "farmer almanac", "almanac predicts",
    )),
    ("lifestyle_trap", 38.0, (
        "craft ideas", "crafts", "napkin folding", "christmas tree", "christmas trees",
        "christmas cactus", "christmas decor", "christmas porch", "ornament",
        "ornaments", "wreath", "halloween", "easter", "thanksgiving", "valentine",
        "hanukkah", "holiday", "fruit flies", "fruit fly", "gnats", "gnat", "mice",
        "mouse", "rats", "ants", "bed bugs", "cockroach", "pest", "pests", "stains",
        "stain", "cast iron", "keurig", "cleaning", "clean shoes", "jewelry",
        "uggs", "laundry detergent", "bleach", "vacuum", "bathtub drain", "unclog",
        "dog breeds", "dog breed", "puppy", "puppies", "kitten", "cat breeds",
        "pets", "pet", "poison plant", "poisonous", "houseplant", "houseplants",
        "ponytail palm", "side hustle", "side hustles", "calendars", "calendar",
        "jokes", "horoscope", "zodiac", "thrift method", "magnetic shelf",
        "bougie things", "decorating rules", "tap aerator", "floral arrangements",
        "home remedies", "home remedy", "constipation", "kitchen gadgets",
    )),
    ("mobile_rv_land", 36.0, (
        "rv ", "rvinspiration", "camper", "motorhome", "tiny house", "tiny home",
        "tinyhousetalk", "shipping container", "mobile home", "mfd mobile home",
        "manufactured home", "farms ranches", "raw land", "type land", "car condos",
        "mortgage free",
    )),
]

# Known domain priors (only modest nudges, never hardcoding individual URL scores)
REAL_ESTATE_HOSTS = {
    "realtor.com", "zillow.com", "trulia.com", "redfin.com", "remax.com",
    "housingwire.com", "nationalmortgagenews.com", "housingfinance.com",
    "livability.com", "floorplans.com", "builderhouseplans.com", "eplans.com",
    "barndominiumlife.com", "mashvisor.com", "foreclosurelistings.com",
    "oldhousedreams.com", "theclose.com", "propertyclub.nyc", "6sqft.com",
    "bankerandtradesman.com", "thepinnaclelist.com", "dallas.urbanize.city",
    "realestate.usnews.com", "realestate.oregonlive.com",
    "realestate.cleveland.com", "realestate.syracuse.com",
}

NON_US_RE_HOSTS = {
    "rightmove.co.uk", "remax.ca", "realtor.ca", "daft.ie", "idealhome.co.uk",
    "homebeautiful.com.au", "financialpost.com",
}

HOME_DESIGN_HOSTS = {
    "homesandgardens.com", "housebeautiful.com", "elledecor.com", "veranda.com",
    "houzz.com", "bhg.com", "homedit.com", "bobvila.com", "thespruce.com",
    "onekindesign.com", "yellowbrickhome.com", "theoldhouselife.com",
    "blesserhouse.com", "hometalk.com", "hgtv.com", "realsimple.com",
    "gardenista.com", "construct101.com", "homecrux.com",
}

OFF_TOPIC_HOSTS = {
    "espn.com", "si.com", "allrecipes.com", "delish.com", "weather.com",
    "ign.com", "wowhead.com", "buzzfeed.com", "dailymotion.com", "people.com",
    "givemesport.com", "caranddriver.com", "simpleflying.com", "game8.co",
    "printabulls.com",
}


def _compile_phrase_pattern(phrase: str) -> re.Pattern:
    """Compile a word-boundary regex for safe exact phrase matching."""
    escaped = re.escape(phrase.strip())
    return re.compile(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", re.IGNORECASE)


# Single fast regexes built at import time (speeds up 20k URL scoring ~10x)
def _build_group_lookup(phrases: Iterable[str]) -> re.Pattern:
    # Longest phrases first so multi-word phrases match before shorter sub-phrases
    ordered = sorted(set(p.strip().lower() for p in phrases), key=len, reverse=True)
    return re.compile(
        r"(?<![a-z0-9])(?:" + "|".join(re.escape(p) for p in ordered) + r")(?![a-z0-9])",
        re.IGNORECASE,
    )


_POS_ALL_WEIGHTS: Dict[str, float] = {}
for _d in (POSITIVE_TIER3, POSITIVE_TIER2, POSITIVE_TIER1):
    _POS_ALL_WEIGHTS.update(_d)
_POS_FAST_RE = _build_group_lookup(_POS_ALL_WEIGHTS.keys())
_POS_TIER1_SET = set(POSITIVE_TIER1.keys())

_NEG_FAST_PATTERNS: List[Tuple[str, float, re.Pattern]] = [
    (cat, penalty, _build_group_lookup(phrases))
    for cat, penalty, phrases in NEGATIVE_GROUPS
]

_CITY_STATE_RE = re.compile(r"/realestateandhomes-(?:search|detail)/[^/]*_([a-z]{2})(?:[/_]|$)")
_REALTOR_TYPE_TRAP_RE = re.compile(
    r"(?:type-(?:mfd-mobile-home|farms-ranches|land)(?:,|$|/)|/(?:land|farms|ranches|mobile-homes)(?:/|$))"
)
_REALTOR_GOOD_TYPE_RE = re.compile(r"type-(?:single-family-home|townhome|condo,townhome)")
_REALTOR_RENT_RE = re.compile(r"/(?:rentals|apartments|for-rent|for_rent|rooms-for-rent|property-to-rent)(?:/|$)")
_NYPOST_CELEB_RE = re.compile(r"/(?:mansion|celebrity|billionaire|penthouse|spy|overtime|suicide|assault|fraud)")


@dataclass
class ScoreResult:
    """Complete explainable relevance score for a single URL (or crawled page)."""

    url: str
    score: float
    band: str
    scored_from: str
    confidence: str
    reason: str
    lexical_score: float
    tfidf_score: float
    url_structure_score: float
    semantic_score: Optional[float]
    matched_positive: List[str]
    matched_negative: List[str]


def classify_band(score: float) -> str:
    """Map a 0-100 score to Relevant, Review, or Irrelevant."""
    if score >= RELEVANT_THRESHOLD:
        return "Relevant"
    if score < IRRELEVANT_THRESHOLD:
        return "Irrelevant"
    return "Review"


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return float(max(low, min(high, value)))


class HybridRelevanceScorer:
    """
    Hybrid explainable relevance scorer combining:
      1. Multi-tier lexical topic & trap detection
      2. TF-IDF n-gram cosine similarity against campaign intent prototypes
      3. URL structural / domain / geography priors
      4. Optional non-blocking sentence-transformers semantic similarity
    """

    def __init__(self, enable_semantic: bool = False) -> None:
        self.semantic_model = None
        self.semantic_available = False
        self.pos_embeddings = None
        self.neg_embeddings = None

        if enable_semantic:
            self._try_load_semantic_model()

        self.weights = (
            dict(DEFAULT_WEIGHTS_WITH_SEMANTIC)
            if self.semantic_available
            else dict(DEFAULT_WEIGHTS_NO_SEMANTIC)
        )

        # Fit TF-IDF vectorizer on campaign intent prototypes (CPU, <10 ms)
        self.all_prototypes = POSITIVE_PROTOTYPES + NEGATIVE_PROTOTYPES
        self.n_pos_proto = len(POSITIVE_PROTOTYPES)
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            token_pattern=r"(?u)\b[a-z][a-z]+\b",
        )
        proto_matrix = self.vectorizer.fit_transform(self.all_prototypes)
        self.pos_tfidf = proto_matrix[: self.n_pos_proto]
        self.neg_tfidf = proto_matrix[self.n_pos_proto :]

    def _try_load_semantic_model(self) -> None:
        """Attempt non-blocking load of lightweight embedding model if installed."""
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            # Only load locally cached model unless user intentionally enables online download
            self.semantic_model = SentenceTransformer(
                "all-MiniLM-L6-v2", local_files_only=True
            )
            self.pos_embeddings = self.semantic_model.encode(
                POSITIVE_PROTOTYPES, normalize_embeddings=True
            )
            self.neg_embeddings = self.semantic_model.encode(
                NEGATIVE_PROTOTYPES, normalize_embeddings=True
            )
            self.semantic_available = True
        except Exception:
            self.semantic_model = None
            self.semantic_available = False

    def _lexical_signal(
        self, text: str, is_non_us_tld: bool
    ) -> Tuple[float, List[str], List[str], List[str]]:
        """
        Compute lexical score (0-100) from positive tiers minus negative traps.

        Returns (score, matched_pos, matched_neg_phrases, neg_categories).
        """
        padded = f" {text} "
        seen_pos = set(m.group(0).lower() for m in _POS_FAST_RE.finditer(padded))
        pos_hits: List[Tuple[str, float]] = [(p, _POS_ALL_WEIGHTS[p]) for p in seen_pos]

        # Diminishing returns so keyword-stuffed slugs don't explode artificially
        pos_hits.sort(key=lambda x: x[1], reverse=True)
        pos_raw = 0.0
        for idx, (_, w) in enumerate(pos_hits[:6]):
            pos_raw += w * (0.72 ** idx)

        neg_hits: List[str] = []
        neg_cats: List[str] = []
        neg_raw = 0.0
        for cat, penalty, pat in _NEG_FAST_PATTERNS:
            cat_matches = list(dict.fromkeys(m.group(0).lower() for m in pat.finditer(padded)))
            if cat_matches:
                neg_cats.append(cat)
                neg_hits.extend(cat_matches[:2])
                neg_raw += penalty + min(12.0, (len(cat_matches) - 1) * 6.0)

        if is_non_us_tld and "non_us_geo" not in neg_cats:
            neg_cats.append("non_us_tld")
            neg_hits.append("non-US TLD")
            neg_raw += 36.0

        # Non-opaque zero-signal URLs sit cleanly below Review (32) so unrelated pages
        # don't flood the crawl queue, while strong positive hits jump rapidly above 60.
        baseline = 32.0
        pos_boost = pos_raw * 1.25
        score = _clamp(baseline + pos_boost - neg_raw)
        return score, [p for p, _ in pos_hits[:4]], neg_hits[:4], neg_cats

    def _tfidf_scores_batch(self, texts: Sequence[str]) -> np.ndarray:
        """Vectorized TF-IDF cosine similarity vs positive and negative prototypes."""
        if not texts:
            return np.array([], dtype=float)
        mat = self.vectorizer.transform(texts)
        pos_sims = cosine_similarity(mat, self.pos_tfidf)
        neg_sims = cosine_similarity(mat, self.neg_tfidf)

        # Blend max similarity (0.7) + 2nd-best (0.3) for robustness
        pos_sorted = np.sort(pos_sims, axis=1)
        pos_agg = 0.7 * pos_sorted[:, -1] + 0.3 * pos_sorted[:, -2]
        neg_max = neg_sims.max(axis=1)

        # Map difference smoothly around 32 (zero-signal neutral); steeper positive slope
        diff = pos_agg - neg_max
        scores = np.where(diff >= 0, 32.0 + diff * 175.0, 32.0 + diff * 135.0)
        return np.clip(scores, 0.0, 100.0)

    def _semantic_scores_batch(self, texts: Sequence[str]) -> Optional[np.ndarray]:
        """Compute semantic similarity scores if embedding model is loaded."""
        if not self.semantic_available or self.semantic_model is None or not texts:
            return None
        embs = self.semantic_model.encode(list(texts), normalize_embeddings=True)
        pos_max = (embs @ self.pos_embeddings.T).max(axis=1)
        neg_max = (embs @ self.neg_embeddings.T).max(axis=1)
        diff = pos_max - neg_max
        return np.clip(50.0 + diff * 140.0, 0.0, 100.0)

    def _url_structure_signal(self, f: URLFeatures) -> Tuple[float, List[str]]:
        """Compute URL structural, domain, and US-geography prior score (0-100)."""
        score = 32.0
        notes: List[str] = []

        # Host-level priors (modest nudges; path still dominates!)
        if f.host in REAL_ESTATE_HOSTS or f.root_domain in REAL_ESTATE_HOSTS:
            score += 22.0
            notes.append("real-estate domain")
        elif f.host in HOME_DESIGN_HOSTS or f.root_domain in HOME_DESIGN_HOSTS:
            score += 14.0
            notes.append("home-design domain")
        elif f.host in NON_US_RE_HOSTS or f.root_domain in NON_US_RE_HOSTS:
            score -= 28.0
            notes.append("non-US property/design domain")
        elif f.host in OFF_TOPIC_HOSTS or f.root_domain in OFF_TOPIC_HOSTS:
            score -= 34.0
            notes.append("off-topic vertical domain")

        # Subdomain bonus/penalty
        if f.subdomain in ("realestate", "homes", "mortgage", "mortgages", "property"):
            score += 14.0
            notes.append(f"'{f.subdomain}' subdomain")
        elif f.subdomain in ("sports", "games", "weather", "recipes", "food", "celebrity"):
            score -= 26.0
            notes.append(f"'{f.subdomain}' subdomain")
        elif f.subdomain in ("es", "br", "fr", "de", "ca", "uk") or f.subdomain.startswith("es-"):
            score -= 20.0
            notes.append(f"non-US subdomain '{f.subdomain}'")

        # US TLD check
        if f.is_non_us_tld:
            score -= 30.0
            notes.append(f"non-US TLD (.{f.tld})")

        # Path-level structural patterns observed in real ad logs
        if _REALTOR_RENT_RE.search(f.path):
            score -= 40.0
            notes.append("rental section path")
        if "/international/" in f.path or f.path.endswith("/international"):
            score -= 38.0
            notes.append("international path")
        if _REALTOR_TYPE_TRAP_RE.search(f.path):
            score -= 26.0
            notes.append("non-target property type (mobile/land/farm)")
        elif _REALTOR_GOOD_TYPE_RE.search(f.path):
            score += 18.0
            notes.append("single-family/townhome filter")

        # Realtor/Zillow US city_state search/detail pages
        m_cs = _CITY_STATE_RE.search(f.path)
        if m_cs and m_cs.group(1) in US_STATES:
            score += 18.0
            notes.append(f"US listing ({m_cs.group(1).upper()})")
        elif f.root_domain == "zillow.com" and re.match(r"^/[a-z]{2}(?:/|$)", f.path):
            st = f.path.strip("/").split("/")[0]
            if st in US_STATES:
                score += 16.0
                notes.append(f"US listing ({st.upper()})")
        elif f.root_domain == "zillow.com" and f.path in ("/homes", "/homes/for_sale"):
            score += 20.0
            notes.append("US for-sale homes index")
        elif f.root_domain == "realtor.com" and f.path == "/realestateforsale":
            score += 22.0
            notes.append("US for-sale homes index")
        elif f.root_domain == "realtor.com" and f.path.startswith("/advice/"):
            if any(k in f.path for k in ("/buy", "/sell", "/mortgage", "/finance", "/home-improvement")):
                score += 18.0
                notes.append("buyer/mortgage advice section")
            elif "/rent" in f.path:
                score -= 36.0
                notes.append("rental advice section")

        # News real-estate celebrity/crime traps
        if _NYPOST_CELEB_RE.search(f.path) and "real-estate" in f.path:
            score -= 26.0
            notes.append("celebrity/off-topic real-estate news")

        # Opaque URL pull toward neutral uncertainty so Phase 4 prioritizes crawling
        if f.is_opaque:
            score = 0.45 * score + 0.55 * 45.0
            notes.append("opaque URL (low slug info)")

        return _clamp(score), notes

    def _compute_confidence(
        self,
        final_score: float,
        signals: List[float],
        is_opaque: bool,
        token_count: int,
    ) -> str:
        """Estimate decision confidence from opacity, signal agreement, and band margin."""
        spread = max(signals) - min(signals)
        dist_from_edge = min(
            abs(final_score - RELEVANT_THRESHOLD),
            abs(final_score - IRRELEVANT_THRESHOLD),
        )
        if is_opaque or token_count == 0:
            return "LOW"
        if spread <= 22.0 and dist_from_edge >= 10.0:
            return "HIGH"
        if spread >= 40.0 or dist_from_edge < 5.0:
            return "LOW"
        return "MEDIUM"

    def _build_reason(
        self,
        band: str,
        pos_hits: List[str],
        neg_hits: List[str],
        neg_cats: List[str],
        struct_notes: List[str],
        is_opaque: bool,
        scored_from: str,
        tfidf_score: float,
    ) -> str:
        """Generate a concise, human-readable explanation for the score."""
        parts: List[str] = []
        prefix = "Crawl" if scored_from == "crawl" else "URL"

        if is_opaque and scored_from == "url":
            parts.append("Opaque URL with minimal slug context (crawl candidate)")
        if neg_cats:
            cat_label = ", ".join(neg_cats[:2]).replace("_", " ")
            kw_label = f" ({', '.join(neg_hits[:2])})" if neg_hits else ""
            parts.append(f"Off-topic/trap [{cat_label}]{kw_label}")
        if pos_hits:
            parts.append(f"Positive signals: {', '.join(pos_hits[:3])}")
        if struct_notes:
            # Avoid duplicating non-US TLD if already noted in neg_cats
            filtered = [n for n in struct_notes if not (n.startswith("non-US TLD") and "non_us_tld" in neg_cats)]
            if filtered:
                parts.append(f"{prefix}: {', '.join(filtered[:2])}")
        if not parts:
            parts.append(f"{prefix} has weak campaign signal (TF-IDF={tfidf_score:.0f}/100)")

        return f"{band}: " + "; ".join(parts)

    def _combine_and_finalize(
        self,
        url: str,
        features: URLFeatures,
        lex_score: float,
        tfidf_score: float,
        struct_score: float,
        sem_score: Optional[float],
        pos_hits: List[str],
        neg_hits: List[str],
        neg_cats: List[str],
        struct_notes: List[str],
        scored_from: str,
    ) -> ScoreResult:
        """Apply transparent weights, trap guardrail, and format ScoreResult."""
        w = self.weights
        final = (
            w["lexical"] * lex_score
            + w["tfidf"] * tfidf_score
            + w["url_structure"] * struct_score
        )
        signals = [lex_score, tfidf_score, struct_score]
        if sem_score is not None and w["semantic"] > 0:
            final += w["semantic"] * sem_score
            signals.append(sem_score)

        # Hard guardrail: strong off-topic traps (rental, commercial, non-US, sports, recipes, crime,
        # celebrity, holiday crafts/pests) cannot slip into Relevant/Review just via "home/" section
        hard_neg_cats = {
            "rental", "commercial", "non_us_geo", "non_us_tld",
            "sports_gaming", "recipes_food", "crime_politics", "weather",
            "celebrity_ent", "lifestyle_trap",
        }
        if any(c in hard_neg_cats for c in neg_cats):
            final = min(final, 34.0)
        elif "gifts_shopping" in neg_cats or "mobile_rv_land" in neg_cats:
            final = min(final, 44.0)

        # Opaque URLs with no hard negative signal stay centered in Review with LOW confidence
        # so Phase 4 selective crawler investigates them instead of guessing blindly.
        if features.is_opaque and scored_from == "url" and not neg_cats and final < 42.0:
            final = 43.0

        # Single-family/townhome listing or clear Tier-1 intent boost guard
        # NEVER override pages flagged with non-target property type (e.g., zillow.com/tx/land)
        is_non_target_type = bool(_REALTOR_TYPE_TRAP_RE.search(features.path))
        if (
            not neg_cats
            and not is_non_target_type
            and features.root_domain in REAL_ESTATE_HOSTS
            and (
                "US listing" in " ".join(struct_notes)
                or "single-family/townhome" in " ".join(struct_notes)
                or "US for-sale homes index" in " ".join(struct_notes)
            )
            and final < RELEVANT_THRESHOLD
        ):
            final = max(final, 62.0)
        elif not neg_cats and not is_non_target_type and any(p in _POS_TIER1_SET for p in pos_hits) and tfidf_score >= 42.0:
            final = max(final, 62.0)

        final = round(_clamp(final), 1)
        band = classify_band(final)
        confidence = self._compute_confidence(
            final, signals, features.is_opaque and scored_from == "url", features.meaningful_token_count
        )
        reason = self._build_reason(
            band, pos_hits, neg_hits, neg_cats, struct_notes,
            features.is_opaque and scored_from == "url", scored_from, tfidf_score
        )
        return ScoreResult(
            url=url,
            score=final,
            band=band,
            scored_from=scored_from,
            confidence=confidence,
            reason=reason,
            lexical_score=round(lex_score, 1),
            tfidf_score=round(tfidf_score, 1),
            url_structure_score=round(struct_score, 1),
            semantic_score=round(sem_score, 1) if sem_score is not None else None,
            matched_positive=pos_hits,
            matched_negative=neg_hits,
        )

    def score_urls(self, urls: Sequence[str], features_list: Optional[Sequence[URLFeatures]] = None) -> List[ScoreResult]:
        """Batch-score a sequence of URLs efficiently using vectorized TF-IDF."""
        feats = list(features_list) if features_list is not None else [extract_url_features(u) for u in urls]
        texts = [f.url_text for f in feats]
        tfidf_arr = self._tfidf_scores_batch(texts)
        sem_arr = self._semantic_scores_batch(texts)

        results: List[ScoreResult] = []
        for i, (u, f) in enumerate(zip(urls, feats)):
            lex_s, pos_hits, neg_hits, neg_cats = self._lexical_signal(f.url_text, f.is_non_us_tld)
            struct_s, struct_notes = self._url_structure_signal(f)
            sem_s = float(sem_arr[i]) if sem_arr is not None else None
            results.append(
                self._combine_and_finalize(
                    url=u,
                    features=f,
                    lex_score=lex_s,
                    tfidf_score=float(tfidf_arr[i]),
                    struct_score=struct_s,
                    sem_score=sem_s,
                    pos_hits=pos_hits,
                    neg_hits=neg_hits,
                    neg_cats=neg_cats,
                    struct_notes=struct_notes,
                    scored_from="url",
                )
            )
        return results

    def score_url(self, url: str) -> ScoreResult:
        """Score a single URL."""
        return self.score_urls([url])[0]

    def score_content_only(
        self,
        title: str = "",
        meta_description: str = "",
        headings: str = "",
        body_text: str = "",
        is_non_us_tld: bool = False,
    ) -> Tuple[float, str, List[str], List[str], List[str]]:
        """
        Compute a pure content-based relevance score (0-100) strictly from
        extracted webpage text — without domain/URL-structure bias.

        Weights title 2x and headings 1.5x (via repetition) alongside meta
        description and cleaned body text. Uses lexical + TF-IDF cosine
        (plus optional local semantic embeddings).
        """
        c_title = re.sub(r"[^a-zA-Z0-9\s]", " ", (title or "").lower())
        c_meta = re.sub(r"[^a-zA-Z0-9\s]", " ", (meta_description or "").lower())
        c_head = re.sub(r"[^a-zA-Z0-9\s]", " ", (headings or "").lower())
        c_body = re.sub(r"[^a-zA-Z0-9\s]", " ", (body_text or "")[:4000].lower())
        combined = f"{c_title} {c_title} {c_head} {c_meta} {c_body}".strip()
        if not combined:
            return 32.0, "Content empty", [], [], []

        lex_s, pos_hits, neg_hits, neg_cats = self._lexical_signal(combined, is_non_us_tld)
        tfidf_s = float(self._tfidf_scores_batch([combined])[0])
        sem_arr = self._semantic_scores_batch([combined])

        if sem_arr is not None:
            raw_score = 0.45 * lex_s + 0.30 * tfidf_s + 0.25 * float(sem_arr[0])
        else:
            raw_score = 0.55 * lex_s + 0.45 * tfidf_s

        # Apply strong negative/trap caps consistently with URL scoring
        hard_neg_cats = {
            "rental", "commercial", "non_us_geo", "non_us_tld",
            "sports_gaming", "recipes_food", "crime_politics", "weather",
            "celebrity_ent", "lifestyle_trap",
        }
        if any(c in hard_neg_cats for c in neg_cats):
            raw_score = min(raw_score, 34.0)
        elif "gifts_shopping" in neg_cats or "mobile_rv_land" in neg_cats:
            raw_score = min(raw_score, 44.0)

        content_score = round(_clamp(raw_score), 1)
        parts: List[str] = []
        if neg_cats:
            parts.append(f"Off-topic/trap [{', '.join(neg_cats[:2]).replace('_', ' ')}] ({', '.join(neg_hits[:2])})")
        if pos_hits:
            parts.append(f"Content signals: {', '.join(pos_hits[:3])}")
        if not parts:
            parts.append(f"Weak campaign signal in content (TF-IDF={tfidf_s:.0f}/100)")
        return content_score, "; ".join(parts), pos_hits, neg_hits, neg_cats

    def blend_url_and_content(
        self,
        url: str,
        url_result: ScoreResult,
        title: str = "",
        meta_description: str = "",
        headings: str = "",
        body_text: str = "",
        content_weight: float = 0.75,
        url_weight: float = 0.25,
    ) -> Tuple[float, ScoreResult]:
        """
        Compute separate content_score and transparent blended final ScoreResult.

        Returns (content_score, final_score_result_with_scored_from_crawl).
        """
        f = extract_url_features(url)
        content_score, c_summary, pos_hits, neg_hits, neg_cats = self.score_content_only(
            title=title,
            meta_description=meta_description,
            headings=headings,
            body_text=body_text,
            is_non_us_tld=f.is_non_us_tld,
        )
        total_w = max(1e-6, content_weight + url_weight)
        cw, uw = content_weight / total_w, url_weight / total_w
        blended = cw * content_score + uw * url_result.score

        # Guardrail: strong negative evidence in actual page content still caps final score
        hard_neg_cats = {
            "rental", "commercial", "non_us_geo", "non_us_tld",
            "sports_gaming", "recipes_food", "crime_politics", "weather",
            "celebrity_ent", "lifestyle_trap",
        }
        if any(c in hard_neg_cats for c in neg_cats):
            blended = min(blended, 34.0)

        final_score = round(_clamp(blended), 1)
        band = classify_band(final_score)
        reason = (
            f"{band}: Crawl blend ({int(round(cw*100))}% content={content_score:.1f} + "
            f"{int(round(uw*100))}% url={url_result.score:.1f}); {c_summary}"
        )
        final_res = ScoreResult(
            url=url,
            score=final_score,
            band=band,
            scored_from="crawl",
            confidence="HIGH" if abs(content_score - url_result.score) <= 20 else "MEDIUM",
            reason=reason,
            lexical_score=url_result.lexical_score,
            tfidf_score=url_result.tfidf_score,
            url_structure_score=url_result.url_structure_score,
            semantic_score=url_result.semantic_score,
            matched_positive=pos_hits,
            matched_negative=neg_hits,
        )
        return content_score, final_res

    def score_content(self, url: str, title: str, body_text: str) -> ScoreResult:
        """
        Rescore a URL using extracted webpage title & body text (Phase 4 crawler hook).

        Title is weighted 2x via repetition so headline topic dominates boilerplate footer noise.
        """
        f = extract_url_features(url)
        cleaned_title = re.sub(r"[^a-zA-Z0-9\s]", " ", (title or "").lower())
        cleaned_body = re.sub(r"[^a-zA-Z0-9\s]", " ", (body_text or "")[:4000].lower())
        combined = f"{cleaned_title} {cleaned_title} {f.slug_text} {cleaned_body}".strip()
        if not combined:
            return self.score_url(url)

        tfidf_s = float(self._tfidf_scores_batch([combined])[0])
        sem_arr = self._semantic_scores_batch([combined])
        sem_s = float(sem_arr[0]) if sem_arr is not None else None

        lex_s, pos_hits, neg_hits, neg_cats = self._lexical_signal(combined, f.is_non_us_tld)
        struct_s, struct_notes = self._url_structure_signal(f)
        # Once real page content is extracted, do not pull toward opacity neutral baseline
        return self._combine_and_finalize(
            url=url,
            features=f,
            lex_score=lex_s,
            tfidf_score=tfidf_s,
            struct_score=struct_s,
            sem_score=sem_s,
            pos_hits=pos_hits,
            neg_hits=neg_hits,
            neg_cats=neg_cats,
            struct_notes=struct_notes,
            scored_from="crawl",
        )

    def score_dataframe(self, df: pd.DataFrame, url_col: str = "url") -> pd.DataFrame:
        """Return a copy of df enriched with relevance scoring columns."""
        results = self.score_urls(df[url_col].tolist())
        out = df.copy()
        out["score"] = [r.score for r in results]
        out["band"] = [r.band for r in results]
        out["scored_from"] = [r.scored_from for r in results]
        out["confidence"] = [r.confidence for r in results]
        out["reason"] = [r.reason for r in results]
        out["lexical_score"] = [r.lexical_score for r in results]
        out["tfidf_score"] = [r.tfidf_score for r in results]
        out["url_structure_score"] = [r.url_structure_score for r in results]
        out["semantic_score"] = [r.semantic_score for r in results]
        return out


if __name__ == "__main__":
    from src.data_loader import load_all_datasets

    bundle = load_all_datasets()
    scorer = HybridRelevanceScorer(enable_semantic=False)
    print(f"Active weights: {scorer.weights} (semantic_available={scorer.semantic_available})")

    for label in ("match_df", "miss_df"):
        scored = scorer.score_dataframe(bundle[label])
        print(f"\n=== {label} Score Distribution ({len(scored):,} URLs) ===")
        print(
            f"  min={scored['score'].min():.1f} | p25={scored['score'].quantile(0.25):.1f} | "
            f"median={scored['score'].median():.1f} | mean={scored['score'].mean():.1f} | "
            f"p75={scored['score'].quantile(0.75):.1f} | max={scored['score'].max():.1f}"
        )
        print("  Bands:")
        for band, cnt in scored["band"].value_counts().items():
            traf = int(scored.loc[scored["band"] == band, "sampled_count"].sum())
            print(f"    {band:11s}: {cnt:5d} URLs ({cnt/len(scored)*100:5.1f}%) | sampled_count={traf:,}")
        print("  Confidence:")
        for conf, cnt in scored["confidence"].value_counts().items():
            print(f"    {conf:8s}: {cnt:5d} ({cnt/len(scored)*100:5.1f}%)")

        print("\n  Top 5 highest-scoring examples:")
        for _, r in scored.sort_values(["score", "sampled_count"], ascending=False).head(5).iterrows():
            print(f"    [{r['score']:5.1f} | {r['confidence']:6s}] {r['url']}\n       {r['reason']}")

        print("\n  5 borderline (Review) examples:")
        rev = scored[scored["band"] == "Review"].sort_values("sampled_count", ascending=False).head(5)
        for _, r in rev.iterrows():
            print(f"    [{r['score']:5.1f} | {r['confidence']:6s}] {r['url']}\n       {r['reason']}")

        print("\n  5 lowest-scoring high-volume examples:")
        low = scored[scored["band"] == "Irrelevant"].sort_values("sampled_count", ascending=False).head(5)
        for _, r in low.iterrows():
            print(f"    [{r['score']:5.1f} | {r['confidence']:6s}] {r['url']}\n       {r['reason']}")
