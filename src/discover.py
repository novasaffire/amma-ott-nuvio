"""OTT & Kannada-audio movie discovery engine (OTTplay + JustWatch + Cinemeta + optional TMDB)."""

from __future__ import annotations

import datetime
import difflib
import json
import logging
import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import quote

from .http_utils import PoliteSession
from .models import MovieCandidate, normalize_any_lang, normalize_lang

log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_NETFLIX_CACHE_PATH = DATA_DIR / "netflix_audio_cache.json"
DEFAULT_CINEMETA_CACHE_PATH = DATA_DIR / "cinemeta_cache.json"

JUSTWATCH_URL = "https://apis.justwatch.com/graphql"
CINEMETA_URL = "https://v3-cinemeta.strem.io/meta/movie/{imdb_id}.json"
CINEMETA_SEARCH_URL = "https://v3-cinemeta.strem.io/catalog/movie/top/search={query}.json"
IMDB_SUGGEST_URL = "https://v3.sg.media-imdb.com/suggestion/{first}/{query}.json"
NETFLIX_TITLE_URL = "https://www.netflix.com/in/title/{netflix_id}"
OTTPLAY_PAGES = [
    ("https://www.ottplay.com/movies/kannada", "ottplay_kannada_audio"),
    ("https://www.ottplay.com/movies/telugu", "ottplay_telugu"),
    ("https://www.ottplay.com/movies/hindi", "ottplay_hindi"),
]

OTT_MONETIZATION_TYPES = {"FLATRATE", "FREE", "ADS"}
MIN_FEATURE_RUNTIME_MINUTES = 55
SHORT_ONLY_PROVIDERS = {"shortfundly"}
STANDUP_DESC_RE = re.compile(
    r"\b(?:stand[- ]?up\s+(?:comedy\s+)?special|comedy\s+special|live\s+stand[- ]?up|solo\s+comedy\s+show)\b",
    re.I,
)

# Indian OTT platforms prioritized for clean display
IGNORED_PACKAGES = {"Plex", "MUBI"}  # Keep mainstream OTTs when others exist, fallback if only one

JUSTWATCH_CONTENT_FIELDS = """
          title
          originalTitle
          originalReleaseYear
          originalReleaseDate
          shortDescription
          runtime
          ageCertification
          posterUrl
          productionCountries
          credits { name role }
          externalIds { imdbId tmdbId }
          scoring { imdbScore imdbVotes tmdbScore }
          genres { translation(language: $language) }
"""

JUSTWATCH_OFFER_FIELDS = """
          monetizationType
          audioLanguages
          standardWebURL
          package { clearName shortName }
"""

JUSTWATCH_POPULAR_QUERY = f"""
query GetPopularIndianOTT(
  $country: Country!,
  $language: Language!,
  $first: Int!,
  $after: String,
  $sortBy: PopularTitlesSorting!,
  $minYear: Int!,
  $maxYear: Int!
) {{
  popularTitles(
    country: $country
    first: $first
    after: $after
    sortBy: $sortBy
    filter: {{
      objectTypes: [MOVIE]
      monetizationTypes: [FLATRATE, FREE, ADS]
      productionCountries: ["IN"]
      releaseYear: {{ min: $minYear, max: $maxYear }}
    }}
  ) {{
    pageInfo {{ hasNextPage endCursor }}
    edges {{
      node {{
        id
        content(country: $country, language: $language) {{{JUSTWATCH_CONTENT_FIELDS}}}
        offers(country: $country, platform: WEB) {{{JUSTWATCH_OFFER_FIELDS}}}
      }}
    }}
  }}
}}
"""

JUSTWATCH_NEW_QUERY = f"""
query GetNewIndianOTT($country: Country!, $language: Language!, $first: Int!, $after: String) {{
  newTitles(
    country: $country
    first: $first
    after: $after
    filter: {{
      objectTypes: [MOVIE]
      monetizationTypes: [FLATRATE, FREE, ADS]
      productionCountries: ["IN"]
    }}
  ) {{
    pageInfo {{ hasNextPage endCursor }}
    edges {{
      node {{
        id
        content(country: $country, language: $language) {{{JUSTWATCH_CONTENT_FIELDS}}}
        offers(country: $country, platform: WEB) {{{JUSTWATCH_OFFER_FIELDS}}}
      }}
    }}
  }}
}}
"""

JUSTWATCH_SEARCH_QUERY = f"""
query SearchIndianMovie($country: Country!, $language: Language!, $searchQuery: String!) {{
  popularTitles(
    country: $country
    first: 8
    filter: {{
      objectTypes: [MOVIE]
      searchQuery: $searchQuery
    }}
  ) {{
    edges {{
      node {{
        id
        content(country: $country, language: $language) {{{JUSTWATCH_CONTENT_FIELDS}}}
        offers(country: $country, platform: WEB) {{{JUSTWATCH_OFFER_FIELDS}}}
      }}
    }}
  }}
}}
"""

JUSTWATCH_QUALITY_QUERY = f"""
query GetQualityIndianOTT(
  $country: Country!,
  $language: Language!,
  $first: Int!,
  $after: String,
  $minYear: Int!,
  $maxYear: Int!,
  $minImdbScore: Float!
) {{
  popularTitles(
    country: $country
    first: $first
    after: $after
    sortBy: POPULAR
    filter: {{
      objectTypes: [MOVIE]
      monetizationTypes: [FLATRATE, FREE, ADS]
      productionCountries: ["IN"]
      releaseYear: {{ min: $minYear, max: $maxYear }}
      imdbScore: {{ min: $minImdbScore }}
    }}
  ) {{
    pageInfo {{ hasNextPage endCursor }}
    edges {{
      node {{
        id
        content(country: $country, language: $language) {{{JUSTWATCH_CONTENT_FIELDS}}}
        offers(country: $country, platform: WEB) {{{JUSTWATCH_OFFER_FIELDS}}}
      }}
    }}
  }}
}}
"""

JUSTWATCH_PACKAGE_QUERY = f"""
query GetPackageIndianOTT(
  $country: Country!,
  $language: Language!,
  $first: Int!,
  $after: String,
  $packages: [String!],
  $minYear: Int!,
  $maxYear: Int!
) {{
  popularTitles(
    country: $country
    first: $first
    after: $after
    sortBy: POPULAR
    filter: {{
      objectTypes: [MOVIE]
      monetizationTypes: [FLATRATE, FREE, ADS]
      productionCountries: ["IN"]
      packages: $packages
      releaseYear: {{ min: $minYear, max: $maxYear }}
    }}
  ) {{
    pageInfo {{ hasNextPage endCursor }}
    edges {{
      node {{
        id
        content(country: $country, language: $language) {{{JUSTWATCH_CONTENT_FIELDS}}}
        offers(country: $country, platform: WEB) {{{JUSTWATCH_OFFER_FIELDS}}}
      }}
    }}
  }}
}}
"""


def normalize_title(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode("ascii")
    text = text.lower()
    text = re.sub(r"\s*&\s*", " and ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    return text


def _collapse_double_letters(text: str) -> str:
    return re.sub(r"([a-z])\1+", r"\1", text)


def _titles_fuzzy_match(norm_a: str, norm_b: str) -> float:
    """Return similarity score (0.0-1.0) tolerating Indian transliteration spelling variations."""
    if not norm_a or not norm_b:
        return 0.0
    if norm_a == norm_b:
        return 1.0
    ca, cb = _collapse_double_letters(norm_a), _collapse_double_letters(norm_b)
    if ca == cb:
        return 0.96
    # Compact acronym match (e.g., "a r m" vs "arm")
    if norm_a.replace(" ", "") == norm_b.replace(" ", ""):
        return 0.95
    if min(len(ca), len(cb)) >= 6:
        ratio = difflib.SequenceMatcher(None, ca, cb).ratio()
        if ratio >= 0.85:
            return ratio
    return 0.0


def _is_standup_or_non_feature(title: str, description: str, genres: list[str], providers: list[str]) -> bool:
    """Filter out stand-up comedy specials and short-film-only platforms."""
    if providers and all(p.lower() in SHORT_ONLY_PROVIDERS for p in providers):
        return True
    tl = (title or "").lower()
    if "short film" in tl or "shortfilm" in tl:
        return True
    if STANDUP_DESC_RE.search(description or ""):
        return True
    genres_l = {g.lower() for g in (genres or [])}
    if genres_l and genres_l <= {"stand-up", "documentary", "made in europe"}:
        return True
    return False


def jw_poster_url(raw_poster: Optional[str]) -> str:
    if not raw_poster:
        return ""
    if raw_poster.startswith("http"):
        return raw_poster
    resolved = raw_poster.replace("{profile}", "s718").replace("{format}", "jpg")
    return f"https://images.justwatch.com{resolved}"


PROVIDER_ALIASES = {
    "sony liv": "SonyLIV",
    "sonyliv": "SonyLIV",
    "sun nxt": "Sun NXT",
    "zee5": "ZEE5",
    "jiohotstar": "JioHotstar",
    "hotstar": "JioHotstar",
    "disney plus hotstar": "JioHotstar",
    "amazon prime video": "Prime Video",
    "prime video": "Prime Video",
    "netflix standard with ads": "Netflix",
    "netflix kids": "Netflix",
    "aha": "aha",
    "manorama max": "ManoramaMAX",
    "manoramamax": "ManoramaMAX",
    "nammaflix": "NammaFlix",
    "vi movies and tv": "Vi Movies & TV",
}


def normalize_provider_name(name: str) -> str:
    clean = re.sub(r"\s+with Ads$", "", (name or "").strip(), flags=re.I)
    clean = re.sub(r"\s+Amazon Channel$", "", clean, flags=re.I)
    clean = re.sub(r"\s+Apple TV Channel$", "", clean, flags=re.I)
    return PROVIDER_ALIASES.get(clean.lower(), clean)


NETFLIX_TITLE_ID_RE = re.compile(r"netflix\.com/(?:[a-z-]+/)?title/(\d+)", re.I)
NETFLIX_AUDIO_TRACK_RE = re.compile(r'"__typename"\s*:\s*"AudioTrack"\s*,\s*"language"\s*:\s*"([^"]+)"')


def _extract_ott_info(offers: list[dict[str, Any]]) -> tuple[list[str], list[str], Optional[str]]:
    """Return (ott_providers, audio_languages, netflix_id) for live India OTT offers."""
    providers: set[str] = set()
    audios: set[str] = set()
    netflix_id: Optional[str] = None
    for offer in offers or []:
        if offer.get("monetizationType") not in OTT_MONETIZATION_TYPES:
            continue
        pkg = (offer.get("package") or {}).get("clearName")
        if pkg:
            clean_pkg = normalize_provider_name(pkg)
            if clean_pkg:
                providers.add(clean_pkg)
        web_url = offer.get("standardWebURL") or ""
        if not netflix_id and web_url:
            m = NETFLIX_TITLE_ID_RE.search(web_url)
            if m:
                netflix_id = m.group(1)
        for lang in offer.get("audioLanguages") or []:
            code = normalize_lang(lang)
            if code:
                audios.add(code)
            elif isinstance(lang, str) and len(lang) == 2:
                audios.add(lang.lower())
    return sorted(providers), sorted(audios), netflix_id


def _extract_credits(credits: list[dict[str, Any]]) -> tuple[list[str], str]:
    """Extract top cast (up to 6 actors) and primary director from JustWatch credits."""
    cast: list[str] = []
    director = ""
    seen_cast: set[str] = set()
    for item in credits or []:
        name = str(item.get("name") or "").strip()
        role = str(item.get("role") or "").upper()
        if not name:
            continue
        if role == "DIRECTOR" and not director:
            director = name
        elif role == "ACTOR" and len(cast) < 6 and name not in seen_cast:
            seen_cast.add(name)
            cast.append(name)
    return cast, director


def parse_netflix_audio_tracks(html: str) -> tuple[Optional[str], list[str]]:
    """Parse exact original_language and available audio tracks from Netflix India title HTML."""
    raw_tracks = NETFLIX_AUDIO_TRACK_RE.findall(html or "")
    if not raw_tracks:
        return None, []

    orig_lang: Optional[str] = None
    audios: set[str] = set()
    for raw in raw_tracks:
        track = raw.replace("\\x20", " ").replace("\\u0020", " ").strip()
        is_orig = "[original]" in track.lower()
        base = re.sub(r"\s*\[original\]", "", track, flags=re.I)
        base = re.sub(r"\s*-\s*audio description.*$", "", base, flags=re.I)
        base = re.sub(r"\s*\([^)]*\)", "", base).strip()
        code = normalize_lang(base)
        if code:
            audios.add(code)
            if is_orig:
                orig_lang = code
        elif is_orig and base:
            orig_lang = "other"

    return orig_lang, sorted(audios)


def compute_recent_cutoff_year(
    settings: dict[str, Any],
    now: Optional[datetime.datetime] = None,
) -> int:
    """Shared recent-window cutoff year used consistently across discovery and catalog building."""
    ref = now or datetime.datetime.now(datetime.timezone.utc)
    dcfg = settings.get("discovery") or {}
    if dcfg.get("recent_window_years"):
        years = max(1, int(dcfg["recent_window_years"]))
        return ref.year - years + 1
    months = int(dcfg.get("recent_window_months", 30))
    cutoff_dt = ref - datetime.timedelta(days=months * 30)
    return cutoff_dt.year


def detect_language_from_script(
    original_title: Optional[str],
    audio_languages: Optional[list[str]] = None,
) -> tuple[Optional[str], bool]:
    """Detect Indian original language from Unicode script in JustWatch's originalTitle.

    Returns (iso_code, is_authoritative).
    Unique regional scripts (Kannada, Telugu, Tamil, Malayalam, Bengali, Punjabi, Gujarati, Odia)
    are authoritative; Devanagari defaults to Hindi (non-authoritative so Marathi/Netflix/TMDB can refine).
    """
    if not original_title:
        return None, False

    counts = {
        "kn": 0,
        "te": 0,
        "ta": 0,
        "ml": 0,
        "devanagari": 0,
        "bn": 0,
        "pa": 0,
        "gu": 0,
        "or": 0,
    }
    for ch in original_title:
        cp = ord(ch)
        if 0x0C80 <= cp <= 0x0CFF:
            counts["kn"] += 1
        elif 0x0C00 <= cp <= 0x0C7F:
            counts["te"] += 1
        elif 0x0B80 <= cp <= 0x0BFF:
            counts["ta"] += 1
        elif 0x0D00 <= cp <= 0x0D7F:
            counts["ml"] += 1
        elif 0x0900 <= cp <= 0x097F:
            counts["devanagari"] += 1
        elif 0x0980 <= cp <= 0x09FF:
            counts["bn"] += 1
        elif 0x0A00 <= cp <= 0x0A7F:
            counts["pa"] += 1
        elif 0x0A80 <= cp <= 0x0AFF:
            counts["gu"] += 1
        elif 0x0B00 <= cp <= 0x0B7F:
            counts["or"] += 1

    best_script = max(counts, key=counts.get)
    if counts[best_script] == 0:
        return None, False

    if best_script == "devanagari":
        audios = set(audio_languages or [])
        if "mr" in audios and "hi" not in audios:
            return "mr", False
        return "hi", False

    return best_script, True


def _infer_original_language(
    audios: list[str],
    allowed: set[str],
) -> Optional[str]:
    """Conservative inference when only one Indian language audio track exists."""
    indian = [a for a in audios if a in allowed]
    if len(indian) == 1:
        return indian[0]
    # If non-target Indian/foreign language (e.g., gu, pa, bn, mr) is sole track, return it so we reject it
    non_english = [a for a in audios if a != "en"]
    if len(non_english) == 1:
        return non_english[0]
    return None


def _node_to_candidate(
    node: dict[str, Any],
    source_tag: str,
    allowed_langs: set[str],
    recent_cutoff_year: int,
    forced_orig_lang: Optional[str] = None,
    forced_orig_authoritative: bool = True,
    ottplay_kannada_audio: bool = False,
    imdb_resolver: Optional[Callable[[str, int, list[str], str], Optional[str]]] = None,
    trending_rank: Optional[int] = None,
) -> Optional[MovieCandidate]:
    content = node.get("content") or {}
    offers = node.get("offers") or []
    providers, audios, netflix_id = _extract_ott_info(offers)
    if not providers:
        return None  # Not currently streaming on OTT in India

    # Filter out non-Indian foreign productions (e.g., dubbed European/US titles on OTTplay)
    prod_countries = [str(c).upper() for c in (content.get("productionCountries") or []) if c]
    if prod_countries and "IN" not in prod_countries:
        return None

    year = int(content.get("originalReleaseYear") or 0)
    if year < 1990:
        return None

    runtime_min = content.get("runtime")
    if isinstance(runtime_min, (int, float)) and 0 < runtime_min < MIN_FEATURE_RUNTIME_MINUTES:
        return None  # Skip short films

    title = str(content.get("title") or "").strip()
    if not title:
        return None

    genres = [g.get("translation") for g in (content.get("genres") or []) if g.get("translation")]
    short_desc = str(content.get("shortDescription") or "").strip()
    if _is_standup_or_non_feature(title, short_desc, genres, providers):
        return None

    cast, director = _extract_credits(content.get("credits") or [])

    ext = content.get("externalIds") or {}
    imdb_id = ext.get("imdbId")
    if not imdb_id or not str(imdb_id).startswith("tt"):
        if imdb_resolver:
            imdb_id = imdb_resolver(title, year, cast, director)
        if not imdb_id or not str(imdb_id).startswith("tt"):
            return None

    scoring = content.get("scoring") or {}

    # Determine original language with clear authority hierarchy:
    # 1. Explicit authoritative forced_orig_lang (e.g., evergreen seed / manual override)
    # 2. Unique Indian script in JustWatch originalTitle (e.g. ஜெயிலர் 2 -> ta, ದൃശ്യം 3 -> ml)
    # 3. Non-authoritative forced_orig_lang (e.g., OTTplay hint) or Devanagari script hint
    # 4. Conservative single-track OTT audio inference
    script_lang, script_auth = detect_language_from_script(content.get("originalTitle"), audios)
    if forced_orig_lang and forced_orig_authoritative:
        orig_lang = forced_orig_lang
        orig_auth = True
    elif script_lang and script_auth:
        orig_lang = script_lang
        orig_auth = True
    elif forced_orig_lang:
        orig_lang = forced_orig_lang
        orig_auth = False
    elif script_lang:
        orig_lang = script_lang
        orig_auth = False
    else:
        orig_lang = _infer_original_language(audios, allowed_langs)
        orig_auth = False

    kannada_confirmed = False
    kannada_source = ""
    if "kn" in audios:
        kannada_confirmed = True
        kannada_source = "JustWatch OTT audio"
    elif ottplay_kannada_audio:
        kannada_confirmed = True
        kannada_source = "OTTplay Kannada catalog"
    elif orig_lang == "kn":
        kannada_confirmed = True
        kannada_source = "Original Kannada"

    runtime_str = f"{runtime_min} min" if runtime_min else ""

    rel_date = content.get("originalReleaseDate") or (f"{year}-01-01" if year else "")
    is_recent = year >= recent_cutoff_year

    return MovieCandidate(
        imdb_id=str(imdb_id),
        title=title,
        year=year,
        original_language=orig_lang,
        original_language_authoritative=orig_auth,
        audio_languages=audios,
        kannada_audio_confirmed=kannada_confirmed,
        kannada_audio_source=kannada_source,
        ott_providers=providers,
        release_date=str(rel_date),
        poster=jw_poster_url(content.get("posterUrl")),
        description=str(content.get("shortDescription") or "").strip(),
        genres=genres,
        runtime=runtime_str,
        age_certification=str(content.get("ageCertification") or "").strip(),
        imdb_rating=scoring.get("imdbScore"),
        imdb_votes=scoring.get("imdbVotes"),
        tmdb_id=str(ext.get("tmdbId")) if ext.get("tmdbId") else None,
        discovery_sources=[source_tag],
        is_recent_ott=is_recent,
        cast=cast,
        director=director,
        netflix_id=netflix_id,
        trending_rank=trending_rank,
    )


def merge_candidate(existing: MovieCandidate, incoming: MovieCandidate) -> MovieCandidate:
    """Merge duplicate candidate metadata without losing confirmed signals."""
    if incoming.original_language and (
        not existing.original_language
        or (incoming.original_language_authoritative and not existing.original_language_authoritative)
    ):
        existing.original_language = incoming.original_language
        existing.original_language_authoritative = incoming.original_language_authoritative
    existing.audio_languages = sorted(set(existing.audio_languages) | set(incoming.audio_languages))
    existing.ott_providers = sorted(set(existing.ott_providers) | set(incoming.ott_providers))
    existing.discovery_sources = sorted(set(existing.discovery_sources) | set(incoming.discovery_sources))
    if incoming.kannada_audio_confirmed and not existing.kannada_audio_confirmed:
        existing.kannada_audio_confirmed = True
        existing.kannada_audio_source = incoming.kannada_audio_source
    if not existing.poster and incoming.poster:
        existing.poster = incoming.poster
    if not existing.background and incoming.background:
        existing.background = incoming.background
    if not existing.description and incoming.description:
        existing.description = incoming.description
    if not existing.genres and incoming.genres:
        existing.genres = incoming.genres
    if not existing.runtime and incoming.runtime:
        existing.runtime = incoming.runtime
    if not existing.age_certification and incoming.age_certification:
        existing.age_certification = incoming.age_certification
    if existing.imdb_rating is None and incoming.imdb_rating is not None:
        existing.imdb_rating = incoming.imdb_rating
    if existing.imdb_votes is None and incoming.imdb_votes is not None:
        existing.imdb_votes = incoming.imdb_votes
    if not existing.tmdb_id and incoming.tmdb_id:
        existing.tmdb_id = incoming.tmdb_id
    if not existing.cast and incoming.cast:
        existing.cast = list(incoming.cast)
    if not existing.director and incoming.director:
        existing.director = incoming.director
    if not existing.netflix_id and incoming.netflix_id:
        existing.netflix_id = incoming.netflix_id
    if incoming.trending_rank is not None:
        if existing.trending_rank is None or incoming.trending_rank < existing.trending_rank:
            existing.trending_rank = incoming.trending_rank
    existing.is_recent_ott = existing.is_recent_ott or incoming.is_recent_ott
    existing.is_evergreen_seed = existing.is_evergreen_seed or incoming.is_evergreen_seed
    return existing


def check_audio_eligibility(
    candidate: MovieCandidate,
    settings: dict[str, Any],
    overrides: dict[str, Any],
) -> tuple[bool, str]:
    """Enforce Mom's exact language & audio rule.

    - Kannada (kn), Telugu (te), Hindi (hi): Eligible natively (Kannada dub is a nice bonus).
    - Malayalam (ml), Tamil (ta): Eligible ONLY if Kannada audio dub is confirmed.
    - Any other language: Rejected.
    - If original_language is still unknown, allow through to Gemini ONLY if Kannada audio is
      already confirmed OR no non-target language dominates (re-checked after Gemini identifies it).
    """
    lang_cfg = settings["languages"]
    native_ok = set(lang_cfg["native_ok"])
    require_kn = set(lang_cfg["require_kannada_dub"])
    allowed = set(lang_cfg["allowed_original_languages"])

    if candidate.imdb_id in set(overrides.get("kannada_dub_confirmed_imdb_ids") or []):
        candidate.kannada_audio_confirmed = True
        if not candidate.kannada_audio_source:
            candidate.kannada_audio_source = "Manual override"

    orig = candidate.original_language
    if orig is None:
        # Unknown original language so far: if non-target languages only, reject early
        non_en = [a for a in candidate.audio_languages if a != "en"]
        if non_en and not any(a in allowed for a in non_en):
            return False, f"Non-target audio languages: {non_en}"
        if candidate.kannada_audio_confirmed:
            return True, "Kannada audio confirmed (original language pending verification)"
        return True, "Original language pending verification"

    if orig not in allowed:
        return False, f"Original language '{orig}' outside target languages"

    if orig in native_ok:
        if orig == "kn" or candidate.kannada_audio_confirmed:
            return True, f"{orig.upper()} with Kannada audio"
        return True, f"{orig.upper()} native audio (Mom understands 70-90%)"

    if orig in require_kn:
        if candidate.kannada_audio_confirmed:
            return True, f"{orig.upper()} with confirmed Kannada dub ({candidate.kannada_audio_source})"
        return False, f"{orig.upper()} without confirmed Kannada audio dub"

    return False, "Unhandled language rule"


class MovieDiscoverer:
    """Combines OTTplay, JustWatch India GraphQL, Netflix India audio probe, Cinemeta, and optional TMDB."""

    def __init__(
        self,
        http: PoliteSession,
        settings: dict[str, Any],
        overrides: dict[str, Any],
        tmdb_api_key: Optional[str] = None,
        netflix_cache_path: Optional[Path] = DEFAULT_NETFLIX_CACHE_PATH,
        cinemeta_cache_path: Optional[Path] = DEFAULT_CINEMETA_CACHE_PATH,
    ):
        self.http = http
        self.settings = settings
        self.overrides = overrides
        self.tmdb_api_key = tmdb_api_key or os.getenv("TMDB_API_KEY", "").strip() or None
        self.allowed_langs = set(settings["languages"]["allowed_original_languages"])
        now = datetime.datetime.now(datetime.timezone.utc)
        self.recent_cutoff_year = compute_recent_cutoff_year(settings, now)
        self.current_year = now.year
        self._imdb_resolve_cache: dict[tuple[str, int], Optional[str]] = {}
        self._last_jw_api_error: bool = False
        self.netflix_cache_path = netflix_cache_path
        self.cinemeta_cache_path = cinemeta_cache_path
        self._netflix_cache: dict[str, dict[str, Any]] = self._load_disk_cache(netflix_cache_path)
        self._cinemeta_cache: dict[str, dict[str, Any]] = self._load_disk_cache(cinemeta_cache_path)

    @staticmethod
    def _load_disk_cache(path: Optional[Path]) -> dict[str, dict[str, Any]]:
        if not path or not path.exists():
            return {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return {str(k): v for k, v in raw.items() if isinstance(v, dict)}
        except Exception as exc:
            log.debug("Could not load cache %s: %s", path, exc)
        return {}

    @staticmethod
    def _save_disk_cache(path: Optional[Path], data: dict[str, dict[str, Any]]) -> None:
        if not path:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            log.debug("Could not save cache %s: %s", path, exc)

    def _jw_post(self, query: str, variables: dict[str, Any]) -> Optional[dict[str, Any]]:
        data = self.http.post_json(
            JUSTWATCH_URL,
            {"query": query, "variables": variables},
            min_delay=0.3,
        )
        if not data or "errors" in data:
            self._last_jw_api_error = True
            if data and "errors" in data:
                log.debug("JustWatch GraphQL error: %s", data["errors"][:1])
            return None
        self._last_jw_api_error = False
        return data.get("data")

    def resolve_missing_imdb_id(
        self,
        title: str,
        year: int,
        cast: Optional[list[str]] = None,
        director: str = "",
    ) -> Optional[str]:
        """Resolve an IMDb ID for brand-new Indian OTT titles where JustWatch lacks externalIds.imdbId."""
        norm_target = normalize_title(title)
        if not norm_target:
            return None
        cache_key = (norm_target, int(year or 0))
        if cache_key in self._imdb_resolve_cache:
            return self._imdb_resolve_cache[cache_key]

        credit_tokens: set[str] = set()
        for person in [*(cast or [])[:4], director]:
            for tok in normalize_title(person).split():
                if len(tok) >= 4:
                    credit_tokens.add(tok)

        best_id: Optional[str] = None
        best_score = 0

        # 1. IMDb public suggestion endpoint (fast, includes cast string 's' and qid='movie')
        queries = [f"{title} {year}"] if year else [title]
        if year:
            queries.append(title)
        for q_str in queries:
            first_char = next((ch for ch in norm_target if ch.isalnum()), "x")
            url = IMDB_SUGGEST_URL.format(first=first_char, query=quote(q_str))
            data = self.http.get_json(url, min_delay=0.25, retries=2, timeout=10)
            for item in (data or {}).get("d") or []:
                iid = str(item.get("id") or "")
                if not iid.startswith("tt"):
                    continue
                qid = str(item.get("qid") or "").lower()
                if qid and qid not in {"movie", "tvmovie"}:
                    continue
                cand_title = normalize_title(str(item.get("l") or ""))
                cand_year = int(item.get("y") or 0)
                score = 0
                sim = _titles_fuzzy_match(norm_target, cand_title)
                if cand_title == norm_target:
                    score += 10
                elif sim >= 0.88:
                    score += 8
                elif norm_target in cand_title or cand_title in norm_target:
                    score += 4
                else:
                    continue
                if year and cand_year:
                    diff = abs(cand_year - year)
                    if diff == 0:
                        score += 8
                    elif diff == 1:
                        score += 4
                    else:
                        continue
                stars_norm = normalize_title(str(item.get("s") or ""))
                if credit_tokens and stars_norm:
                    star_words = set(stars_norm.split())
                    overlap = len(credit_tokens & star_words)
                    score += overlap * 12
                if score > best_score:
                    best_score = score
                    best_id = iid
            if best_score >= 18:
                break

        # 2. Fallback to Cinemeta search (exact or fuzzy transliteration title + year match)
        if best_score < 16:
            cm = self.http.get_json(
                CINEMETA_SEARCH_URL.format(query=quote(title)),
                min_delay=0.2,
                retries=2,
                timeout=10,
            )
            for meta in (cm or {}).get("metas") or []:
                iid = str(meta.get("id") or "")
                if not iid.startswith("tt"):
                    continue
                cand_title = normalize_title(str(meta.get("name") or ""))
                sim = _titles_fuzzy_match(norm_target, cand_title)
                if sim < 0.88:
                    continue
                rel = str(meta.get("releaseInfo") or "")
                m_yr = re.search(r"(19|20)\d{2}", rel)
                cand_year = int(m_yr.group(0)) if m_yr else 0
                if year and cand_year and abs(cand_year - year) <= 1:
                    score = 18 if (cand_year == year and sim >= 0.95) else 16 if cand_year == year else 14
                    if score > best_score:
                        best_score = score
                        best_id = iid

        resolved = best_id if best_score >= 16 else None
        self._imdb_resolve_cache[cache_key] = resolved
        if resolved:
            log.info("Resolved missing IMDb ID: %s (%s) -> %s", title, year, resolved)
        return resolved

    @staticmethod
    def _apply_netflix_result(candidate: MovieCandidate, orig_lang: Optional[str], audios: list[str]) -> None:
        if orig_lang:
            candidate.original_language = orig_lang
            candidate.original_language_authoritative = True
        if audios:
            candidate.audio_languages = sorted(set(candidate.audio_languages) | set(audios))
        if "kn" in audios or orig_lang == "kn":
            candidate.kannada_audio_confirmed = True
            candidate.kannada_audio_source = (
                "Original Kannada" if orig_lang == "kn" else "Netflix India audio"
            )

    def probe_netflix_audio(self, candidate: MovieCandidate) -> bool:
        """Fetch Netflix India public title page to verify exact original language & Kannada dub."""
        if not candidate.netflix_id:
            return False
        url = NETFLIX_TITLE_URL.format(netflix_id=candidate.netflix_id)
        html = self.http.get_text(url, min_delay=0.35, retries=2, timeout=12)
        if not html:
            return False
        orig_lang, audios = parse_netflix_audio_tracks(html)
        if not orig_lang and not audios:
            return False

        self._apply_netflix_result(candidate, orig_lang, audios)
        self._netflix_cache[str(candidate.netflix_id)] = {
            "orig_lang": orig_lang,
            "audios": audios,
            "checked_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"),
        }
        return True

    def _is_low_rated_junk(self, cand: MovieCandidate) -> bool:
        """Skip burning network probes on high-vote low-rated flops (unless top-20 trending or seed)."""
        if cand.is_evergreen_seed:
            return False
        if cand.trending_rank is not None and cand.trending_rank <= 20:
            return False
        votes = int(cand.imdb_votes or 0)
        rating = float(cand.imdb_rating or 0.0)
        return votes >= 600 and 0 < rating < 5.2

    def enrich_netflix_audio(
        self,
        pool: dict[str, MovieCandidate],
        cached_audio_hints: Optional[dict[str, dict[str, Any]]] = None,
    ) -> None:
        """Populate Netflix India audio tracks & original languages using persistent disk cache + smart probing."""
        hints = cached_audio_hints or {}
        now_dt = datetime.datetime.now(datetime.timezone.utc)
        restored = 0
        to_probe: list[MovieCandidate] = []
        cache_dirty = False

        for cand in pool.values():
            if not cand.netflix_id:
                continue
            nf_key = str(cand.netflix_id)

            # 1. Persistent Netflix probe cache (survives across runs even for unscored titles!)
            nf_cached = self._netflix_cache.get(nf_key)
            if nf_cached:
                c_audios = list(nf_cached.get("audios") or [])
                c_orig = nf_cached.get("orig_lang")
                stale = False
                if "kn" not in c_audios and c_orig != "kn" and nf_cached.get("checked_at"):
                    try:
                        chk = datetime.datetime.strptime(nf_cached["checked_at"], "%Y-%m-%d").replace(
                            tzinfo=datetime.timezone.utc
                        )
                        if (now_dt - chk).days >= 30:
                            stale = True
                    except ValueError:
                        stale = True
                if not stale:
                    self._apply_netflix_result(cand, c_orig, c_audios)
                    restored += 1
                    continue

            # 2. Legacy movie_cache hint (only skip live probe if it actually came from Netflix India
            #    or already confirmed Kannada + authoritative original language!)
            hint = hints.get(cand.imdb_id)
            if hint and hint.get("audio_languages"):
                hint_src = str(hint.get("kannada_audio_source") or "").lower()
                hint_auth = bool(hint.get("original_language_authoritative"))
                hint_kn = bool(hint.get("kannada_audio_confirmed"))
                if hint_kn or "netflix" in hint_src:
                    cand.audio_languages = sorted(set(cand.audio_languages) | set(hint["audio_languages"]))
                    if hint_kn and not cand.kannada_audio_confirmed:
                        cand.kannada_audio_confirmed = True
                        cand.kannada_audio_source = hint.get("kannada_audio_source") or "Netflix India audio"
                    if hint.get("original_language") and (
                        not cand.original_language or (hint_auth and not cand.original_language_authoritative)
                    ):
                        cand.original_language = hint["original_language"]
                        cand.original_language_authoritative = hint_auth
                    # Backfill persistent cache so future runs are instant
                    if "netflix" in hint_src or (hint_kn and hint_auth):
                        self._netflix_cache[nf_key] = {
                            "orig_lang": cand.original_language,
                            "audios": list(cand.audio_languages),
                            "checked_at": now_dt.strftime("%Y-%m-%d"),
                        }
                        cache_dirty = True
                        restored += 1
                        continue

            if self._is_low_rated_junk(cand):
                continue

            # Skip probing titles that already have authoritative non-target language (e.g., pa/bn/mr)
            if cand.original_language_authoritative and cand.original_language not in self.allowed_langs:
                continue

            # Always probe ml/ta/unknown lacking Kannada confirmation, or any non-authoritative title
            if not cand.kannada_audio_confirmed or not cand.original_language_authoritative:
                to_probe.append(cand)

        def _probe_priority(c: MovieCandidate) -> tuple[Any, ...]:
            # Priority 1: ml/ta/None without Kannada confirmation (gating eligibility!)
            needs_dub_gate = 1 if (c.original_language in {"ml", "ta", None} and not c.kannada_audio_confirmed) else 0
            # Priority 2: recent releases (2026..2024) + evergreen seeds before older classics
            is_rec = 1 if (c.is_recent_ott or c.is_evergreen_seed) else 0
            high_rating = 1 if (float(c.imdb_rating or 0.0) >= 6.8 and int(c.imdb_votes or 0) >= 500) else 0
            return (
                needs_dub_gate,
                is_rec,
                high_rating,
                int(c.year or 0),
                int(c.imdb_votes or 0),
                -(c.trending_rank if c.trending_rank is not None else 9999),
            )

        to_probe.sort(key=_probe_priority, reverse=True)
        max_probes = int(self.settings["discovery"].get("max_netflix_probes_per_run", 150))
        probed = 0
        confirmed_kn = 0
        confirmed_lang = 0

        for cand in to_probe[:max_probes]:
            probed += 1
            if self.probe_netflix_audio(cand):
                cache_dirty = True
                if cand.kannada_audio_confirmed:
                    confirmed_kn += 1
                if cand.original_language_authoritative:
                    confirmed_lang += 1
                if probed % 30 == 0:
                    self._save_disk_cache(self.netflix_cache_path, self._netflix_cache)

        if cache_dirty:
            self._save_disk_cache(self.netflix_cache_path, self._netflix_cache)

        if probed or restored:
            log.info(
                "Netflix audio enrichment: probed %d/%d pages (orig_lang=%d, kannada_dub=%d), restored %d from cache",
                probed,
                len(to_probe),
                confirmed_lang,
                confirmed_kn,
                restored,
            )

    @staticmethod
    def _apply_cinemeta_record(candidate: MovieCandidate, rec: dict[str, Any]) -> None:
        """Apply compact Cinemeta metadata record without clobbering authoritative language ground truth."""
        if not candidate.poster and rec.get("poster"):
            candidate.poster = rec["poster"]
        if not candidate.background and rec.get("background"):
            candidate.background = rec["background"]
        if not candidate.description and rec.get("description"):
            candidate.description = rec["description"]
        if not candidate.genres and rec.get("genres"):
            candidate.genres = list(rec["genres"])
        if not candidate.runtime and rec.get("runtime"):
            candidate.runtime = str(rec["runtime"])
        if not candidate.cast and rec.get("cast"):
            candidate.cast = list(rec["cast"])[:6]
        if not candidate.director and rec.get("director"):
            candidate.director = str(rec["director"])
        if (not candidate.release_date or candidate.release_date.endswith("-01-01")) and rec.get("released"):
            rel_iso = str(rec["released"])[:10]
            if re.match(r"^\d{4}-\d{2}-\d{2}$", rel_iso):
                candidate.release_date = rel_iso
        if candidate.imdb_rating is None and rec.get("imdb_rating") is not None:
            candidate.imdb_rating = float(rec["imdb_rating"])

        # Cinemeta lists IMDb's primary production language FIRST (e.g. "Malayalam, Hindi").
        # Override missing OR weak non-authoritative language guesses (like OTTplay mislabels),
        # while NEVER overriding authoritative ground truth (Netflix [Original], Unicode script, TMDB, seed).
        cm_lang = rec.get("primary_lang")
        if cm_lang and not candidate.original_language_authoritative:
            candidate.original_language = cm_lang
            if cm_lang == "kn":
                candidate.kannada_audio_confirmed = True
                if not candidate.kannada_audio_source:
                    candidate.kannada_audio_source = "Original Kannada"

    def _fetch_cinemeta_record(self, imdb_id: str) -> Optional[dict[str, Any]]:
        if imdb_id in self._cinemeta_cache:
            return self._cinemeta_cache[imdb_id]
        cm = self.http.get_json(
            CINEMETA_URL.format(imdb_id=imdb_id),
            min_delay=0.08,
            retries=2,
            timeout=10,
        )
        meta = (cm or {}).get("meta") or {}
        if not meta:
            return None

        raw_lang = str(meta.get("language") or "").strip()
        first_token = raw_lang.split(",")[0].strip() if raw_lang else ""
        primary_lang = normalize_any_lang(first_token)

        dirs = meta.get("director")
        director = ""
        if isinstance(dirs, list) and dirs:
            director = str(dirs[0]).strip()
        elif isinstance(dirs, str):
            director = dirs.strip()

        imdb_rating: Optional[float] = None
        if meta.get("imdbRating"):
            try:
                imdb_rating = float(meta["imdbRating"])
            except (TypeError, ValueError):
                pass

        rec: dict[str, Any] = {
            "primary_lang": primary_lang,
            "raw_lang": raw_lang[:80],
            "released": str(meta.get("released") or "")[:10],
            "director": director,
            "cast": list(meta.get("cast") or [])[:6],
            "genres": list(meta.get("genres") or [])[:5],
            "runtime": str(meta.get("runtime") or ""),
            "imdb_rating": imdb_rating,
            "poster": str(meta.get("poster") or ""),
            "background": str(meta.get("background") or ""),
            "description": str(meta.get("description") or "")[:500],
        }
        self._cinemeta_cache[imdb_id] = rec
        return rec

    def enrich_languages_from_cinemeta(self, pool: dict[str, MovieCandidate]) -> None:
        """Resolve unknown/non-authoritative original languages via cached Cinemeta BEFORE audio filtering."""
        restored = 0
        to_fetch: list[MovieCandidate] = []

        for cand in pool.values():
            if cand.imdb_id in self._cinemeta_cache:
                self._apply_cinemeta_record(cand, self._cinemeta_cache[cand.imdb_id])
                restored += 1
                continue
            if cand.original_language_authoritative:
                continue
            if self._is_low_rated_junk(cand):
                continue
            to_fetch.append(cand)

        # Prioritize recent movies with missing/non-authoritative language, then high-vote classics
        to_fetch.sort(
            key=lambda c: (
                1 if c.original_language is None else 0,
                1 if c.is_recent_ott else 0,
                int(c.year or 0),
                int(c.imdb_votes or 0),
                -(c.trending_rank if c.trending_rank is not None else 9999),
            ),
            reverse=True,
        )
        max_fetches = int(self.settings["discovery"].get("max_cinemeta_probes_per_run", 220))
        fetched = 0
        resolved_lang = 0
        cache_dirty = False

        for cand in to_fetch[:max_fetches]:
            rec = self._fetch_cinemeta_record(cand.imdb_id)
            fetched += 1
            if rec:
                cache_dirty = True
                prev = cand.original_language
                self._apply_cinemeta_record(cand, rec)
                if cand.original_language and cand.original_language != prev:
                    resolved_lang += 1
                if fetched % 40 == 0:
                    self._save_disk_cache(self.cinemeta_cache_path, self._cinemeta_cache)

        if cache_dirty:
            self._save_disk_cache(self.cinemeta_cache_path, self._cinemeta_cache)

        if fetched or restored:
            log.info(
                "Cinemeta language enrichment: fetched %d/%d (updated_lang=%d), restored %d from cache",
                fetched,
                len(to_fetch),
                resolved_lang,
                restored,
            )

    def resolve_on_justwatch(
        self,
        title: str,
        year: Optional[int] = None,
        forced_orig_lang: Optional[str] = None,
        forced_orig_authoritative: bool = True,
        ottplay_kannada_audio: bool = False,
        source_tag: str = "justwatch_search",
        allow_non_ott_fallback: bool = False,
    ) -> Optional[MovieCandidate]:
        data = self._jw_post(
            JUSTWATCH_SEARCH_QUERY,
            {"country": "IN", "language": "en", "searchQuery": title},
        )
        if not data:
            return None
        edges = (data.get("popularTitles") or {}).get("edges") or []
        norm_target = normalize_title(title)
        best_node = None
        best_rank = -1

        for edge in edges:
            node = edge.get("node") or {}
            content = node.get("content") or {}
            prod_countries = [str(c).upper() for c in (content.get("productionCountries") or []) if c]
            if prod_countries and "IN" not in prod_countries:
                continue
            cand_title = normalize_title(content.get("title") or "")
            cand_orig_title = normalize_title(content.get("originalTitle") or "")
            cand_year = int(content.get("originalReleaseYear") or 0)

            score = 0
            sim_main = _titles_fuzzy_match(norm_target, cand_title)
            sim_orig = _titles_fuzzy_match(norm_target, cand_orig_title)
            best_sim = max(sim_main, sim_orig)

            if cand_title == norm_target or cand_orig_title == norm_target:
                score += 10
            elif best_sim >= 0.85:
                score += 8
            elif norm_target in cand_title or cand_title in norm_target:
                score += 5
            else:
                continue

            if year and cand_year:
                diff = abs(cand_year - year)
                if diff == 0:
                    score += 8
                elif diff == 1:
                    score += 4
                elif diff > 2:
                    continue

            providers, _, _ = _extract_ott_info(node.get("offers") or [])
            if providers:
                score += 4
            elif not allow_non_ott_fallback:
                continue

            ext = content.get("externalIds") or {}
            if ext.get("imdbId"):
                score += 2

            if score > best_rank:
                best_rank = score
                best_node = node

        if not best_node:
            return None

        return _node_to_candidate(
            best_node,
            source_tag=source_tag,
            allowed_langs=self.allowed_langs,
            recent_cutoff_year=self.recent_cutoff_year,
            forced_orig_lang=forced_orig_lang,
            forced_orig_authoritative=forced_orig_authoritative,
            ottplay_kannada_audio=ottplay_kannada_audio,
            imdb_resolver=self.resolve_missing_imdb_id,
        )

    def fetch_ottplay_candidates(
        self,
        existing_pool: Optional[dict[str, MovieCandidate]] = None,
    ) -> list[MovieCandidate]:
        """Scrape OTTplay's __NEXT_DATA__ JSON for Kannada-audio, Telugu, and Hindi OTT drops."""
        found: dict[str, MovieCandidate] = {}
        existing_by_title: dict[str, list[MovieCandidate]] = {}
        existing_by_collapsed: dict[str, list[MovieCandidate]] = {}
        for c in (existing_pool or {}).values():
            nt = normalize_title(c.title)
            existing_by_title.setdefault(nt, []).append(c)
            existing_by_collapsed.setdefault(_collapse_double_letters(nt), []).append(c)
        matched_in_pool = 0

        for url, tag in OTTPLAY_PAGES:
            consecutive_api_errors = 0  # Only trip on real JustWatch HTTP/API errors
            html = self.http.get_text(url, min_delay=0.6)
            if not html:
                log.warning("Could not fetch OTTplay page: %s", url)
                continue
            m = re.search(
                r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>',
                html,
                re.S,
            )
            if not m:
                log.warning("OTTplay __NEXT_DATA__ missing on %s", url)
                continue
            try:
                payload = json.loads(m.group(1))
                items = (
                    payload.get("props", {})
                    .get("pageProps", {})
                    .get("initialState", {})
                    .get("movieListingReducer", {})
                    .get("contents", [])
                )
            except (ValueError, AttributeError):
                continue

            is_kannada_audio_page = tag == "ottplay_kannada_audio"
            log.info("OTTplay %s returned %d raw items", tag, len(items))

            for item in items:
                name = (item.get("name") or "").strip()
                prim_lang = normalize_lang((item.get("primary_language") or {}).get("name"))
                if not name or prim_lang not in self.allowed_langs:
                    continue
                if "shortfilm" in name.lower() or "short film" in name.lower():
                    continue
                # On /movies/telugu or /movies/hindi, only take native te/hi to avoid unverified ml/ta
                if tag == "ottplay_telugu" and prim_lang != "te":
                    continue
                if tag == "ottplay_hindi" and prim_lang != "hi":
                    continue

                rel_str = str(item.get("release_date") or "")
                year = int(rel_str[:4]) if len(rel_str) >= 4 and rel_str[:4].isdigit() else None
                wtw = item.get("where_to_watch") or []
                ottplay_providers = [
                    normalize_provider_name((w.get("provider") or {}).get("name"))
                    for w in wtw
                    if isinstance(w, dict) and (w.get("provider") or {}).get("name")
                ]
                if ottplay_providers and all(p.lower() in SHORT_ONLY_PROVIDERS for p in ottplay_providers):
                    continue

                # Fast path: enrich an already-discovered JustWatch candidate (year-checked!)
                clean_name = re.sub(r"\s*\((?:Tamil|Telugu|Kannada|Malayalam|Hindi)\)\s*$", "", name, flags=re.I)
                nt = normalize_title(clean_name)
                existing_match: Optional[MovieCandidate] = None
                for cand in (
                    existing_by_title.get(nt, [])
                    + existing_by_collapsed.get(_collapse_double_letters(nt), [])
                ):
                    if not year or not cand.year or abs(cand.year - year) <= 1:
                        existing_match = cand
                        break
                if existing_match is not None:
                    if ottplay_providers:
                        existing_match.ott_providers = sorted(set(existing_match.ott_providers) | set(ottplay_providers))
                    if tag not in existing_match.discovery_sources:
                        existing_match.discovery_sources.append(tag)
                    if is_kannada_audio_page:
                        existing_match.kannada_audio_confirmed = True
                        if not existing_match.kannada_audio_source:
                            existing_match.kannada_audio_source = "OTTplay Kannada catalog"
                        if "kn" not in existing_match.audio_languages:
                            existing_match.audio_languages = sorted(set(existing_match.audio_languages) | {"kn"})
                    if existing_match.year >= self.recent_cutoff_year:
                        existing_match.is_recent_ott = True
                    matched_in_pool += 1
                    continue

                if consecutive_api_errors >= 4:
                    continue

                # OTTplay often labels dubbed foreign/south titles with the page's language;
                # keep OTTplay's language hint non-authoritative so JustWatch script/Netflix/Cinemeta/Gemini win.
                resolved = self.resolve_on_justwatch(
                    title=clean_name,
                    year=year,
                    forced_orig_lang=prim_lang,
                    forced_orig_authoritative=False,
                    ottplay_kannada_audio=is_kannada_audio_page,
                    source_tag=tag,
                )
                if not resolved:
                    if self._last_jw_api_error:
                        consecutive_api_errors += 1
                    continue
                consecutive_api_errors = 0
                if ottplay_providers:
                    resolved.ott_providers = sorted(set(resolved.ott_providers) | set(ottplay_providers))
                if is_kannada_audio_page:
                    resolved.kannada_audio_confirmed = True
                    if not resolved.kannada_audio_source:
                        resolved.kannada_audio_source = "OTTplay Kannada catalog"
                    if "kn" not in resolved.audio_languages:
                        resolved.audio_languages = sorted(set(resolved.audio_languages) | {"kn"})
                resolved.is_recent_ott = resolved.year >= self.recent_cutoff_year

                if resolved.imdb_id in found:
                    merge_candidate(found[resolved.imdb_id], resolved)
                else:
                    found[resolved.imdb_id] = resolved

        log.info(
            "OTTplay: enriched %d existing JustWatch titles, resolved %d additional Indian OTT movies",
            matched_in_pool,
            len(found),
        )
        return list(found.values())

    def fetch_justwatch_recent(self) -> list[MovieCandidate]:
        """Pull Indian OTT movies per year (2026 -> 2025 -> 2024) via Trending, Popular, Quality >=6.8, Netflix, and New."""
        found: dict[str, MovieCandidate] = {}
        page_size = int(self.settings["discovery"].get("justwatch_page_size", 40))
        max_pages = int(self.settings["discovery"].get("justwatch_recent_pages", 7))
        quality_min_imdb = float(self.settings["discovery"].get("justwatch_quality_min_imdb", 6.8))
        quality_pages = int(self.settings["discovery"].get("justwatch_quality_pages_per_year", 5))

        def _collect_edges(
            edges: list[dict[str, Any]],
            tag: str,
            rank_offset: Optional[int] = None,
            start_rank: int = 0,
        ) -> int:
            rk = start_rank
            for edge in edges or []:
                rk += 1
                cand = _node_to_candidate(
                    edge.get("node") or {},
                    source_tag=tag,
                    allowed_langs=self.allowed_langs,
                    recent_cutoff_year=self.recent_cutoff_year,
                    imdb_resolver=self.resolve_missing_imdb_id,
                    trending_rank=(rk + rank_offset) if rank_offset is not None else None,
                )
                if not cand:
                    continue
                cand.is_recent_ott = cand.year >= self.recent_cutoff_year
                if cand.imdb_id in found:
                    merge_candidate(found[cand.imdb_id], cand)
                else:
                    found[cand.imdb_id] = cand
            return rk

        # 1. Per-year Trending & Popular passes in decreasing recency order (2026 -> 2025 -> 2024)
        recent_years = list(range(self.current_year, self.recent_cutoff_year - 1, -1))
        year_plans: list[tuple[int, str, str, int, int]] = []
        for idx, yr in enumerate(recent_years):
            if idx == 0:
                year_plans.append((yr, "TRENDING", f"justwatch_trending_{yr}", max_pages, 0))
                year_plans.append((yr, "POPULAR", f"justwatch_popular_{yr}", max_pages, 10))
            elif idx == 1:
                year_plans.append((yr, "POPULAR", f"justwatch_popular_{yr}", max(5, max_pages), 25))
                year_plans.append((yr, "TRENDING", f"justwatch_trending_{yr}", 2, 20))
            else:
                year_plans.append((yr, "POPULAR", f"justwatch_popular_{yr}", max(5, max_pages), 45))

        for yr, sort_mode, tag, pages, rank_offset in year_plans:
            cursor = None
            rank_counter = 0
            for _ in range(pages):
                data = self._jw_post(
                    JUSTWATCH_POPULAR_QUERY,
                    {
                        "country": "IN",
                        "language": "en",
                        "first": page_size,
                        "after": cursor,
                        "sortBy": sort_mode,
                        "minYear": yr,
                        "maxYear": yr,
                    },
                )
                if not data:
                    break
                pt = data.get("popularTitles") or {}
                rank_counter = _collect_edges(pt.get("edges") or [], tag, rank_offset, rank_counter)
                pi = pt.get("pageInfo") or {}
                if not pi.get("hasNextPage") or not pi.get("endCursor"):
                    break
                cursor = pi["endCursor"]

        # 2. High-rated Quality pass (imdbScore >= 6.8) per recent year: guarantees regional Kannada,
        #    Malayalam, Telugu, Tamil & Hindi gems are NEVER buried behind low-rated all-India flops!
        for yr in recent_years:
            cursor = None
            for _ in range(quality_pages):
                data = self._jw_post(
                    JUSTWATCH_QUALITY_QUERY,
                    {
                        "country": "IN",
                        "language": "en",
                        "first": page_size,
                        "after": cursor,
                        "minYear": yr,
                        "maxYear": yr,
                        "minImdbScore": quality_min_imdb,
                    },
                )
                if not data:
                    break
                pt = data.get("popularTitles") or {}
                _collect_edges(pt.get("edges") or [], f"justwatch_quality_{yr}")
                pi = pt.get("pageInfo") or {}
                if not pi.get("hasNextPage") or not pi.get("endCursor"):
                    break
                cursor = pi["endCursor"]

        # 3. Complete Netflix India pass across recent years (only ~230 Indian Netflix movies total!)
        cursor = None
        for _ in range(7):
            data = self._jw_post(
                JUSTWATCH_PACKAGE_QUERY,
                {
                    "country": "IN",
                    "language": "en",
                    "first": page_size,
                    "after": cursor,
                    "packages": ["nfx"],
                    "minYear": self.recent_cutoff_year,
                    "maxYear": self.current_year,
                },
            )
            if not data:
                break
            pt = data.get("popularTitles") or {}
            _collect_edges(pt.get("edges") or [], "justwatch_netflix_recent")
            pi = pt.get("pageInfo") or {}
            if not pi.get("hasNextPage") or not pi.get("endCursor"):
                break
            cursor = pi["endCursor"]

        # 4. Brand-new OTT drops via newTitles (catches newly added streaming releases immediately)
        cursor = None
        for _ in range(max(2, max_pages - 1)):
            data = self._jw_post(
                JUSTWATCH_NEW_QUERY,
                {"country": "IN", "language": "en", "first": page_size, "after": cursor},
            )
            if not data:
                break
            nt = data.get("newTitles") or {}
            _collect_edges(nt.get("edges") or [], "justwatch_new_ott")
            pi = nt.get("pageInfo") or {}
            if not pi.get("hasNextPage") or not pi.get("endCursor"):
                break
            cursor = pi["endCursor"]

        by_yr: dict[int, int] = {}
        for c in found.values():
            by_yr[c.year] = by_yr.get(c.year, 0) + 1
        log.info(
            "JustWatch recent OTT fetched %d candidates (by year: %s)",
            len(found),
            dict(sorted(by_yr.items(), reverse=True)),
        )
        return list(found.values())

    def fetch_justwatch_classics(self) -> list[MovieCandidate]:
        """Pull popular older Indian OTT movies (2000 .. recent-1) from JustWatch India."""
        found: dict[str, MovieCandidate] = {}
        page_size = int(self.settings["discovery"].get("justwatch_page_size", 40))
        max_pages = int(self.settings["discovery"].get("justwatch_classic_pages", 6))
        min_year = int(self.settings["discovery"].get("classic_min_year", 2000))
        min_votes = int(self.settings["discovery"].get("min_imdb_votes_for_classics", 1500))
        min_score = float(self.settings["discovery"].get("min_imdb_score_prefilter", 5.5))

        cursor = None
        for _ in range(max_pages):
            data = self._jw_post(
                JUSTWATCH_POPULAR_QUERY,
                {
                    "country": "IN",
                    "language": "en",
                    "first": page_size,
                    "after": cursor,
                    "sortBy": "POPULAR",
                    "minYear": min_year,
                    "maxYear": max(min_year, self.recent_cutoff_year - 1),
                },
            )
            if not data:
                break
            pt = data.get("popularTitles") or {}
            for edge in pt.get("edges") or []:
                cand = _node_to_candidate(
                    edge.get("node") or {},
                    source_tag="justwatch_popular_classics",
                    allowed_langs=self.allowed_langs,
                    recent_cutoff_year=self.recent_cutoff_year,
                )
                if not cand:
                    continue
                if cand.imdb_votes is not None and cand.imdb_votes < min_votes:
                    continue
                if cand.imdb_rating is not None and cand.imdb_rating < min_score:
                    continue
                if cand.imdb_id in found:
                    merge_candidate(found[cand.imdb_id], cand)
                else:
                    found[cand.imdb_id] = cand
            pi = pt.get("pageInfo") or {}
            if not pi.get("hasNextPage") or not pi.get("endCursor"):
                break
            cursor = pi["endCursor"]

        log.info("JustWatch classics fetched %d candidates", len(found))
        return list(found.values())

    def resolve_evergreen_seeds(
        self,
        seeds: list[dict[str, Any]],
        skip_normalized_titles: Optional[set[Any]] = None,
        existing_pool: Optional[dict[str, MovieCandidate]] = None,
    ) -> list[MovieCandidate]:
        """Verify curated evergreen seeds live against JustWatch India OTT + audio tracks (newest first)."""
        found: dict[str, MovieCandidate] = {}
        existing_by_title: dict[str, list[MovieCandidate]] = {}
        existing_by_collapsed: dict[str, list[MovieCandidate]] = {}
        for cand in (existing_pool or {}).values():
            nt = normalize_title(cand.title)
            existing_by_title.setdefault(nt, []).append(cand)
            existing_by_collapsed.setdefault(_collapse_double_letters(nt), []).append(cand)

        max_searches = int(self.settings["discovery"].get("max_seed_searches_per_run", 60))
        searches_done = 0
        consecutive_api_errors = 0
        matched_in_pool = 0
        skipped = 0

        # Support both year-aware (norm_title, year) tuples and legacy bare norm_title strings
        skip_set = skip_normalized_titles or set()

        # Sort newest years FIRST so 2026/2025/2024 seeds across ALL languages resolve before older classics
        ordered_seeds = sorted(seeds, key=lambda s: int(s.get("year") or 0), reverse=True)

        for seed in ordered_seeds:
            title = (seed.get("title") or "").strip()
            year = int(seed["year"]) if seed.get("year") else None
            lang = normalize_lang(seed.get("original_language"))
            if not title:
                continue
            nt = normalize_title(title)
            cnt = _collapse_double_letters(nt)

            # Fast path 1: already matched in JustWatch bulk popularTitles/quality/newTitles (year-aware!)
            existing_cand: Optional[MovieCandidate] = None
            for cand in existing_by_title.get(nt, []) + existing_by_collapsed.get(cnt, []):
                if not year or not cand.year or abs(cand.year - year) <= 1:
                    existing_cand = cand
                    break
            if existing_cand is not None:
                existing_cand.is_evergreen_seed = True
                if lang:
                    existing_cand.original_language = lang
                    existing_cand.original_language_authoritative = True
                if "evergreen_seed" not in existing_cand.discovery_sources:
                    existing_cand.discovery_sources.append("evergreen_seed")
                matched_in_pool += 1
                continue

            # Fast path 2: already cached from a previous run (year-aware so Drishyam 2013 != 2015)
            already_cached = nt in skip_set or (
                year is not None
                and any((nt, y) in skip_set for y in (year - 1, year, year + 1))
            )
            if already_cached:
                skipped += 1
                continue

            # Guard against actual JustWatch HTTP/API throttling (never trip on normal non-OTT misses!)
            if searches_done >= max_searches or consecutive_api_errors >= 4:
                continue

            searches_done += 1
            resolved = self.resolve_on_justwatch(
                title=title,
                year=year,
                forced_orig_lang=lang,
                source_tag="evergreen_seed",
            )
            if not resolved:
                if self._last_jw_api_error:
                    consecutive_api_errors += 1
                    if consecutive_api_errors == 4:
                        log.warning(
                            "JustWatch search API errors (4 consecutive); "
                            "skipping remaining seed searches this run"
                        )
                continue

            consecutive_api_errors = 0
            resolved.is_evergreen_seed = True
            if resolved.imdb_id in found:
                merge_candidate(found[resolved.imdb_id], resolved)
            else:
                found[resolved.imdb_id] = resolved

        log.info(
            "Evergreen seeds: %d matched from bulk batch, %d resolved via search (%d calls), %d already cached",
            matched_in_pool,
            len(found),
            searches_done,
            skipped,
        )
        return list(found.values())

    def enrich_with_tmdb_and_cinemeta(self, candidate: MovieCandidate) -> None:
        """Fill in original_language (if TMDB key present) and crisp poster/metadata via cached Cinemeta."""
        if self.tmdb_api_key and candidate.tmdb_id and (
            not candidate.original_language or not candidate.original_language_authoritative
        ):
            tmdb = self.http.get_json(
                f"https://api.themoviedb.org/3/movie/{candidate.tmdb_id}",
                params={"api_key": self.tmdb_api_key},
                min_delay=0.15,
            )
            if tmdb:
                orig = normalize_any_lang(tmdb.get("original_language"))
                if orig:
                    candidate.original_language = orig
                    candidate.original_language_authoritative = True
                if not candidate.poster and tmdb.get("poster_path"):
                    candidate.poster = f"https://image.tmdb.org/t/p/w500{tmdb['poster_path']}"

        # Always enrich sparse posters/genres/descriptions/language/credits via cached Cinemeta
        needs_cm = (
            not candidate.poster
            or not candidate.genres
            or not candidate.description
            or not candidate.original_language
            or not candidate.original_language_authoritative
            or not candidate.cast
            or not candidate.release_date
            or candidate.release_date.endswith("-01-01")
        )
        if needs_cm:
            had_cached = candidate.imdb_id in self._cinemeta_cache
            rec = self._fetch_cinemeta_record(candidate.imdb_id)
            if rec:
                self._apply_cinemeta_record(candidate, rec)
                if not had_cached:
                    self._save_disk_cache(self.cinemeta_cache_path, self._cinemeta_cache)

        # Rock-solid Metahub fallback poster by IMDb ID
        if not candidate.poster:
            candidate.poster = f"https://images.metahub.space/poster/medium/{candidate.imdb_id}/img"

    def discover_all(
        self,
        evergreen_seeds: list[dict[str, Any]],
        *,
        include_seeds: bool = True,
        max_seeds: Optional[int] = None,
        cached_seed_titles: Optional[set[Any]] = None,
        cached_audio_hints: Optional[dict[str, dict[str, Any]]] = None,
    ) -> dict[str, MovieCandidate]:
        """Run full multi-source discovery and return deduplicated IMDb-keyed candidates."""
        pool: dict[str, MovieCandidate] = {}

        def _add(items: list[MovieCandidate]) -> None:
            for item in items:
                if item.imdb_id in pool:
                    merge_candidate(pool[item.imdb_id], item)
                else:
                    pool[item.imdb_id] = item

        # 1. JustWatch recent (Trending + Popular + Quality>=6.8 + Netflix + New OTT)
        _add(self.fetch_justwatch_recent())
        # 2. OTTplay enriches existing pool + adds extra regional OTT releases
        _add(self.fetch_ottplay_candidates(existing_pool=pool))
        # 3. Popular classics & evergreen seeds
        _add(self.fetch_justwatch_classics())

        if include_seeds and evergreen_seeds:
            seed_slice = evergreen_seeds[:max_seeds] if max_seeds else evergreen_seeds
            _add(
                self.resolve_evergreen_seeds(
                    seed_slice,
                    skip_normalized_titles=cached_seed_titles,
                    existing_pool=pool,
                )
            )

        # Apply manual overrides (blocked/watched filtered later in catalog builder; force-includes added here)
        for forced in self.overrides.get("force_include") or []:
            imdb_id = forced.get("imdb_id")
            title = forced.get("title", "")
            if not imdb_id or not title:
                continue
            cand = MovieCandidate(
                imdb_id=imdb_id,
                title=title,
                year=int(forced.get("year") or self.current_year),
                original_language=normalize_lang(forced.get("original_language")),
                original_language_authoritative=bool(normalize_lang(forced.get("original_language"))),
                kannada_audio_confirmed=bool(forced.get("kannada_audio_confirmed", True)),
                kannada_audio_source="Manual force_include",
                ott_providers=list(forced.get("ott_providers") or ["OTT"]),
                discovery_sources=["manual_override"],
                is_recent_ott=bool(forced.get("is_recent_ott", False)),
            )
            _add([cand])

        # 4. Warm instant Cinemeta cache hits BEFORE Netflix probing so we know ml/ta vs hi/mr/pa
        for cand in pool.values():
            if cand.imdb_id in self._cinemeta_cache:
                self._apply_cinemeta_record(cand, self._cinemeta_cache[cand.imdb_id])

        # 5. Probe Netflix India title pages (cached on disk!) so Netflix Tamil/Malayalam Kannada dubs are verified
        self.enrich_netflix_audio(pool, cached_audio_hints=cached_audio_hints)

        # 6. Resolve remaining unknown/non-authoritative original languages via cached Cinemeta BEFORE audio filter!
        self.enrich_languages_from_cinemeta(pool)

        # 7. Pre-filter by audio eligibility (preserving truly unknown original_language for Gemini check)
        eligible: dict[str, MovieCandidate] = {}
        rejected_audio = 0
        for imdb_id, cand in pool.items():
            ok, reason = check_audio_eligibility(cand, self.settings, self.overrides)
            if ok:
                eligible[imdb_id] = cand
            else:
                rejected_audio += 1
                log.debug("Audio-filtered %s (%s): %s", cand.title, imdb_id, reason)

        log.info(
            "Discovery complete: %d total Indian OTT movies -> %d passed initial audio filter (%d filtered out)",
            len(pool),
            len(eligible),
            rejected_audio,
        )
        return eligible
