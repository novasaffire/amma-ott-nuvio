"""OTT & Kannada-audio movie discovery engine (OTTplay + JustWatch + Cinemeta + optional TMDB)."""

from __future__ import annotations

import datetime
import json
import logging
import os
import re
import unicodedata
from typing import Any, Callable, Optional
from urllib.parse import quote

from .http_utils import PoliteSession
from .models import MovieCandidate, normalize_lang

log = logging.getLogger(__name__)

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
MIN_FEATURE_RUNTIME_MINUTES = 65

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


def normalize_title(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode("ascii")
    text = text.lower()
    text = re.sub(r"\s*&\s*", " and ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    return text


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

    cast, director = _extract_credits(content.get("credits") or [])

    ext = content.get("externalIds") or {}
    imdb_id = ext.get("imdbId")
    if not imdb_id or not str(imdb_id).startswith("tt"):
        if imdb_resolver:
            imdb_id = imdb_resolver(title, year, cast, director)
        if not imdb_id or not str(imdb_id).startswith("tt"):
            return None

    scoring = content.get("scoring") or {}
    genres = [g.get("translation") for g in (content.get("genres") or []) if g.get("translation")]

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
    """Combines OTTplay, JustWatch India GraphQL, Cinemeta, and optional TMDB."""

    def __init__(
        self,
        http: PoliteSession,
        settings: dict[str, Any],
        overrides: dict[str, Any],
        tmdb_api_key: Optional[str] = None,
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

    def _jw_post(self, query: str, variables: dict[str, Any]) -> Optional[dict[str, Any]]:
        data = self.http.post_json(
            JUSTWATCH_URL,
            {"query": query, "variables": variables},
            min_delay=0.3,
        )
        if not data or "errors" in data:
            if data and "errors" in data:
                log.debug("JustWatch GraphQL error: %s", data["errors"][:1])
            return None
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
            data = self.http.get_json(url, min_delay=0.3, retries=2, timeout=10)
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
                if cand_title == norm_target:
                    score += 10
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

        # 2. Fallback to Cinemeta search (exact title + year match)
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
                if cand_title != norm_target:
                    continue
                rel = str(meta.get("releaseInfo") or "")
                m_yr = re.search(r"(19|20)\d{2}", rel)
                cand_year = int(m_yr.group(0)) if m_yr else 0
                if year and cand_year and abs(cand_year - year) <= 1:
                    score = 18 if cand_year == year else 14
                    if score > best_score:
                        best_score = score
                        best_id = iid

        resolved = best_id if best_score >= 16 else None
        self._imdb_resolve_cache[cache_key] = resolved
        if resolved:
            log.info("Resolved missing IMDb ID: %s (%s) -> %s", title, year, resolved)
        return resolved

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
        return True

    def enrich_netflix_audio(
        self,
        pool: dict[str, MovieCandidate],
        cached_audio_hints: Optional[dict[str, dict[str, Any]]] = None,
    ) -> None:
        """Populate missing Netflix India audio tracks & original languages."""
        hints = cached_audio_hints or {}
        restored = 0
        to_probe: list[MovieCandidate] = []

        for cand in pool.values():
            if not cand.netflix_id:
                continue
            hint = hints.get(cand.imdb_id)
            if hint and hint.get("audio_languages"):
                cand.audio_languages = sorted(set(cand.audio_languages) | set(hint["audio_languages"]))
                if hint.get("kannada_audio_confirmed") and not cand.kannada_audio_confirmed:
                    cand.kannada_audio_confirmed = True
                    cand.kannada_audio_source = hint.get("kannada_audio_source") or "Netflix India audio"
                if hint.get("original_language") and (
                    not cand.original_language
                    or (hint.get("original_language_authoritative") and not cand.original_language_authoritative)
                ):
                    cand.original_language = hint["original_language"]
                    cand.original_language_authoritative = bool(hint.get("original_language_authoritative", True))
                restored += 1
                continue

            if not cand.kannada_audio_confirmed or not cand.original_language_authoritative:
                to_probe.append(cand)

        # Prioritize newest years first (2026 -> 2025 -> 2024 -> older), then trending & popularity
        to_probe.sort(
            key=lambda c: (
                int(c.year or 0),
                1 if c.is_recent_ott else 0,
                -(c.trending_rank if c.trending_rank is not None else 9999),
                int(c.imdb_votes or 0),
            ),
            reverse=True,
        )
        max_probes = int(self.settings["discovery"].get("max_netflix_probes_per_run", 90))
        probed = 0
        confirmed_kn = 0
        confirmed_lang = 0

        for cand in to_probe[:max_probes]:
            probed += 1
            if self.probe_netflix_audio(cand):
                if cand.kannada_audio_confirmed:
                    confirmed_kn += 1
                if cand.original_language_authoritative:
                    confirmed_lang += 1

        if probed or restored:
            log.info(
                "Netflix audio enrichment: probed %d pages (orig_lang=%d, kannada_dub=%d), restored %d from cache",
                probed,
                confirmed_lang,
                confirmed_kn,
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
            if cand_title == norm_target or cand_orig_title == norm_target:
                score += 10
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
        for c in (existing_pool or {}).values():
            existing_by_title.setdefault(normalize_title(c.title), []).append(c)
        matched_in_pool = 0

        for url, tag in OTTPLAY_PAGES:
            consecutive_misses = 0  # Reset circuit breaker per OTTplay page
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

                # Fast path: enrich an already-discovered JustWatch candidate (year-checked!)
                clean_name = re.sub(r"\s*\((?:Tamil|Telugu|Kannada|Malayalam|Hindi)\)\s*$", "", name, flags=re.I)
                nt = normalize_title(clean_name)
                existing_match: Optional[MovieCandidate] = None
                for cand in existing_by_title.get(nt, []):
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

                if consecutive_misses >= 5:
                    continue

                # OTTplay often labels dubbed foreign/south titles with the page's language;
                # keep OTTplay's language hint non-authoritative so JustWatch script/Netflix/Gemini win.
                resolved = self.resolve_on_justwatch(
                    title=clean_name,
                    year=year,
                    forced_orig_lang=prim_lang,
                    forced_orig_authoritative=False,
                    ottplay_kannada_audio=is_kannada_audio_page,
                    source_tag=tag,
                )
                if not resolved:
                    consecutive_misses += 1
                    continue
                consecutive_misses = 0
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
        """Pull Indian OTT movies per year in decreasing recency order (2026 -> 2025 -> 2024)."""
        found: dict[str, MovieCandidate] = {}
        page_size = int(self.settings["discovery"].get("justwatch_page_size", 40))
        max_pages = int(self.settings["discovery"].get("justwatch_recent_pages", 4))

        # Per-year passes in decreasing order (e.g. 2026 -> 2025 -> 2024) with deep enough
        # pagination (up to 7 pages = 280 titles/year) so regional Kannada/Malayalam/Telugu OTT
        # drops aren't pushed past the cutoff by all-India Hindi/Tamil titles.
        recent_years = list(range(self.current_year, self.recent_cutoff_year - 1, -1))
        year_plans: list[tuple[int, str, str, int, int]] = []
        for idx, yr in enumerate(recent_years):
            if idx == 0:
                # Current year (e.g. 2026): deepest Trending + Popular coverage
                year_plans.append((yr, "TRENDING", f"justwatch_trending_{yr}", max_pages, 0))
                year_plans.append((yr, "POPULAR", f"justwatch_popular_{yr}", max_pages, 10))
            elif idx == 1:
                # Previous year (e.g. 2025): deep Popular + Trending coverage
                year_plans.append((yr, "POPULAR", f"justwatch_popular_{yr}", max(5, max_pages), 25))
                year_plans.append((yr, "TRENDING", f"justwatch_trending_{yr}", 2, 20))
            else:
                # Older recent year (e.g. 2024): deep Popular coverage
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
                for edge in pt.get("edges") or []:
                    rank_counter += 1
                    cand = _node_to_candidate(
                        edge.get("node") or {},
                        source_tag=tag,
                        allowed_langs=self.allowed_langs,
                        recent_cutoff_year=self.recent_cutoff_year,
                        imdb_resolver=self.resolve_missing_imdb_id,
                        trending_rank=rank_counter + rank_offset,
                    )
                    if not cand:
                        continue
                    cand.is_recent_ott = cand.year >= self.recent_cutoff_year
                    if cand.imdb_id in found:
                        merge_candidate(found[cand.imdb_id], cand)
                    else:
                        found[cand.imdb_id] = cand
                pi = pt.get("pageInfo") or {}
                if not pi.get("hasNextPage") or not pi.get("endCursor"):
                    break
                cursor = pi["endCursor"]

        # Brand-new OTT drops via newTitles (catches newly added streaming releases immediately)
        cursor = None
        for _ in range(max(2, max_pages - 1)):
            data = self._jw_post(
                JUSTWATCH_NEW_QUERY,
                {"country": "IN", "language": "en", "first": page_size, "after": cursor},
            )
            if not data:
                break
            nt = data.get("newTitles") or {}
            for edge in nt.get("edges") or []:
                cand = _node_to_candidate(
                    edge.get("node") or {},
                    source_tag="justwatch_new_ott",
                    allowed_langs=self.allowed_langs,
                    recent_cutoff_year=self.recent_cutoff_year,
                    imdb_resolver=self.resolve_missing_imdb_id,
                )
                if not cand:
                    continue
                cand.is_recent_ott = cand.year >= self.recent_cutoff_year
                if cand.imdb_id in found:
                    merge_candidate(found[cand.imdb_id], cand)
                else:
                    found[cand.imdb_id] = cand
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
        max_pages = int(self.settings["discovery"].get("justwatch_classic_pages", 4))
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
        """Verify curated evergreen seeds live against JustWatch India OTT + audio tracks."""
        found: dict[str, MovieCandidate] = {}
        existing_by_title: dict[str, list[MovieCandidate]] = {}
        for cand in (existing_pool or {}).values():
            existing_by_title.setdefault(normalize_title(cand.title), []).append(cand)

        max_searches = int(self.settings["discovery"].get("max_seed_searches_per_run", 25))
        searches_done = 0
        consecutive_failures = 0
        matched_in_pool = 0
        skipped = 0

        # Support both year-aware (norm_title, year) tuples and legacy bare norm_title strings
        skip_set = skip_normalized_titles or set()

        for seed in seeds:
            title = (seed.get("title") or "").strip()
            year = int(seed["year"]) if seed.get("year") else None
            lang = normalize_lang(seed.get("original_language"))
            if not title:
                continue
            nt = normalize_title(title)

            # Fast path 1: already matched in JustWatch bulk popularTitles/newTitles (year-aware!)
            existing_cand: Optional[MovieCandidate] = None
            for cand in existing_by_title.get(nt, []):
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

            # Guard against JustWatch search throttling on cloud runner IPs
            if searches_done >= max_searches or consecutive_failures >= 4:
                continue

            searches_done += 1
            resolved = self.resolve_on_justwatch(
                title=title,
                year=year,
                forced_orig_lang=lang,
                source_tag="evergreen_seed",
            )
            if not resolved:
                consecutive_failures += 1
                if consecutive_failures == 4:
                    log.warning(
                        "JustWatch search appears rate-limited after 4 consecutive misses; "
                        "skipping remaining seed searches this run"
                    )
                continue

            consecutive_failures = 0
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
        """Fill in original_language (if TMDB key present) and crisp poster/metadata via Cinemeta."""
        if self.tmdb_api_key and candidate.tmdb_id and (
            not candidate.original_language or not candidate.original_language_authoritative
        ):
            tmdb = self.http.get_json(
                f"https://api.themoviedb.org/3/movie/{candidate.tmdb_id}",
                params={"api_key": self.tmdb_api_key},
                min_delay=0.15,
            )
            if tmdb:
                orig = normalize_lang(tmdb.get("original_language"))
                if orig:
                    candidate.original_language = orig
                    candidate.original_language_authoritative = True
                elif tmdb.get("original_language"):
                    candidate.original_language = str(tmdb["original_language"]).lower()
                    candidate.original_language_authoritative = True
                if not candidate.poster and tmdb.get("poster_path"):
                    candidate.poster = f"https://image.tmdb.org/t/p/w500{tmdb['poster_path']}"

        # Always enrich sparse posters/genres/descriptions/language/credits via free Cinemeta
        needs_cm = (
            not candidate.poster
            or not candidate.genres
            or not candidate.description
            or not candidate.original_language
            or not candidate.cast
            or not candidate.release_date
            or candidate.release_date.endswith("-01-01")
        )
        if needs_cm:
            cm = self.http.get_json(
                CINEMETA_URL.format(imdb_id=candidate.imdb_id),
                min_delay=0.1,
                retries=2,
            )
            meta = (cm or {}).get("meta") or {}
            if meta:
                if not candidate.poster and meta.get("poster"):
                    candidate.poster = meta["poster"]
                if not candidate.background and meta.get("background"):
                    candidate.background = meta["background"]
                if not candidate.description and meta.get("description"):
                    candidate.description = meta["description"]
                if not candidate.genres and meta.get("genres"):
                    candidate.genres = list(meta["genres"])
                if not candidate.runtime and meta.get("runtime"):
                    candidate.runtime = str(meta["runtime"])
                if not candidate.cast and meta.get("cast"):
                    candidate.cast = list(meta["cast"])[:6]
                if not candidate.director and meta.get("director"):
                    dirs = meta["director"]
                    if isinstance(dirs, list) and dirs:
                        candidate.director = str(dirs[0])
                    elif isinstance(dirs, str):
                        candidate.director = dirs
                if (not candidate.release_date or candidate.release_date.endswith("-01-01")) and meta.get("released"):
                    rel_iso = str(meta["released"])[:10]
                    if re.match(r"^\d{4}-\d{2}-\d{2}$", rel_iso):
                        candidate.release_date = rel_iso
                if not candidate.original_language and meta.get("language"):
                    # Cinemeta lists primary original language first (e.g. "Tamil, Hindi, Telugu")
                    first_lang_token = str(meta["language"]).split(",")[0].strip()
                    cm_lang = normalize_lang(first_lang_token)
                    if cm_lang:
                        candidate.original_language = cm_lang
                if candidate.imdb_rating is None and meta.get("imdbRating"):
                    try:
                        candidate.imdb_rating = float(meta["imdbRating"])
                    except ValueError:
                        pass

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

        # 1. JustWatch recent first (Trending/Popular/New + rescues missing IMDb IDs like Scene)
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

        # 4. Probe Netflix India title pages so Netflix Tamil/Malayalam Kannada dubs are verified!
        self.enrich_netflix_audio(pool, cached_audio_hints=cached_audio_hints)

        # 5. Pre-filter by audio eligibility (preserving unknown original_language for Gemini check)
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
