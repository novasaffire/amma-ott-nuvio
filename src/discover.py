"""OTT & Kannada-audio movie discovery engine (OTTplay + JustWatch + Cinemeta + optional TMDB)."""

from __future__ import annotations

import datetime
import json
import logging
import os
import re
import unicodedata
from typing import Any, Optional

from .http_utils import PoliteSession
from .models import MovieCandidate, normalize_lang

log = logging.getLogger(__name__)

JUSTWATCH_URL = "https://apis.justwatch.com/graphql"
CINEMETA_URL = "https://v3-cinemeta.strem.io/meta/movie/{imdb_id}.json"
OTTPLAY_PAGES = [
    ("https://www.ottplay.com/movies/kannada", "ottplay_kannada_audio"),
    ("https://www.ottplay.com/movies/telugu", "ottplay_telugu"),
    ("https://www.ottplay.com/movies/hindi", "ottplay_hindi"),
]

OTT_MONETIZATION_TYPES = {"FLATRATE", "FREE", "ADS"}

# Indian OTT platforms prioritized for clean display
IGNORED_PACKAGES = {"Plex", "MUBI"}  # Keep mainstream OTTs when others exist, fallback if only one

JUSTWATCH_POPULAR_QUERY = """
query GetPopularIndianOTT(
  $country: Country!,
  $language: Language!,
  $first: Int!,
  $after: String,
  $sortBy: PopularTitlesSorting!,
  $minYear: Int!,
  $maxYear: Int!
) {
  popularTitles(
    country: $country
    first: $first
    after: $after
    sortBy: $sortBy
    filter: {
      objectTypes: [MOVIE]
      monetizationTypes: [FLATRATE, FREE, ADS]
      productionCountries: ["IN"]
      releaseYear: { min: $minYear, max: $maxYear }
    }
  ) {
    pageInfo { hasNextPage endCursor }
    edges {
      node {
        id
        content(country: $country, language: $language) {
          title
          originalTitle
          originalReleaseYear
          originalReleaseDate
          shortDescription
          runtime
          ageCertification
          posterUrl
          externalIds { imdbId tmdbId }
          scoring { imdbScore imdbVotes tmdbScore }
          genres { translation(language: $language) }
        }
        offers(country: $country, platform: WEB) {
          monetizationType
          audioLanguages
          package { clearName shortName }
        }
      }
    }
  }
}
"""

JUSTWATCH_NEW_QUERY = """
query GetNewIndianOTT($country: Country!, $language: Language!, $first: Int!, $after: String) {
  newTitles(
    country: $country
    first: $first
    after: $after
    filter: {
      objectTypes: [MOVIE]
      monetizationTypes: [FLATRATE, FREE, ADS]
      productionCountries: ["IN"]
    }
  ) {
    pageInfo { hasNextPage endCursor }
    edges {
      node {
        id
        content(country: $country, language: $language) {
          title
          originalTitle
          originalReleaseYear
          originalReleaseDate
          shortDescription
          runtime
          ageCertification
          posterUrl
          externalIds { imdbId tmdbId }
          scoring { imdbScore imdbVotes tmdbScore }
          genres { translation(language: $language) }
        }
        offers(country: $country, platform: WEB) {
          monetizationType
          audioLanguages
          package { clearName shortName }
        }
      }
    }
  }
}
"""

JUSTWATCH_SEARCH_QUERY = """
query SearchIndianMovie($country: Country!, $language: Language!, $searchQuery: String!) {
  popularTitles(
    country: $country
    first: 8
    filter: {
      objectTypes: [MOVIE]
      searchQuery: $searchQuery
    }
  ) {
    edges {
      node {
        id
        content(country: $country, language: $language) {
          title
          originalTitle
          originalReleaseYear
          originalReleaseDate
          shortDescription
          runtime
          ageCertification
          posterUrl
          externalIds { imdbId tmdbId }
          scoring { imdbScore imdbVotes tmdbScore }
          genres { translation(language: $language) }
        }
        offers(country: $country, platform: WEB) {
          monetizationType
          audioLanguages
          package { clearName shortName }
        }
      }
    }
  }
}
"""


def normalize_title(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode("ascii")
    text = text.lower()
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


def _extract_ott_info(offers: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """Return (ott_providers, audio_languages) for live India OTT offers (FLATRATE/FREE/ADS)."""
    providers: set[str] = set()
    audios: set[str] = set()
    for offer in offers or []:
        if offer.get("monetizationType") not in OTT_MONETIZATION_TYPES:
            continue
        pkg = (offer.get("package") or {}).get("clearName")
        if pkg:
            clean_pkg = normalize_provider_name(pkg)
            if clean_pkg:
                providers.add(clean_pkg)
        for lang in offer.get("audioLanguages") or []:
            code = normalize_lang(lang)
            if code:
                audios.add(code)
            elif isinstance(lang, str) and len(lang) == 2:
                audios.add(lang.lower())
    return sorted(providers), sorted(audios)


def _infer_original_language(
    audios: list[str],
    allowed: set[str],
) -> Optional[str]:
    """Conservative inference when only one Indian language audio track exists."""
    indian = [a for a in audios if a in allowed]
    if len(indian) == 1:
        return indian[0]
    # If non-Indian Indian language (e.g., gu, pa, bn, mr) is sole track, return it so we reject it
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
    ottplay_kannada_audio: bool = False,
) -> Optional[MovieCandidate]:
    content = node.get("content") or {}
    ext = content.get("externalIds") or {}
    imdb_id = ext.get("imdbId")
    if not imdb_id or not str(imdb_id).startswith("tt"):
        return None

    offers = node.get("offers") or []
    providers, audios = _extract_ott_info(offers)
    if not providers:
        return None  # Not currently streaming on OTT in India

    year = int(content.get("originalReleaseYear") or 0)
    if year < 1990:
        return None

    scoring = content.get("scoring") or {}
    genres = [g.get("translation") for g in (content.get("genres") or []) if g.get("translation")]
    orig_lang = forced_orig_lang or _infer_original_language(audios, allowed_langs)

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

    runtime_min = content.get("runtime")
    runtime_str = f"{runtime_min} min" if runtime_min else ""

    rel_date = content.get("originalReleaseDate") or (f"{year}-01-01" if year else "")
    is_recent = year >= recent_cutoff_year

    return MovieCandidate(
        imdb_id=str(imdb_id),
        title=str(content.get("title") or "").strip(),
        year=year,
        original_language=orig_lang,
        original_language_authoritative=bool(forced_orig_lang),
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
        months = int(settings["discovery"].get("recent_window_months", 18))
        cutoff_dt = now - datetime.timedelta(days=months * 30)
        self.recent_cutoff_year = cutoff_dt.year
        self.current_year = now.year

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

    def resolve_on_justwatch(
        self,
        title: str,
        year: Optional[int] = None,
        forced_orig_lang: Optional[str] = None,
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
            ext = content.get("externalIds") or {}
            if not ext.get("imdbId"):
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

            providers, _ = _extract_ott_info(node.get("offers") or [])
            if providers:
                score += 4
            elif not allow_non_ott_fallback:
                continue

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
            ottplay_kannada_audio=ottplay_kannada_audio,
        )

    def fetch_ottplay_candidates(self) -> list[MovieCandidate]:
        """Scrape OTTplay's __NEXT_DATA__ JSON for Kannada-audio, Telugu, and Hindi OTT drops."""
        found: dict[str, MovieCandidate] = {}
        for url, tag in OTTPLAY_PAGES:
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

                resolved = self.resolve_on_justwatch(
                    title=name,
                    year=year,
                    forced_orig_lang=prim_lang,
                    ottplay_kannada_audio=is_kannada_audio_page,
                    source_tag=tag,
                )
                if not resolved:
                    continue
                if ottplay_providers:
                    resolved.ott_providers = sorted(set(resolved.ott_providers) | set(ottplay_providers))
                if is_kannada_audio_page:
                    resolved.kannada_audio_confirmed = True
                    if not resolved.kannada_audio_source:
                        resolved.kannada_audio_source = "OTTplay Kannada catalog"
                    if "kn" not in resolved.audio_languages:
                        resolved.audio_languages = sorted(set(resolved.audio_languages) | {"kn"})
                resolved.is_recent_ott = True

                if resolved.imdb_id in found:
                    merge_candidate(found[resolved.imdb_id], resolved)
                else:
                    found[resolved.imdb_id] = resolved

        log.info("OTTplay resolved %d verified Indian OTT movies", len(found))
        return list(found.values())

    def fetch_justwatch_recent(self) -> list[MovieCandidate]:
        """Pull newest & trending Indian OTT movies from JustWatch India."""
        found: dict[str, MovieCandidate] = {}
        page_size = int(self.settings["discovery"].get("justwatch_page_size", 40))
        max_pages = int(self.settings["discovery"].get("justwatch_recent_pages", 3))

        # 1. Brand-new OTT drops via newTitles
        cursor = None
        for _ in range(max_pages):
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

        # 2. Trending & Popular recent Indian OTT movies (catches top-rated recent hits, not just weekly drops)
        for sort_mode, tag, pages in (
            ("TRENDING", "justwatch_trending_recent", max_pages),
            ("POPULAR", "justwatch_popular_recent", max(2, max_pages - 1)),
        ):
            cursor = None
            for _ in range(pages):
                data = self._jw_post(
                    JUSTWATCH_POPULAR_QUERY,
                    {
                        "country": "IN",
                        "language": "en",
                        "first": page_size,
                        "after": cursor,
                        "sortBy": sort_mode,
                        "minYear": self.recent_cutoff_year,
                        "maxYear": self.current_year,
                    },
                )
                if not data:
                    break
                pt = data.get("popularTitles") or {}
                for edge in pt.get("edges") or []:
                    cand = _node_to_candidate(
                        edge.get("node") or {},
                        source_tag=tag,
                        allowed_langs=self.allowed_langs,
                        recent_cutoff_year=self.recent_cutoff_year,
                    )
                    if not cand:
                        continue
                    cand.is_recent_ott = True
                    if cand.imdb_id in found:
                        merge_candidate(found[cand.imdb_id], cand)
                    else:
                        found[cand.imdb_id] = cand
                pi = pt.get("pageInfo") or {}
                if not pi.get("hasNextPage") or not pi.get("endCursor"):
                    break
                cursor = pi["endCursor"]

        log.info("JustWatch recent OTT fetched %d candidates", len(found))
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
        skip_normalized_titles: Optional[set[str]] = None,
        existing_pool: Optional[dict[str, MovieCandidate]] = None,
    ) -> list[MovieCandidate]:
        """Verify curated evergreen seeds live against JustWatch India OTT + audio tracks."""
        found: dict[str, MovieCandidate] = {}
        existing_by_title: dict[str, MovieCandidate] = {}
        for cand in (existing_pool or {}).values():
            existing_by_title[normalize_title(cand.title)] = cand

        max_searches = int(self.settings["discovery"].get("max_seed_searches_per_run", 20))
        searches_done = 0
        consecutive_failures = 0
        matched_in_pool = 0
        skipped = 0

        for seed in seeds:
            title = (seed.get("title") or "").strip()
            year = seed.get("year")
            lang = normalize_lang(seed.get("original_language"))
            if not title:
                continue
            nt = normalize_title(title)

            # Fast path 1: already matched in JustWatch bulk popularTitles/newTitles!
            if nt in existing_by_title:
                existing_cand = existing_by_title[nt]
                existing_cand.is_evergreen_seed = True
                if lang:
                    existing_cand.original_language = lang
                    existing_cand.original_language_authoritative = True
                if "evergreen_seed" not in existing_cand.discovery_sources:
                    existing_cand.discovery_sources.append("evergreen_seed")
                matched_in_pool += 1
                continue

            # Fast path 2: already cached from a previous run
            if skip_normalized_titles and nt in skip_normalized_titles:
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

        # Always enrich sparse posters/genres/descriptions via free Cinemeta
        if not candidate.poster or not candidate.genres or not candidate.description:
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
        cached_seed_titles: Optional[set[str]] = None,
    ) -> dict[str, MovieCandidate]:
        """Run full multi-source discovery and return deduplicated IMDb-keyed candidates."""
        pool: dict[str, MovieCandidate] = {}

        def _add(items: list[MovieCandidate]) -> None:
            for item in items:
                if item.imdb_id in pool:
                    merge_candidate(pool[item.imdb_id], item)
                else:
                    pool[item.imdb_id] = item

        _add(self.fetch_ottplay_candidates())
        _add(self.fetch_justwatch_recent())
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

        # Pre-filter by audio eligibility (preserving unknown original_language for Gemini check)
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
