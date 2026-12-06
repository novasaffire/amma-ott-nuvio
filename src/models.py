"""Shared data structures and validation models."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Optional


LANGUAGE_NAMES = {
    "kn": "Kannada",
    "te": "Telugu",
    "hi": "Hindi",
    "ml": "Malayalam",
    "ta": "Tamil",
}

LANGUAGE_NAME_TO_CODE = {
    "kannada": "kn",
    "telugu": "te",
    "hindi": "hi",
    "malayalam": "ml",
    "tamil": "ta",
    "kn": "kn",
    "te": "te",
    "hi": "hi",
    "ml": "ml",
    "ta": "ta",
}

# Extended language map used to cleanly identify & filter out non-target languages early
EXTENDED_LANGUAGE_TO_CODE = {
    **LANGUAGE_NAME_TO_CODE,
    "marathi": "mr",
    "mr": "mr",
    "punjabi": "pa",
    "panjabi": "pa",
    "pa": "pa",
    "bengali": "bn",
    "bangla": "bn",
    "bn": "bn",
    "gujarati": "gu",
    "gu": "gu",
    "odia": "or",
    "oriya": "or",
    "or": "or",
    "assamese": "as",
    "as": "as",
    "bhojpuri": "bho",
    "bho": "bho",
    "tulu": "tcy",
    "tcy": "tcy",
    "konkani": "kok",
    "kok": "kok",
    "urdu": "ur",
    "ur": "ur",
    "rajasthani": "raj",
    "haryanvi": "bgc",
    "english": "en",
    "en": "en",
    "korean": "ko",
    "ko": "ko",
    "japanese": "ja",
    "ja": "ja",
    "french": "fr",
    "fr": "fr",
    "spanish": "es",
    "es": "es",
    "german": "de",
    "de": "de",
    "italian": "it",
    "it": "it",
    "chinese": "zh",
    "mandarin": "zh",
    "cantonese": "zh",
    "zh": "zh",
    "turkish": "tr",
    "tr": "tr",
    "thai": "th",
    "th": "th",
    "dutch": "nl",
    "nl": "nl",
    "polish": "pl",
    "pl": "pl",
    "portuguese": "pt",
    "pt": "pt",
    "russian": "ru",
    "ru": "ru",
    "arabic": "ar",
    "ar": "ar",
    "persian": "fa",
    "fa": "fa",
}

GENRE_FILTER_BY_LANG = {
    "kn": "Kannada",
    "te": "Telugu",
    "hi": "Hindi",
    "ml": "Malayalam-Dub",
    "ta": "Tamil-Dub",
}


def normalize_lang(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    return LANGUAGE_NAME_TO_CODE.get(value.strip().lower())


def normalize_any_lang(value: Optional[str]) -> Optional[str]:
    """Normalize target AND non-target language names/codes so foreign/non-target titles filter cleanly."""
    if not value:
        return None
    clean = value.strip().lower()
    if clean in EXTENDED_LANGUAGE_TO_CODE:
        return EXTENDED_LANGUAGE_TO_CODE[clean]
    if len(clean) == 2 and clean.isalpha():
        return clean
    return None


@dataclass
class RedditThread:
    id: str
    subreddit: str
    title: str
    score: int
    num_comments: int
    created_utc: int
    permalink: str
    selftext: str = ""
    top_comments: list[dict[str, Any]] = field(default_factory=list)
    source: str = "pullpush"
    is_official_megathread: bool = False
    flair: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MovieCandidate:
    imdb_id: str
    title: str
    year: int
    original_language: Optional[str] = None  # kn, te, hi, ml, ta
    original_language_authoritative: bool = False
    audio_languages: list[str] = field(default_factory=list)
    kannada_audio_confirmed: bool = False
    kannada_audio_source: str = ""
    ott_providers: list[str] = field(default_factory=list)
    release_date: str = ""
    poster: str = ""
    background: str = ""
    description: str = ""
    genres: list[str] = field(default_factory=list)
    runtime: str = ""
    age_certification: str = ""
    imdb_rating: Optional[float] = None
    imdb_votes: Optional[int] = None
    tmdb_id: Optional[str] = None
    discovery_sources: list[str] = field(default_factory=list)
    is_recent_ott: bool = False
    is_evergreen_seed: bool = False
    cast: list[str] = field(default_factory=list)
    director: str = ""
    netflix_id: Optional[str] = None
    trending_rank: Optional[int] = None
    reddit_buzz_posts: int = 0
    reddit_buzz_comments: int = 0
    has_official_megathread: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MovieCandidate":
        valid_keys = cls.__dataclass_fields__.keys()
        return cls(**{k: v for k, v in (data or {}).items() if k in valid_keys})


@dataclass
class MomScore:
    approved: bool
    reddit_score: float              # 1.0 - 10.0 audience consensus on Reddit
    entertainment_score: float       # 1.0 - 10.0 how fun/engaging/watchable
    mom_fit_score: float             # 1.0 - 10.0 fit for Mom's exact preferences
    original_language: str           # kn, te, hi, ml, ta, or other
    has_heavy_gore_or_extreme_violence: bool
    has_explicit_or_vulgar_content: bool
    is_slow_depressing_arthouse: bool
    is_mindless_action_only: bool
    mood_buckets: list[str]          # subset of: family_comedy, thrillers_mysteries, fun_action_horror
    tags: list[str]                  # e.g., ["Feel-Good", "Family Watch", "Great Twists"]
    reddit_verdict: str              # Crisp 1-2 sentence summary of Reddit consensus
    reject_reason: str = ""          # Non-empty if rejected
    confidence: str = "medium"       # high, medium, low
    scored_with: str = "gemini"      # gemini, gemini-search, heuristic
    scored_at: str = ""
    evidence_threads: int = 0
    evidence_comments: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
