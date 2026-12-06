"""Reddit review collector targeting each movie's single official main review megathread.

Architecture:
1. Maintains a persisted 2024-present official review megathread index across all primary Indian
   cinema subreddits (r/ChitraLoka, r/tollywood, r/MalayalamMovies, r/kollywood, r/bollywood,
   r/IndianOTTbestof) with fast incremental updates and paginated historical backfill.
2. Recognizes every subreddit's exact official thread conventions (including r/MalayalamMovies
   'Couch Premiere Discussion' OTT threads, r/tollywood 'SPOILERS MUST BE TAGGED' threads,
   r/kollywood 'Review/Discussion Megathread', r/bollywood 'Reviews and Discussions', and
   r/ChitraLoka '|| REVIEW ||' / '[Megathread]' / OTT review threads).
3. Handles Indian transliteration spelling variants, acronyms (A.R.M -> ARM), Roman/Arabic
   sequel numerals (Vaazha II <-> Vaazha 2), franchise subtitles (Dacoit: A Love Story -> Dacoit),
   and emoticon/short titles (Hi :), Scene, With Love) without false collisions.
4. Bounds ad-hoc Arctic Shift & PullPush searches to tight release-date windows so queries stay
   fast, avoid Arctic Shift 422 timeouts, and skip PullPush stale-score pre-release promos.
"""

from __future__ import annotations

import datetime
import difflib
import json
import logging
import math
import re
import unicodedata
from pathlib import Path
from typing import Any, Optional

from .http_utils import PoliteSession
from .models import MovieCandidate, RedditThread

log = logging.getLogger(__name__)

DEFAULT_MEGATHREAD_CACHE_PATH = Path(__file__).resolve().parent.parent / "data" / "megathread_cache.json"
MEGATHREAD_KEEP_FIELDS = (
    "id", "subreddit", "title", "score", "num_comments",
    "created_utc", "permalink", "link_flair_text", "author", "selftext",
)
MAX_CACHED_THREADS_PER_SUB = 750

ARCTIC_POSTS_URL = "https://arctic-shift.photon-reddit.com/api/posts/search"
ARCTIC_POSTS_IDS_URL = "https://arctic-shift.photon-reddit.com/api/posts/ids"
ARCTIC_COMMENTS_TREE_URL = "https://arctic-shift.photon-reddit.com/api/comments/tree"
ARCTIC_COMMENTS_URL = "https://arctic-shift.photon-reddit.com/api/comments/search"
PULLPUSH_POSTS_URL = "https://api.pullpush.io/reddit/search/submission/"
PULLPUSH_COMMENTS_URL = "https://api.pullpush.io/reddit/search/comment/"

# Indexed Arctic Shift preload queries (ONLY clean alphanumeric `title` or B-tree `author` params;
# avoid `/` or `&` punctuation or unindexed `link_flair_text` which trigger Arctic Shift 422 timeouts).
# Each tuple is (subreddit, extra_params, default_months_back).
OFFICIAL_MEGATHREAD_PRELOAD_SPECS: list[tuple[str, dict[str, Any], int]] = [
    ("kollywood", {"title": "megathread"}, 36),
    ("tollywood", {"author": "saketpalle"}, 0),
    ("tollywood", {"title": "SPOILERS MUST BE TAGGED"}, 36),
    ("MalayalamMovies", {"author": "6mm_mod"}, 0),
    ("MalayalamMovies", {"title": "Reviews and Ratings"}, 36),
    ("MalayalamMovies", {"title": "Now streaming on"}, 24),
    ("bollywood", {"title": "Reviews and Discussions"}, 36),
    ("ChitraLoka", {"title": "megathread"}, 36),
    ("ChitraLoka", {"title": "review"}, 24),
    ("IndianOTTbestof", {"title": "review"}, 18),
]

REVIEW_SIGNAL_WORDS = {
    "review", "reviews", "megathread", "discussion", "ott", "watched", "watching",
    "thoughts", "opinion", "worth", "recommend", "recommendation", "underrated",
    "entertaining", "family", "hilarious", "masterpiece", "boring", "disappointing",
    "verdict", "spoilers", "spoiler", "thread", "ratings", "streaming",
}

NOISE_SIGNAL_WORDS = {
    "box office", "collection", "collections", "crore", "cr worldwide", "trailer",
    "teaser", "first look", "poster", "shoot", "shooting", "shoot wrapped", "rumor",
    "rumour", "announced", "announcement", "budget", "day 1", "pre-sales", "booking",
    "bookings", "ticket", "song promo", "glimpse", "first single", "video song",
    "lyrical", "audio launch", "preponed", "postponed", "countdown", "days to go",
    "re-release", "rerelease", "confirms", "to play as", "interview", "interviews",
    "title announcement", "fan show", "early buzz", "anticipating", "looking forward",
    "look forward", "theme", "ost", "jukebox", "bgm", "thanks card", "gratitude",
    "auditions",
}

HARD_PROMO_PATTERNS = (
    "announcement megathread",
    "teaser megathread",
    "trailer megathread",
    "booking megathread",
    "event megathread",
    "trailer",
    "teaser",
    "first look",
    "first single",
    "official poster",
    "title announcement",
    "shoot wrapped",
    "video song",
    "lyrical",
    "song promo",
    "glimpse",
    "preponed to",
    "postponed to",
    "days to go",
    "marks 1 year",
    "years of ",
    "will re-release",
    "re-release",
    "rerelease",
    "anticipating ",
    "early buzz and theories",
    "joins the elite",
    "cr worldwide",
    "crore club",
    "imdb image for",
    "begins with heartful",
    "interval bang theme",
    " album",
    "soundtrack",
    "rumoured",
    "rumored",
    "defeated by",
    "auditions have not",
    "fake audition",
)

BAD_FLAIR_KEYWORDS = (
    "shitpost",
    "meme",
    "memelu",
    "humor",
    "humour",
    "music",
    "trailer",
    "teaser",
    "poster",
    "box office",
    "rumor",
    "rumour",
    "announcement",
    "casting",
    "celebrity",
    "gossip",
    "ask",
    "promo",
    "obituary",
)

OFFICIAL_FLAIR_PATTERNS = (
    "review/discussion megathread",
    "review megathread",
    "official discussion",
    "megathreads - review",
    "official review",
    "couch premiere discussion",
    "non-malayalam discussion",
    "ott discussion",
)

OFFICIAL_TITLE_PATTERNS = (
    "review megathread",
    "review/discussion thread",
    "review & discussion",
    "reviews & discussions",
    "reviews and discussions",
    "reviews & discussion",
    "review and discussion",
    "reviews and ratings",
    "reviews & ratings",
    "official discussion",
    "official review",
    "reviews thread",
    "review thread",
    "|| review ||",
    "- megathread",
    "| megathread",
    "[megathread]",
    "discussion megathread",
    "ott megathread",
    "ott discussion megathread",
    "megathread (no spoilers)",
    "review mwga thread",
    "spoilers must be tagged",
)

# Short or ambiguous titles/phrases that require strict movie/review/cast/official context
COMMON_SHORT_WORDS = {
    "2018", "96", "29", "418", "dia", "pk", "arm", "rrr", "queen", "doctor", "dada", "bala",
    "good night", "dragon", "blink", "lucia", "jersey", "animal", "jailer", "vikram", "manam",
    "scene", "anna", "aura", "cult", "vibe", "spark", "retro", "hero", "king", "love", "game",
    "family", "home", "life", "dream", "light", "summer holidays", "baby girl", "immortal",
    "blue", "dc", "toxic", "train", "original", "orijinal", "paradise", "the paradise",
    "mirzapur", "fighter", "bail", "deewana", "agadha", "balti", "i m game", "im game",
    "with love", "leader", "youth", "blast", "jockey", "video", "hi", "om", "dacoit",
    "haq", "maa", "alpha", "raid", "war", "kill", "crew", "savi", "deva", "vadh",
    "jumper", "shera", "dose", "sigma", "drones", "uyir", "haiku", "aasha", "bhogi",
    "city lights", "blind game", "couple friendly", "seat edge", "dark chocolate",
    "mr", "mrs", "gdn",
}

SEQUEL_SUBTITLE_WORDS = {
    "part", "chapter", "revenge", "conclusion", "returns", "rises", "begins",
    "origin", "legend", "rule", "rise", "sequel", "2", "3", "4", "ii", "iii", "iv",
}

GENERIC_SCENE_MODIFIERS = (
    r"(?:best|worst|favorite|favourite|fight|action|comedy|climax|intro|entry|"
    r"interval|opening|ending|final|last|first|second|third|one|that|this|every|"
    r"any|some|post\s+credit|mid\s+credit|end\s+credit|deleted|emotional|romantic|"
    r"iconic|goosebumps|mass|cringe|sad|funny|horror|scary|hospital|court|bar|"
    r"train|bus|car|chase|death|murder|kiss|item|dance|song|love|family|epic|"
    r"single|whole|entire|crazy|wild|insane|brutal|violent|hilarious)\s+scene\b"
)
GENERIC_SCENE_RE = re.compile(GENERIC_SCENE_MODIFIERS, re.I)

PRE_WATCH_QUESTION_RE = re.compile(
    r"(?:can someone (?:please )?(?:say|tell)|anyone watched|how is (?:the |it)|"
    r"is it worth watching|spoiler[- ]?free review please|waiting for (?:fdfs|reviews)|"
    r"first half is over.*please)",
    re.I,
)

ACRONYM_RE = re.compile(r"\b(?:[A-Za-z]\.){2,}[A-Za-z]?\b")
ROMAN_TO_ARABIC = {"ii": "2", "iii": "3", "iv": "4"}
ARABIC_TO_ROMAN = {"2": "ii", "3": "iii", "4": "iv"}


def _collapse_acronyms(text: str) -> str:
    """Turn 'A.R.M' -> 'ARM', 'O.M.' -> 'OM', 'G.D.N' -> 'GDN' before punctuation stripping."""
    return ACRONYM_RE.sub(lambda m: m.group(0).replace(".", ""), text or "")


def _norm(text: str) -> str:
    text = _collapse_acronyms(text or "")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = text.lower()
    text = re.sub(r"\s*&\s*", " and ", text)
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _collapse_double_letters(text: str) -> str:
    return re.sub(r"([a-z])\1+", r"\1", text)


def _indian_phonetic_fold(text: str) -> str:
    """Fold common Indian transliteration variants (double letters + aspirated h: bh/dh/th/kh/gh/ph)."""
    s = _collapse_double_letters(text)
    s = re.sub(r"([bdkgpt])h", r"\1", s)
    return _collapse_double_letters(s)


def _credit_tokens(cast: Optional[list[str]], director: str) -> set[str]:
    tokens: set[str] = set()
    for person in [*(cast or [])[:5], director or ""]:
        for tok in _norm(person).split():
            if len(tok) >= 4:
                tokens.add(tok)
    return tokens


def _clean_search_title(title: str) -> str:
    """Clean language tags/trailing noise while PRESERVING sequel/part subtitles."""
    t = re.sub(r"\s*\((?:Tamil|Telugu|Kannada|Malayalam|Hindi|\d{4})\)\s*$", "", (title or "").strip(), flags=re.I)
    if " - " in t:
        left, right = t.split(" - ", 1)
        right_words = set(_norm(right).split())
        if not (right_words & SEQUEL_SUBTITLE_WORDS) and len(left.strip()) >= 4:
            t = left.strip()
    if ":" in t and len(t) > 28:
        left, right = t.split(":", 1)
        right_words = set(_norm(right).split())
        if not (right_words & SEQUEL_SUBTITLE_WORDS) and len(left.strip()) >= 4:
            t = left.strip()
    return t.strip()


def _swap_roman_arabic(text: str) -> list[str]:
    """Generate Roman <-> Arabic numeral variants (e.g. 'Vaazha II' <-> 'Vaazha 2')."""
    out: list[str] = []
    words = text.split()
    if not words:
        return out
    changed_to_num = [ROMAN_TO_ARABIC.get(w.lower(), w) for w in words]
    if changed_to_num != words:
        out.append(" ".join(changed_to_num))
    changed_to_rom = [ARABIC_TO_ROMAN.get(w.lower(), w) for w in words]
    if changed_to_rom != words:
        out.append(" ".join(changed_to_rom))
    return out


def _title_variants(title: str) -> list[str]:
    """Generate clean matching/search variants for subtitles, acronyms, and Roman/Arabic sequels."""
    raw_clean = re.sub(
        r"\s*\((?:Tamil|Telugu|Kannada|Malayalam|Hindi|\d{4})\)\s*$",
        "",
        (title or "").strip(),
        flags=re.I,
    )
    base = _clean_search_title(title)
    variants: list[str] = []
    seen: set[str] = set()

    def _add(v: str) -> None:
        v = v.strip()
        nv = _norm(v)
        if nv and len(nv) >= 2 and nv not in seen:
            seen.add(nv)
            variants.append(v)

    _add(base)
    _add(raw_clean)

    # Acronym-collapsed form (e.g., "A.R.M" -> "ARM", "O.M: Operation Mole" -> "OM Operation Mole")
    ac = _collapse_acronyms(base)
    if ac != base:
        _add(ac)

    # Joined hyphenated form (e.g., "Hanu-Man" -> "HanuMan")
    if "-" in raw_clean and " - " not in raw_clean:
        joined = re.sub(r"([A-Za-z])-([A-Za-z])", r"\1\2", raw_clean)
        if joined != raw_clean:
            _add(joined)

    # Split on ":" (regardless of length!) to handle:
    # - "Dacoit: A Love Story" -> "Dacoit"
    # - "Stree 2: Sarkate Ka Aatank" -> "Stree 2"
    # - "O.M: Operation Mole" -> "Operation Mole", "OM"
    # - "Kantara - A Legend: Chapter 1" -> "Kantara Chapter 1"
    # - "Vaazha II: Biopic of a Billion Bros" -> "Vaazha II", "Vaazha 2"
    if ":" in raw_clean:
        left, right = [p.strip() for p in raw_clean.split(":", 1)]
        right_words = set(_norm(right).split())
        left_norm = _norm(left)
        right_norm = _norm(right)

        # If left already has sequel number OR right has no sequel indicator, left is a clean variant
        if re.search(r"\b(?:2|3|4|ii|iii|iv|part\s*\d+|chapter\s*\d+)\b", left, re.I):
            _add(left)
        elif not (right_words & SEQUEL_SUBTITLE_WORDS) and len(left_norm) >= 4:
            _add(left)

        # If left is a short acronym (e.g. "O.M: Operation Mole") and right is distinctive, add right!
        if len(left_norm) <= 4 and len(right_norm) >= 6:
            _add(right)

        # Handle "Kantara - A Legend: Chapter 1" -> "Kantara Chapter 1"
        m_chap = re.search(r"\b((?:chapter|part)\s*\d+)\b", right, re.I)
        if m_chap:
            root = re.split(r"\s*[-:]\s*", left)[0].strip()
            if root and len(_norm(root)) >= 3:
                _add(f"{root} {m_chap.group(1)}")

    # Split on " - " to handle "A.R.M - Ajayante Randam Moshanam" -> both "ARM" and "Ajayante Randam Moshanam"
    if " - " in raw_clean:
        left, right = [p.strip() for p in raw_clean.split(" - ", 1)]
        if len(_norm(left)) >= 3:
            _add(left)
        if len(_norm(right)) >= 6 and not (set(_norm(right).split()) & SEQUEL_SUBTITLE_WORDS):
            _add(right)

    # Handle "Pushpa: The Rule - Part 2" -> "Pushpa 2"
    m_part = re.search(r"\bpart\s*(\d+)\b", raw_clean, re.I)
    if m_part:
        root = re.split(r"\s*[-:]\s*", raw_clean)[0].strip()
        if root and len(_norm(root)) >= 3:
            _add(f"{root} {m_part.group(1)}")

    # Handle "Lokah Chapter 1: Chandra" -> "Lokah Chapter 1"
    m_chap_full = re.search(r"^(.+?)\s+((?:chapter|part)\s*\d+)\b", raw_clean, re.I)
    if m_chap_full:
        root = m_chap_full.group(1).strip(" -:")
        if len(_norm(root)) >= 3:
            _add(f"{root} {m_chap_full.group(2)}")

    # Generate Roman <-> Arabic numeral variants for every variant so far
    for v in list(variants):
        for swapped in _swap_roman_arabic(v):
            _add(swapped)

    return variants


def _best_search_queries(title: str) -> list[str]:
    """Return 1-2 clean alphanumeric search queries ordered best-first for Arctic Shift / PullPush."""
    variants = _title_variants(title)
    if not variants:
        return []

    def _clean_q(v: str) -> str:
        q = _collapse_acronyms(v)
        q = re.sub(r"[:/|&\-–—]+", " ", q)
        q = re.sub(r"\s+", " ", q).strip()
        return q

    cleaned: list[str] = []
    seen: set[str] = set()
    # Prefer shorter, clean variants (like "Kantara Chapter 1", "Vaazha 2", "Dacoit") over 6-word full subtitles!
    ranked = sorted(
        variants,
        key=lambda v: (
            1 if 1 <= len(_norm(v).split()) <= 3 else 0,
            1 if re.search(r"\b(?:2|3|4|chapter\s*\d+|part\s*\d+)\b", v, re.I) else 0,
            -len(v),
        ),
        reverse=True,
    )
    for v in ranked:
        q = _clean_q(v)
        nq = _norm(q)
        if nq and len(nq) >= 3 and nq not in seen:
            seen.add(nq)
            cleaned.append(q)
        if len(cleaned) >= 2:
            break
    if not cleaned:
        q0 = _clean_q(variants[0])
        if q0:
            cleaned.append(q0)
    return cleaned


def is_promo_or_noise_post(post: dict[str, Any]) -> bool:
    """Return True if a post is clearly a trailer, poster, announcement, meme, or shitpost."""
    title_l = (post.get("title") or "").strip().lower()
    flair_l = (post.get("link_flair_text") or "").strip().lower()

    # Reject shitposts/memes/obituaries even if title jokes "Review Megathread"
    if any(bad in flair_l for bad in ("shitpost", "meme", "memelu", "humor", "humour", "obituary")):
        return True

    # Explicit announcement/trailer/teaser/booking/event megathreads are NOT review megathreads
    if any(
        p in title_l
        for p in (
            "announcement megathread",
            "teaser megathread",
            "trailer megathread",
            "booking megathread",
            "event megathread",
        )
    ):
        return True

    has_official_flair = any(p in flair_l for p in OFFICIAL_FLAIR_PATTERNS)
    has_official_title = any(p in title_l for p in OFFICIAL_TITLE_PATTERNS)

    if has_official_flair or has_official_title:
        return False

    if any(bad in flair_l for bad in BAD_FLAIR_KEYWORDS):
        if "review" not in flair_l and "discussion" not in flair_l and "ott" not in flair_l:
            return True

    # Always block non-review promos/rumors/album-fights/re-releases/audition notices
    if any(
        p in title_l
        for p in ("re-release", "rerelease", " album", "rumoured", "rumored", "defeated by", "auditions have not", "fake audition")
    ):
        return True

    is_review = any(w in title_l for w in ("review", "megathread", "verdict", "watched", "ott", "now streaming"))
    if any(p in title_l for p in HARD_PROMO_PATTERNS) and not (
        is_review and "trailer" not in title_l and "teaser" not in title_l
    ):
        return True

    return False


def is_official_review_megathread(post: dict[str, Any]) -> bool:
    """Detect whether a Reddit post is a subreddit's official main review/discussion megathread."""
    if is_promo_or_noise_post(post):
        return False

    title_l = (post.get("title") or "").strip().lower()
    flair_l = (post.get("link_flair_text") or "").strip().lower()
    author_l = (post.get("author") or "").strip().lower()

    if any(bad in flair_l for bad in ("shitpost", "meme", "memelu", "humor", "humour", "obituary")):
        return False

    # r/MalayalamMovies official OTT premiere threads ("Couch Premiere Discussion" + "Now streaming on")
    if "couch premiere discussion" in flair_l or (
        ("streaming" in flair_l or "non-malayalam discussion" in flair_l or author_l == "6mm_mod")
        and "now streaming on" in title_l
    ):
        return True

    if any(p in flair_l for p in OFFICIAL_FLAIR_PATTERNS):
        if (
            "review" in title_l
            or "discussion" in title_l
            or "megathread" in title_l
            or "now streaming" in title_l
            or "ratings" in title_l
        ):
            return True

    if any(p in title_l for p in OFFICIAL_TITLE_PATTERNS):
        return True

    if author_l in {"automoderator", "6mm_mod"} and (
        "review" in title_l or "discussion" in title_l or "now streaming" in title_l
    ):
        return True

    return False


def _has_sequel_mismatch(norm_movie: str, norm_post: str) -> bool:
    """Prevent base-title movies (e.g. 'Jailer', 'Kantara', 'Drishyam') matching sequel threads ('Jailer 2', 'Kantara Chapter 1')."""
    movie_has_num = bool(re.search(r"\b(?:2|3|4|ii|iii|iv|part\s*\d+|chapter\s*\d+)\b", norm_movie))
    if movie_has_num:
        return False

    after_re = re.compile(
        r"(?:^|\s)" + re.escape(norm_movie) + r"\s+(?:2|3|4|ii|iii|iv|part\s*[1234]|chapter\s*[1234])\b"
    )
    return bool(after_re.search(norm_post))


def _title_matches(
    movie_title: str,
    post_title: str,
    movie_year: int,
    *,
    cast: Optional[list[str]] = None,
    director: str = "",
    selftext: str = "",
    flair: str = "",
    post_created_utc: int = 0,
    is_official: Optional[bool] = None,
) -> bool:
    raw_movie_l = (movie_title or "").strip().lower()
    raw_post_l = (post_title or "").strip().lower()
    norm_post = _norm(post_title)
    if not norm_post:
        return False

    # Special guard for punctuation/emoticon titles like "Hi :)" so "Hi guys, my review..." NEVER false-matches!
    if re.search(r"[:;][)D(P]", raw_movie_l):
        return raw_movie_l in raw_post_l

    flair_l = (flair or "").lower()
    matched_variant: Optional[str] = None
    collapsed_post: Optional[str] = None
    phonetic_post: Optional[str] = None
    variants = _title_variants(movie_title)

    for variant in variants:
        norm_v = _norm(variant)
        if not norm_v or len(norm_v) < 2:
            continue
        pattern = r"(?:^|\s)" + re.escape(norm_v) + r"(?:$|\s)"
        if re.search(pattern, norm_post):
            if _has_sequel_mismatch(norm_v, norm_post):
                continue
            matched_variant = norm_v
            break
        # Indian transliteration double-letter spelling differences
        # (e.g. "Premada Oorali" <-> "Premada Ooralli", "Shankaraabharana" <-> "Shankarabharana")
        if (" " in norm_v and len(norm_v) >= 8) or (len(norm_v) >= 7 and " " not in norm_v):
            if collapsed_post is None:
                collapsed_post = _collapse_double_letters(norm_post)
            cv = _collapse_double_letters(norm_v)
            if len(cv) >= 6 and re.search(r"(?:^|\s)" + re.escape(cv) + r"(?:$|\s)", collapsed_post):
                if _has_sequel_mismatch(cv, collapsed_post):
                    continue
                matched_variant = norm_v
                break
        # Aspirated-h + double-letter Indian transliteration for long distinctive titles >= 9 chars
        # (e.g. "Shankarabharana" <-> "Shankarabaranna")
        if len(norm_v) >= 9:
            if phonetic_post is None:
                phonetic_post = _indian_phonetic_fold(norm_post)
            pv = _indian_phonetic_fold(norm_v)
            if len(pv) >= 8 and re.search(r"(?:^|\s)" + re.escape(pv) + r"(?:$|\s)", phonetic_post):
                if _has_sequel_mismatch(pv, phonetic_post):
                    continue
                matched_variant = norm_v
                break
            # Tight fuzzy sliding-window match for 1-character Indian spelling typos on long multi-word titles
            # (e.g. JustWatch "Sankrathiki Vasthunam" <-> Reddit "Sankranthiki Vasthunam")
            if " " in pv and len(pv) >= 12:
                pv_words = pv.split()
                post_words = phonetic_post.split()
                n_w = len(pv_words)
                if len(post_words) >= n_w:
                    found_fuzzy = False
                    for idx_w in range(len(post_words) - n_w + 1):
                        window = " ".join(post_words[idx_w : idx_w + n_w])
                        if abs(len(window) - len(pv)) <= 2 and difflib.SequenceMatcher(None, pv, window).ratio() >= 0.89:
                            if not _has_sequel_mismatch(window, phonetic_post):
                                found_fuzzy = True
                                break
                    if found_fuzzy:
                        matched_variant = norm_v
                        break

    # Same-year official megathread franchise-root fallback:
    # e.g. "Kantara - A Legend: Chapter 1" (2025) matching r/ChitraLoka's Oct 2025 "Kantara Review Megathread !"
    if not matched_variant and movie_year >= 2024 and post_created_utc > 0:
        post_yr = datetime.datetime.fromtimestamp(post_created_utc, datetime.timezone.utc).year
        official_ok = is_official if is_official is not None else any(
            p in raw_post_l for p in OFFICIAL_TITLE_PATTERNS
        ) or any(p in flair_l for p in OFFICIAL_FLAIR_PATTERNS)
        if official_ok and post_yr == movie_year and (":" in movie_title or " - " in movie_title):
            root = re.split(r"\s*[-:]\s*", movie_title)[0].strip()
            root_norm = _norm(root)
            if (
                len(root_norm) >= 5
                and root_norm not in COMMON_SHORT_WORDS
                and norm_post.startswith(root_norm + " ")
                and not _has_sequel_mismatch(root_norm, norm_post)
            ):
                matched_variant = root_norm

    if not matched_variant:
        return False

    # For very short or ambiguous titles/phrases ("Scene", "With Love", "Summer Holidays", "DC", "2018", "29", "Doctor"),
    # require strict movie/review/cast/OTT/official context and reject generic cinema noun phrases.
    if len(matched_variant) <= 5 or matched_variant in COMMON_SHORT_WORDS:
        credits = _credit_tokens(cast, director)
        combined = f"{norm_post} {_norm(selftext[:400])}" if selftext else norm_post
        combined_words = set(combined.split())
        has_credit = bool(credits and (credits & combined_words))
        has_year = bool(movie_year and str(movie_year) in norm_post)
        has_official_flair = any(p in flair_l for p in OFFICIAL_FLAIR_PATTERNS)
        has_official_title = any(p in raw_post_l for p in OFFICIAL_TITLE_PATTERNS)

        # Reject numeric titles like "29" matching dates like "29 August 2025"!
        if matched_variant.isdigit() and len(matched_variant) <= 2:
            if re.search(
                r"\b" + re.escape(matched_variant) + r"\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)",
                norm_post,
            ) or re.search(
                r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+" + re.escape(matched_variant) + r"\b",
                norm_post,
            ):
                return False
            # Numeric 2-digit titles must start the post title or appear directly next to movie/review/megathread
            starts_title = norm_post.startswith(matched_variant + " ")
            return has_credit or (starts_title and (has_official_flair or has_official_title or has_year))

        if matched_variant == "scene":
            if GENERIC_SCENE_RE.search(norm_post) and not has_credit and not has_official_flair:
                return False
            has_direct_phrase = bool(
                re.search(
                    r"\b(?:scene\s+(?:movie|film|review|reviews|megathread|discussion|ott|"
                    r"netflix|verdict|spoiler|spoilers|tamil|telugu|kannada|hindi|dub|dubbed|2026)|"
                    r"(?:watched|watching|about|regarding|review\s+of|review\s+for)\s+scene)\b",
                    norm_post,
                )
            )
            has_streaming_title = ("netflix" in norm_post) and (
                norm_post.startswith("scene ") or " scene " in f" {norm_post} "
            )
            return has_credit or has_direct_phrase or has_year or has_streaming_title or has_official_flair

        # For multi-word or common-word titles ("With Love", "Leader", "Youth", "Blast", "Summer Holidays"):
        # Require official thread OR title appearing near start/with review/movie/OTT/cast/year context
        starts_with_title = norm_post.startswith(matched_variant + " ") or norm_post == matched_variant
        has_context = any(
            w in norm_post
            for w in (
                "movie", "film", "review", "reviews", "megathread", "ott", "watched",
                "discussion", "spoiler", "verdict", "netflix", "prime", "hotstar",
                "sonyliv", "zee5", "ratings", "now streaming",
            )
        )
        if has_official_flair or has_official_title:
            return starts_with_title or has_credit or has_year or (
                # Allow e.g. "Watched Scene on Netflix" or "[Official] With Love Review"
                bool(re.search(r"\b" + re.escape(matched_variant) + r"\s+(?:20\d\d|movie|film|review|reviews|megathread|ott|discussion)", norm_post))
            )
        return has_credit or (has_context and (starts_with_title or has_year or bool(
            re.search(r"(?:^|\s)(?:watched|watching|review\s+of|about)\s+" + re.escape(matched_variant) + r"(?:$|\s)", norm_post)
        )))

    return True


def _is_too_early_for_movie(post: dict[str, Any], movie_year: int, release_date: str = "") -> bool:
    """Reject pre-release hype posts created long before the movie released.

    Careful: JustWatch/OTTplay occasionally populate `release_date` with the OTT premiere date
    (4-8 weeks AFTER theatrical release), so official review megathreads posted in the same
    release year within 95 days before `release_date` are NEVER dropped!
    """
    created_utc = int(post.get("created_utc") or 0)
    if created_utc <= 0 or movie_year < 2000:
        return False

    post_dt = datetime.datetime.fromtimestamp(created_utc, datetime.timezone.utc)
    if post_dt.year < movie_year - 1 or (post_dt.year == movie_year - 1 and post_dt.month < 12):
        return True

    if release_date and re.match(r"^\d{4}-\d{2}-\d{2}$", release_date) and not release_date.endswith("-01-01"):
        try:
            rel_dt = datetime.datetime.strptime(release_date, "%Y-%m-%d").replace(tzinfo=datetime.timezone.utc)
            if is_official_review_megathread(post):
                # Allow theatrical official megathreads even when JustWatch lists a later OTT release_date
                if post_dt < rel_dt - datetime.timedelta(days=95):
                    return True
            else:
                buffer_days = 45 if post_dt.year == movie_year else 14
                if post_dt < rel_dt - datetime.timedelta(days=buffer_days):
                    return True
        except ValueError:
            pass
    return False


def _is_wrong_era_for_movie(post: dict[str, Any], movie_year: int, release_date: str = "") -> bool:
    """Reject posts outside the movie's release era (pre-release hype OR much-later sequel/remake megathreads)."""
    if _is_too_early_for_movie(post, movie_year, release_date):
        return True
    created_utc = int(post.get("created_utc") or 0)
    if created_utc <= 0 or movie_year < 2000:
        return False
    post_yr = datetime.datetime.fromtimestamp(created_utc, datetime.timezone.utc).year
    # An official release megathread posted 2+ years AFTER movie_year belongs to a sequel or remake
    # (e.g. Oct 2025 "Kantara Review Megathread !" belongs to Kantara Chapter 1 (2025), NOT Kantara (2022)!)
    if is_official_review_megathread(post) and post_yr > movie_year + 1:
        return True
    return False


def _rank_thread(
    post: dict[str, Any],
    movie_year: int,
    primary_sub: Optional[str] = None,
    release_date: str = "",
) -> float:
    title_l = (post.get("title") or "").lower()
    sub_l = (post.get("subreddit") or "").lower()
    num_comments = int(post.get("num_comments") or 0)
    score = int(post.get("score") or 0)

    rank = math.log1p(max(num_comments, 0)) * 28.0 + min(num_comments, 400) * 0.25 + min(max(score, 0), 500) * 0.08

    if primary_sub and sub_l == primary_sub.lower():
        rank += 120.0

    if is_official_review_megathread(post):
        rank += 185.0

    flair_l = (post.get("link_flair_text") or "").strip().lower()
    if flair_l in {"review", "reviews", "ott", "discussion", "couch premiere discussion"}:
        rank += 45.0

    for w in REVIEW_SIGNAL_WORDS:
        if w in title_l:
            rank += 14.0
    if "megathread" in title_l or "official discussion" in title_l or "spoilers must be tagged" in title_l:
        rank += 45.0
    if "review" in title_l:
        rank += 30.0
    if "ott" in title_l or "now streaming" in title_l:
        rank += 20.0

    for w in NOISE_SIGNAL_WORDS:
        if w in title_l:
            rank -= 35.0

    if _is_too_early_for_movie(post, movie_year, release_date):
        rank -= 250.0

    return rank


def _extract_tree_comments(tree_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract top-level comments (and depth-1 fallbacks if sparse) from Arctic Shift /api/comments/tree."""
    top_level: list[dict[str, Any]] = []
    depth_one: list[dict[str, Any]] = []

    for node in tree_items or []:
        d = node.get("data") if isinstance(node, dict) and isinstance(node.get("data"), dict) else node
        if not isinstance(d, dict):
            continue
        if d.get("body"):
            top_level.append(d)
        replies = d.get("replies")
        if isinstance(replies, dict):
            children = (replies.get("data") or {}).get("children") or []
            for ch in children:
                cd = ch.get("data") if isinstance(ch, dict) and isinstance(ch.get("data"), dict) else ch
                if isinstance(cd, dict) and cd.get("body"):
                    depth_one.append(cd)

    return top_level if len(top_level) >= 8 else (top_level + depth_one)


def _clean_comments(raw_comments: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    questions_fallback: list[dict[str, Any]] = []
    seen_bodies: set[str] = set()

    sorted_raw = sorted(
        raw_comments,
        key=lambda c: (int(c.get("score") or 0), min(len(c.get("body") or ""), 400)),
        reverse=True,
    )
    for c in sorted_raw:
        author = (c.get("author") or "").lower()
        body = (c.get("body") or "").strip()
        if author in {"automoderator", "[deleted]", "deleted", "bot"} or author.endswith("bot"):
            continue
        if c.get("stickied") or str(c.get("distinguished") or "").lower() == "moderator":
            continue
        if not body or body in {"[deleted]", "[removed]"} or len(body) < 25:
            continue
        body = re.sub(r"\s+", " ", body)[:520]
        non_url_text = re.sub(r"!\[[^\]]*\]\([^)]*\)|https?://\S+", "", body).strip()
        if len(non_url_text) < 20:
            continue
        key = body[:65].lower()
        if key in seen_bodies:
            continue
        seen_bodies.add(key)

        item = {
            "score": int(c.get("score") or 0),
            "body": body,
        }
        if PRE_WATCH_QUESTION_RE.search(body) and len(body) < 180:
            questions_fallback.append(item)
            continue

        cleaned.append(item)
        if len(cleaned) >= limit:
            break

    if len(cleaned) < limit and questions_fallback:
        cleaned.extend(questions_fallback[: limit - len(cleaned)])
    return cleaned


class RedditCollector:
    """Fetches each movie's official main subreddit review megathread & top-voted audience reviews."""

    def __init__(
        self,
        http: PoliteSession,
        settings: dict[str, Any],
        megathread_cache_path: Optional[Path] = DEFAULT_MEGATHREAD_CACHE_PATH,
    ):
        self.http = http
        self.settings = settings
        self.megathread_cache_path = megathread_cache_path
        self.subs_by_lang: dict[str, list[str]] = settings["reddit"]["subreddits_by_language"]
        self.primary_subs: list[str] = list(
            dict.fromkeys(subs[0] for subs in self.subs_by_lang.values() if subs)
        )
        self.all_subs = list(
            dict.fromkeys(
                self.primary_subs
                + sorted({s for subs in self.subs_by_lang.values() for s in subs})
            )
        )
        self.arctic_limit = int(settings["reddit"].get("arctic_shift_posts_per_sub", 100))
        self.prefer_single_main = bool(settings["reddit"].get("prefer_single_main_review_thread", True))
        self.max_threads = int(settings["reddit"].get("max_threads_per_movie", 2))
        self.max_comments = int(settings["reddit"].get("max_comments_per_thread", 20))
        self._live_feed_by_sub: dict[str, list[dict[str, Any]]] = {}
        self._megathreads_by_sub: dict[str, list[dict[str, Any]]] = {}
        self._live_feed_loaded = False
        self._arctic_search_calls = 0
        self._arctic_search_consecutive_fails = 0
        self._max_arctic_adhoc_searches = int(settings["reddit"].get("max_arctic_adhoc_searches_per_run", 30))

    def _load_megathread_cache(self) -> None:
        if not self.megathread_cache_path or not self.megathread_cache_path.exists():
            return
        try:
            raw = json.loads(self.megathread_cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for sub, posts in raw.items():
                    if isinstance(posts, list):
                        self._megathreads_by_sub[sub] = [p for p in posts if isinstance(p, dict)]
        except Exception as exc:
            log.debug("Could not load megathread cache (%s): %s", self.megathread_cache_path, exc)

    def _save_megathread_cache(self) -> None:
        if not self.megathread_cache_path:
            return
        try:
            compact: dict[str, list[dict[str, Any]]] = {}
            for sub, posts in self._megathreads_by_sub.items():
                # Keep official megathreads + genuine high-signal review threads, up to MAX_CACHED_THREADS_PER_SUB
                filtered = [
                    p for p in posts
                    if not is_promo_or_noise_post(p)
                    and (
                        is_official_review_megathread(p)
                        or int(p.get("num_comments") or 0) >= 4
                        or int(p.get("score") or 0) >= 10
                    )
                ]
                ordered = sorted(
                    filtered,
                    key=lambda p: (
                        1 if is_official_review_megathread(p) else 0,
                        int(p.get("created_utc") or 0),
                        int(p.get("num_comments") or 0),
                    ),
                    reverse=True,
                )[:MAX_CACHED_THREADS_PER_SUB]
                # Sort saved list newest-first for clean diffs
                ordered.sort(key=lambda p: int(p.get("created_utc") or 0), reverse=True)
                compact[sub] = [
                    {
                        k: (str(p.get(k) or "")[:500] if k == "selftext" else p.get(k))
                        for k in MEGATHREAD_KEEP_FIELDS
                        if k in p
                    }
                    for p in ordered
                ]
            self.megathread_cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.megathread_cache_path.write_text(
                json.dumps(compact, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            log.debug("Could not save megathread cache (%s): %s", self.megathread_cache_path, exc)

    def _primary_subreddit(self, candidate: MovieCandidate) -> Optional[str]:
        if candidate.original_language and candidate.original_language in self.subs_by_lang:
            subs = self.subs_by_lang[candidate.original_language]
            return subs[0] if subs else None
        return None

    def _target_subreddits(self, candidate: MovieCandidate) -> list[str]:
        if candidate.original_language and candidate.original_language in self.subs_by_lang:
            return list(self.subs_by_lang[candidate.original_language])
        return list(self.all_subs)

    def _ingest_spec_page(
        self,
        sub: str,
        extra_params: dict[str, Any],
        by_sub_and_id: dict[str, dict[str, dict[str, Any]]],
        *,
        after: Optional[str] = None,
        before: Optional[int] = None,
        min_delay: float = 2.4,
        retries: int = 3,
        max_backoff: float = 20.0,
    ) -> tuple[list[dict[str, Any]], int]:
        params: dict[str, Any] = {
            "subreddit": sub,
            "limit": 100,
            "sort": "desc",
            **extra_params,
        }
        if after:
            params["after"] = after
        if before:
            params["before"] = before

        data = self.http.get_json(
            ARCTIC_POSTS_URL,
            params=params,
            min_delay=min_delay,
            retries=retries,
            timeout=16,
            max_backoff=max_backoff,
        )
        posts = (data or {}).get("data") or []
        sub_map = by_sub_and_id.setdefault(sub, {})
        new_count = 0
        for p in posts:
            pid = str(p.get("id") or "")
            if not pid or is_promo_or_noise_post(p):
                continue
            # For author-indexed queries (AutoModerator, saketpalle, 6mm_mod), keep ONLY real official review/OTT threads
            if "author" in extra_params and not is_official_review_megathread(p):
                continue
            # For generic "Discussion" queries on r/tollywood, only store official/review posts
            if extra_params.get("title") == "Discussion" and not is_official_review_megathread(p):
                if "review" not in (p.get("title") or "").lower():
                    continue
            if pid not in sub_map:
                new_count += 1
            sub_map[pid] = p
        return posts, new_count

    def backfill_megathreads(
        self,
        *,
        since_year: int = 2024,
        max_pages_per_spec: int = 6,
    ) -> dict[str, int]:
        """Backfill complete official megathreads since `since_year` using fast 6-month slices."""
        self._load_megathread_cache()
        by_sub_and_id: dict[str, dict[str, dict[str, Any]]] = {}
        for sub, posts in self._megathreads_by_sub.items():
            by_sub_and_id[sub] = {
                str(p["id"]): p for p in posts if p.get("id") and not is_promo_or_noise_post(p)
            }

        now = datetime.datetime.now(datetime.timezone.utc)
        target_start = datetime.datetime(since_year, 1, 1, tzinfo=datetime.timezone.utc)
        target_ts = int(target_start.timestamp())

        # Build 6-month slices from newest to oldest so Arctic Shift text queries stay fast & avoid 422s
        slices: list[tuple[str, int]] = []
        cursor_end = now + datetime.timedelta(days=1)
        while cursor_end > target_start and len(slices) < max(max_pages_per_spec, 8):
            cursor_start = max(target_start, cursor_end - datetime.timedelta(days=182))
            slices.append((cursor_start.strftime("%Y-%m-%d"), int(cursor_end.timestamp())))
            cursor_end = cursor_start

        for sub, extra_params, _ in OFFICIAL_MEGATHREAD_PRELOAD_SPECS:
            if sub not in self.all_subs:
                continue
            # Skip redundant generic "Discussion" slice backfill on r/tollywood ("SPOILERS MUST BE TAGGED" covers all official threads!)
            if sub == "tollywood" and extra_params.get("title") == "Discussion":
                continue

            if "author" in extra_params:
                # B-tree indexed author query: simple cursor pagination backwards
                before_ts: Optional[int] = None
                for page in range(max_pages_per_spec):
                    posts, new_cnt = self._ingest_spec_page(
                        sub,
                        extra_params,
                        by_sub_and_id,
                        before=before_ts,
                        min_delay=2.0,
                    )
                    if not posts:
                        break
                    oldest = min(int(p.get("created_utc") or 0) for p in posts if p.get("created_utc"))
                    log.info(
                        "Backfill r/%s (%s) page %d: %d posts (+%d new, oldest=%s)",
                        sub, extra_params, page + 1, len(posts), new_cnt,
                        datetime.datetime.fromtimestamp(oldest, datetime.timezone.utc).strftime("%Y-%m-%d") if oldest else "?",
                    )
                    if len(posts) < 90 or not oldest or oldest <= target_ts:
                        break
                    before_ts = oldest - 1
            else:
                for after_iso, before_epoch in slices:
                    posts, new_cnt = self._ingest_spec_page(
                        sub,
                        extra_params,
                        by_sub_and_id,
                        after=after_iso,
                        before=before_epoch,
                        min_delay=3.2,
                    )
                    log.info(
                        "Backfill r/%s (%s) [%s..%s]: %d posts (+%d new)",
                        sub,
                        extra_params,
                        after_iso,
                        datetime.datetime.fromtimestamp(before_epoch, datetime.timezone.utc).strftime("%Y-%m-%d"),
                        len(posts),
                        new_cnt,
                    )

            self._megathreads_by_sub = {s: list(mp.values()) for s, mp in by_sub_and_id.items()}
            self._save_megathread_cache()

        return {s: len(v) for s, v in self._megathreads_by_sub.items()}

    def preload_live_feeds(self) -> None:
        """Preload official review megathreads (incremental disk-cached) + latest posts across subreddits."""
        if self._live_feed_loaded:
            return

        self._load_megathread_cache()
        by_sub_and_id: dict[str, dict[str, dict[str, Any]]] = {}
        for sub, posts in self._megathreads_by_sub.items():
            by_sub_and_id[sub] = {
                str(p["id"]): p for p in posts if p.get("id") and not is_promo_or_noise_post(p)
            }

        now = datetime.datetime.now(datetime.timezone.utc)
        added_mega = 0

        for sub, extra_params, months_back in OFFICIAL_MEGATHREAD_PRELOAD_SPECS:
            if sub not in self.all_subs:
                continue
            existing_posts = list(by_sub_and_id.get(sub, {}).values())

            # Fast incremental window when this subreddit already has a warm cache!
            # Fetches the last 21 days to pick up new drops & refresh recent comment counts without 422s.
            is_warm = len(existing_posts) >= 40
            if is_warm:
                newest_ts = max((int(p.get("created_utc") or 0) for p in existing_posts), default=0)
                if newest_ts > 0:
                    inc_dt = min(
                        now - datetime.timedelta(days=21),
                        datetime.datetime.fromtimestamp(newest_ts, datetime.timezone.utc) - datetime.timedelta(days=14),
                    )
                    after_str = inc_dt.strftime("%Y-%m-%d")
                else:
                    after_str = (now - datetime.timedelta(days=max(1, months_back) * 30)).strftime("%Y-%m-%d") if months_back > 0 else None
            else:
                after_str = (
                    (now - datetime.timedelta(days=months_back * 30)).strftime("%Y-%m-%d")
                    if months_back > 0
                    else None
                )

            posts, new_for_spec = self._ingest_spec_page(
                sub,
                extra_params,
                by_sub_and_id,
                after=after_str if "author" not in extra_params else None,
                min_delay=2.0,
                retries=1 if is_warm else 2,
                max_backoff=8.0 if is_warm else 15.0,
            )
            added_mega += new_for_spec
            log.info(
                "Arctic Shift megathread index r/%s (%s): fetched %d (+%d new, %d total cached)",
                sub,
                extra_params,
                len(posts),
                new_for_spec,
                len(by_sub_and_id.get(sub, {})),
            )

        self._megathreads_by_sub = {sub: list(mp.values()) for sub, mp in by_sub_and_id.items()}
        total_mega = sum(len(v) for v in self._megathreads_by_sub.values())
        if total_mega > 0:
            self._save_megathread_cache()

        # Fast latest posts per subreddit (no text scan, ~0.3s each)
        total_live = 0
        for sub in self.all_subs:
            data = self.http.get_json(
                ARCTIC_POSTS_URL,
                params={"subreddit": sub, "limit": min(self.arctic_limit, 100), "sort": "desc"},
                min_delay=0.8,
                retries=3,
                timeout=14,
                max_backoff=15.0,
            )
            posts = (data or {}).get("data") or []
            self._live_feed_by_sub[sub] = posts
            total_live += len(posts)
            log.info("Arctic Shift live feed r/%s: %d recent posts", sub, len(posts))

        self._live_feed_loaded = True
        log.info(
            "Preloaded %d official review megathreads (+%d new) + %d live posts across %d subreddits",
            total_mega,
            added_mega,
            total_live,
            len(self.all_subs),
        )

    def _in_memory_matches(self, candidate: MovieCandidate) -> dict[str, dict[str, Any]]:
        """Match a movie against preloaded official megathreads & live feeds (with cross-sub bilingual fallback)."""
        raw_by_id: dict[str, dict[str, Any]] = {}
        subreddits = self._target_subreddits(candidate)

        def _scan_subs(subs_to_scan: list[str], *, official_only: bool = False) -> None:
            for sub in subs_to_scan:
                pools = (
                    (("arctic_shift_megathread", self._megathreads_by_sub.get(sub, [])),)
                    if official_only
                    else (
                        ("arctic_shift_megathread", self._megathreads_by_sub.get(sub, [])),
                        ("arctic_shift", self._live_feed_by_sub.get(sub, [])),
                    )
                )
                for pool_name, posts in pools:
                    for post in posts:
                        pid = str(post.get("id") or "")
                        if not pid or pid in raw_by_id:
                            continue
                        if is_promo_or_noise_post(post):
                            continue
                        official = is_official_review_megathread(post)
                        if official_only and not official:
                            continue
                        if _is_wrong_era_for_movie(post, candidate.year, candidate.release_date):
                            continue
                        if _title_matches(
                            candidate.title,
                            post.get("title") or "",
                            candidate.year,
                            cast=candidate.cast,
                            director=candidate.director,
                            selftext=post.get("selftext") or "",
                            flair=post.get("link_flair_text") or "",
                            post_created_utc=int(post.get("created_utc") or 0),
                            is_official=official,
                        ):
                            # Allow official megathreads even when Arctic Shift stored stale num_comments=0
                            # (the actual comment tree is fetched live via /api/comments/tree!)
                            if official or int(post.get("num_comments") or 0) >= 2:
                                post_copy = dict(post)
                                post_copy["_source"] = pool_name
                                raw_by_id[pid] = post_copy

        _scan_subs(subreddits, official_only=False)

        # Cross-subreddit official megathread safety net (zero API calls!):
        # Catches bilingual/pan-India releases (e.g. Dacoit in r/tollywood, Mandaadi in r/kollywood,
        # Scene in r/tollywood/r/MalayalamMovies) when tentative language was mislabeled or bilingual.
        has_official = any(
            is_official_review_megathread(p) and int(p.get("num_comments") or 0) >= 5
            for p in raw_by_id.values()
        )
        if not has_official:
            other_primary = [s for s in self.primary_subs if s not in subreddits]
            if other_primary:
                _scan_subs(other_primary, official_only=True)

        return raw_by_id

    def estimate_live_buzz(self, candidate: MovieCandidate) -> tuple[int, int]:
        """Fast in-memory buzz count (matching_posts, total_comments) from megathreads + live feeds."""
        self.preload_live_feeds()
        matches = self._in_memory_matches(candidate)
        total_comments = sum(int(p.get("num_comments") or 0) for p in matches.values())
        return len(matches), total_comments

    def has_official_megathread_in_index(self, candidate: MovieCandidate) -> bool:
        """Check in-memory whether we already have an official review megathread for this movie."""
        self.preload_live_feeds()
        for post in self._in_memory_matches(candidate).values():
            if is_official_review_megathread(post) and int(post.get("num_comments") or 0) >= 5:
                return True
        return False

    def _rehydrate_posts_from_arctic(self, posts: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Refresh stale PullPush scores/comment counts/flairs via fast Arctic Shift /api/posts/ids."""
        ids = [str(p.get("id") or "") for p in posts if p.get("id")]
        if not ids:
            return posts
        data = self.http.get_json(
            ARCTIC_POSTS_IDS_URL,
            params={"ids": ",".join(dict.fromkeys(ids))},
            min_delay=0.4,
            retries=1,
            timeout=10,
        )
        fresh_by_id = {str(p.get("id") or ""): p for p in ((data or {}).get("data") or []) if p.get("id")}
        if not fresh_by_id:
            return posts

        updated: list[dict[str, Any]] = []
        for p in posts:
            pid = str(p.get("id") or "")
            if pid in fresh_by_id:
                merged = dict(fresh_by_id[pid])
                merged["_source"] = p.get("_source", "pullpush")
                updated.append(merged)
            else:
                updated.append(p)
        return updated

    def _fetch_comments(self, post_id: str, source: str) -> list[dict[str, Any]]:
        """Fetch top-voted top-level reviews using Arctic Shift's comment tree (with fallbacks)."""
        tree_data = self.http.get_json(
            ARCTIC_COMMENTS_TREE_URL,
            params={"link_id": post_id, "limit": 250},
            min_delay=0.6,
            retries=2,
            timeout=14,
        )
        tree_items = (tree_data or {}).get("data") or []
        if tree_items:
            raw = _extract_tree_comments(tree_items)
            cleaned = _clean_comments(raw, self.max_comments)
            if cleaned:
                return cleaned

        flat_data = self.http.get_json(
            ARCTIC_COMMENTS_URL,
            params={"link_id": post_id, "limit": 100, "sort": "desc"},
            min_delay=0.7,
            retries=1,
            timeout=12,
        )
        raw = (flat_data or {}).get("data") or []
        if raw:
            cleaned = _clean_comments(raw, self.max_comments)
            if cleaned:
                return cleaned

        if source == "pullpush":
            pp_data = self.http.get_json(
                PULLPUSH_COMMENTS_URL,
                params={"link_id": post_id, "size": 40, "sort": "desc", "sort_type": "score"},
                min_delay=3.2,
                retries=2,
                timeout=12,
            )
            raw = (pp_data or {}).get("data") or []
            return _clean_comments(raw, self.max_comments)

        return []

    @staticmethod
    def _date_window_for_movie(candidate: MovieCandidate) -> tuple[Optional[str], Optional[str], Optional[int]]:
        """Compute tight (after_iso, before_iso, after_epoch) around release date to prevent 422 timeouts."""
        now = datetime.datetime.now(datetime.timezone.utc)
        rd = (candidate.release_date or "").strip()
        if rd and re.match(r"^\d{4}-\d{2}-\d{2}$", rd) and not rd.endswith("-01-01"):
            try:
                rel_dt = datetime.datetime.strptime(rd, "%Y-%m-%d").replace(tzinfo=datetime.timezone.utc)
                after_dt = rel_dt - datetime.timedelta(days=50)
                before_dt = min(now + datetime.timedelta(days=2), rel_dt + datetime.timedelta(days=180))
                return (
                    after_dt.strftime("%Y-%m-%d"),
                    before_dt.strftime("%Y-%m-%d"),
                    int(after_dt.timestamp()),
                )
            except ValueError:
                pass
        if candidate.year and candidate.year >= 2000:
            after_dt = datetime.datetime(candidate.year, 1, 1, tzinfo=datetime.timezone.utc) - datetime.timedelta(days=15)
            before_dt = min(
                now + datetime.timedelta(days=2),
                datetime.datetime(candidate.year + 1, 4, 1, tzinfo=datetime.timezone.utc),
            )
            return (
                after_dt.strftime("%Y-%m-%d"),
                before_dt.strftime("%Y-%m-%d"),
                int(after_dt.timestamp()),
            )
        return None, None, None

    def _search_arctic_primary(self, candidate: MovieCandidate, primary_sub: str) -> list[dict[str, Any]]:
        """Date-bounded Arctic Shift title search on the primary subreddit (fast & avoids 422 scans)."""
        if (
            self._arctic_search_calls >= self._max_arctic_adhoc_searches
            or self._arctic_search_consecutive_fails >= 3
        ):
            return []

        queries = _best_search_queries(candidate.title)
        if not queries:
            return []

        after_iso, before_iso, _ = self._date_window_for_movie(candidate)
        matches: list[dict[str, Any]] = []

        for query in queries[:2]:
            if len(_norm(query)) < 3:
                continue
            if self._arctic_search_calls >= self._max_arctic_adhoc_searches:
                break
            self._arctic_search_calls += 1

            params: dict[str, Any] = {
                "subreddit": primary_sub,
                "title": query,
                "limit": 40,
                "sort": "asc" if after_iso else "desc",
            }
            if after_iso:
                params["after"] = after_iso
            if before_iso:
                params["before"] = before_iso

            data = self.http.get_json(
                ARCTIC_POSTS_URL,
                params=params,
                min_delay=2.5,
                retries=1,
                timeout=14,
            )
            if data is None:
                self._arctic_search_consecutive_fails += 1
                if self._arctic_search_consecutive_fails >= 3:
                    break
                continue
            self._arctic_search_consecutive_fails = 0

            for post in data.get("data") or []:
                if is_promo_or_noise_post(post):
                    continue
                if _is_wrong_era_for_movie(post, candidate.year, candidate.release_date):
                    continue
                official = is_official_review_megathread(post)
                if _title_matches(
                    candidate.title,
                    post.get("title") or "",
                    candidate.year,
                    cast=candidate.cast,
                    director=candidate.director,
                    selftext=post.get("selftext") or "",
                    flair=post.get("link_flair_text") or "",
                    post_created_utc=int(post.get("created_utc") or 0),
                    is_official=official,
                ):
                    if int(post.get("num_comments") or 0) >= (2 if official else 3):
                        post_copy = dict(post)
                        post_copy["_source"] = "arctic_shift_search"
                        matches.append(post_copy)

            if matches:
                break

        return matches

    def _search_pullpush(self, candidate: MovieCandidate, subreddits: list[str]) -> list[dict[str, Any]]:
        """Search PullPush historical archive (date-bounded; uses created_utc for 2025+ to skip stale-score promos)."""
        raw_matches: list[dict[str, Any]] = []
        queries = _best_search_queries(candidate.title)
        if not queries:
            return []

        _, _, after_epoch = self._date_window_for_movie(candidate)
        sub_limit = 2 if candidate.original_language else 3

        # PullPush stopped updating scores on 2025/2026 posts (all score=1), so sort_type="score"
        # only returns old pre-release First Look/Teaser posts! Use created_utc asc + Arctic rehydration!
        is_recent_pp = int(candidate.year or 0) >= 2025

        for sub in subreddits[:sub_limit]:
            posts: list[dict[str, Any]] = []
            for pp_query in queries[:2]:
                for param_key in ("title", "q"):
                    params: dict[str, Any] = {
                        "subreddit": sub,
                        param_key: pp_query,
                        "size": 35 if is_recent_pp else 20,
                        "sort": "asc" if is_recent_pp else "desc",
                        "sort_type": "created_utc" if is_recent_pp else "score",
                    }
                    if after_epoch:
                        params["after"] = after_epoch
                    data = self.http.get_json(
                        PULLPUSH_POSTS_URL,
                        params=params,
                        min_delay=3.0,
                        retries=2,
                        timeout=12,
                    )
                    posts = (data or {}).get("data") or []
                    if posts:
                        break
                if posts:
                    break

            sub_hits: list[dict[str, Any]] = []
            for post in posts:
                if is_promo_or_noise_post(post):
                    continue
                if _is_wrong_era_for_movie(post, candidate.year, candidate.release_date):
                    continue
                official = is_official_review_megathread(post)
                if _title_matches(
                    candidate.title,
                    post.get("title") or "",
                    candidate.year,
                    cast=candidate.cast,
                    director=candidate.director,
                    selftext=post.get("selftext") or "",
                    flair=post.get("link_flair_text") or "",
                    post_created_utc=int(post.get("created_utc") or 0),
                    is_official=official,
                ):
                    post_copy = dict(post)
                    post_copy["_source"] = "pullpush"
                    sub_hits.append(post_copy)

            if sub_hits:
                sub_hits = self._rehydrate_posts_from_arctic(sub_hits)
                for p in sub_hits:
                    if not is_promo_or_noise_post(p) and int(p.get("num_comments") or 0) >= 3:
                        raw_matches.append(p)

            if any(is_official_review_megathread(p) for p in raw_matches):
                break
            if len(raw_matches) >= 3:
                break

        return raw_matches

    def collect_for_movie(self, candidate: MovieCandidate) -> list[RedditThread]:
        """Collect the single main official review megathread (or top genuine review threads)."""
        self.preload_live_feeds()
        primary_sub = self._primary_subreddit(candidate)
        subreddits = self._target_subreddits(candidate)

        # Layer 1: In-memory match against preloaded 2024-2026 official megathread index + live feeds
        raw_by_id = self._in_memory_matches(candidate)

        has_primary_official = any(
            is_official_review_megathread(p)
            and (not primary_sub or (p.get("subreddit") or "").lower() == primary_sub.lower())
            and int(p.get("num_comments") or 0) >= 6
            for p in raw_by_id.values()
        )
        has_any_strong_official = any(
            is_official_review_megathread(p) and int(p.get("num_comments") or 0) >= 15
            for p in raw_by_id.values()
        )

        # Layer 2A: Date-bounded Arctic Shift search on primary subreddit for 2024+ titles missing an official thread
        if not has_primary_official and not has_any_strong_official and primary_sub and candidate.year >= 2024:
            for post in self._search_arctic_primary(candidate, primary_sub):
                pid = str(post.get("id") or "")
                if pid and pid not in raw_by_id:
                    raw_by_id[pid] = post
            has_primary_official = any(
                is_official_review_megathread(p)
                and (p.get("subreddit") or "").lower() == primary_sub.lower()
                and int(p.get("num_comments") or 0) >= 6
                for p in raw_by_id.values()
            )

        # Layer 2B: Historical archive search via PullPush (great for 2000..Oct-2026 classics & older drops)
        if not has_primary_official and not has_any_strong_official and len(raw_by_id) < 2:
            for post in self._search_pullpush(candidate, subreddits):
                pid = str(post.get("id") or "")
                if pid and pid not in raw_by_id:
                    raw_by_id[pid] = post

        if not raw_by_id:
            return []

        ranked = sorted(
            raw_by_id.values(),
            key=lambda p: _rank_thread(p, candidate.year, primary_sub, candidate.release_date),
            reverse=True,
        )

        # Prefer the SINGLE main official review megathread on the movie's main subreddit!
        # Only pull a second supplemental thread if no strong official megathread was found
        # or if the top megathread yielded very few usable review comments.
        threads: list[RedditThread] = []
        for idx, post in enumerate(ranked[: max(self.max_threads, 2)]):
            pid = str(post.get("id") or "")
            sub = str(post.get("subreddit") or "")
            permalink = post.get("permalink") or f"/r/{sub}/comments/{pid}/"
            if not permalink.startswith("http"):
                permalink = f"https://www.reddit.com{permalink}"
            source = post.get("_source", "pullpush")
            comments = self._fetch_comments(pid, source)
            selftext = re.sub(r"\s+", " ", (post.get("selftext") or "").strip())[:600]
            if selftext in {"[deleted]", "[removed]"}:
                selftext = ""

            official = is_official_review_megathread(post)
            threads.append(
                RedditThread(
                    id=pid,
                    subreddit=sub,
                    title=str(post.get("title") or "").strip(),
                    score=int(post.get("score") or 0),
                    num_comments=int(post.get("num_comments") or 0),
                    created_utc=int(post.get("created_utc") or 0),
                    permalink=permalink,
                    selftext=selftext,
                    top_comments=comments,
                    source=source,
                    is_official_megathread=official,
                    flair=str(post.get("link_flair_text") or "").strip(),
                )
            )

            if (
                self.prefer_single_main
                and idx == 0
                and official
                and (not primary_sub or sub.lower() == primary_sub.lower())
                and len(comments) >= 6
            ):
                break
            if len(threads) >= self.max_threads:
                break

        return threads
