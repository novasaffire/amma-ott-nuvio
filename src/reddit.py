"""Reddit review collector targeting each movie's single official main review megathread.

Architecture:
1. Preloads official review megathreads from each primary Indian cinema subreddit
   (r/ChitraLoka, r/tollywood, r/bollywood, r/MalayalamMovies, r/kollywood) via Arctic Shift,
   plus recent live feeds across all configured subreddits.
2. Falls back to targeted primary-subreddit Arctic Shift title search (for post-Oct-2026 titles
   after PullPush's archive cutoff) and PullPush historical search (re-hydrated via Arctic Shift).
3. Strictly filters out trailers, teasers, songs, posters, announcements, box-office posts,
   shitposts/memes, pre-release hype, and wrong-sequel collisions.
4. Prefers the SINGLE main official review/discussion megathread from the movie's primary
   subreddit and extracts top-voted top-level audience reviews via Arctic Shift's comment tree.
"""

from __future__ import annotations

import datetime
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

ARCTIC_POSTS_URL = "https://arctic-shift.photon-reddit.com/api/posts/search"
ARCTIC_POSTS_IDS_URL = "https://arctic-shift.photon-reddit.com/api/posts/ids"
ARCTIC_COMMENTS_TREE_URL = "https://arctic-shift.photon-reddit.com/api/comments/tree"
ARCTIC_COMMENTS_URL = "https://arctic-shift.photon-reddit.com/api/comments/search"
PULLPUSH_POSTS_URL = "https://api.pullpush.io/reddit/search/submission/"
PULLPUSH_COMMENTS_URL = "https://api.pullpush.io/reddit/search/comment/"

# Default main-subreddit query templates for preloading official review megathreads via Arctic Shift.
# Each tuple is (subreddit, extra_params, months_back).
OFFICIAL_MEGATHREAD_PRELOAD_SPECS: list[tuple[str, dict[str, Any], int]] = [
    ("kollywood", {"title": "megathread"}, 24),
    ("tollywood", {"title": "Discussion"}, 18),
    ("MalayalamMovies", {"author": "6mm_mod"}, 0),
    ("MalayalamMovies", {"title": "Reviews and Ratings"}, 24),
    ("bollywood", {"title": "Reviews and Discussions"}, 18),
    ("ChitraLoka", {"title": "megathread"}, 30),
    ("ChitraLoka", {"title": "review"}, 18),
]

REVIEW_SIGNAL_WORDS = {
    "review", "reviews", "megathread", "discussion", "ott", "watched", "watching",
    "thoughts", "opinion", "worth", "recommend", "recommendation", "underrated",
    "entertaining", "family", "hilarious", "masterpiece", "boring", "disappointing",
    "verdict", "spoilers", "spoiler", "thread", "ratings",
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
}

# Pure pre-release / non-review patterns that should never be treated as movie reviews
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
)

OFFICIAL_FLAIR_PATTERNS = (
    "review/discussion megathread",
    "review megathread",
    "official discussion",
    "megathreads - review",
    "official review",
)

OFFICIAL_TITLE_PATTERNS = (
    "review megathread",
    "review/discussion thread",
    "review & discussion",
    "reviews & discussions",
    "reviews and discussions",
    "reviews and ratings",
    "reviews & ratings",
    "official discussion",
    "official review",
    "reviews thread",
    "review thread",
    "|| review ||",
    "- megathread",
    "| megathread",
    "review mwga thread",
)

# Short or ambiguous titles/phrases that require stricter movie/review context
COMMON_SHORT_WORDS = {
    "2018", "96", "dia", "pk", "arm", "rrr", "queen", "doctor", "dada", "bala",
    "good night", "dragon", "blink", "lucia", "jersey", "animal", "jailer",
    "vikram", "manam", "scene", "anna", "aura", "cult", "vibe", "spark", "retro",
    "hero", "king", "love", "game", "family", "home", "life", "dream", "light",
    "summer holidays", "baby girl", "immortal", "blue", "dc", "toxic", "train",
    "original", "orijinal", "paradise", "the paradise", "mirzapur", "fighter",
    "bail", "deewana", "agadha", "balti", "i m game", "im game",
}

SEQUEL_SUBTITLE_WORDS = {
    "part", "chapter", "revenge", "conclusion", "returns", "rises", "begins",
    "origin", "legend", "rule", "rise", "sequel", "2", "3", "4", "ii", "iii",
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


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode("ascii")
    text = text.lower()
    text = re.sub(r"\s*&\s*", " and ", text)
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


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
    # Keep sequel/part/chapter subtitles intact (e.g. "Dhurandhar: The Revenge", "Kantara - A Legend: Chapter 1")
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


def _title_variants(title: str) -> list[str]:
    """Generate clean matching/search variants (handling franchise subtitles like 'Stree 2: Sarkate Ka Aatank')."""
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

    # Handle "Stree 2: Sarkate Ka Aatank" -> also allow "Stree 2" (left side already has sequel number!)
    if ":" in base:
        left, right = [p.strip() for p in base.split(":", 1)]
        if re.search(r"\b(?:2|3|4|ii|iii|part\s*\d+|chapter\s*\d+)\b", left, re.I):
            _add(left)
        # Handle "Kantara - A Legend: Chapter 1" -> "Kantara Chapter 1"
        m_chap = re.search(r"\b((?:chapter|part)\s*\d+)\b", right, re.I)
        if m_chap:
            root = re.split(r"\s*[-:]\s*", left)[0].strip()
            if root and len(_norm(root)) >= 3:
                _add(f"{root} {m_chap.group(1)}")

    # Handle "Pushpa: The Rule - Part 2" -> "Pushpa 2"
    m_part = re.search(r"\bpart\s*(\d+)\b", base, re.I)
    if m_part:
        root = re.split(r"\s*[-:]\s*", base)[0].strip()
        if root and len(_norm(root)) >= 3:
            _add(f"{root} {m_part.group(1)}")

    return variants


def is_promo_or_noise_post(post: dict[str, Any]) -> bool:
    """Return True if a post is clearly a trailer, poster, announcement, meme, or shitpost."""
    title_l = (post.get("title") or "").strip().lower()
    flair_l = (post.get("link_flair_text") or "").strip().lower()

    has_official_flair = any(p in flair_l for p in OFFICIAL_FLAIR_PATTERNS)
    if not has_official_flair and any(bad in flair_l for bad in BAD_FLAIR_KEYWORDS):
        # Allow "Reviews" flair even if another word appears, reject shitpost/meme/music/etc.
        if "review" not in flair_l and "discussion" not in flair_l:
            return True

    # Explicit announcement/trailer/teaser megathreads are NOT review megathreads
    if any(p in title_l for p in ("announcement megathread", "teaser megathread", "trailer megathread", "booking megathread", "event megathread")):
        return True

    # Always block non-review promos/rumors/album-fights/re-releases unless it's an official megathread
    if any(p in title_l for p in ("re-release", "rerelease", " album", "rumoured", "rumored", "defeated by")):
        if not has_official_flair and not any(p in title_l for p in OFFICIAL_TITLE_PATTERNS):
            return True

    is_review = any(p in title_l for p in OFFICIAL_TITLE_PATTERNS) or any(
        w in title_l for w in ("review", "megathread", "verdict", "watched", "ott")
    )
    if any(p in title_l for p in HARD_PROMO_PATTERNS) and not (is_review and "trailer" not in title_l and "teaser" not in title_l):
        return True

    return False


def is_official_review_megathread(post: dict[str, Any]) -> bool:
    """Detect whether a Reddit post is a subreddit's official main review/discussion megathread."""
    if is_promo_or_noise_post(post):
        return False

    title_l = (post.get("title") or "").strip().lower()
    flair_l = (post.get("link_flair_text") or "").strip().lower()
    author_l = (post.get("author") or "").strip().lower()

    # Reject shitposts/memes even if title jokes "Review Megathread"
    if any(bad in flair_l for bad in ("shitpost", "meme", "memelu", "humor", "humour")):
        return False

    if any(p in flair_l for p in OFFICIAL_FLAIR_PATTERNS):
        # In r/tollywood, flair "Megathreads - Review/Predictions" is also used for events;
        # require title to mention review/discussion/megathread (and not purely event/predictions).
        if "review" in title_l or "discussion" in title_l or "megathread" in title_l:
            return True

    if any(p in title_l for p in OFFICIAL_TITLE_PATTERNS):
        return True

    if author_l == "automoderator" and ("review" in title_l or "discussion" in title_l):
        return True

    return False


def _has_sequel_mismatch(norm_movie: str, norm_post: str) -> bool:
    """Prevent base-title movies (e.g. 'Jailer', 'Kantara', 'Drishyam') matching sequel threads ('Jailer 2', 'Kantara Chapter 1')."""
    movie_has_num = bool(re.search(r"\b(?:2|3|4|ii|iii|part\s*\d+|chapter\s*\d+)\b", norm_movie))
    if movie_has_num:
        return False

    # Look immediately after the matched base title in norm_post for a sequel indicator
    after_re = re.compile(
        r"(?:^|\s)" + re.escape(norm_movie) + r"\s+(?:2|3|4|ii|iii|part\s*[1234]|chapter\s*[1234])\b"
    )
    return bool(after_re.search(norm_post))


def _collapse_double_letters(text: str) -> str:
    return re.sub(r"([a-z])\1+", r"\1", text)


def _title_matches(
    movie_title: str,
    post_title: str,
    movie_year: int,
    *,
    cast: Optional[list[str]] = None,
    director: str = "",
    selftext: str = "",
    flair: str = "",
) -> bool:
    norm_post = _norm(post_title)
    if not norm_post:
        return False

    flair_l = (flair or "").lower()
    matched_variant: Optional[str] = None
    collapsed_post: Optional[str] = None
    for variant in _title_variants(movie_title):
        norm_v = _norm(variant)
        if not norm_v or len(norm_v) < 2:
            continue
        pattern = r"(?:^|\s)" + re.escape(norm_v) + r"(?:$|\s)"
        if re.search(pattern, norm_post):
            if _has_sequel_mismatch(norm_v, norm_post):
                continue
            matched_variant = norm_v
            break
        # Handle common Indian transliteration double-letter spelling differences
        # (e.g., "Premada Oorali" vs "Premada Ooralli") for distinctive multi-word titles
        if len(norm_v) >= 10 and " " in norm_v:
            if collapsed_post is None:
                collapsed_post = _collapse_double_letters(norm_post)
            cv = _collapse_double_letters(norm_v)
            if re.search(r"(?:^|\s)" + re.escape(cv) + r"(?:$|\s)", collapsed_post):
                if _has_sequel_mismatch(cv, collapsed_post):
                    continue
                matched_variant = norm_v
                break

    if not matched_variant:
        return False

    # For very short or ambiguous titles (like "Scene", "Summer Holidays", "DC", "2018", "96", "Doctor"),
    # require strict movie/review/cast/OTT context and reject generic cinema noun phrases.
    if len(matched_variant) <= 5 or matched_variant in COMMON_SHORT_WORDS:
        credits = _credit_tokens(cast, director)
        combined = f"{norm_post} {_norm(selftext[:400])}" if selftext else norm_post
        combined_words = set(combined.split())
        has_credit = bool(credits and (credits & combined_words))
        has_year = bool(movie_year and str(movie_year) in norm_post)
        has_official_flair = any(p in flair_l for p in OFFICIAL_FLAIR_PATTERNS)

        if matched_variant == "scene":
            # Guard against "best fight scene", "climax scene", "that scene", etc.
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

        # For multi-word ambiguous phrases like "summer holidays" or "baby girl", require review/movie/official context
        has_context = any(
            w in norm_post
            for w in (
                "movie", "film", "review", "reviews", "megathread", "ott", "watched",
                "discussion", "spoiler", "verdict", "netflix", "prime", "hotstar",
                "sonyliv", "zee5", "ratings",
            )
        )
        return has_credit or has_year or has_context or has_official_flair

    return True


def _is_too_early_for_movie(post: dict[str, Any], movie_year: int, release_date: str = "") -> bool:
    """Reject pre-release hype posts created long before the movie actually released."""
    created_utc = int(post.get("created_utc") or 0)
    if created_utc <= 0 or movie_year < 2000:
        return False

    post_dt = datetime.datetime.fromtimestamp(created_utc, datetime.timezone.utc)
    if release_date and re.match(r"^\d{4}-\d{2}-\d{2}$", release_date) and not release_date.endswith("-01-01"):
        try:
            rel_dt = datetime.datetime.strptime(release_date, "%Y-%m-%d").replace(tzinfo=datetime.timezone.utc)
            # Allow threads posted up to 7 days before official release (overseas premieres / early shows)
            if post_dt < rel_dt - datetime.timedelta(days=10):
                return True
        except ValueError:
            pass
    else:
        # Without exact release date, reject posts from years strictly before movie_year
        # (allow late December of prior year for Jan 1 releases)
        if post_dt.year < movie_year - 1 or (post_dt.year == movie_year - 1 and post_dt.month < 12):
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

    # Huge preference for the movie's primary language subreddit!
    if primary_sub and sub_l == primary_sub.lower():
        rank += 120.0

    # Massive preference for the single official review megathread!
    if is_official_review_megathread(post):
        rank += 180.0

    flair_l = (post.get("link_flair_text") or "").strip().lower()
    if flair_l in {"review", "reviews", "ott", "discussion"}:
        rank += 45.0

    for w in REVIEW_SIGNAL_WORDS:
        if w in title_l:
            rank += 14.0
    if "megathread" in title_l or "official discussion" in title_l:
        rank += 45.0
    if "review" in title_l:
        rank += 30.0
    if "ott" in title_l:
        rank += 15.0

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

    # Prefer direct top-level reviews; only mix in depth-1 replies when top-level reviews are scarce
    return top_level if len(top_level) >= 8 else (top_level + depth_one)


def _clean_comments(raw_comments: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    questions_fallback: list[dict[str, Any]] = []
    seen_bodies: set[str] = set()

    # Sort by score desc, breaking ties by comment substance length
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
        # Strip excess whitespace & truncate long walls of text
        body = re.sub(r"\s+", " ", body)[:520]
        # Skip pure URL / GIF / image-only comments with no review text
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
        # Deprioritize pure "how is the movie?" questions vs actual viewer reviews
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
        self._max_arctic_adhoc_searches = int(settings["reddit"].get("max_arctic_adhoc_searches_per_run", 20))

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
                # Keep up to 220 newest/richest review megathreads per subreddit
                ordered = sorted(
                    posts,
                    key=lambda p: (int(p.get("created_utc") or 0), int(p.get("num_comments") or 0)),
                    reverse=True,
                )[:220]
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
        # When original_language is unknown, search the 5 main language subreddits FIRST (never alphabetical!)
        return list(self.all_subs)

    def preload_live_feeds(self) -> None:
        """Preload official review megathreads (with disk cache) + latest posts across subreddits."""
        if self._live_feed_loaded:
            return

        # 0. Seed from persisted megathread cache so transient Arctic Shift 422s never lose known threads
        self._load_megathread_cache()
        by_sub_and_id: dict[str, dict[str, dict[str, Any]]] = {}
        for sub, posts in self._megathreads_by_sub.items():
            by_sub_and_id[sub] = {
                str(p["id"]): p for p in posts if p.get("id") and not is_promo_or_noise_post(p)
            }

        # 1. Preload official review megathread index FIRST (highest signal; avoids burning rate budget on feeds first)
        now = datetime.datetime.now(datetime.timezone.utc)
        added_mega = 0
        for sub, extra_params, months_back in OFFICIAL_MEGATHREAD_PRELOAD_SPECS:
            if sub not in self.all_subs:
                continue
            params: dict[str, Any] = {
                "subreddit": sub,
                "limit": 100,
                "sort": "desc",
                **extra_params,
            }
            if months_back > 0:
                after_dt = now - datetime.timedelta(days=months_back * 30)
                params["after"] = after_dt.strftime("%Y-%m-%d")

            data = self.http.get_json(
                ARCTIC_POSTS_URL,
                params=params,
                min_delay=2.0,
                retries=3,
                timeout=18,
                max_backoff=20.0,
            )
            posts = (data or {}).get("data") or []
            sub_map = by_sub_and_id.setdefault(sub, {})
            new_for_spec = 0
            for p in posts:
                pid = str(p.get("id") or "")
                if not pid or is_promo_or_noise_post(p):
                    continue
                if pid not in sub_map:
                    new_for_spec += 1
                # Always keep the freshest copy with updated score/num_comments
                sub_map[pid] = p
            added_mega += new_for_spec
            log.info(
                "Arctic Shift megathread index r/%s (%s): fetched %d (+%d new, %d total cached)",
                sub,
                extra_params,
                len(posts),
                new_for_spec,
                len(sub_map),
            )

        self._megathreads_by_sub = {sub: list(mp.values()) for sub, mp in by_sub_and_id.items()}
        total_mega = sum(len(v) for v in self._megathreads_by_sub.values())
        if total_mega > 0:
            self._save_megathread_cache()

        # 2. Fast latest posts per subreddit (no text scan, ~0.3s each)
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
        """Match a movie against both the preloaded official megathread index and live feeds."""
        raw_by_id: dict[str, dict[str, Any]] = {}
        subreddits = self._target_subreddits(candidate)

        for sub in subreddits:
            for pool_name, posts in (
                ("arctic_shift_megathread", self._megathreads_by_sub.get(sub, [])),
                ("arctic_shift", self._live_feed_by_sub.get(sub, [])),
            ):
                for post in posts:
                    pid = str(post.get("id") or "")
                    if not pid or pid in raw_by_id:
                        continue
                    if is_promo_or_noise_post(post):
                        continue
                    if _is_too_early_for_movie(post, candidate.year, candidate.release_date):
                        continue
                    if _title_matches(
                        candidate.title,
                        post.get("title") or "",
                        candidate.year,
                        cast=candidate.cast,
                        director=candidate.director,
                        selftext=post.get("selftext") or "",
                        flair=post.get("link_flair_text") or "",
                    ):
                        if int(post.get("num_comments") or 0) >= 2:
                            post_copy = dict(post)
                            post_copy["_source"] = pool_name
                            raw_by_id[pid] = post_copy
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
        # 1. Best source: Arctic Shift /api/comments/tree returns top-level comments with real scores!
        tree_data = self.http.get_json(
            ARCTIC_COMMENTS_TREE_URL,
            params={"link_id": post_id, "limit": 200},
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

        # 2. Fallback: Arctic Shift flat comments search (sort=desc avoids timeouts on huge threads)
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

        # 3. Historical fallback: PullPush comments (for older archive threads)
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

    def _search_arctic_primary(self, candidate: MovieCandidate, primary_sub: str) -> list[dict[str, Any]]:
        """Targeted Arctic Shift title search on the primary subreddit (essential for post-Oct-2026 titles)."""
        if (
            self._arctic_search_calls >= self._max_arctic_adhoc_searches
            or self._arctic_search_consecutive_fails >= 3
        ):
            return []

        variants = _title_variants(candidate.title)
        query = re.sub(r"\s*&\s*", " ", variants[0]).strip()
        if not query or len(_norm(query)) < 3:
            return []

        self._arctic_search_calls += 1
        data = self.http.get_json(
            ARCTIC_POSTS_URL,
            params={
                "subreddit": primary_sub,
                "title": query,
                "limit": 25,
                "sort": "desc",
            },
            min_delay=2.0,
            retries=1,
            timeout=14,
        )
        if data is None:
            self._arctic_search_consecutive_fails += 1
            return []
        self._arctic_search_consecutive_fails = 0

        matches: list[dict[str, Any]] = []
        for post in data.get("data") or []:
            if is_promo_or_noise_post(post):
                continue
            if _is_too_early_for_movie(post, candidate.year, candidate.release_date):
                continue
            if _title_matches(
                candidate.title,
                post.get("title") or "",
                candidate.year,
                cast=candidate.cast,
                director=candidate.director,
                selftext=post.get("selftext") or "",
                flair=post.get("link_flair_text") or "",
            ):
                if int(post.get("num_comments") or 0) >= 3:
                    post_copy = dict(post)
                    post_copy["_source"] = "arctic_shift_search"
                    matches.append(post_copy)
        return matches

    def _search_pullpush(self, candidate: MovieCandidate, subreddits: list[str]) -> list[dict[str, Any]]:
        """Search PullPush historical archive (primary subreddit first; re-hydrates stale stats)."""
        raw_matches: list[dict[str, Any]] = []
        variants = _title_variants(candidate.title)
        pp_query = re.sub(r"\s*&\s*", " ", variants[0]).strip()
        if not pp_query:
            return []

        # When original language is known, check primary_sub first, then 1 fallback;
        # when unknown, check up to 3 primary language subs instead of only ChitraLoka/IndianCinema.
        sub_limit = 2 if candidate.original_language else 3

        for sub in subreddits[:sub_limit]:
            # Prefer title= search first (far cleaner than full-body q=); fallback to q= if empty
            posts: list[dict[str, Any]] = []
            for param_key in ("title", "q"):
                data = self.http.get_json(
                    PULLPUSH_POSTS_URL,
                    params={
                        "subreddit": sub,
                        param_key: pp_query,
                        "size": 20,
                        "sort": "desc",
                        "sort_type": "score",
                    },
                    min_delay=3.2,
                    retries=2,
                    timeout=12,
                )
                posts = (data or {}).get("data") or []
                if posts:
                    break

            sub_hits: list[dict[str, Any]] = []
            for post in posts:
                if is_promo_or_noise_post(post):
                    continue
                if _is_too_early_for_movie(post, candidate.year, candidate.release_date):
                    continue
                if _title_matches(
                    candidate.title,
                    post.get("title") or "",
                    candidate.year,
                    cast=candidate.cast,
                    director=candidate.director,
                    selftext=post.get("selftext") or "",
                    flair=post.get("link_flair_text") or "",
                ):
                    post_copy = dict(post)
                    post_copy["_source"] = "pullpush"
                    sub_hits.append(post_copy)

            if sub_hits:
                # Re-hydrate PullPush hits via Arctic Shift /api/posts/ids to get real up-to-date
                # comment counts, scores, and flairs (fixes PullPush's stale score=1/cmts=1 on 2026 posts!)
                sub_hits = self._rehydrate_posts_from_arctic(sub_hits)
                for p in sub_hits:
                    if not is_promo_or_noise_post(p) and int(p.get("num_comments") or 0) >= 3:
                        raw_matches.append(p)

            # Stop early if we already found the primary subreddit's official megathread!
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

        # Layer 1: In-memory match against preloaded official megathread index + live feeds
        raw_by_id = self._in_memory_matches(candidate)

        has_primary_official = any(
            is_official_review_megathread(p)
            and (not primary_sub or (p.get("subreddit") or "").lower() == primary_sub.lower())
            and int(p.get("num_comments") or 0) >= 8
            for p in raw_by_id.values()
        )

        # Layer 2A: For recent releases missing from preloaded megathreads, run targeted Arctic Shift
        # search on the primary subreddit (PullPush stopped indexing on Oct 13, 2026!)
        if not has_primary_official and primary_sub and candidate.year >= 2025:
            for post in self._search_arctic_primary(candidate, primary_sub):
                pid = str(post.get("id") or "")
                if pid and pid not in raw_by_id:
                    raw_by_id[pid] = post
            has_primary_official = any(
                is_official_review_megathread(p)
                and (p.get("subreddit") or "").lower() == primary_sub.lower()
                and int(p.get("num_comments") or 0) >= 8
                for p in raw_by_id.values()
            )

        # Layer 2B: Historical archive search via PullPush (great for 2000..Oct-2026 films)
        if not has_primary_official and len(raw_by_id) < 2:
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

            # Single main official review megathread found with rich comments -> stop here!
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
