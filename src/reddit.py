"""3-layer Reddit evidence collector designed to work reliably on GitHub Actions.

Layer 1: Arctic Shift live feed (up-to-the-minute posts without slow full-text scans)
Layer 2: PullPush historical archive search (full keyword search + top comments)
Layer 3: Relevance ranking prioritizing actual review / megathread / OTT discussions
"""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import Any, Optional

from .http_utils import PoliteSession
from .models import MovieCandidate, RedditThread

log = logging.getLogger(__name__)

ARCTIC_POSTS_URL = "https://arctic-shift.photon-reddit.com/api/posts/search"
ARCTIC_COMMENTS_URL = "https://arctic-shift.photon-reddit.com/api/comments/search"
PULLPUSH_POSTS_URL = "https://api.pullpush.io/reddit/search/submission/"
PULLPUSH_COMMENTS_URL = "https://api.pullpush.io/reddit/search/comment/"

REVIEW_SIGNAL_WORDS = {
    "review", "reviews", "megathread", "discussion", "ott", "watched", "watching",
    "thoughts", "opinion", "worth", "recommend", "recommendation", "underrated",
    "entertaining", "family", "hilarious", "masterpiece", "boring", "disappointing",
    "verdict", "spoilers", "spoiler", "thread",
}

NOISE_SIGNAL_WORDS = {
    "box office", "collection", "crore", "trailer", "teaser", "first look",
    "poster", "shoot", "shooting", "rumor", "rumour", "announced", "announcement",
    "budget", "day 1", "pre-sales", "booking", "ticket", "song promo", "glimpse",
}

# Short/ambiguous titles that need stricter matching in Reddit titles
COMMON_SHORT_WORDS = {
    "2018", "96", "dia", "pk", "arm", "rrr", "queen", "doctor", "dada", "bala",
    "good night", "dragon", "blink", "lucia", "jersey", "animal", "jailer",
    "vikram", "manam", "scene", "anna", "aura", "cult", "vibe", "spark", "retro",
    "hero", "king", "love", "game", "family", "home", "life", "dream", "light",
}

GENERIC_SCENE_MODIFIERS = (
    r"(?:best|worst|favorite|favourite|fight|action|comedy|climax|intro|entry|"
    r"interval|opening|ending|final|last|first|second|third|one|that|this|every|"
    r"any|some|post\s+credit|mid\s+credit|end\s+credit|deleted|emotional|romantic|"
    r"iconic|goosebumps|mass|cringe|sad|funny|horror|scary|hospital|court|bar|"
    r"train|bus|car|chase|death|murder|kiss|item|dance|song|love|family|epic|"
    r"single|whole|entire|crazy|wild|insane|brutal|violent|funny|hilarious)\s+scene\b"
)
GENERIC_SCENE_RE = re.compile(GENERIC_SCENE_MODIFIERS, re.I)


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


def _title_matches(
    movie_title: str,
    post_title: str,
    movie_year: int,
    *,
    cast: Optional[list[str]] = None,
    director: str = "",
    selftext: str = "",
) -> bool:
    norm_movie = _norm(movie_title)
    norm_post = _norm(post_title)
    if not norm_movie or len(norm_movie) < 2:
        return False

    # Build word-boundary regex for exact phrase match
    pattern = r"(?:^|\s)" + re.escape(norm_movie) + r"(?:$|\s)"
    if not re.search(pattern, norm_post):
        return False

    # For very short or ambiguous titles (like "Scene", "Cult", "2018", "96", "Doctor", "Queen"),
    # require strict movie/cast/OTT context and reject generic cinema noun phrases like "fight scene".
    if len(norm_movie) <= 5 or norm_movie in COMMON_SHORT_WORDS:
        credits = _credit_tokens(cast, director)
        combined = f"{norm_post} {_norm(selftext[:400])}" if selftext else norm_post
        combined_words = set(combined.split())
        has_credit = bool(credits and (credits & combined_words))
        has_year = str(movie_year) in norm_post

        if norm_movie == "scene":
            # Guard against "best fight scene", "climax scene", "that scene", etc.
            if GENERIC_SCENE_RE.search(norm_post) and not has_credit:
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
            return has_credit or has_direct_phrase or has_year or has_streaming_title

        has_context = any(
            w in norm_post
            for w in (
                "movie", "film", "review", "megathread", "ott", "watched",
                "discussion", "spoiler", "verdict", "netflix", "prime", "hotstar",
            )
        )
        return has_credit or has_year or has_context

    return True


def _rank_thread(post: dict[str, Any], movie_year: int) -> float:
    title_l = (post.get("title") or "").lower()
    num_comments = int(post.get("num_comments") or 0)
    score = int(post.get("score") or 0)

    rank = min(num_comments, 200) * 0.4 + min(max(score, 0), 500) * 0.1

    for w in REVIEW_SIGNAL_WORDS:
        if w in title_l:
            rank += 25.0
    if "megathread" in title_l or "official discussion" in title_l:
        rank += 50.0
    if "review" in title_l:
        rank += 35.0
    if "ott" in title_l:
        rank += 20.0

    for w in NOISE_SIGNAL_WORDS:
        if w in title_l:
            rank -= 30.0

    # Slight penalty for posts from years before the movie released (hype/casting rumors)
    created_utc = int(post.get("created_utc") or 0)
    if created_utc > 0 and movie_year >= 2000:
        import datetime
        post_year = datetime.datetime.fromtimestamp(created_utc, datetime.timezone.utc).year
        if post_year < movie_year:
            rank -= 60.0

    return rank


def _clean_comments(raw_comments: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    seen_bodies: set[str] = set()
    # Sort by score desc
    sorted_raw = sorted(raw_comments, key=lambda c: int(c.get("score") or 0), reverse=True)
    for c in sorted_raw:
        author = (c.get("author") or "").lower()
        body = (c.get("body") or "").strip()
        if author in {"automoderator", "[deleted]", "deleted", "bot"}:
            continue
        if not body or body in {"[deleted]", "[removed]"} or len(body) < 25:
            continue
        # Strip excessive whitespace/quotes & truncate long walls of text
        body = re.sub(r"\s+", " ", body)[:500]
        key = body[:60].lower()
        if key in seen_bodies:
            continue
        seen_bodies.add(key)
        cleaned.append(
            {
                "score": int(c.get("score") or 0),
                "body": body,
            }
        )
        if len(cleaned) >= limit:
            break
    return cleaned


def _clean_search_title(title: str) -> str:
    """Strip long subtitles after ':' or ' - ' for sharper Reddit search matching."""
    t = title.strip()
    if " - " in t:
        t = t.split(" - ")[0].strip()
    if ":" in t and len(t) > 22:
        t = t.split(":")[0].strip()
    return t


class RedditCollector:
    """Fetches real Indian cinema Reddit threads & top comments without hitting 403s."""

    def __init__(self, http: PoliteSession, settings: dict[str, Any]):
        self.http = http
        self.settings = settings
        self.subs_by_lang: dict[str, list[str]] = settings["reddit"]["subreddits_by_language"]
        self.all_subs = sorted({s for subs in self.subs_by_lang.values() for s in subs})
        self.arctic_limit = int(settings["reddit"].get("arctic_shift_posts_per_sub", 120))
        self.max_threads = int(settings["reddit"].get("max_threads_per_movie", 4))
        self.max_comments = int(settings["reddit"].get("max_comments_per_thread", 12))
        self._live_feed_by_sub: dict[str, list[dict[str, Any]]] = {}
        self._live_feed_loaded = False

    def preload_live_feeds(self) -> None:
        """Fetch latest posts per Indian movie subreddit via Arctic Shift (fast, no text scan)."""
        if self._live_feed_loaded:
            return
        total = 0
        for sub in self.all_subs:
            data = self.http.get_json(
                ARCTIC_POSTS_URL,
                params={"subreddit": sub, "limit": min(self.arctic_limit, 100), "sort": "desc"},
                min_delay=0.9,
                retries=2,
            )
            posts = (data or {}).get("data") or []
            self._live_feed_by_sub[sub] = posts
            total += len(posts)
            log.info("Arctic Shift live feed r/%s: %d recent posts", sub, len(posts))
        self._live_feed_loaded = True
        log.info("Preloaded %d live Reddit posts across %d subreddits", total, len(self.all_subs))

    def _target_subreddits(self, candidate: MovieCandidate) -> list[str]:
        if candidate.original_language and candidate.original_language in self.subs_by_lang:
            return self.subs_by_lang[candidate.original_language]
        return list(self.all_subs)

    def estimate_live_buzz(self, candidate: MovieCandidate) -> tuple[int, int]:
        """Fast in-memory buzz count (matching_posts, total_comments) from preloaded live feeds."""
        self.preload_live_feeds()
        base_title = _clean_search_title(candidate.title)
        seen_ids: set[str] = set()
        total_comments = 0
        for sub in self._target_subreddits(candidate):
            for post in self._live_feed_by_sub.get(sub, []):
                pid = str(post.get("id") or "")
                if not pid or pid in seen_ids:
                    continue
                if _title_matches(
                    base_title,
                    post.get("title") or "",
                    candidate.year,
                    cast=candidate.cast,
                    director=candidate.director,
                    selftext=post.get("selftext") or "",
                ):
                    seen_ids.add(pid)
                    total_comments += int(post.get("num_comments") or 0)
        return len(seen_ids), total_comments

    def _fetch_comments(self, post_id: str, source: str) -> list[dict[str, Any]]:
        # Arctic Shift comments endpoint is fast (~0.4s) for both recent & historical posts
        raw: list[dict[str, Any]] = []
        data = self.http.get_json(
            ARCTIC_COMMENTS_URL,
            params={"link_id": post_id, "limit": 25},
            min_delay=0.5,
            retries=1,
            timeout=10,
        )
        raw = (data or {}).get("data") or []
        if not raw and source == "pullpush":
            data = self.http.get_json(
                PULLPUSH_COMMENTS_URL,
                params={"link_id": post_id, "size": 20, "sort": "desc", "sort_type": "score"},
                min_delay=3.2,
                retries=2,
                timeout=12,
            )
            raw = (data or {}).get("data") or []
        return _clean_comments(raw, self.max_comments)

    def _search_pullpush(self, candidate: MovieCandidate, subreddits: list[str]) -> list[dict[str, Any]]:
        matches: list[dict[str, Any]] = []
        base_title = _clean_search_title(candidate.title)
        # Drop '&' in query string so PullPush matches both "Vishwanath & Sons" and "Vishwanath and Sons"
        pp_query = re.sub(r"\s*&\s*", " ", base_title).strip()

        # PullPush enforces ~15 req/min; stay well below with 3.2s pacing and primary-sub-first search
        for sub in subreddits[:2]:
            data = self.http.get_json(
                PULLPUSH_POSTS_URL,
                params={
                    "subreddit": sub,
                    "q": pp_query,
                    "size": 12,
                    "sort": "desc",
                    "sort_type": "score",
                },
                min_delay=3.2,
                retries=2,
                timeout=12,
            )
            for post in (data or {}).get("data") or []:
                ptitle = post.get("title") or ""
                ptitle_l = ptitle.lower()
                # Skip pure pre-release promo noise (teasers/trailers/posters) unless it's a review/OTT thread
                is_promo = any(w in ptitle_l for w in ("teaser", "trailer", "first look", "poster", "glimpse", "song promo"))
                is_review = any(w in ptitle_l for w in ("review", "megathread", "discussion", "ott", "watched", "verdict"))
                if is_promo and not is_review:
                    continue
                if _title_matches(
                    base_title,
                    ptitle,
                    candidate.year,
                    cast=candidate.cast,
                    director=candidate.director,
                    selftext=post.get("selftext") or "",
                ):
                    if int(post.get("num_comments") or 0) >= 3:
                        post["_source"] = "pullpush"
                        matches.append(post)
            if len(matches) >= 2:
                break
        return matches

    def collect_for_movie(self, candidate: MovieCandidate) -> list[RedditThread]:
        """Collect top ranked Reddit review/discussion threads + top comments for a movie."""
        self.preload_live_feeds()
        subreddits = self._target_subreddits(candidate)
        raw_by_id: dict[str, dict[str, Any]] = {}

        # Layer 1: Match against today-fresh Arctic Shift live feed
        base_title = _clean_search_title(candidate.title)
        for sub in subreddits:
            for post in self._live_feed_by_sub.get(sub, []):
                if _title_matches(
                    base_title,
                    post.get("title") or "",
                    candidate.year,
                    cast=candidate.cast,
                    director=candidate.director,
                    selftext=post.get("selftext") or "",
                ):
                    pid = str(post.get("id") or "")
                    if pid and int(post.get("num_comments") or 0) >= 2:
                        post_copy = dict(post)
                        post_copy["_source"] = "arctic_shift"
                        raw_by_id[pid] = post_copy

        # Layer 2: Deep search via PullPush archive if live feed didn't already yield >= 2 threads
        if len(raw_by_id) < 2:
            for post in self._search_pullpush(candidate, subreddits):
                pid = str(post.get("id") or "")
                if pid and pid not in raw_by_id:
                    raw_by_id[pid] = post

        if not raw_by_id:
            return []

        # Rank threads to pick genuine review/OTT discussions over trailer/box-office noise
        ranked = sorted(
            raw_by_id.values(),
            key=lambda p: _rank_thread(p, candidate.year),
            reverse=True,
        )[: self.max_threads]

        threads: list[RedditThread] = []
        for post in ranked:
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
                )
            )

        return threads
