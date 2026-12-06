"""Main pipeline CLI for Amma's Cinema Nuvio/Stremio addon."""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

from .catalog_builder import build_static_addon
from .discover import MovieDiscoverer, merge_candidate, normalize_title
from .http_utils import PoliteSession
from .models import MovieCandidate
from .reddit import RedditCollector
from .scorer import MovieScorer

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
DOCS_DIR = ROOT / "docs"
CACHE_PATH = DATA_DIR / "movie_cache.json"

log = logging.getLogger("amma_ott")


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _needs_scoring(
    cached_entry: dict[str, Any] | None,
    candidate: MovieCandidate,
    settings: dict[str, Any],
    *,
    force_rescore: bool = False,
    using_llm: bool = True,
) -> bool:
    if force_rescore or not cached_entry:
        return True
    score = cached_entry.get("score") or {}
    if not score or "scored_at" not in score:
        return True
    # Upgrade heuristic-scored entries once a real GEMINI_API_KEY is available
    if using_llm and score.get("scored_with") == "heuristic":
        return True

    try:
        scored_dt = datetime.datetime.fromisoformat(score["scored_at"].replace("Z", "+00:00"))
    except ValueError:
        return True

    age_days = (datetime.datetime.now(datetime.timezone.utc) - scored_dt).days
    low_evidence_days = int(settings["scoring"].get("rescore_after_days_if_low_evidence", 14))
    general_days = int(settings["scoring"].get("rescore_after_days_general", 120))

    # Re-check recent movies that had sparse Reddit reviews once OTT discussions mature
    if candidate.is_recent_ott and int(score.get("evidence_threads") or 0) < 2 and age_days >= low_evidence_days:
        return True
    if age_days >= general_days:
        return True
    return False


def _recent_priority_score(c: MovieCandidate, current_year: int) -> float:
    """Rank recent Indian OTT candidates by real audience buzz, JustWatch Trending, and quality."""
    score = 0.0
    # 1. Live Reddit buzz across Indian movie subreddits (strongest organic signal!)
    score += min(int(c.reddit_buzz_posts or 0), 6) * 20.0
    score += min(int(c.reddit_buzz_comments or 0), 200) * 0.25

    # 2. JustWatch India Trending / Popular rank (#1..#80)
    if c.trending_rank is not None:
        score += max(0.0, 120.0 - float(c.trending_rank) * 1.4)

    # 3. IMDb popularity (log-scaled votes prevent 50-vote dumps from beating real hits)
    votes = int(c.imdb_votes or 0)
    if votes > 0:
        score += math.log10(max(1, votes)) * 18.0

    # 4. IMDb quality signal (only trust rating once meaningful votes exist)
    rating = float(c.imdb_rating or 0.0)
    if rating > 0 and votes >= 300:
        if rating >= 7.0:
            score += (rating - 6.0) * 14.0
        elif rating < 5.5:
            score -= 45.0

    # 5. Gentle tiebreakers: confirmed Kannada audio & current-year freshness
    if c.kannada_audio_confirmed:
        score += 10.0
    if c.year >= current_year:
        score += 8.0
    return score


def _select_balanced_batch(to_score: list[MovieCandidate], max_score: int) -> list[MovieCandidate]:
    """Balance scoring budget between buzzing recent OTT releases and multi-language classics."""
    if len(to_score) <= max_score:
        return to_score

    current_year = datetime.datetime.now(datetime.timezone.utc).year
    recent = [c for c in to_score if c.is_recent_ott]
    classics = [c for c in to_score if not c.is_recent_ott]

    recent.sort(
        key=lambda c: (
            _recent_priority_score(c, current_year),
            int(c.imdb_votes or 0),
            float(c.imdb_rating or 0),
        ),
        reverse=True,
    )

    # Interleave classics across languages so Kannada, Telugu, Hindi, Malayalam & Tamil all get covered
    lang_order = ["kn", "te", "hi", "ml", "ta", None]
    by_lang: dict[str | None, list[MovieCandidate]] = {k: [] for k in lang_order}
    for c in classics:
        key = c.original_language if c.original_language in by_lang else None
        by_lang[key].append(c)
    for bucket in by_lang.values():
        bucket.sort(
            key=lambda c: (
                1 if c.is_evergreen_seed else 0,
                1 if c.kannada_audio_confirmed else 0,
                float(c.imdb_rating or 0),
                int(c.imdb_votes or 0),
            ),
            reverse=True,
        )

    interleaved_classics: list[MovieCandidate] = []
    while any(by_lang.values()):
        for k in lang_order:
            if by_lang[k]:
                interleaved_classics.append(by_lang[k].pop(0))

    recent_quota = int(round(max_score * 0.6)) if max_score >= 20 else (max_score // 2)
    picked_recent = recent[:recent_quota]
    remaining = max_score - len(picked_recent)
    picked_classics = interleaved_classics[:remaining]

    # Backfill if either side had fewer candidates than its quota
    picked = picked_recent + picked_classics
    if len(picked) < max_score:
        leftovers = recent[len(picked_recent):] + interleaved_classics[len(picked_classics):]
        picked.extend(leftovers[: max_score - len(picked)])
    return picked


def run_pipeline(args: argparse.Namespace) -> int:
    settings = _load_json(CONFIG_DIR / "settings.json", {})
    overrides = _load_json(CONFIG_DIR / "overrides.json", {})
    seeds_doc = _load_json(CONFIG_DIR / "evergreen_seeds.json", {"seeds": []})
    cache: dict[str, dict[str, Any]] = _load_json(CACHE_PATH, {})

    if args.rebuild_only:
        log.info("Rebuild-only mode: regenerating docs/ from %d cached movies", len(cache))
        summary = build_static_addon(cache, settings, overrides, DOCS_DIR)
        log.info("Done! Catalog counts: %s", summary)
        return 0

    http = PoliteSession()
    discoverer = MovieDiscoverer(http, settings, overrides)
    reddit = RedditCollector(http, settings)
    scorer = MovieScorer(settings, overrides, use_llm=not args.no_llm)

    cached_seed_titles = (
        {
            normalize_title((entry.get("candidate") or {}).get("title") or "")
            for entry in cache.values()
            if (entry.get("candidate") or {}).get("is_evergreen_seed")
        }
        if not args.force_rescore
        else set()
    )

    cached_audio_hints: dict[str, dict[str, Any]] = {}
    for iid, entry in cache.items():
        cd = entry.get("candidate") or {}
        if cd.get("audio_languages"):
            cached_audio_hints[iid] = {
                "audio_languages": cd.get("audio_languages") or [],
                "kannada_audio_confirmed": bool(cd.get("kannada_audio_confirmed")),
                "kannada_audio_source": cd.get("kannada_audio_source") or "",
                "original_language": cd.get("original_language"),
                "original_language_authoritative": bool(cd.get("original_language_authoritative")),
            }

    candidates = discoverer.discover_all(
        seeds_doc.get("seeds", []),
        include_seeds=not args.skip_seeds,
        max_seeds=args.max_seeds,
        cached_seed_titles=cached_seed_titles,
        cached_audio_hints=cached_audio_hints,
    )

    # Refresh OTT/audio metadata for already-cached movies so OTT availability stays current
    to_score: list[MovieCandidate] = []
    for imdb_id, cand in candidates.items():
        cached = cache.get(imdb_id)
        if cached:
            # Preserve existing poster/description if richer, update live OTT & audio flags
            old_cand_dict = cached.get("candidate") or {}
            if old_cand_dict.get("poster") and not cand.poster:
                cand.poster = old_cand_dict["poster"]
            if old_cand_dict.get("description") and not cand.description:
                cand.description = old_cand_dict["description"]
            if old_cand_dict.get("original_language") and not cand.original_language:
                cand.original_language = old_cand_dict["original_language"]
            if old_cand_dict.get("kannada_audio_confirmed") and not cand.kannada_audio_confirmed:
                cand.kannada_audio_confirmed = True
                cand.kannada_audio_source = old_cand_dict.get("kannada_audio_source", "")
            cached["candidate"] = cand.to_dict()

        if _needs_scoring(
            cached,
            cand,
            settings,
            force_rescore=args.force_rescore,
            using_llm=scorer.client is not None,
        ):
            to_score.append(cand)

    # Also upgrade previously cached evergreen seeds if switching from heuristic -> Gemini
    if scorer.client is not None:
        seen_to_score = {c.imdb_id for c in to_score}
        for imdb_id, entry in cache.items():
            if imdb_id in seen_to_score:
                continue
            cand_dict = entry.get("candidate") or {}
            if not cand_dict.get("imdb_id"):
                continue
            cand = MovieCandidate.from_dict(cand_dict)
            if _needs_scoring(entry, cand, settings, force_rescore=args.force_rescore, using_llm=True):
                to_score.append(cand)

    # Preload live Reddit feeds once so recent OTT hits buzzing on Reddit shoot to the top of the queue
    if to_score:
        reddit.preload_live_feeds()
        for cand in to_score:
            if cand.is_recent_ott:
                posts, comments = reddit.estimate_live_buzz(cand)
                cand.reddit_buzz_posts = posts
                cand.reddit_buzz_comments = comments

    max_score = args.max_score if args.max_score is not None else int(
        settings["discovery"].get("max_new_candidates_to_score_per_run", 75)
    )
    batch = _select_balanced_batch(to_score, max_score)
    recent_in_batch = [c for c in batch if c.is_recent_ott]
    log.info(
        "Found %d candidates needing scoring; scoring top %d this run (%d recent, %d classics; cache has %d movies)",
        len(to_score),
        len(batch),
        len(recent_in_batch),
        len(batch) - len(recent_in_batch),
        len(cache),
    )
    if recent_in_batch:
        top_preview = ", ".join(
            f"{c.title} ({c.year}) [rank={c.trending_rank or '-'}, buzz={c.reddit_buzz_posts}]"
            for c in recent_in_batch[:10]
        )
        log.info("Top prioritized recent OTT picks: %s", top_preview)

    approved_this_run = 0
    chunk_size = scorer.batch_size
    done_count = 0

    for start in range(0, len(batch), chunk_size):
        chunk_cands = batch[start : start + chunk_size]
        chunk_inputs = []
        for cand in chunk_cands:
            discoverer.enrich_with_tmdb_and_cinemeta(cand)
            threads = reddit.collect_for_movie(cand)
            chunk_inputs.append((cand, threads))

        scores_by_id = scorer.score_batch(chunk_inputs)

        for cand, threads in chunk_inputs:
            done_count += 1
            mom_score = scores_by_id[cand.imdb_id]
            cache[cand.imdb_id] = {
                "candidate": cand.to_dict(),
                "reddit_threads": [t.to_dict() for t in threads],
                "score": mom_score.to_dict(),
            }

            status = "APPROVED" if mom_score.approved else f"REJECTED ({mom_score.reject_reason})"
            if mom_score.approved:
                approved_this_run += 1
            log.info(
                "[%d/%d] %s (%s) [%s] -> Reddit %.1f | MomFit %.1f | via=%s | threads=%d | %s",
                done_count,
                len(batch),
                cand.title,
                cand.year,
                (cand.original_language or "?").upper(),
                mom_score.reddit_score,
                mom_score.mom_fit_score,
                mom_score.scored_with,
                len(threads),
                status,
            )

        # Checkpoint cache after every batch so progress is always preserved
        _save_json(CACHE_PATH, cache)

    _save_json(CACHE_PATH, cache)
    summary = build_static_addon(cache, settings, overrides, DOCS_DIR)
    log.info(
        "Pipeline complete! Scored=%d (approved=%d) | Total cached=%d | Catalogs=%s",
        len(batch),
        approved_this_run,
        len(cache),
        summary,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Amma's Cinema — Reddit-curated Nuvio catalog pipeline")
    parser.add_argument("--rebuild-only", action="store_true", help="Only rebuild docs/ from movie_cache.json")
    parser.add_argument("--no-llm", action="store_true", help="Use offline heuristic scorer (no Gemini API)")
    parser.add_argument("--force-rescore", action="store_true", help="Ignore cache timestamps and re-score")
    parser.add_argument("--skip-seeds", action="store_true", help="Skip resolving evergreen_seeds.json")
    parser.add_argument("--max-seeds", type=int, default=None, help="Limit number of evergreen seeds to resolve")
    parser.add_argument("--max-score", type=int, default=None, help="Limit number of new movies to score this run")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose debug logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    return run_pipeline(args)


if __name__ == "__main__":
    sys.exit(main())
