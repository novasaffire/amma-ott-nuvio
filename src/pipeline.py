"""Main pipeline CLI for Amma's Cinema Nuvio/Stremio addon."""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Optional

from .catalog_builder import build_static_addon
from .discover import MovieDiscoverer, check_audio_eligibility, merge_candidate, normalize_title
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
    has_new_official_thread: bool = False,
) -> bool:
    if force_rescore or not cached_entry:
        return True
    score = cached_entry.get("score") or {}
    if not score or "scored_at" not in score:
        return True
    # Upgrade heuristic-scored entries once a real GEMINI_API_KEY is available
    if using_llm and score.get("scored_with") == "heuristic":
        return True

    # Re-score immediately if a previously Kannada-dub-rejected ml/ta movie NOW has confirmed Kannada audio!
    reject_reason_l = str(score.get("reject_reason") or "").lower()
    if (
        not score.get("approved")
        and candidate.kannada_audio_confirmed
        and "without confirmed kannada" in reject_reason_l
    ):
        return True

    # Re-score if previously evaluated WITHOUT an official main review megathread (e.g. 0 threads
    # or only thin side threads like Jailer 2's 2-comment r/IndianCinema post) and an official
    # main review megathread (or r/ChitraLoka review thread) is now available in the preloaded index!
    had_official = any(
        bool(t.get("is_official_megathread"))
        for t in (cached_entry.get("reddit_threads") or [])
    )
    if using_llm and has_new_official_thread and not had_official:
        return True

    try:
        scored_dt = datetime.datetime.fromisoformat(score["scored_at"].replace("Z", "+00:00"))
    except ValueError:
        return True

    age_days = (datetime.datetime.now(datetime.timezone.utc) - scored_dt).days
    low_evidence_days = int(settings["scoring"].get("rescore_after_days_if_low_evidence", 14))
    general_days = int(settings["scoring"].get("rescore_after_days_general", 120))

    # Re-check recent movies that had sparse Reddit reviews once OTT discussions mature
    if candidate.is_recent_ott and int(score.get("evidence_threads") or 0) < 1 and age_days >= low_evidence_days:
        return True
    if age_days >= general_days:
        return True
    return False


def _recent_priority_score(c: MovieCandidate, current_year: int) -> float:
    """Rank recent Indian OTT candidates with clear 2026 > 2025 > 2024 focus + buzz & quality."""
    score = 0.0

    # 0. Decreasing recency focus: strongly prefer current year (2026) -> prev year (2025) -> 2024
    yr = int(c.year or 0)
    if yr >= current_year:
        score += 60.0
    elif yr == current_year - 1:
        score += 35.0
    elif yr == current_year - 2:
        score += 15.0

    # 1. Live Reddit buzz (official megathreads + live feeds — strongest organic signal!)
    score += min(int(c.reddit_buzz_posts or 0), 6) * 18.0
    score += min(int(c.reddit_buzz_comments or 0), 400) * 0.18

    # 2. JustWatch India Trending / Popular rank (#1..#120)
    if c.trending_rank is not None:
        score += max(0.0, 125.0 - float(c.trending_rank) * 1.1)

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

    # 5. Native Kannada priority (Mom's primary language; r/ChitraLoka & Kannada votes are smaller
    # than pan-India Tamil/Telugu/Hindi subs, so avoid drowning out Kannada OTT hits!)
    if c.original_language == "kn":
        score += 40.0
    elif c.kannada_audio_confirmed:
        score += 10.0
    if c.is_evergreen_seed:
        score += 15.0
    return score


def _select_language_balanced_tier(
    candidates: list[MovieCandidate],
    quota: int,
    sort_key: Any,
) -> tuple[list[MovieCandidate], list[MovieCandidate]]:
    """Pick top candidates for a year tier while guaranteeing all 5 target languages get fair seats.

    First ~55% of the tier's quota is interleaved round-robin across (kn, te, hi, ta, ml) so
    Kannada & regional hits (like Premada Oorali, Su from So) are never crowded out by larger
    pan-India subreddits; remaining slots go to the highest-priority overall hits in the tier.
    """
    if quota <= 0 or not candidates:
        return [], list(candidates)

    ranked_all = sorted(candidates, key=sort_key, reverse=True)
    if len(ranked_all) <= quota:
        return ranked_all, []

    lang_order = ["kn", "te", "hi", "ta", "ml"]
    by_lang: dict[str, list[MovieCandidate]] = {k: [] for k in lang_order}
    for c in ranked_all:
        if c.original_language in by_lang:
            by_lang[c.original_language].append(c)

    picked: list[MovieCandidate] = []
    picked_ids: set[str] = set()

    # Reserve ~55% of tier quota round-robin across the 5 languages (Kannada first!)
    reserved_budget = int(round(quota * 0.55))
    while len(picked) < reserved_budget and any(by_lang.values()):
        for lang in lang_order:
            if len(picked) >= reserved_budget:
                break
            if by_lang[lang]:
                cand = by_lang[lang].pop(0)
                if cand.imdb_id not in picked_ids:
                    picked.append(cand)
                    picked_ids.add(cand.imdb_id)

    # Fill the rest of the tier quota with the highest-scoring overall titles
    for cand in ranked_all:
        if len(picked) >= quota:
            break
        if cand.imdb_id not in picked_ids:
            picked.append(cand)
            picked_ids.add(cand.imdb_id)

    # Sort the chosen tier cleanly by priority score so logging/scoring order starts with top hits
    picked.sort(key=sort_key, reverse=True)
    leftovers = [c for c in ranked_all if c.imdb_id not in picked_ids]
    return picked, leftovers


def _interleave_by_language(
    candidates: list[MovieCandidate],
    sort_key: Any,
) -> list[MovieCandidate]:
    """Interleave candidates across target languages so no single language starves others."""
    lang_order = ["kn", "te", "hi", "ml", "ta", None]
    by_lang: dict[str | None, list[MovieCandidate]] = {k: [] for k in lang_order}
    for c in candidates:
        key = c.original_language if c.original_language in by_lang else None
        by_lang[key].append(c)
    for bucket in by_lang.values():
        bucket.sort(key=sort_key, reverse=True)

    interleaved: list[MovieCandidate] = []
    while any(by_lang.values()):
        for k in lang_order:
            if by_lang[k]:
                interleaved.append(by_lang[k].pop(0))
    return interleaved


def _select_balanced_batch(
    to_score: list[MovieCandidate],
    max_score: int,
    current_year: Optional[int] = None,
) -> list[MovieCandidate]:
    """Allocate scoring budget in decreasing recency order: current year (2026) -> 2025 -> 2024 -> classics.

    Tier quotas (each recent tier also reserves multi-language seats with Kannada first):
      - Current year (e.g. 2026): ~45%
      - Previous year (e.g. 2025): ~25%
      - Two years ago (e.g. 2024): ~15%
      - Older classics (2000-2023): ~15% (language-interleaved)
    Any unused slots automatically roll into remaining candidates in strict decreasing year order.
    """
    if len(to_score) <= max_score:
        return to_score

    ref_year = current_year or datetime.datetime.now(datetime.timezone.utc).year

    tier_y0 = [c for c in to_score if int(c.year or 0) >= ref_year]
    tier_y1 = [c for c in to_score if int(c.year or 0) == ref_year - 1]
    tier_y2 = [c for c in to_score if int(c.year or 0) == ref_year - 2]
    tier_older = [c for c in to_score if int(c.year or 0) < ref_year - 2]

    recent_key = lambda c: (
        _recent_priority_score(c, ref_year),
        int(c.imdb_votes or 0),
        float(c.imdb_rating or 0),
    )
    classic_key = lambda c: (
        1 if c.is_evergreen_seed else 0,
        1 if c.original_language == "kn" else 0,
        1 if c.kannada_audio_confirmed else 0,
        int(c.year or 0),
        float(c.imdb_rating or 0),
        int(c.imdb_votes or 0),
    )
    interleaved_older = _interleave_by_language(tier_older, classic_key)

    q0 = max(1, int(round(max_score * 0.45)))
    q1 = max(1, int(round(max_score * 0.25)))
    q2 = max(1, int(round(max_score * 0.15)))
    q_old = max(0, max_score - q0 - q1 - q2)

    picked_y0, left_y0 = _select_language_balanced_tier(tier_y0, q0, recent_key)
    picked_y1, left_y1 = _select_language_balanced_tier(tier_y1, q1, recent_key)
    picked_y2, left_y2 = _select_language_balanced_tier(tier_y2, q2, recent_key)
    picked_old = interleaved_older[:q_old]

    picked = picked_y0 + picked_y1 + picked_y2 + picked_old
    if len(picked) < max_score:
        # Roll unused quota into newest-first leftovers (2026 -> 2025 -> 2024 -> classics)
        leftovers = left_y0 + left_y1 + left_y2 + interleaved_older[len(picked_old):]
        picked.extend(leftovers[: max_score - len(picked)])

    return picked[:max_score]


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

    # Year-aware cached seed set so same-name remakes (e.g. Drishyam 2013 ml vs 2015 hi) never collide
    cached_seed_titles = (
        {
            (
                normalize_title((entry.get("candidate") or {}).get("title") or ""),
                int((entry.get("candidate") or {}).get("year") or 0),
            )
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

    # Preload live Reddit feeds + official review megathreads ONCE before selecting/scoring
    reddit.preload_live_feeds()

    # Refresh OTT/audio metadata safely for already-cached movies (never dropping verified fields!)
    to_score: list[MovieCandidate] = []
    for imdb_id, cand in candidates.items():
        cached = cache.get(imdb_id)
        if cached:
            old_cand = MovieCandidate.from_dict(cached.get("candidate") or {})
            # Preserve live discovery fields (ott_providers, trending_rank, is_recent_ott) while keeping
            # previously verified language/audio/credits/posters if missing in live discovery.
            merged = merge_candidate(cand, old_cand)
            merged.is_recent_ott = merged.year >= discoverer.recent_cutoff_year
            cand = merged
            cached["candidate"] = cand.to_dict()

        had_official = any(
            bool(t.get("is_official_megathread"))
            for t in ((cached or {}).get("reddit_threads") or [])
        )
        has_new_mega = (
            cached is not None
            and not had_official
            and (
                reddit.has_official_megathread_in_index(cand)
                or (
                    int((cached.get("score") or {}).get("evidence_threads") or 0) == 0
                    and reddit.estimate_live_buzz(cand)[1] >= 10
                )
            )
        )
        if _needs_scoring(
            cached,
            cand,
            settings,
            force_rescore=args.force_rescore,
            using_llm=scorer.client is not None,
            has_new_official_thread=has_new_mega,
        ):
            to_score.append(cand)

    # Also upgrade previously cached eligible movies (e.g. heuristic -> Gemini or newly matched megathread)
    if scorer.client is not None:
        seen_to_score = {c.imdb_id for c in to_score}
        for imdb_id, entry in cache.items():
            if imdb_id in seen_to_score:
                continue
            cand_dict = entry.get("candidate") or {}
            if not cand_dict.get("imdb_id"):
                continue
            cand = MovieCandidate.from_dict(cand_dict)
            # Never re-queue non-Indian ('other') or audio-ineligible cached entries
            audio_ok, _ = check_audio_eligibility(cand, settings, overrides)
            if not audio_ok:
                continue
            had_official = any(
                bool(t.get("is_official_megathread"))
                for t in (entry.get("reddit_threads") or [])
            )
            has_new_mega = (
                not had_official
                and (
                    reddit.has_official_megathread_in_index(cand)
                    or (
                        int((entry.get("score") or {}).get("evidence_threads") or 0) == 0
                        and reddit.estimate_live_buzz(cand)[1] >= 10
                    )
                )
            )
            if _needs_scoring(
                entry,
                cand,
                settings,
                force_rescore=args.force_rescore,
                using_llm=True,
                has_new_official_thread=has_new_mega,
            ):
                to_score.append(cand)

    # Estimate in-memory buzz across preloaded megathreads + live feeds for all 2024-2026 candidates
    for cand in to_score:
        if cand.is_recent_ott or int(cand.year or 0) >= discoverer.recent_cutoff_year:
            posts, comments = reddit.estimate_live_buzz(cand)
            cand.reddit_buzz_posts = posts
            cand.reddit_buzz_comments = comments

    max_score = args.max_score if args.max_score is not None else int(
        settings["discovery"].get("max_new_candidates_to_score_per_run", 90)
    )
    batch = _select_balanced_batch(to_score, max_score, current_year=discoverer.current_year)
    by_year: dict[int, int] = {}
    for c in batch:
        by_year[int(c.year or 0)] = by_year.get(int(c.year or 0), 0) + 1
    log.info(
        "Found %d candidates needing scoring; scoring top %d this run (by year=%s; cache has %d movies)",
        len(to_score),
        len(batch),
        dict(sorted(by_year.items(), reverse=True)),
        len(cache),
    )
    recent_in_batch = [c for c in batch if int(c.year or 0) >= discoverer.recent_cutoff_year]
    if recent_in_batch:
        top_preview = ", ".join(
            f"{c.title} ({c.year}, {(c.original_language or '?').upper()}) [rank={c.trending_rank or '-'}, buzz={c.reddit_buzz_comments}c]"
            for c in recent_in_batch[:12]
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
            mega_flag = " [OFFICIAL]" if any(t.is_official_megathread for t in threads) else ""
            log.info(
                "[%d/%d] %s (%s) [%s] -> Reddit %.1f | MomFit %.1f | via=%s | threads=%d%s | %s",
                done_count,
                len(batch),
                cand.title,
                cand.year,
                (cand.original_language or "?").upper(),
                mom_score.reddit_score,
                mom_score.mom_fit_score,
                mom_score.scored_with,
                len(threads),
                mega_flag,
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
