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
from .reddit import RedditCollector, is_official_review_megathread, is_promo_or_noise_post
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
    live_buzz_comments: int = 0,
    primary_sub: Optional[str] = None,
) -> bool:
    if force_rescore or not cached_entry:
        return True
    score = cached_entry.get("score") or {}
    if not score or "scored_at" not in score:
        return True
    # Upgrade heuristic-scored entries once a real GEMINI_API_KEY is available
    if using_llm and score.get("scored_with") == "heuristic":
        return True

    reject_reason_l = str(score.get("reject_reason") or "").lower()

    # 1. Re-score immediately if a previously Kannada-dub-rejected ml/ta movie NOW has confirmed Kannada audio!
    if (
        not score.get("approved")
        and candidate.kannada_audio_confirmed
        and "without confirmed kannada" in reject_reason_l
    ):
        return True

    # 2. Re-score if a movie was promoted into the recent window (e.g. 2024 Vaazha rejected ONLY under
    #    the stricter classic Reddit threshold 7.4 when it passes recent threshold 6.8!)
    scfg = settings.get("scoring") or {}
    min_recent = float(scfg.get("min_reddit_score_recent", 6.8))
    min_classic = float(scfg.get("min_reddit_score_classic", 7.4))
    if (
        not score.get("approved")
        and candidate.is_recent_ott
        and score.get("reddit_score") is not None
        and float(score["reddit_score"]) >= min_recent
        and f"< {min_classic:.1f}" in reject_reason_l
        and ";" not in reject_reason_l
    ):
        return True

    # 3. Re-score if previously REJECTED (or low-confidence) WITHOUT an official main review megathread
    #    (0 threads, thin <5 comments, low confidence, wrong-language subreddit, or a now-filtered promo/re-release post)
    #    and we now have an official megathread or real community discussion!
    #    Never burn free Gemini API quota re-scoring an already-approved high/medium-confidence movie or a
    #    solidly-rejected movie that already had real Reddit comment evidence.
    cached_threads = cached_entry.get("reddit_threads") or []
    had_official = any(
        bool(t.get("is_official_megathread")) or is_official_review_megathread(t)
        for t in cached_threads
    )
    had_noise_thread = any(is_promo_or_noise_post(t) for t in cached_threads)
    ev_threads = int(score.get("evidence_threads") or 0)
    ev_comments = int(score.get("evidence_comments") or 0)
    is_low_conf = score.get("confidence") == "low"
    has_hard_dealbreaker = bool(
        score.get("has_heavy_gore_or_extreme_violence")
        or score.get("has_explicit_or_vulgar_content")
        or score.get("is_slow_depressing_arthouse")
        or score.get("is_mindless_action_only")
    )
    needs_better_evidence = (
        not score.get("approved")
        and not has_hard_dealbreaker
        and (
            ev_threads == 0
            or ev_comments < 5
            or had_noise_thread
            or is_low_conf
            or "insufficient reddit evidence" in reject_reason_l
        )
    )

    if using_llm and not had_official and (needs_better_evidence or is_low_conf):
        if has_new_official_thread:
            return True
        if (
            ev_threads == 0
            or ev_comments < 5
            or had_noise_thread
            or is_low_conf
        ) and live_buzz_comments >= 10:
            return True
        # Wrong-subreddit repair (e.g. Malayalam movie previously scraped on r/kollywood with 2 comments)
        if (
            not score.get("approved")
            and primary_sub
            and cached_threads
            and ev_comments < 10
            and not any((t.get("subreddit") or "").lower() == primary_sub.lower() for t in cached_threads)
        ):
            return True

    try:
        scored_dt = datetime.datetime.fromisoformat(score["scored_at"].replace("Z", "+00:00"))
    except ValueError:
        return True

    age_days = (datetime.datetime.now(datetime.timezone.utc) - scored_dt).days
    low_evidence_days = int(scfg.get("rescore_after_days_if_low_evidence", 14))
    general_days = int(scfg.get("rescore_after_days_general", 120))

    # Re-check brand-new / low-confidence recent movies once OTT Reddit discussions mature,
    # without wasting free Gemini quota re-scoring already-approved high-confidence 2024/2025 hits every 14 days!
    now_year = datetime.datetime.now(datetime.timezone.utc).year
    if (
        candidate.is_recent_ott
        and ev_threads < 1
        and age_days >= low_evidence_days
        and (
            score.get("confidence") == "low"
            or (not score.get("approved") and int(candidate.year or 0) >= now_year)
        )
    ):
        return True
    if age_days >= general_days:
        return True
    return False


def _should_skip_low_quality_recent(c: MovieCandidate) -> bool:
    """Skip high-vote low-rated flops so they never steal scoring slots from genuine OTT hits."""
    if c.is_evergreen_seed:
        return False
    votes = int(c.imdb_votes or 0)
    rating = float(c.imdb_rating or 0.0)
    if rating <= 0:
        return False
    # High-confidence flop (1000+ votes & <5.2 IMDb) will never be a Reddit/Mom hit
    if votes >= 1000 and rating < 5.2:
        return True
    if votes >= 600 and rating < 5.2 and int(c.reddit_buzz_comments or 0) < 25:
        return True
    return False


def _recent_priority_score(c: MovieCandidate, current_year: int) -> float:
    """Rank recent Indian OTT candidates with clear 2026 > 2025 > 2024 focus + verified quality & Reddit buzz."""
    score = 0.0

    # 0. Decreasing recency focus: strongly prefer current year (2026) -> prev year (2025) -> 2024
    yr = int(c.year or 0)
    if yr >= current_year:
        score += 60.0
    elif yr == current_year - 1:
        score += 35.0
    elif yr == current_year - 2:
        score += 15.0

    # 1. Verified official megathread & live Reddit buzz (strongest organic signal!)
    if c.has_official_megathread:
        score += 55.0
    score += min(int(c.reddit_buzz_posts or 0), 6) * 16.0
    score += min(int(c.reddit_buzz_comments or 0), 400) * 0.16

    votes = int(c.imdb_votes or 0)
    rating = float(c.imdb_rating or 0.0)
    is_weak_rating = votes >= 300 and 0 < rating < 6.0

    # 2. JustWatch India Trending / Popular rank (dampened for weak-rated trending flops!)
    if c.trending_rank is not None:
        raw_rank_bonus = max(0.0, 110.0 - float(c.trending_rank) * 1.0)
        score += raw_rank_bonus * (0.25 if is_weak_rating else 1.0)

    # 3. IMDb popularity (log-scaled votes prevent 50-vote dumps from beating real hits)
    if votes > 0:
        score += math.log10(max(1, votes)) * 18.0

    # 4. IMDb quality signal (reward 7.0+ hits strongly; strongly penalize sub-6.0 flops!)
    if rating > 0 and votes >= 250:
        if rating >= 7.0:
            score += (rating - 6.2) * 24.0
        elif rating >= 6.3:
            score += 5.0
        elif rating < 5.5 and int(c.reddit_buzz_comments or 0) < 50:
            score -= 140.0
        elif int(c.reddit_buzz_comments or 0) < 35:
            score -= 45.0

    # 5. Deprioritize mid/low-rated A (18+) adult films so family-friendly hits get scored first
    if c.age_certification.upper() in {"A", "18+", "NC-17"} and votes >= 300 and 0 < rating < 7.2:
        score -= 45.0

    # 6. Native Kannada priority (Mom's primary language; r/ChitraLoka & Kannada votes are smaller
    #    than pan-India Tamil/Telugu/Hindi subs, so avoid drowning out Kannada OTT hits!)
    if c.original_language == "kn":
        score += 42.0
    elif c.kannada_audio_confirmed:
        score += 12.0
    if c.is_evergreen_seed:
        score += 22.0
    return score


def _select_language_balanced_tier(
    candidates: list[MovieCandidate],
    quota: int,
    sort_key: Any,
) -> tuple[list[MovieCandidate], list[MovieCandidate]]:
    """Pick top candidates for a year tier while guaranteeing all 5 target languages get fair seats."""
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

    Always sorts newest-priority-first even when len(to_score) <= max_score so top hits get scored
    first if API rate limits occur mid-run.
    """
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

    if len(to_score) <= max_score:
        return (
            sorted(tier_y0, key=recent_key, reverse=True)
            + sorted(tier_y1, key=recent_key, reverse=True)
            + sorted(tier_y2, key=recent_key, reverse=True)
            + interleaved_older
        )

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
        leftovers = left_y0 + left_y1 + left_y2 + interleaved_older[len(picked_old):]
        picked.extend(leftovers[: max_score - len(picked)])

    return picked[:max_score]


def run_pipeline(args: argparse.Namespace) -> int:
    settings = _load_json(CONFIG_DIR / "settings.json", {})
    overrides = _load_json(CONFIG_DIR / "overrides.json", {})
    seeds_doc = _load_json(CONFIG_DIR / "evergreen_seeds.json", {"seeds": []})
    cache: dict[str, dict[str, Any]] = _load_json(CACHE_PATH, {})

    if args.backfill_megathreads:
        http = PoliteSession()
        reddit = RedditCollector(http, settings)
        since_year = max(2024, datetime.datetime.now(datetime.timezone.utc).year - 2)
        log.info("Backfilling official Reddit review megathreads since %d...", since_year)
        counts = reddit.backfill_megathreads(since_year=since_year, max_pages_per_spec=6)
        log.info("Megathread backfill complete: %s", counts)
        return 0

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

    # Preload live Reddit feeds + 2024-present official review megathreads ONCE before selecting/scoring
    reddit.preload_live_feeds()

    # Refresh OTT/audio metadata safely for already-cached movies (never clobbering Gemini-verified language!)
    to_score: list[MovieCandidate] = []
    skipped_low_quality = 0
    for imdb_id, cand in candidates.items():
        cached = cache.get(imdb_id)
        if cached:
            old_cand = MovieCandidate.from_dict(cached.get("candidate") or {})
            old_score = cached.get("score") or {}
            # Preserve Gemini-confirmed language when live discovery only had a non-authoritative guess
            if (
                not cand.original_language_authoritative
                and str(old_score.get("scored_with") or "").startswith("gemini")
                and old_score.get("original_language") in {"kn", "te", "hi", "ml", "ta"}
            ):
                old_cand.original_language = old_score["original_language"]
                cand.original_language = old_score["original_language"]
            merged = merge_candidate(cand, old_cand)
            merged.is_recent_ott = merged.year >= discoverer.recent_cutoff_year
            cand = merged
            cached["candidate"] = cand.to_dict()

        posts_cnt, cmts_cnt = reddit.estimate_live_buzz(cand)
        has_mega = reddit.has_official_megathread_in_index(cand)
        cand.reddit_buzz_posts = posts_cnt
        cand.reddit_buzz_comments = cmts_cnt
        cand.has_official_megathread = has_mega

        if not cached and _should_skip_low_quality_recent(cand):
            skipped_low_quality += 1
            continue

        primary_sub = reddit._primary_subreddit(cand)
        if _needs_scoring(
            cached,
            cand,
            settings,
            force_rescore=args.force_rescore,
            using_llm=scorer.client is not None,
            has_new_official_thread=has_mega,
            live_buzz_comments=cmts_cnt,
            primary_sub=primary_sub,
        ):
            to_score.append(cand)

    # Also upgrade previously cached eligible movies (e.g. heuristic -> Gemini, newly matched megathread,
    # Vaazha 2024 promoted to recent window, or wrong-sub/promo-thread repair)
    if scorer.client is not None:
        seen_to_score = {c.imdb_id for c in to_score}
        for imdb_id, entry in cache.items():
            if imdb_id in seen_to_score:
                continue
            cand_dict = entry.get("candidate") or {}
            if not cand_dict.get("imdb_id"):
                continue
            cand = MovieCandidate.from_dict(cand_dict)
            cand.is_recent_ott = cand.year >= discoverer.recent_cutoff_year
            old_score = entry.get("score") or {}
            if (
                not cand.original_language_authoritative
                and str(old_score.get("scored_with") or "").startswith("gemini")
                and old_score.get("original_language") in {"kn", "te", "hi", "ml", "ta"}
            ):
                cand.original_language = old_score["original_language"]
            audio_ok, _ = check_audio_eligibility(cand, settings, overrides)
            if not audio_ok:
                continue

            posts_cnt, cmts_cnt = reddit.estimate_live_buzz(cand)
            has_mega = reddit.has_official_megathread_in_index(cand)
            cand.reddit_buzz_posts = posts_cnt
            cand.reddit_buzz_comments = cmts_cnt
            cand.has_official_megathread = has_mega

            primary_sub = reddit._primary_subreddit(cand)
            if _needs_scoring(
                entry,
                cand,
                settings,
                force_rescore=args.force_rescore,
                using_llm=True,
                has_new_official_thread=has_mega,
                live_buzz_comments=cmts_cnt,
                primary_sub=primary_sub,
            ):
                to_score.append(cand)

    max_score = args.max_score if args.max_score is not None else int(
        settings["discovery"].get("max_new_candidates_to_score_per_run", 120)
    )
    batch = _select_balanced_batch(to_score, max_score, current_year=discoverer.current_year)
    by_year: dict[int, int] = {}
    for c in batch:
        by_year[int(c.year or 0)] = by_year.get(int(c.year or 0), 0) + 1
    log.info(
        "Found %d candidates needing scoring (skipped %d low-rated flops); scoring top %d this run "
        "(by year=%s; cache has %d movies)",
        len(to_score),
        skipped_low_quality,
        len(batch),
        dict(sorted(by_year.items(), reverse=True)),
        len(cache),
    )
    recent_in_batch = [c for c in batch if int(c.year or 0) >= discoverer.recent_cutoff_year]
    if recent_in_batch:
        top_preview = ", ".join(
            f"{c.title} ({c.year}, {(c.original_language or '?').upper()}) "
            f"[imdb={c.imdb_rating or '-'}, mega={'Y' if c.has_official_megathread else 'N'}, buzz={c.reddit_buzz_comments}c]"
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
    parser.add_argument("--backfill-megathreads", action="store_true", help="Paginate Arctic Shift to backfill 2024+ megathreads")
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
