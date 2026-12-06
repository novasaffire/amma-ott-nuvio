"""Generates Nuvio/Stremio static addon files (manifest.json + catalog JSONs) & dashboard data."""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import shutil
from pathlib import Path
from typing import Any

from .discover import compute_recent_cutoff_year, normalize_provider_name
from .models import GENRE_FILTER_BY_LANG, LANGUAGE_NAMES, normalize_lang

log = logging.getLogger(__name__)

def _build_catalog_defs(current_year: int, recent_cutoff_year: int) -> list[dict[str, str]]:
    yrs = list(range(current_year, recent_cutoff_year - 1, -1))
    yrs_arrow = " → ".join(str(y) for y in yrs)
    yrs_comma = ", ".join(str(y) for y in yrs[:-1]) + f" & {yrs[-1]}" if len(yrs) > 1 else str(current_year)
    return [
        {
            "id": "top_picks",
            "name": "Start Here • Top Picks for Amma",
            "subtitle": f"Best {yrs_comma} OTT hits across languages plus timeless classics (refreshed weekly)",
        },
        {
            "id": "recent_ott",
            "name": "New on OTT • Reddit Approved",
            "subtitle": f"{yrs_arrow} Indian OTT releases vetted by Redditors for Mom",
        },
        {
            "id": "all_time_entertainers",
            "name": "All-Time Entertainers",
            "subtitle": "Beloved classics & hidden gems (rotated weekly)",
        },
        {
            "id": "family_comedy",
            "name": "Feel-Good, Comedy & Family",
            "subtitle": "Heartwarming dramas & laugh-out-loud family watches (newest hits first)",
        },
        {
            "id": "thrillers_mysteries",
            "name": "Gripping Thrillers & Mysteries",
            "subtitle": "Smart suspense & twists without extreme gore (newest hits first)",
        },
        {
            "id": "fun_action_horror",
            "name": "Fun Action, Mass & Supernatural",
            "subtitle": "Entertaining mass flicks with comedy & spooky fun (newest hits first)",
        },
    ]


# Backwards-compatible static reference for external callers
CATALOG_DEFS = _build_catalog_defs(datetime.datetime.now(datetime.timezone.utc).year, datetime.datetime.now(datetime.timezone.utc).year - 2)

LANGUAGE_FILTER_ORDER = ["Kannada", "Telugu", "Hindi", "Malayalam-Dub", "Tamil-Dub"]

ADDON_SVG_ICON = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#e85d04"/>
      <stop offset="55%" stop-color="#dc2f02"/>
      <stop offset="100%" stop-color="#6a040f"/>
    </linearGradient>
    <linearGradient id="gold" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#ffd166"/>
      <stop offset="100%" stop-color="#f48c06"/>
    </linearGradient>
  </defs>
  <rect width="256" height="256" rx="56" fill="url(#bg)"/>
  <circle cx="128" cy="112" r="64" fill="none" stroke="url(#gold)" stroke-width="10"/>
  <polygon points="110,82 162,112 110,142" fill="url(#gold)"/>
  <text x="128" y="216" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-weight="800" font-size="30" fill="#fff8eb">AMMA'S OTT</text>
</svg>
"""


def _audio_badge(entry: dict[str, Any]) -> str:
    cand = entry["candidate"]
    sc = entry.get("score") or {}
    lang = cand.get("original_language") or sc.get("original_language") or ""
    kn_ok = bool(cand.get("kannada_audio_confirmed"))
    if lang == "kn":
        return "Kannada Original"
    if lang in ("ml", "ta"):
        return f"{LANGUAGE_NAMES.get(lang, lang.upper())} • Kannada Audio Confirmed"
    if lang in ("te", "hi"):
        base = LANGUAGE_NAMES.get(lang, lang.upper())
        return f"{base} • Kannada Audio Available" if kn_ok else f"{base} Audio"
    return "Kannada Audio" if kn_ok else "Indian OTT"


def _clean_providers(raw_providers: list[str] | None) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for p in raw_providers or []:
        norm = normalize_provider_name(p)
        if norm and norm.lower() not in seen:
            seen.add(norm.lower())
            cleaned.append(norm)
    return cleaned


def _recency_boost(year: int, current_year: int) -> float:
    """Decreasing recency bonus: current year (2026) > 2025 > 2024 > 2023 > older."""
    if year >= current_year:
        return 1.35
    if year == current_year - 1:
        return 0.90
    if year == current_year - 2:
        return 0.50
    if year == current_year - 3:
        return 0.20
    return 0.0


def _release_month_key(cand: dict[str, Any]) -> str:
    yr = int(cand.get("year") or 0)
    rd = str(cand.get("release_date") or "").strip()
    if len(rd) >= 7 and rd[:4].isdigit():
        return rd[:7]
    return f"{yr:04d}-01" if yr else "0000-00"


def _entry_passes_audio_rule(
    entry: dict[str, Any],
    settings: dict[str, Any],
    manual_kn_ids: set[str],
) -> bool:
    cand = entry["candidate"]
    sc = entry.get("score") or {}
    lang = cand.get("original_language") or sc.get("original_language") or ""
    allowed = set(settings["languages"]["allowed_original_languages"])
    require_kn = set(settings["languages"]["require_kannada_dub"])
    if lang not in allowed:
        return False
    if cand.get("imdb_id") in manual_kn_ids:
        cand["kannada_audio_confirmed"] = True
        if not cand.get("kannada_audio_source"):
            cand["kannada_audio_source"] = "Manual override"
    if lang in require_kn and not cand.get("kannada_audio_confirmed"):
        return False
    return True


def _build_stremio_meta_preview(entry: dict[str, Any]) -> dict[str, Any]:
    cand = entry["candidate"]
    sc = entry.get("score") or {}
    imdb_id = cand["imdb_id"]
    lang = cand.get("original_language") or sc.get("original_language") or ""
    providers = ", ".join(_clean_providers(cand.get("ott_providers"))[:3]) or "OTT"
    badge = _audio_badge(entry)
    verdict = sc.get("reddit_verdict", "")
    synopsis = (cand.get("description") or "").strip()

    rich_desc_lines = [
        f"★ Reddit: {float(sc.get('reddit_score') or 0):.1f}/10 | Mom Fit: {float(sc.get('mom_fit_score') or 0):.1f}/10",
        f"🔊 {badge} | 📺 {providers}",
    ]
    if verdict:
        rich_desc_lines.append(f"💬 {verdict}")
    if synopsis:
        rich_desc_lines.append("")
        rich_desc_lines.append(synopsis)

    genres = list(cand.get("genres") or [])
    lang_tag = GENRE_FILTER_BY_LANG.get(lang)
    if lang_tag and lang_tag not in genres:
        genres.insert(0, lang_tag)

    poster = cand.get("poster") or f"https://images.metahub.space/poster/medium/{imdb_id}/img"
    meta: dict[str, Any] = {
        "id": imdb_id,
        "type": "movie",
        "name": cand["title"],
        "poster": poster,
        "posterShape": "poster",
        "releaseInfo": str(cand.get("year") or ""),
        "imdbRating": f"{float(cand.get('imdb_rating') or sc.get('reddit_score') or 7.5):.1f}",
        "genres": genres[:5],
        "description": "\n".join(rich_desc_lines),
    }
    if cand.get("background"):
        meta["background"] = cand["background"]
    if cand.get("runtime"):
        meta["runtime"] = cand["runtime"]
    return meta


def _weekly_rotation_key(imdb_id: str, week_seed: str) -> str:
    return hashlib.sha256(f"{week_seed}:{imdb_id}".encode()).hexdigest()


def _apply_pins(items: list[dict[str, Any]], pinned_ids: list[str]) -> list[dict[str, Any]]:
    if not pinned_ids:
        return items
    by_id = {e["candidate"]["imdb_id"]: e for e in items}
    pinned = [by_id[i] for i in pinned_ids if i in by_id]
    pinned_set = {e["candidate"]["imdb_id"] for e in pinned}
    rest = [e for e in items if e["candidate"]["imdb_id"] not in pinned_set]
    return pinned + rest


def build_static_addon(
    cache: dict[str, dict[str, Any]],
    settings: dict[str, Any],
    overrides: dict[str, Any],
    docs_dir: Path,
) -> dict[str, Any]:
    """Write manifest.json, catalog JSONs, optional meta JSONs, and dashboard.json into docs/."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / ".nojekyll").write_text("", encoding="utf-8")
    (docs_dir / "icon.svg").write_text(ADDON_SVG_ICON, encoding="utf-8")

    # Clean stale generated catalog files
    catalog_root = docs_dir / "catalog"
    if catalog_root.exists():
        shutil.rmtree(catalog_root)
    movie_cat_dir = catalog_root / "movie"
    movie_cat_dir.mkdir(parents=True, exist_ok=True)

    hidden_ids = set(overrides.get("blocked_imdb_ids") or []) | set(overrides.get("watched_imdb_ids") or [])
    manual_kn_ids = set(overrides.get("kannada_dub_confirmed_imdb_ids") or [])
    force_entries_by_id = {
        f["imdb_id"]: f
        for f in (overrides.get("force_include") or [])
        if isinstance(f, dict) and f.get("imdb_id")
    }
    force_ids = set(force_entries_by_id.keys())

    max_per_cat = int(settings["catalogs"].get("max_items_per_catalog", 50))
    now = datetime.datetime.now(datetime.timezone.utc)
    current_year = now.year
    iso_year, iso_week, _ = now.isocalendar()
    week_seed = f"{iso_year}-W{iso_week:02d}"
    recent_cutoff_year = compute_recent_cutoff_year(settings, now)

    # Filter to approved, audio-compliant, non-hidden movies
    approved_entries: list[dict[str, Any]] = []
    rejected_entries: list[dict[str, Any]] = []
    seen_in_cache: set[str] = set()

    for imdb_id, raw_entry in cache.items():
        seen_in_cache.add(imdb_id)
        if imdb_id in hidden_ids:
            continue
        # Shallow copy candidate so manual overrides never mutate caller's in-memory cache unexpectedly
        entry = {
            **raw_entry,
            "candidate": dict(raw_entry.get("candidate") or {}),
            "score": dict(raw_entry.get("score") or {}),
        }
        score = entry["score"]
        is_forced = imdb_id in force_ids
        if is_forced:
            forced_cfg = force_entries_by_id[imdb_id]
            if forced_cfg.get("kannada_audio_confirmed"):
                entry["candidate"]["kannada_audio_confirmed"] = True
                if not entry["candidate"].get("kannada_audio_source"):
                    entry["candidate"]["kannada_audio_source"] = "Manual force_include"
            if forced_cfg.get("ott_providers"):
                entry["candidate"]["ott_providers"] = sorted(
                    set(entry["candidate"].get("ott_providers") or []) | set(forced_cfg["ott_providers"])
                )

        # Honor manual kannada_dub_confirmed_imdb_ids immediately even during --rebuild-only!
        was_only_dub_rejected = (
            not score.get("approved")
            and imdb_id in manual_kn_ids
            and "without confirmed kannada" in str(score.get("reject_reason") or "").lower()
            and ";" not in str(score.get("reject_reason") or "")
        )

        if (score.get("approved") or was_only_dub_rejected or is_forced) and _entry_passes_audio_rule(
            entry, settings, manual_kn_ids
        ):
            approved_entries.append(entry)
        else:
            rejected_entries.append(entry)

    # Support force_include items even if not yet cached (e.g. after editing overrides.json + --rebuild-only)
    for imdb_id, forced in force_entries_by_id.items():
        if imdb_id in seen_in_cache or imdb_id in hidden_ids:
            continue
        title = str(forced.get("title") or "").strip()
        if not title:
            continue
        lang = normalize_lang(forced.get("original_language")) or "kn"
        yr = int(forced.get("year") or current_year)
        kn_ok = bool(forced.get("kannada_audio_confirmed", lang == "kn"))
        synth_entry = {
            "candidate": {
                "imdb_id": imdb_id,
                "title": title,
                "year": yr,
                "original_language": lang,
                "kannada_audio_confirmed": kn_ok or (imdb_id in manual_kn_ids),
                "kannada_audio_source": "Manual force_include",
                "ott_providers": list(forced.get("ott_providers") or ["OTT"]),
                "poster": forced.get("poster") or f"https://images.metahub.space/poster/medium/{imdb_id}/img",
                "genres": list(forced.get("genres") or []),
                "is_recent_ott": bool(forced.get("is_recent_ott", yr >= recent_cutoff_year)),
                "release_date": str(forced.get("release_date") or f"{yr}-01-01"),
            },
            "reddit_threads": [],
            "score": {
                "approved": True,
                "reddit_score": float(forced.get("reddit_score") or 8.0),
                "entertainment_score": float(forced.get("entertainment_score") or 8.0),
                "mom_fit_score": float(forced.get("mom_fit_score") or 8.2),
                "original_language": lang,
                "mood_buckets": list(forced.get("mood_buckets") or ["family_comedy"]),
                "tags": list(forced.get("tags") or ["Handpicked"]),
                "reddit_verdict": str(forced.get("reddit_verdict") or "Handpicked addition for Mom."),
                "scored_with": "manual_override",
                "confidence": "high",
            },
        }
        if _entry_passes_audio_rule(synth_entry, settings, manual_kn_ids):
            approved_entries.append(synth_entry)

    # 1. Recent OTT catalog — STRICT decreasing year order (2026 -> 2025 -> 2024), then quality + release month
    recent_pool = [
        e for e in approved_entries
        if int(e["candidate"].get("year") or 0) >= recent_cutoff_year
    ]
    recent_pool.sort(
        key=lambda e: (
            int(e["candidate"].get("year") or 0),
            float(e["score"].get("mom_fit_score") or 0) * 0.55
            + float(e["score"].get("reddit_score") or 0) * 0.45,
            _release_month_key(e["candidate"]),
        ),
        reverse=True,
    )
    recent_pool = _apply_pins(recent_pool, overrides.get("pinned_recent") or [])[:max_per_cat]

    # 2. All-Time Entertainers (older classics + evergreen gems, with weekly gentle rotation)
    classics_pool = [
        e for e in approved_entries
        if int(e["candidate"].get("year") or 0) < recent_cutoff_year
        or e["candidate"].get("is_evergreen_seed")
    ]
    if len(classics_pool) < 15:
        seen_ids = {e["candidate"]["imdb_id"] for e in classics_pool}
        for e in approved_entries:
            if e["candidate"]["imdb_id"] not in seen_ids:
                classics_pool.append(e)

    classics_pool.sort(
        key=lambda e: (
            float(e["score"].get("mom_fit_score") or 0) * 0.55
            + float(e["score"].get("reddit_score") or 0) * 0.45,
            int(e["candidate"].get("imdb_votes") or 0),
        ),
        reverse=True,
    )
    if settings["catalogs"].get("weekly_shuffle_classics", True) and len(classics_pool) > 10:
        top_n = int(settings["catalogs"].get("pinned_top_classics_count", 6))
        head = classics_pool[:top_n]
        tail = sorted(
            classics_pool[top_n:],
            key=lambda e: _weekly_rotation_key(e["candidate"]["imdb_id"], week_seed),
        )
        classics_pool = head + tail
    classics_pool = _apply_pins(classics_pool, overrides.get("pinned_classics") or [])[:max_per_cat]

    # 3-5. Mood catalogs (recency-boosted 2026 > 2025 > 2024 > classics blended with MomFit & Reddit score)
    def _mood_list(bucket: str) -> list[dict[str, Any]]:
        matched = [
            e for e in approved_entries
            if bucket in (e.get("score", {}).get("mood_buckets") or [])
        ]
        matched.sort(
            key=lambda e: (
                float(e["score"].get("mom_fit_score") or 0) * 0.55
                + float(e["score"].get("reddit_score") or 0) * 0.45
                + _recency_boost(int(e["candidate"].get("year") or 0), current_year),
                int(e["candidate"].get("year") or 0),
                float(e["score"].get("mom_fit_score") or 0),
            ),
            reverse=True,
        )
        return matched[:max_per_cat]

    # 0. Start Here • Top Picks for Amma (blends top 2026/2025/2024 hits with language diversity + timeless classics)
    def _blended_recent_score(e: dict[str, Any]) -> tuple[float, int]:
        yr = int(e["candidate"].get("year") or 0)
        q = float(e["score"].get("mom_fit_score") or 0) * 0.55 + float(e["score"].get("reddit_score") or 0) * 0.45
        return (q + _recency_boost(yr, current_year) * 0.75, yr)

    recent_by_blended = sorted(recent_pool, key=_blended_recent_score, reverse=True)
    # Reserve first wave round-robin across target languages (Kannada first) so Mom's home screen stays diverse
    top_recent: list[dict[str, Any]] = []
    top_recent_ids: set[str] = set()
    for lang_code in ("kn", "te", "hi", "ta", "ml"):
        for e in recent_by_blended:
            e_lang = e["candidate"].get("original_language") or e["score"].get("original_language")
            eid = e["candidate"]["imdb_id"]
            if e_lang == lang_code and eid not in top_recent_ids:
                top_recent.append(e)
                top_recent_ids.add(eid)
                break
    for e in recent_by_blended:
        if len(top_recent) >= 12:
            break
        eid = e["candidate"]["imdb_id"]
        if eid not in top_recent_ids:
            top_recent.append(e)
            top_recent_ids.add(eid)
    top_recent.sort(key=_blended_recent_score, reverse=True)

    top_classics_candidates = [
        e for e in sorted(
            approved_entries,
            key=lambda e: (
                float(e["score"].get("mom_fit_score") or 0) * 0.6
                + float(e["score"].get("reddit_score") or 0) * 0.4
            ),
            reverse=True,
        )
        if e["candidate"]["imdb_id"] not in top_recent_ids
    ][:24]
    if len(top_classics_candidates) > 4:
        top_classics_pick = top_classics_candidates[:4] + sorted(
            top_classics_candidates[4:],
            key=lambda e: _weekly_rotation_key(e["candidate"]["imdb_id"], f"top:{week_seed}"),
        )[:4]
    else:
        top_classics_pick = top_classics_candidates
    top_picks = _apply_pins(
        top_recent + top_classics_pick,
        (overrides.get("pinned_recent") or []) + (overrides.get("pinned_classics") or []),
    )[:20]

    catalog_defs = _build_catalog_defs(current_year, recent_cutoff_year)
    catalog_entries_map: dict[str, list[dict[str, Any]]] = {
        "top_picks": top_picks,
        "recent_ott": recent_pool,
        "all_time_entertainers": classics_pool,
        "family_comedy": _mood_list("family_comedy"),
        "thrillers_mysteries": _mood_list("thrillers_mysteries"),
        "fun_action_horror": _mood_list("fun_action_horror"),
    }

    manifest_catalogs: list[dict[str, Any]] = []

    for cdef in catalog_defs:
        cid = cdef["id"]
        entries = catalog_entries_map.get(cid, [])
        metas = [_build_stremio_meta_preview(e) for e in entries]

        # Write main catalog JSON: /catalog/movie/{cid}.json
        (movie_cat_dir / f"{cid}.json").write_text(
            json.dumps({"metas": metas}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # Write language filter sub-catalogs: /catalog/movie/{cid}/genre={Lang}.json
        by_lang_filter: dict[str, list[dict[str, Any]]] = {}
        for entry, meta in zip(entries, metas):
            lang = entry["candidate"].get("original_language") or entry["score"].get("original_language")
            opt = GENRE_FILTER_BY_LANG.get(lang or "")
            if opt:
                by_lang_filter.setdefault(opt, []).append(meta)

        available_options = [opt for opt in LANGUAGE_FILTER_ORDER if by_lang_filter.get(opt)]
        if available_options:
            sub_dir = movie_cat_dir / cid
            sub_dir.mkdir(parents=True, exist_ok=True)
            for opt in available_options:
                (sub_dir / f"genre={opt}.json").write_text(
                    json.dumps({"metas": by_lang_filter[opt]}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

        cat_manifest: dict[str, Any] = {
            "type": "movie",
            "id": cid,
            "name": cdef["name"],
        }
        if available_options:
            cat_manifest["genres"] = available_options
            cat_manifest["extra"] = [
                {
                    "name": "genre",
                    "isRequired": False,
                    "options": available_options,
                }
            ]
        manifest_catalogs.append(cat_manifest)

    # Optional meta resource if user enables enable_meta_verdict
    addon_cfg = settings["addon"]
    resources: list[str] = ["catalog"]
    if addon_cfg.get("enable_meta_verdict", False):
        resources.append("meta")
        meta_dir = docs_dir / "meta" / "movie"
        if meta_dir.exists():
            shutil.rmtree(meta_dir)
        meta_dir.mkdir(parents=True, exist_ok=True)
        for e in approved_entries:
            meta_obj = _build_stremio_meta_preview(e)
            (meta_dir / f"{meta_obj['id']}.json").write_text(
                json.dumps({"meta": meta_obj}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    manifest = {
        "id": addon_cfg["id"],
        "version": addon_cfg["version"],
        "name": addon_cfg["name"],
        "description": addon_cfg["description"],
        "resources": resources,
        "types": ["movie"],
        "idPrefixes": ["tt"],
        "catalogs": manifest_catalogs,
        "behaviorHints": {
            "adult": False,
            "p2p": False,
        },
    }
    logo = addon_cfg.get("logo", "")
    if logo and "YOUR_GITHUB_USERNAME" not in logo:
        manifest["logo"] = logo

    (docs_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Write rich companion dashboard data for docs/index.html
    dash_dir = docs_dir / "data"
    dash_dir.mkdir(parents=True, exist_ok=True)

    def _dash_item(e: dict[str, Any]) -> dict[str, Any]:
        c = e["candidate"]
        s = e.get("score") or {}
        lang = c.get("original_language") or s.get("original_language") or ""
        return {
            "imdb_id": c["imdb_id"],
            "title": c["title"],
            "year": c.get("year"),
            "original_language": lang,
            "original_language_name": LANGUAGE_NAMES.get(lang, lang.upper()),
            "audio_badge": _audio_badge(e),
            "kannada_audio_confirmed": bool(c.get("kannada_audio_confirmed")),
            "ott_providers": _clean_providers(c.get("ott_providers")),
            "poster": c.get("poster") or f"https://images.metahub.space/poster/medium/{c['imdb_id']}/img",
            "genres": c.get("genres") or [],
            "imdb_rating": c.get("imdb_rating"),
            "reddit_score": s.get("reddit_score"),
            "entertainment_score": s.get("entertainment_score"),
            "mom_fit_score": s.get("mom_fit_score"),
            "mood_buckets": s.get("mood_buckets") or [],
            "tags": s.get("tags") or [],
            "reddit_verdict": s.get("reddit_verdict") or "",
            "scored_with": s.get("scored_with") or "",
            "confidence": s.get("confidence") or "",
            "is_recent_ott": int(c.get("year") or 0) >= recent_cutoff_year,
            "reddit_threads": [
                {
                    "subreddit": t.get("subreddit"),
                    "title": t.get("title"),
                    "permalink": t.get("permalink"),
                    "score": t.get("score"),
                    "num_comments": t.get("num_comments"),
                    "is_official_megathread": bool(t.get("is_official_megathread")),
                    "fetched_comments": len(t.get("top_comments") or []),
                }
                for t in (e.get("reddit_threads") or [])[:3]
            ],
        }

    recent_years = list(range(current_year, recent_cutoff_year - 1, -1))
    dashboard_payload = {
        "addon_name": addon_cfg["name"],
        "updated_at": now.isoformat(timespec="seconds"),
        "rotation_week": week_seed,
        "recent_cutoff_year": recent_cutoff_year,
        "recent_years": recent_years,
        "stats": {
            "total_approved": len(approved_entries),
            "total_evaluated": len(cache),
            "total_rejected": len(rejected_entries),
            "recent_ott_count": len(recent_pool),
            "classics_count": len(classics_pool),
        },
        "catalogs": [
            {
                "id": cdef["id"],
                "name": cdef["name"],
                "subtitle": cdef["subtitle"],
                "items": [_dash_item(e) for e in catalog_entries_map.get(cdef["id"], [])],
            }
            for cdef in catalog_defs
        ],
    }

    (dash_dir / "dashboard.json").write_text(
        json.dumps(dashboard_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary = {cdef["id"]: len(catalog_entries_map.get(cdef["id"], [])) for cdef in catalog_defs}
    log.info("Static Nuvio addon built in %s | catalogs=%s", docs_dir, summary)
    return summary
