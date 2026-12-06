"""Unit and Stremio/Nuvio protocol compliance tests for Amma's Cinema."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.catalog_builder import build_static_addon
from src.discover import (
    MovieDiscoverer,
    _node_to_candidate,
    _titles_fuzzy_match,
    check_audio_eligibility,
    compute_recent_cutoff_year,
    detect_language_from_script,
    merge_candidate,
    normalize_provider_name,
    normalize_title,
    parse_netflix_audio_tracks,
)
from src.models import MovieCandidate, normalize_any_lang
from src.pipeline import (
    _needs_scoring,
    _recent_priority_score,
    _select_balanced_batch,
    _should_skip_low_quality_recent,
)
from src.reddit import (
    RedditCollector,
    _best_search_queries,
    _clean_search_title,
    _extract_tree_comments,
    _is_too_early_for_movie,
    _is_wrong_era_for_movie,
    _rank_thread,
    _title_matches,
    is_official_review_megathread,
    is_promo_or_noise_post,
)
from src.scorer import GeminiReviewOutput, MovieScorer, _apply_guardrails

ROOT = Path(__file__).resolve().parent.parent
SETTINGS = json.loads((ROOT / "config" / "settings.json").read_text(encoding="utf-8"))


class AudioEligibilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.overrides = {"kannada_dub_confirmed_imdb_ids": []}

    def test_kannada_telugu_hindi_eligible_without_dub(self) -> None:
        for lang in ("kn", "te", "hi"):
            c = MovieCandidate(
                imdb_id="tt0000001",
                title="Test",
                year=2024,
                original_language=lang,
                kannada_audio_confirmed=(lang == "kn"),
            )
            ok, _ = check_audio_eligibility(c, SETTINGS, self.overrides)
            self.assertTrue(ok, f"{lang} should be eligible")

    def test_malayalam_and_tamil_rejected_without_kannada_dub(self) -> None:
        for lang in ("ml", "ta"):
            c = MovieCandidate(
                imdb_id="tt0000002",
                title="No Dub Movie",
                year=2024,
                original_language=lang,
                audio_languages=[lang],
                kannada_audio_confirmed=False,
            )
            ok, reason = check_audio_eligibility(c, SETTINGS, self.overrides)
            self.assertFalse(ok, f"{lang} without Kannada dub must be rejected")
            self.assertIn("without confirmed Kannada", reason)

    def test_malayalam_and_tamil_approved_with_kannada_dub(self) -> None:
        for lang in ("ml", "ta"):
            c = MovieCandidate(
                imdb_id="tt0000003",
                title="Dubbed Movie",
                year=2024,
                original_language=lang,
                audio_languages=[lang, "kn"],
                kannada_audio_confirmed=True,
                kannada_audio_source="JustWatch OTT audio",
            )
            ok, _ = check_audio_eligibility(c, SETTINGS, self.overrides)
            self.assertTrue(ok, f"{lang} with Kannada dub should be approved")

    def test_manual_kannada_dub_override_works(self) -> None:
        c = MovieCandidate(
            imdb_id="tt9999999",
            title="Manual Dub",
            year=2024,
            original_language="ml",
            kannada_audio_confirmed=False,
        )
        ok, _ = check_audio_eligibility(
            c, SETTINGS, {"kannada_dub_confirmed_imdb_ids": ["tt9999999"]}
        )
        self.assertTrue(ok)
        self.assertTrue(c.kannada_audio_confirmed)

    def test_non_target_language_rejected(self) -> None:
        c = MovieCandidate(
            imdb_id="tt0000004",
            title="Gujarati Film",
            year=2024,
            original_language="gu",
            audio_languages=["gu"],
        )
        ok, _ = check_audio_eligibility(c, SETTINGS, self.overrides)
        self.assertFalse(ok)


    def test_authoritative_language_overrides_weak_guess(self) -> None:
        weak = MovieCandidate(
            imdb_id="tt5555555",
            title="Rekhachithram",
            year=2025,
            original_language="hi",
            original_language_authoritative=False,
        )
        strong = MovieCandidate(
            imdb_id="tt5555555",
            title="Rekhachithram",
            year=2025,
            original_language="ml",
            original_language_authoritative=True,
        )
        merge_candidate(weak, strong)
        self.assertEqual(weak.original_language, "ml")
        self.assertTrue(weak.original_language_authoritative)


class GuardrailTests(unittest.TestCase):
    def _base_output(self, **kwargs) -> GeminiReviewOutput:
        data = dict(
            original_language="te",
            reddit_score=8.8,
            entertainment_score=8.9,
            mom_fit_score=9.0,
            has_heavy_gore_or_extreme_violence=False,
            has_explicit_or_vulgar_content=False,
            is_slow_depressing_arthouse=False,
            is_mindless_action_only=False,
            mood_buckets=["family_comedy"],
            tags=["Family Watch", "Hilarious"],
            reddit_verdict="Loved by Reddit as a fun, heartwarming entertainer.",
            reject_reason="",
            confidence="high",
        )
        data.update(kwargs)
        return GeminiReviewOutput(**data)

    def test_rejects_dealbreakers_even_with_high_reddit_score(self) -> None:
        cand = MovieCandidate(imdb_id="tt1111111", title="Test", year=2024, original_language="hi")
        for flag in (
            "has_heavy_gore_or_extreme_violence",
            "has_explicit_or_vulgar_content",
            "is_slow_depressing_arthouse",
            "is_mindless_action_only",
        ):
            raw = self._base_output(**{flag: True})
            sc = _apply_guardrails(cand, raw, SETTINGS, {}, [], "gemini")
            self.assertFalse(sc.approved, f"Must reject when {flag}=True")

    def test_rechecks_malayalam_without_kannada_dub_after_gemini_identifies_language(self) -> None:
        # Simulates a Netflix movie where JustWatch had empty audioLanguages & unknown orig lang
        cand = MovieCandidate(
            imdb_id="tt2222222",
            title="Unknown Lang ML",
            year=2024,
            original_language=None,
            kannada_audio_confirmed=False,
        )
        raw = self._base_output(original_language="ml")
        sc = _apply_guardrails(cand, raw, SETTINGS, {}, [], "gemini")
        self.assertFalse(sc.approved)
        self.assertIn("Kannada", sc.reject_reason)


    def test_crowd_pleaser_exception_and_provider_normalization(self) -> None:
        cand = MovieCandidate(
            imdb_id="tt3333333",
            title="Sweet Family Film",
            year=2025,
            original_language="kn",
            kannada_audio_confirmed=True,
            is_recent_ott=True,
        )
        raw = self._base_output(
            original_language="kn",
            reddit_score=6.5,
            entertainment_score=7.8,
            mom_fit_score=8.3,
        )
        sc = _apply_guardrails(cand, raw, SETTINGS, {}, [], "gemini:gemini-4-hydrogen")
        self.assertTrue(sc.approved)
        self.assertEqual(normalize_provider_name("Sony Liv"), "SonyLIV")
        self.assertEqual(normalize_provider_name("Amazon Prime Video with Ads"), "Prime Video")

    def test_daily_quota_error_removes_exhausted_model(self) -> None:
        scorer = MovieScorer(SETTINGS, {}, use_llm=False)
        scorer.models = ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"]
        scorer._handle_model_error(
            "gemini-4-hydrogen",
            "batch",
            RuntimeError("429 RESOURCE_EXHAUSTED: Generate content requests per day limit exceeded on Free Tier"),
        )
        self.assertEqual(scorer.models, ["gemini-3.8-flash", "gemini-3.5-flash-lite"])


class StaticAddonProtocolTests(unittest.TestCase):
    def test_manifest_and_all_declared_static_routes_exist(self) -> None:
        cache = {
            "tt15327088": {
                "candidate": {
                    "imdb_id": "tt15327088",
                    "title": "Kantara",
                    "year": 2022,
                    "original_language": "kn",
                    "kannada_audio_confirmed": True,
                    "ott_providers": ["Amazon Prime Video"],
                    "poster": "https://images.metahub.space/poster/medium/tt15327088/img",
                    "genres": ["Action", "Drama"],
                    "imdb_rating": 8.2,
                    "imdb_votes": 100000,
                    "is_recent_ott": False,
                    "is_evergreen_seed": True,
                },
                "reddit_threads": [],
                "score": {
                    "approved": True,
                    "reddit_score": 8.8,
                    "entertainment_score": 9.0,
                    "mom_fit_score": 8.9,
                    "original_language": "kn",
                    "mood_buckets": ["fun_action_horror"],
                    "tags": ["Supernatural", "Engaging"],
                    "reddit_verdict": "Huge Reddit favorite for its folklore and climax.",
                },
            },
            "tt33318732": {
                "candidate": {
                    "imdb_id": "tt33318732",
                    "title": "Jailer 2",
                    "year": 2026,
                    "original_language": "ta",
                    "kannada_audio_confirmed": True,
                    "ott_providers": ["Amazon Prime Video"],
                    "poster": "https://images.metahub.space/poster/medium/tt33318732/img",
                    "genres": ["Action", "Comedy"],
                    "imdb_rating": 7.7,
                    "is_recent_ott": True,
                    "release_date": "2026-10-01",
                },
                "reddit_threads": [],
                "score": {
                    "approved": True,
                    "reddit_score": 8.2,
                    "entertainment_score": 8.5,
                    "mom_fit_score": 8.3,
                    "original_language": "ta",
                    "mood_buckets": ["fun_action_horror", "family_comedy"],
                    "tags": ["Fun Mass", "Comedy"],
                    "reddit_verdict": "Fun mass entertainer with comedy and Kannada dub.",
                },
            },
            "tt0000999": {
                "candidate": {
                    "imdb_id": "tt0000999",
                    "title": "Watched Movie",
                    "year": 2026,
                    "original_language": "te",
                    "ott_providers": ["Netflix"],
                    "is_recent_ott": True,
                },
                "reddit_threads": [],
                "score": {
                    "approved": True,
                    "reddit_score": 8.5,
                    "entertainment_score": 8.5,
                    "mom_fit_score": 8.5,
                    "original_language": "te",
                    "mood_buckets": ["family_comedy"],
                    "tags": [],
                    "reddit_verdict": "Great film.",
                },
            },
        }
        overrides = {
            "watched_imdb_ids": ["tt0000999"],
            "blocked_imdb_ids": [],
            "pinned_recent": [],
            "pinned_classics": [],
        }

        with tempfile.TemporaryDirectory() as td:
            docs_dir = Path(td)
            build_static_addon(cache, SETTINGS, overrides, docs_dir)

            manifest = json.loads((docs_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["resources"], ["catalog"])
            self.assertTrue((docs_dir / ".nojekyll").exists())
            self.assertTrue((docs_dir / "data" / "dashboard.json").exists())

            for cat in manifest["catalogs"]:
                base_file = docs_dir / "catalog" / cat["type"] / f"{cat['id']}.json"
                self.assertTrue(base_file.exists(), f"Missing {base_file}")
                metas = json.loads(base_file.read_text(encoding="utf-8"))["metas"]
                ids = [m["id"] for m in metas]
                self.assertNotIn("tt0000999", ids, "Watched movie must be hidden")

                for extra in cat.get("extra", []):
                    if extra["name"] == "genre":
                        for opt in extra["options"]:
                            self.assertNotIn(" ", opt, "Static filter option must not have spaces")
                            gf = docs_dir / "catalog" / cat["type"] / cat["id"] / f"genre={opt}.json"
                            self.assertTrue(gf.exists(), f"Missing static genre file {gf}")


class BatchSelectionTests(unittest.TestCase):
    def test_balanced_split_between_recent_and_multilang_classics(self) -> None:
        y2026 = [
            MovieCandidate(imdb_id=f"tt26000{i}", title=f"Hit2026 {i}", year=2026, original_language="kn", is_recent_ott=True)
            for i in range(15)
        ]
        y2025 = [
            MovieCandidate(imdb_id=f"tt25000{i}", title=f"Hit2025 {i}", year=2025, original_language="te", is_recent_ott=True)
            for i in range(15)
        ]
        y2024 = [
            MovieCandidate(imdb_id=f"tt24000{i}", title=f"Hit2024 {i}", year=2024, original_language="hi", is_recent_ott=True)
            for i in range(15)
        ]
        classics = [
            MovieCandidate(imdb_id=f"tt20000{i}", title=f"Classic {lang}", year=2018, original_language=lang, is_recent_ott=False, is_evergreen_seed=True)
            for i, lang in enumerate(["kn", "te", "hi", "ml", "ta", "kn", "te", "hi"])
        ]
        picked = _select_balanced_batch(y2026 + y2025 + y2024 + classics, 40, current_year=2026)
        self.assertEqual(len(picked), 40)
        c2026 = sum(1 for c in picked if c.year == 2026)
        c2025 = sum(1 for c in picked if c.year == 2025)
        c2024 = sum(1 for c in picked if c.year == 2024)
        c_old = sum(1 for c in picked if c.year < 2024)
        # Strict decreasing focus: 2026 > 2025 > 2024 and all 5 classic languages represented
        self.assertGreater(c2026, c2025)
        self.assertGreater(c2025, c2024)
        self.assertGreaterEqual(c_old, 5)
        classic_langs = {c.original_language for c in picked if c.year < 2024}
        self.assertEqual(classic_langs, {"kn", "te", "hi", "ml", "ta"})

    def test_buzzing_trending_hits_beat_obscure_ottplay_dumps(self) -> None:
        scene = MovieCandidate(
            imdb_id="tt38192494",
            title="Scene",
            year=2026,
            original_language="ta",
            kannada_audio_confirmed=True,
            is_recent_ott=True,
            trending_rank=1,
            reddit_buzz_posts=4,
            reddit_buzz_comments=150,
        )
        vishwanath = MovieCandidate(
            imdb_id="tt35836025",
            title="Vishwanath & Sons",
            year=2026,
            original_language="ta",
            kannada_audio_confirmed=True,
            is_recent_ott=True,
            trending_rank=26,
            imdb_rating=7.1,
            imdb_votes=10871,
        )
        obscure = MovieCandidate(
            imdb_id="tt9999991",
            title="Obscure Dump",
            year=2026,
            original_language="ml",
            kannada_audio_confirmed=True,
            discovery_sources=["ottplay_kannada_audio"],
            is_recent_ott=True,
            imdb_rating=8.5,
            imdb_votes=40,
        )
        self.assertGreater(_recent_priority_score(scene, 2026), _recent_priority_score(obscure, 2026))
        self.assertGreater(_recent_priority_score(vishwanath, 2026), _recent_priority_score(obscure, 2026))

    def test_recency_decreasing_priority_2026_over_2025_over_2024(self) -> None:
        m2026 = MovieCandidate(imdb_id="tt1", title="A", year=2026, imdb_votes=10000, imdb_rating=7.6, is_recent_ott=True)
        m2025 = MovieCandidate(imdb_id="tt2", title="B", year=2025, imdb_votes=10000, imdb_rating=7.6, is_recent_ott=True)
        m2024 = MovieCandidate(imdb_id="tt3", title="C", year=2024, imdb_votes=10000, imdb_rating=7.6, is_recent_ott=True)
        self.assertGreater(_recent_priority_score(m2026, 2026), _recent_priority_score(m2025, 2026))
        self.assertGreater(_recent_priority_score(m2025, 2026), _recent_priority_score(m2024, 2026))

    def test_kannada_2026_hits_not_crowded_out_by_larger_tamil_telugu_subs(self) -> None:
        # 20 high-buzz Tamil hits + 3 Kannada hits (like Premada Oorali) -> Kannada MUST get reserved seats!
        tamil = [
            MovieCandidate(
                imdb_id=f"ttta{i}", title=f"Tamil Hit {i}", year=2026, original_language="ta",
                kannada_audio_confirmed=True, is_recent_ott=True, trending_rank=i + 1,
                reddit_buzz_posts=5, reddit_buzz_comments=400, imdb_votes=25000, imdb_rating=7.8,
            )
            for i in range(20)
        ]
        kannada = [
            MovieCandidate(
                imdb_id="tt33381528", title="Premada Oorali", year=2026, original_language="kn",
                kannada_audio_confirmed=True, is_recent_ott=True, trending_rank=16,
                reddit_buzz_posts=2, reddit_buzz_comments=66, imdb_votes=2503, imdb_rating=7.3,
            ),
            MovieCandidate(
                imdb_id="ttkn2", title="Rakkasapuradhol", year=2026, original_language="kn",
                kannada_audio_confirmed=True, is_recent_ott=True, trending_rank=140,
                reddit_buzz_posts=1, reddit_buzz_comments=25, imdb_votes=1070, imdb_rating=6.8,
            ),
        ]
        picked = _select_balanced_batch(tamil + kannada, 15, current_year=2026)
        picked_ids = {c.imdb_id for c in picked}
        self.assertIn("tt33381528", picked_ids, "Premada Oorali must be included in 2026 batch")
        self.assertIn("ttkn2", picked_ids, "Kannada 2026 hits must get balanced seats")

    def test_needs_scoring_retriggers_when_kannada_dub_added_or_megathread_found(self) -> None:
        cand = MovieCandidate(
            imdb_id="tt33318732",
            title="Jailer 2",
            year=2026,
            original_language="ta",
            kannada_audio_confirmed=True,
            is_recent_ott=True,
        )
        cached_dub_rejected = {
            "candidate": cand.to_dict(),
            "score": {
                "approved": False,
                "reject_reason": "TA without confirmed Kannada audio dub",
                "scored_with": "gemini:gemini-4-hydrogen",
                "scored_at": "2026-12-06T09:00:00+00:00",
                "evidence_threads": 1,
            },
        }
        self.assertTrue(_needs_scoring(cached_dub_rejected, cand, SETTINGS, using_llm=True))

        cached_zero_threads = {
            "candidate": cand.to_dict(),
            "score": {
                "approved": False,
                "reject_reason": "Insufficient Reddit evidence yet",
                "scored_with": "gemini:gemini-4-hydrogen",
                "scored_at": "2026-12-06T09:00:00+00:00",
                "evidence_threads": 0,
            },
        }
        self.assertTrue(
            _needs_scoring(cached_zero_threads, cand, SETTINGS, using_llm=True, has_new_official_thread=True)
        )

        # Also upgrades thin non-megathread cached entries (e.g. Jailer 2 scored on a 2-comment side post)
        cached_side_thread = {
            "candidate": cand.to_dict(),
            "reddit_threads": [{"subreddit": "IndianCinema", "num_comments": 2, "is_official_megathread": False}],
            "score": {
                "approved": False,
                "reject_reason": "Mom-fit score 6.7 < 7.0",
                "scored_with": "gemini:gemini-4-hydrogen",
                "scored_at": "2026-12-06T10:00:00+00:00",
                "evidence_threads": 1,
            },
        }
        self.assertTrue(
            _needs_scoring(cached_side_thread, cand, SETTINGS, using_llm=True, has_new_official_thread=True)
        )


class DiscoveryAndRedditTests(unittest.TestCase):
    def test_netflix_audio_track_parser(self) -> None:
        html = (
            '{"__typename":"AudioTrack","language":"Hindi"},'
            '{"__typename":"AudioTrack","language":"Kannada"},'
            '{"__typename":"AudioTrack","language":"Malayalam"},'
            '{"__typename":"AudioTrack","language":"Tamil\\x20-\\x20Audio\\x20Description"},'
            '{"__typename":"AudioTrack","language":"Tamil\\x20[Original]"},'
            '{"__typename":"AudioTrack","language":"Telugu"}'
        )
        orig, audios = parse_netflix_audio_tracks(html)
        self.assertEqual(orig, "ta")
        self.assertEqual(audios, ["hi", "kn", "ml", "ta", "te"])

        hollywood = '{"__typename":"AudioTrack","language":"English\\x20[Original]"}'
        orig_h, audios_h = parse_netflix_audio_tracks(hollywood)
        self.assertEqual(orig_h, "other")
        self.assertEqual(audios_h, [])

    def test_filters_non_indian_and_short_films_and_resolves_missing_imdb(self) -> None:
        foreign_node = {
            "content": {
                "title": "Our Girls",
                "originalReleaseYear": 2025,
                "productionCountries": ["NL"],
                "runtime": 98,
                "externalIds": {"imdbId": "tt1234567"},
            },
            "offers": [{"monetizationType": "FLATRATE", "audioLanguages": ["kn"], "package": {"clearName": "Prime Video"}}],
        }
        self.assertIsNone(_node_to_candidate(foreign_node, "test", {"kn", "te", "hi", "ml", "ta"}, 2025))

        short_node = {
            "content": {
                "title": "Random Short",
                "originalReleaseYear": 2026,
                "productionCountries": ["IN"],
                "runtime": 22,
                "externalIds": {"imdbId": "tt1234568"},
            },
            "offers": [{"monetizationType": "FLATRATE", "audioLanguages": ["kn"], "package": {"clearName": "Prime Video"}}],
        }
        self.assertIsNone(_node_to_candidate(short_node, "test", {"kn", "te", "hi", "ml", "ta"}, 2025))

        scene_node = {
            "content": {
                "title": "Scene",
                "originalReleaseYear": 2026,
                "productionCountries": ["IN"],
                "runtime": 145,
                "credits": [{"name": "Suriya", "role": "ACTOR"}, {"name": "Jithu Madhavan", "role": "DIRECTOR"}],
                "externalIds": {"imdbId": None, "tmdbId": "1402181"},
            },
            "offers": [{
                "monetizationType": "FLATRATE",
                "audioLanguages": [],
                "standardWebURL": "https://www.netflix.com/title/82685003",
                "package": {"clearName": "Netflix"},
            }],
        }
        cand = _node_to_candidate(
            scene_node,
            "justwatch_trending_recent",
            {"kn", "te", "hi", "ml", "ta"},
            2025,
            imdb_resolver=lambda t, y, c, d: "tt38192494" if t == "Scene" and y == 2026 else None,
            trending_rank=1,
        )
        self.assertIsNotNone(cand)
        assert cand is not None
        self.assertEqual(cand.imdb_id, "tt38192494")
        self.assertEqual(cand.netflix_id, "82685003")
        self.assertEqual(cand.trending_rank, 1)
        self.assertEqual(cand.director, "Jithu Madhavan")
        self.assertIn("Suriya", cand.cast)

    def test_ampersand_and_scene_reddit_matching(self) -> None:
        self.assertEqual(normalize_title("Vishwanath & Sons"), normalize_title("Vishwanath and Sons"))
        self.assertTrue(_title_matches("Vishwanath & Sons", "Vishwanath and Sons (2026) Official Review Thread", 2026))
        self.assertTrue(
            _title_matches(
                "Scene",
                "who dubbed for naslen in (scene movie) telugu??",
                2026,
                cast=["Suriya", "Nazriya Nazim", "Naslen Gafoor"],
                director="Jithu Madhavan",
            )
        )
        self.assertTrue(
            _title_matches(
                "Scene",
                "Suriya's Scene on Netflix was actually hilarious",
                2026,
                cast=["Suriya", "Nazriya Nazim"],
                director="Jithu Madhavan",
            )
        )
        self.assertFalse(
            _title_matches(
                "Scene",
                "What is the best fight scene in a Tamil movie?",
                2026,
                cast=["Suriya", "Nazriya Nazim"],
                director="Jithu Madhavan",
            )
        )
        self.assertFalse(
            _title_matches(
                "Scene",
                "That climax scene in this movie gave me goosebumps",
                2026,
                cast=["Suriya", "Nazriya Nazim"],
                director="Jithu Madhavan",
            )
        )

    def test_unicode_script_language_detection_and_jailer2_node(self) -> None:
        self.assertEqual(detect_language_from_script("ஜெயிலர் 2"), ("ta", True))
        self.assertEqual(detect_language_from_script("ദൃശ്യം 3"), ("ml", True))
        self.assertEqual(detect_language_from_script("రణబాలి"), ("te", True))
        self.assertEqual(detect_language_from_script("ಅಮೆರಿಕಾ ಅಮೆರಿಕಾ 2"), ("kn", True))
        self.assertEqual(detect_language_from_script("दृश्यम: आखिरी हिस्सा"), ("hi", False))
        self.assertEqual(detect_language_from_script("দেশু৭"), ("bn", True))
        # Corrupted CJK title on an Indian film should not falsely return a language
        self.assertEqual(detect_language_from_script("初视罪犯"), (None, False))

        # Jailer 2 multi-audio Prime Video node gets exact original_language='ta' + kannada_audio_confirmed=True
        jailer2_node = {
            "content": {
                "title": "Jailer 2",
                "originalTitle": "ஜெயிலர் 2",
                "originalReleaseYear": 2026,
                "originalReleaseDate": "2026-10-14",
                "productionCountries": ["IN"],
                "runtime": 165,
                "externalIds": {"imdbId": "tt33318732", "tmdbId": "1234139"},
                "scoring": {"imdbScore": 7.7, "imdbVotes": 23390},
                "genres": [{"translation": "Action & Adventure"}, {"translation": "Comedy"}],
            },
            "offers": [{
                "monetizationType": "FLATRATE",
                "audioLanguages": ["hi", "kn", "ml", "ta", "te"],
                "package": {"clearName": "Amazon Prime Video"},
            }],
        }
        cand = _node_to_candidate(jailer2_node, "justwatch_trending_2026", {"kn", "te", "hi", "ml", "ta"}, 2024)
        self.assertIsNotNone(cand)
        assert cand is not None
        self.assertEqual(cand.original_language, "ta")
        self.assertTrue(cand.original_language_authoritative)
        self.assertTrue(cand.kannada_audio_confirmed)

        # Dubbed Tamil movie with only Hindi audio on ZEE5 must be identified as Tamil & rejected!
        dubbed_ta_node = {
            "content": {
                "title": "Jana Nayagan",
                "originalTitle": "ஜன நாயகன்",
                "originalReleaseYear": 2026,
                "productionCountries": ["IN"],
                "runtime": 150,
                "externalIds": {"imdbId": "tt33379543"},
            },
            "offers": [{
                "monetizationType": "FLATRATE",
                "audioLanguages": ["hi"],
                "package": {"clearName": "ZEE5"},
            }],
        }
        cand_jn = _node_to_candidate(dubbed_ta_node, "justwatch_trending_2026", {"kn", "te", "hi", "ml", "ta"}, 2024)
        self.assertIsNotNone(cand_jn)
        assert cand_jn is not None
        self.assertEqual(cand_jn.original_language, "ta")
        ok, _ = check_audio_eligibility(cand_jn, SETTINGS, {})
        self.assertFalse(ok)

    def test_official_megathread_detection_sequel_guards_and_promo_filtering(self) -> None:
        # Preserves sequel subtitles instead of chopping to Part 1!
        self.assertEqual(_clean_search_title("Dhurandhar: The Revenge"), "Dhurandhar: The Revenge")
        self.assertEqual(_clean_search_title("Drishyam: The Conclusion"), "Drishyam: The Conclusion")

        # Sequel mismatch guard: Jailer (2023) must NOT match Jailer 2; Kantara (2022) must NOT match Chapter 1
        self.assertFalse(_title_matches("Jailer", "Jailer 2 - megathread", 2023))
        self.assertTrue(_title_matches("Jailer 2", "Jailer 2 - megathread", 2026, flair="Review/Discussion Megathread"))
        self.assertFalse(_title_matches("Kantara", "Kantara Chapter 1 review thread", 2022))
        self.assertTrue(_title_matches("Kantara - A Legend: Chapter 1", "Kantara Chapter 1 review megathread", 2025))

        # Ambiguous common phrase guard ("Summer Holidays") & double-letter Indian transliteration
        self.assertFalse(_title_matches("Summer Holidays", "Peddi long weekend + summer holidays", 2026))
        self.assertTrue(_title_matches("Summer Holidays", "Summer Holidays (2026) - Review/Discussion Thread", 2026))
        self.assertTrue(_title_matches("Premada Oorali", "Premada Oorali, honest review", 2026))
        self.assertTrue(_title_matches("Premada Oorali", "The incredulous luck of Premada Ooralli (Not another review post)", 2026))

        # Official megathread detection + shitpost/promo rejection
        jailer_mega = {
            "subreddit": "kollywood",
            "title": "Jailer 2 - megathread",
            "link_flair_text": "Review/Discussion Megathread",
            "num_comments": 670,
            "score": 348,
            "created_utc": 1791936000,
        }
        shitpost_mega = {
            "subreddit": "tollywood",
            "title": "Peddi Review Megathread",
            "link_flair_text": "Shitpost",
            "num_comments": 114,
            "score": 697,
        }
        announce_mega = {
            "subreddit": "kollywood",
            "title": "Jailer 2 Announcement Megathread",
            "link_flair_text": "News",
            "num_comments": 50,
            "score": 100,
        }
        bollywood_auto = {
            "subreddit": "bollywood",
            "title": "Awarapan 2 - Reviews and Discussions",
            "author": "AutoModerator",
            "link_flair_text": "Reviews",
            "num_comments": 115,
            "score": 86,
        }
        self.assertTrue(is_official_review_megathread(jailer_mega))
        self.assertTrue(is_official_review_megathread(bollywood_auto))
        self.assertFalse(is_official_review_megathread(shitpost_mega))
        self.assertTrue(is_promo_or_noise_post(shitpost_mega))
        self.assertTrue(is_promo_or_noise_post(announce_mega))
        self.assertTrue(is_promo_or_noise_post({"title": "Baththa album >> Jailer 2 album", "link_flair_text": "Discussion"}))
        self.assertTrue(is_promo_or_noise_post({"title": "Jailer 2 rumoured to not have a larger presence", "link_flair_text": "News"}))
        self.assertTrue(is_promo_or_noise_post({"title": "Badly want Mungaru Male to re-release after watching Premada Oorali", "link_flair_text": "Discussion"}))
        self.assertTrue(is_promo_or_noise_post({"title": "Paradise was defeated by our premada oorali", "link_flair_text": "Discussion"}))
        self.assertFalse(is_promo_or_noise_post({"title": "Premada Oorali, honest review", "link_flair_text": "OTT"}))

        # Primary subreddit official megathread ranks massively above side threads
        side_post = {
            "subreddit": "IndianCinema",
            "title": "Jailer 2 thoughts after watching",
            "link_flair_text": "Discussion",
            "num_comments": 25,
            "score": 40,
            "created_utc": 1792000000,
        }
        self.assertGreater(
            _rank_thread(jailer_mega, 2026, primary_sub="kollywood"),
            _rank_thread(side_post, 2026, primary_sub="kollywood"),
        )

    def test_tree_comments_extract_top_level_reviews(self) -> None:
        tree = [
            {"kind": "t1", "data": {"author": "AutoModerator", "score": 1, "body": "Welcome to the megathread, follow rules!"}},
            {"kind": "t1", "data": {"author": "sub_mod", "distinguished": "moderator", "stickied": True, "score": 50, "body": "Please post only reviews and post-viewing opinions of the film in this thread."}},
            {"kind": "t1", "data": {"author": "gif_user", "score": 99, "body": "https://i.redd.it/c712q5hikajh1.gif"}},
            {"kind": "t1", "data": {"author": "viewer1", "score": 201, "body": "Mass first half and comedy is way better than Jailer 1, total family entertainer!"}},
            {"kind": "t1", "data": {"author": "viewer2", "score": 45, "body": "Can someone please tell how the first half is?"}},
            {"kind": "t1", "data": {"author": "viewer3", "score": 129, "body": "Pure Nelson dark humor with superb elevation scenes and Rajini swagger throughout."}},
        ]
        extracted = _extract_tree_comments(tree)
        self.assertEqual(len(extracted), 6)
        from src.reddit import _clean_comments
        cleaned = _clean_comments(extracted, 10)
        # AutoModerator, stickied mod reminders, and URL/GIF-only comments filtered out;
        # real reviews come BEFORE the pre-watch question!
        self.assertEqual(len(cleaned), 3)
        self.assertEqual(cleaned[0]["score"], 201)
        self.assertEqual(cleaned[1]["score"], 129)
        self.assertIn("first half is", cleaned[2]["body"])

    def test_single_main_official_review_thread_selected(self) -> None:
        from src.http_utils import PoliteSession
        rc = RedditCollector(PoliteSession(), SETTINGS)
        rc._live_feed_loaded = True
        rc._megathreads_by_sub = {
            "kollywood": [
                {
                    "id": "1x5q637",
                    "subreddit": "kollywood",
                    "title": "Jailer 2 - megathread",
                    "link_flair_text": "Review/Discussion Megathread",
                    "score": 348,
                    "num_comments": 670,
                    "created_utc": 1791936000,
                    "permalink": "/r/kollywood/comments/1x5q637/jailer_2_megathread/",
                },
                {
                    "id": "1x79kck",
                    "subreddit": "kollywood",
                    "title": "Jailer 2 - Review & Discussion: My personal take",
                    "link_flair_text": "Review",
                    "score": 24,
                    "num_comments": 49,
                    "created_utc": 1792108800,
                    "permalink": "/r/kollywood/comments/1x79kck/jailer_2_take/",
                },
            ]
        }
        rc._fetch_comments = lambda pid, src: [  # type: ignore[method-assign]
            {"score": 100 - i, "body": f"Detailed positive review comment #{i} praising comedy and mass moments."}
            for i in range(10)
        ]
        cand = MovieCandidate(
            imdb_id="tt33318732",
            title="Jailer 2",
            year=2026,
            original_language="ta",
            release_date="2026-10-14",
        )
        threads = rc.collect_for_movie(cand)
        self.assertEqual(len(threads), 1, "Must select ONLY the single main official review megathread")
        self.assertEqual(threads[0].id, "1x5q637")
        self.assertTrue(threads[0].is_official_megathread)
        self.assertEqual(len(threads[0].top_comments), 10)

    def test_catalog_recent_ordering_and_build_time_audio_enforcement(self) -> None:
        cache = {
            "tt2024": {
                "candidate": {"imdb_id": "tt2024", "title": "Hit 2024", "year": 2024, "original_language": "kn", "kannada_audio_confirmed": True, "ott_providers": ["Prime Video"]},
                "score": {"approved": True, "reddit_score": 9.2, "mom_fit_score": 9.5, "mood_buckets": ["family_comedy"], "original_language": "kn"},
            },
            "tt2025": {
                "candidate": {"imdb_id": "tt2025", "title": "Hit 2025", "year": 2025, "original_language": "te", "kannada_audio_confirmed": False, "ott_providers": ["Netflix"]},
                "score": {"approved": True, "reddit_score": 8.5, "mom_fit_score": 8.8, "mood_buckets": ["family_comedy"], "original_language": "te"},
            },
            "tt2026": {
                "candidate": {"imdb_id": "tt2026", "title": "Hit 2026", "year": 2026, "original_language": "ta", "kannada_audio_confirmed": True, "ott_providers": ["Prime Video"]},
                "score": {"approved": True, "reddit_score": 8.0, "mom_fit_score": 8.2, "mood_buckets": ["family_comedy"], "original_language": "ta"},
            },
            "ttbadta": {
                "candidate": {"imdb_id": "ttbadta", "title": "Bad Tamil No Dub", "year": 2026, "original_language": "ta", "kannada_audio_confirmed": False, "ott_providers": ["ZEE5"]},
                "score": {"approved": True, "reddit_score": 9.0, "mom_fit_score": 9.0, "mood_buckets": ["family_comedy"], "original_language": "ta"},
            },
        }
        with tempfile.TemporaryDirectory() as td:
            docs_dir = Path(td)
            build_static_addon(cache, SETTINGS, {}, docs_dir)
            recent = json.loads((docs_dir / "catalog" / "movie" / "recent_ott.json").read_text(encoding="utf-8"))["metas"]
            ids = [m["id"] for m in recent]
            # Strict decreasing order: 2026 -> 2025 -> 2024, and bad Tamil without Kannada dub excluded!
            self.assertEqual(ids, ["tt2026", "tt2025", "tt2024"])
            self.assertNotIn("ttbadta", ids)
            dash = json.loads((docs_dir / "data" / "dashboard.json").read_text(encoding="utf-8"))
            self.assertIn("recent_cutoff_year", dash)
            self.assertIn("recent_years", dash)

    def test_ultimate_title_matching_acronyms_roman_numerals_subtitles_and_emoticons(self) -> None:
        # Acronym collapse & hyphenated dual titles
        self.assertTrue(_title_matches("A.R.M", "ARM (2024) | Reviews and Ratings", 2024))
        self.assertTrue(_title_matches("A.R.M - Ajayante Randam Moshanam", "Ajayante Randam Moshanam Reviews & Ratings", 2024))
        self.assertTrue(_title_matches("O.M: Operation Mole", "O.M: Operation Mole (2026) - Review Megathread", 2026))
        self.assertTrue(_title_matches("O.M: Operation Mole", "Operation Mole honest review", 2026))

        # Roman <-> Arabic sequel swaps + subtitle stripping regardless of length
        self.assertTrue(_title_matches("Vaazha II: Biopic of a Billion Bros", "Vaazha 2 | Reviews & Discussions", 2026))
        self.assertTrue(_title_matches("Dacoit: A Love Story", "Dacoit (2026) - Review/Discussion Thread. SPOILERS MUST BE TAGGED", 2026))
        self.assertIn("Kantara Chapter 1", _best_search_queries("Kantara - A Legend: Chapter 1"))

        # Same-year franchise root fallback for 2025 Kantara Chapter 1 vs blocking 2022 Kantara!
        kantara_2025_post = {
            "title": "Kantara Review Megathread !",
            "link_flair_text": "Review",
            "created_utc": 1759536000,  # Oct 2025
        }
        self.assertTrue(
            _title_matches(
                "Kantara - A Legend: Chapter 1",
                kantara_2025_post["title"],
                2025,
                flair=kantara_2025_post["link_flair_text"],
                post_created_utc=kantara_2025_post["created_utc"],
                is_official=True,
            )
        )
        self.assertTrue(_is_wrong_era_for_movie(kantara_2025_post, 2022))

        # Emoticon & short-word collision guards
        self.assertTrue(_title_matches("Hi :)", "Hi :) | Review Megathread", 2026, flair="Review/Discussion Megathread"))
        self.assertFalse(_title_matches("Hi :)", "Hi everyone, my review of Jailer 2", 2026))
        self.assertFalse(_title_matches("29", "Odum Kuthira Chaadum Kuthira - Reviews and Ratings - 29 August, 2025", 2026))
        self.assertFalse(_title_matches("With Love", "Even in Thiruchitrambalam we witnessed how friendship turned into love", 2026))
        self.assertTrue(_title_matches("With Love", "With Love (2026) - Review Megathread", 2026, flair="Review/Discussion Megathread"))

        # Single-word double-letter + aspirated-h Indian transliteration & 1-char typo tolerance
        self.assertTrue(_title_matches("Shankarabharana", "Shankarabaranna movie honest review", 2026))
        self.assertTrue(_title_matches("Sankrathiki Vasthunam", "Sankranthiki Vasthunam (2025) - Review/Discussion Thread. SPOILERS MUST BE TAGGED", 2025))
        self.assertTrue(_title_matches("Hanu-Man", "HanuMan (2024) - Review/Discussion Thread. SPOILERS MUST BE TAGGED", 2024))

    def test_couch_premiere_ott_megathreads_and_ott_release_date_guard(self) -> None:
        couch_post = {
            "subreddit": "MalayalamMovies",
            "title": "I'm Game (2026) - Now streaming on JioHotstar",
            "link_flair_text": "Couch Premiere Discussion",
            "author": "6mm_mod",
            "num_comments": 64,
            "created_utc": 1793500000,
        }
        youth_ott = {
            "subreddit": "kollywood",
            "title": "Youth - OTT Discussion Megathread ( Discussion , Memes & More )",
            "link_flair_text": "💬Discussion",
            "num_comments": 34,
        }
        kannada_bracket = {
            "subreddit": "ChitraLoka",
            "title": "Dhurandhar 2 Kannada - [Megathread]",
            "link_flair_text": "Review",
            "num_comments": 74,
        }
        self.assertTrue(is_official_review_megathread(couch_post))
        self.assertTrue(is_official_review_megathread(youth_ott))
        self.assertTrue(is_official_review_megathread(kannada_bracket))

        # Official theatrical megathread posted 60 days before OTT-dated release_date must NOT be rejected!
        theatrical_mega = {
            "title": "Baththa | Review Megathread",
            "link_flair_text": "Review/Discussion Megathread",
            "created_utc": 1785801600,  # 2026-08-04
        }
        self.assertFalse(_is_too_early_for_movie(theatrical_mega, 2026, "2026-10-01"))

    def test_fuzzy_transliteration_standup_filter_and_cinemeta_language_resolution(self) -> None:
        self.assertGreaterEqual(
            _titles_fuzzy_match(normalize_title("Sankranthiki Vasthunam"), normalize_title("Sankrathiki Vasthunam")),
            0.88,
        )
        # 61-min Netflix feature Dilwali Diwali is kept; standup special & Shortfundly are dropped
        feature_61 = {
            "content": {
                "title": "Dilwali Diwali",
                "originalReleaseYear": 2026,
                "productionCountries": ["IN"],
                "runtime": 61,
                "shortDescription": "A festive family comedy on Diwali night.",
                "genres": [{"translation": "Comedy"}],
                "externalIds": {"imdbId": "tt50107649"},
            },
            "offers": [{"monetizationType": "FLATRATE", "audioLanguages": ["hi"], "package": {"clearName": "Netflix"}}],
        }
        self.assertIsNotNone(_node_to_candidate(feature_61, "test", {"kn", "te", "hi", "ml", "ta"}, 2024))

        standup = {
            "content": {
                "title": "Comedian: Live Special",
                "originalReleaseYear": 2026,
                "productionCountries": ["IN"],
                "runtime": 62,
                "shortDescription": "A hilarious stand-up comedy special filmed live in Bengaluru.",
                "genres": [{"translation": "Comedy"}],
                "externalIds": {"imdbId": "tt9990001"},
            },
            "offers": [{"monetizationType": "FLATRATE", "audioLanguages": ["hi"], "package": {"clearName": "Netflix"}}],
        }
        self.assertIsNone(_node_to_candidate(standup, "test", {"kn", "te", "hi", "ml", "ta"}, 2024))

        # Cinemeta overrides weak non-auth mislabel (Varshangalkku Shesham) and identifies non-target Marathi
        self.assertEqual(normalize_any_lang("Marathi"), "mr")
        self.assertEqual(normalize_any_lang("Punjabi"), "pa")
        weak_vs = MovieCandidate(imdb_id="tt28364355", title="Varshangalkku Shesham", year=2024, original_language="ta", original_language_authoritative=False)
        MovieDiscoverer._apply_cinemeta_record(weak_vs, {"primary_lang": "ml"})
        self.assertEqual(weak_vs.original_language, "ml")

        auth_ta = MovieCandidate(imdb_id="tt33318732", title="Jailer 2", year=2026, original_language="ta", original_language_authoritative=True)
        MovieDiscoverer._apply_cinemeta_record(auth_ta, {"primary_lang": "hi"})
        self.assertEqual(auth_ta.original_language, "ta")

    def test_quality_priority_flop_skip_rescore_healing_and_compact_rpd(self) -> None:
        # High-rated megathread hit MUST beat a 3.7 IMDb trending flop!
        flop = MovieCandidate(
            imdb_id="ttflop", title="Alpha", year=2026, original_language="hi",
            is_recent_ott=True, trending_rank=10, imdb_rating=3.7, imdb_votes=28880,
        )
        hit = MovieCandidate(
            imdb_id="tthit", title="Baththa", year=2026, original_language="ta",
            kannada_audio_confirmed=True, is_recent_ott=True, trending_rank=60,
            imdb_rating=8.5, imdb_votes=16086, has_official_megathread=True,
            reddit_buzz_posts=1, reddit_buzz_comments=165,
        )
        self.assertTrue(_should_skip_low_quality_recent(flop))
        self.assertFalse(_should_skip_low_quality_recent(hit))
        self.assertGreater(_recent_priority_score(hit, 2026), _recent_priority_score(flop, 2026))

        # Even when len(to_score) <= max_score, batch is sorted newest-priority-first!
        old_c = MovieCandidate(imdb_id="ttold", title="Old Classic", year=2015, original_language="hi")
        ordered = _select_balanced_batch([old_c, hit], 50, current_year=2026)
        self.assertEqual(ordered[0].imdb_id, "tthit")

        # Vaazha (2024) promoted to recent window triggers rescore!
        vaazha = MovieCandidate(imdb_id="tt29470244", title="Vaazha", year=2024, original_language="ml", kannada_audio_confirmed=True, is_recent_ott=True)
        vaazha_cached = {
            "candidate": vaazha.to_dict(),
            "reddit_threads": [],
            "score": {
                "approved": False, "reddit_score": 6.8, "reject_reason": "Reddit score 6.8 < 7.4",
                "scored_with": "gemini:gemini-4-hydrogen", "scored_at": "2026-12-06T10:00:00+00:00",
                "evidence_threads": 0, "evidence_comments": 0, "confidence": "medium",
            },
        }
        self.assertTrue(_needs_scoring(vaazha_cached, vaazha, SETTINGS, using_llm=True))

        # Wrong-subreddit cached entry triggers rescore!
        vs_cand = MovieCandidate(imdb_id="tt28364355", title="Varshangalkku Shesham", year=2024, original_language="ml", kannada_audio_confirmed=True, is_recent_ott=True)
        vs_cached = {
            "candidate": vs_cand.to_dict(),
            "reddit_threads": [{"subreddit": "kollywood", "title": "Varshangalkku shesham", "is_official_megathread": False}],
            "score": {
                "approved": False, "reddit_score": 6.5, "reject_reason": "Reddit score 6.5 < 6.8",
                "scored_with": "gemini:gemini-4-hydrogen", "scored_at": "2026-12-06T10:00:00+00:00",
                "evidence_threads": 1, "evidence_comments": 2, "confidence": "low",
            },
        }
        self.assertTrue(_needs_scoring(vs_cached, vs_cand, SETTINGS, using_llm=True, primary_sub="MalayalamMovies"))

        # Compact RPD error string (no spaces) removes exhausted model!
        scorer = MovieScorer(SETTINGS, {}, use_llm=False)
        scorer.models = ["gemini-4-hydrogen", "gemini-3.8-flash"]
        scorer._handle_model_error(
            "gemini-4-hydrogen",
            "batch",
            RuntimeError("429 RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerProjectPerModel exceeded"),
        )
        self.assertEqual(scorer.models, ["gemini-3.8-flash"])

        # Cached force_include honors kannada_audio_confirmed override!
        cache_fi = {
            "tt9991111": {
                "candidate": {"imdb_id": "tt9991111", "title": "Forced Tamil", "year": 2026, "original_language": "ta", "kannada_audio_confirmed": False, "ott_providers": ["Netflix"]},
                "score": {"approved": False, "reddit_score": 8.2, "mom_fit_score": 8.4, "mood_buckets": ["family_comedy"], "original_language": "ta"},
            }
        }
        ov_fi = {"force_include": [{"imdb_id": "tt9991111", "title": "Forced Tamil", "kannada_audio_confirmed": True}]}
        with tempfile.TemporaryDirectory() as td:
            docs_dir = Path(td)
            build_static_addon(cache_fi, SETTINGS, ov_fi, docs_dir)
            recent = json.loads((docs_dir / "catalog" / "movie" / "recent_ott.json").read_text(encoding="utf-8"))["metas"]
            self.assertEqual([m["id"] for m in recent], ["tt9991111"])

        # Quota protection: already-approved high-confidence movies (even with 0 cached threads)
        # must NOT burn free Gemini API quota on megathread or 14-day low-evidence triggers!
        approved_recent = MovieCandidate(
            imdb_id="tt34365591", title="Mahavatar Narsimha", year=2025,
            original_language="hi", kannada_audio_confirmed=True, is_recent_ott=True,
        )
        approved_cached = {
            "candidate": approved_recent.to_dict(),
            "reddit_threads": [],
            "score": {
                "approved": True, "reddit_score": 8.8, "mom_fit_score": 9.5,
                "scored_with": "gemini:gemini-4-neon", "scored_at": "2026-11-10T10:00:00+00:00",
                "evidence_threads": 0, "evidence_comments": 0, "confidence": "high",
            },
        }
        self.assertFalse(
            _needs_scoring(
                approved_cached, approved_recent, SETTINGS, using_llm=True,
                has_new_official_thread=True, live_buzz_comments=150,
            )
        )


if __name__ == "__main__":
    unittest.main()
