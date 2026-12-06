"""Unit and Stremio/Nuvio protocol compliance tests for Amma's Cinema."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.catalog_builder import build_static_addon
from src.discover import (
    _node_to_candidate,
    check_audio_eligibility,
    compute_recent_cutoff_year,
    detect_language_from_script,
    merge_candidate,
    normalize_provider_name,
    normalize_title,
    parse_netflix_audio_tracks,
)
from src.models import MovieCandidate
from src.pipeline import _needs_scoring, _recent_priority_score, _select_balanced_batch
from src.reddit import (
    RedditCollector,
    _clean_search_title,
    _extract_tree_comments,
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


if __name__ == "__main__":
    unittest.main()
