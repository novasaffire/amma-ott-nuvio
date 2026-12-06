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
    merge_candidate,
    normalize_provider_name,
    normalize_title,
    parse_netflix_audio_tracks,
)
from src.models import MovieCandidate
from src.pipeline import _recent_priority_score, _select_balanced_batch
from src.reddit import _title_matches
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
        recent = [
            MovieCandidate(imdb_id=f"tt10000{i}", title=f"Recent {i}", year=2026, original_language="kn", is_recent_ott=True)
            for i in range(10)
        ]
        classics = [
            MovieCandidate(imdb_id=f"tt20000{i}", title=f"Classic {lang}", year=2018, original_language=lang, is_recent_ott=False, is_evergreen_seed=True)
            for i, lang in enumerate(["kn", "te", "hi", "ml", "ta", "kn", "te", "hi"])
        ]
        picked = _select_balanced_batch(recent + classics, 10)
        self.assertEqual(len(picked), 10)
        recent_count = sum(1 for c in picked if c.is_recent_ott)
        classic_langs = {c.original_language for c in picked if not c.is_recent_ott}
        self.assertEqual(recent_count, 5)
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


if __name__ == "__main__":
    unittest.main()
