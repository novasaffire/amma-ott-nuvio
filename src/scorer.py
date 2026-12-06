"""Mom-tailored Gemini review analyzer + heuristic fallback."""

from __future__ import annotations

import datetime
import json
import logging
import os
import re
import time
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from .discover import check_audio_eligibility
from .models import LANGUAGE_NAMES, MomScore, MovieCandidate, RedditThread, normalize_lang

log = logging.getLogger(__name__)


class GeminiReviewOutput(BaseModel):
    original_language: Literal["kn", "te", "hi", "ml", "ta", "other"] = Field(
        description="True original primary language ISO code of the movie: kn, te, hi, ml, ta, or other."
    )
    reddit_score: float = Field(
        ge=1.0, le=10.0,
        description="Audience verdict on Reddit (1.0-10.0), ignoring PR hype and critic snobbery.",
    )
    entertainment_score: float = Field(
        ge=1.0, le=10.0,
        description="How genuinely fun, engaging, gripping, and enjoyable to watch (1.0-10.0).",
    )
    mom_fit_score: float = Field(
        ge=1.0, le=10.0,
        description="Overall suitability for Mom's exact preferences (1.0-10.0).",
    )
    has_heavy_gore_or_extreme_violence: bool = Field(
        description="True if the film features extreme bloodshed, graphic gore, brutal torture, or relentless violent mayhem (e.g. Animal, Marco, Kill)."
    )
    has_explicit_or_vulgar_content: bool = Field(
        description="True if the film has explicit sexual scenes, heavy vulgarity, or awkward adult content unsuitable for family TV viewing."
    )
    is_slow_depressing_arthouse: bool = Field(
        description="True if the film is widely noted as very slow-paced, bleak, deeply depressing, or festival art-house rather than entertaining."
    )
    is_mindless_action_only: bool = Field(
        description="True if the film is mostly non-stop fighting/action without solid comedy, heart, emotional hooks, or engaging story."
    )
    mood_buckets: list[Literal["family_comedy", "thrillers_mysteries", "fun_action_horror"]] = Field(
        description="1 or 2 fitting mood buckets for this movie."
    )
    tags: list[str] = Field(
        description="2 to 4 short pill tags like 'Family Watch', 'Hilarious', 'Great Twists', 'Heartwarming', 'Fun Mass', 'Spooky Fun'."
    )
    reddit_verdict: str = Field(
        description="1 to 2 warm, honest sentences summarizing what Reddit viewers loved (or disliked) and why it fits Mom."
    )
    reject_reason: str = Field(
        default="",
        description="If not recommended for Mom, explain briefly why; empty string if recommended.",
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="Confidence based on amount of Reddit review evidence and clear consensus."
    )


class BatchMovieReviewItem(GeminiReviewOutput):
    imdb_id: str = Field(description="Exact IMDb ID (e.g., tt15327088) matching the input movie.")


class GeminiBatchOutput(BaseModel):
    reviews: list[BatchMovieReviewItem] = Field(
        description="One review object per input movie, in the same order, keyed by exact imdb_id."
    )


SYSTEM_PROMPT = """You are a movie curator helping a son pick genuinely great, entertaining Indian OTT movies for his Mom to watch on Android TV.

MOM'S EXACT TASTE PROFILE:
- LOVES:
  1. Family entertainers, clean comedies, and feel-good dramas
  2. Gripping thrillers, mysteries, and smart crime dramas (high suspense, great twists)
  3. Romance and emotional dramas that feel satisfying (not bleak/hopeless)
  4. Horror / supernatural / horror-comedy (fun/spooky is great, graphic torture/gore is NOT)
  5. Action / mass entertainers that ALSO have genuine comedy, charm, swagger, family moments, or an engaging story (e.g. Jailer, Jailer 2, Doctor, Aavesham, RRR, Stree 2) — NOT bleak gore-fests or mindless non-stop fighting!
- STRICT DEALBREAKERS (set the corresponding boolean flag to true):
  1. Heavy gore, extreme violence, graphic brutality, or harrowing torture (e.g. Animal, Marco, Kill, Salaar-level relentless bloodshed, or brutal custodial torture). Note: Do NOT flag fun U/A commercial action-comedy mass entertainers (like Nelson's Jailer/Jailer 2/Doctor) as heavy gore just for stylized masala fights if Reddit viewers highlight comedy and entertainment value!
  2. Explicit sexual scenes, crude vulgarity, or awkward adult content for living-room family TV
  3. Very slow-paced, bleak, depressing, or dry art-house films
  4. Mindless action-only flicks that are just endless fighting with weak comedy/story

SCORING RULES:
- Prioritize honest REDDIT audience consensus (especially from the provided OFFICIAL MAIN REVIEW MEGATHREAD on the movie's primary subreddit) over inflated Day-1 IMDb hype or snobbish critic reviews.
- Subreddit size calibration: r/ChitraLoka (Kannada) is a smaller subreddit than r/bollywood, r/kollywood, or r/tollywood — 15-40 comments or a detailed OTT review discussion on r/ChitraLoka is strong, authentic Kannada audience buzz; judge the sentiment fairly rather than penalizing smaller comment volume!
- Be honest and selective: mediocre or mixed-reception movies should get reddit_score <= 6.3. Truly beloved crowd-pleasers deserve 7.8-9.5.
- Always identify the TRUE original_language of the movie (`kn`, `te`, `hi`, `ml`, `ta`, or `other`).
- Pick 1-2 mood_buckets strictly from:
  * `family_comedy`: Feel-good dramas, clean comedies, family entertainers, heartwarming romances, and emotional/biographical dramas (do NOT put pure emotional/romance dramas in thrillers_mysteries!).
  * `thrillers_mysteries`: Gripping suspense, whodunits, smart crime/heist dramas, and investigative mysteries.
  * `fun_action_horror`: Entertaining mass/action-comedy flicks with charm & story, mythological/fantasy spectacles, and fun spooky horror-comedies.
- Keep `reddit_verdict` concise (max 220 characters), natural, and useful for the son & mom."""


def _format_evidence(candidate: MovieCandidate, threads: list[RedditThread]) -> str:
    lang_label = LANGUAGE_NAMES.get(candidate.original_language or "", candidate.original_language or "Unknown")
    lines = [
        f"MOVIE: {candidate.title} ({candidate.year})",
        f"IMDb ID: {candidate.imdb_id}",
        f"Tentative Original Language: {lang_label}",
        f"OTT Platforms (India): {', '.join(candidate.ott_providers) or 'Unknown'}",
        f"OTT Audio Tracks Detected: {', '.join(candidate.audio_languages) or 'Not listed'}",
        f"Kannada Audio Confirmed: {candidate.kannada_audio_confirmed} ({candidate.kannada_audio_source or 'n/a'})",
        f"Genres: {', '.join(candidate.genres) or 'Unknown'}",
        f"Director: {candidate.director or 'Unknown'} | Cast: {', '.join(candidate.cast[:5]) or 'Unknown'}",
        f"Age Certification: {candidate.age_certification or 'Unknown'}",
        f"IMDb Rating: {candidate.imdb_rating or 'N/A'} ({candidate.imdb_votes or 'N/A'} votes)",
        f"Synopsis: {candidate.description[:400] or 'N/A'}",
        "",
    ]

    if not threads:
        lines.append("REDDIT EVIDENCE: No direct threads were scraped for this title.")
        lines.append(
            "If you know the genuine Reddit audience reception for this Indian film (especially on r/ChitraLoka, r/tollywood, r/MalayalamMovies, r/kollywood, r/bollywood, r/IndianOTTbestof), evaluate conservatively and set confidence='low' or 'medium'. If unsure or obscure, score conservatively."
        )
    else:
        per_thread_limit = 20 if len(threads) == 1 else 12
        lines.append(f"REDDIT EVIDENCE ({len(threads)} thread{'s' if len(threads) != 1 else ''}):")
        for idx, t in enumerate(threads, 1):
            header_tag = (
                "OFFICIAL MAIN REVIEW MEGATHREAD"
                if t.is_official_megathread
                else f"Thread {idx}"
            )
            lines.append(
                f"\n--- {header_tag}: r/{t.subreddit} | score={t.score}, comments={t.num_comments} ---"
            )
            lines.append(f"Title: {t.title}")
            if t.selftext:
                lines.append(f"Post text: {t.selftext[:400]}")
            for c in t.top_comments[:per_thread_limit]:
                lines.append(f"  [+{c.get('score', 0)}] {c.get('body', '')[:420]}")

    return "\n".join(lines)


def _apply_guardrails(
    candidate: MovieCandidate,
    raw: GeminiReviewOutput,
    settings: dict[str, Any],
    overrides: dict[str, Any],
    threads: list[RedditThread],
    scored_with: str,
) -> MomScore:
    """Enforce deterministic Python guardrails on top of Gemini's structured evaluation."""
    scfg = settings["scoring"]
    min_reddit = float(
        scfg["min_reddit_score_recent"] if candidate.is_recent_ott else scfg["min_reddit_score_classic"]
    )
    min_ent = float(scfg.get("min_entertainment_score", 6.8))
    min_fit = float(scfg.get("min_mom_fit_score", 7.0))
    allowed_langs = set(settings["languages"]["allowed_original_languages"])

    # Update candidate's original language when unknown/non-authoritative, or when Gemini confirms
    # a non-Indian ('other') film; keep verified authoritative ground truth (Netflix/TMDB/script/seed) intact.
    confirmed_lang = normalize_lang(raw.original_language) or raw.original_language
    if confirmed_lang in {"kn", "te", "hi", "ml", "ta", "other"}:
        if (
            not candidate.original_language
            or not candidate.original_language_authoritative
            or (scored_with.startswith("gemini") and confirmed_lang == "other")
        ):
            candidate.original_language = confirmed_lang

    effective_lang = candidate.original_language or confirmed_lang
    if effective_lang == "kn":
        candidate.kannada_audio_confirmed = True
        if not candidate.kannada_audio_source:
            candidate.kannada_audio_source = "Original Kannada"

    reject_reasons: list[str] = []

    # 1. Re-enforce Mom's strict audio & language eligibility rule!
    if effective_lang not in allowed_langs:
        reject_reasons.append(f"Language '{effective_lang}' not in target 5 Indian languages")
    else:
        candidate.original_language = effective_lang
        audio_ok, audio_reason = check_audio_eligibility(candidate, settings, overrides)
        if not audio_ok:
            reject_reasons.append(audio_reason)

    # 2. Dealbreaker hard checks
    if raw.has_heavy_gore_or_extreme_violence:
        reject_reasons.append("Heavy gore / extreme violence")
    if raw.has_explicit_or_vulgar_content:
        reject_reasons.append("Explicit / vulgar content")
    if raw.is_slow_depressing_arthouse:
        reject_reasons.append("Too slow / depressing / art-house")
    if raw.is_mindless_action_only:
        reject_reasons.append("Mindless action-only without comedy/story")

    # 3. Quality thresholds (with gentle crowd-pleaser exception for heartwarming Mom-favorites)
    is_crowd_pleaser = (
        raw.mom_fit_score >= 8.0
        and raw.entertainment_score >= 7.5
        and raw.reddit_score >= 6.4
    )
    if raw.reddit_score < min_reddit and not is_crowd_pleaser:
        reject_reasons.append(f"Reddit score {raw.reddit_score:.1f} < {min_reddit:.1f}")
    if raw.entertainment_score < min_ent:
        reject_reasons.append(f"Entertainment score {raw.entertainment_score:.1f} < {min_ent:.1f}")
    if raw.mom_fit_score < min_fit:
        reject_reasons.append(f"Mom-fit score {raw.mom_fit_score:.1f} < {min_fit:.1f}")

    # 4. Require at least minimal confidence for recent unknowns
    if raw.confidence == "low" and not threads and not candidate.is_evergreen_seed:
        reject_reasons.append("Insufficient Reddit evidence yet")

    approved = len(reject_reasons) == 0
    final_reason = "; ".join(reject_reasons) if not approved else ""
    if not approved and raw.reject_reason and raw.reject_reason not in final_reason:
        final_reason = f"{final_reason} ({raw.reject_reason})" if final_reason else raw.reject_reason

    buckets = list(dict.fromkeys(raw.mood_buckets)) or ["family_comedy"]
    total_comments = sum(len(t.top_comments) for t in threads)

    return MomScore(
        approved=approved,
        reddit_score=round(float(raw.reddit_score), 1),
        entertainment_score=round(float(raw.entertainment_score), 1),
        mom_fit_score=round(float(raw.mom_fit_score), 1),
        original_language=effective_lang or "other",
        has_heavy_gore_or_extreme_violence=raw.has_heavy_gore_or_extreme_violence,
        has_explicit_or_vulgar_content=raw.has_explicit_or_vulgar_content,
        is_slow_depressing_arthouse=raw.is_slow_depressing_arthouse,
        is_mindless_action_only=raw.is_mindless_action_only,
        mood_buckets=buckets,
        tags=raw.tags[:4],
        reddit_verdict=raw.reddit_verdict.strip()[:280],
        reject_reason=final_reason[:260],
        confidence=raw.confidence,
        scored_with=scored_with,
        scored_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        evidence_threads=len(threads),
        evidence_comments=total_comments,
    )


POSITIVE_WORDS = {
    "great", "amazing", "loved", "entertaining", "hilarious", "funny", "must watch",
    "brilliant", "superb", "fantastic", "gem", "underrated", "wholesome", "feel good",
    "gripping", "thrilling", "worth watching", "enjoyed", "masterpiece", "awesome",
    "engaging", "classic", "heartwarming", "good watch", "fun watch", "family",
}
NEGATIVE_WORDS = {
    "boring", "terrible", "worst", "waste of time", "cringe", "awful", "horrible",
    "trash", "disaster", "overrated", "disappointing", "skip", "unwatchable", "pathetic",
}
GORE_WORDS = {"extreme gore", "bloodbath", "brutal violence", "gory", "slasher", "torture porn", "too violent"}
EXPLICIT_WORDS = {"explicit", "nudity", "sex scene", "vulgar", "nsfw", "not family friendly", "don't watch with parents"}
SLOW_WORDS = {"very slow", "slow burn", "depressing", "bleak", "art house", "boring slow", "sleep inducing"}


def _count_non_negated(corpus: str, phrases: set[str]) -> int:
    hits = 0
    for w in phrases:
        for m in re.finditer(re.escape(w), corpus):
            prefix = corpus[max(0, m.start() - 24) : m.start()]
            if any(neg in prefix for neg in ("not ", "no ", "without ", "wasn't ", "isn't ", "zero ", "less ")):
                continue
            hits += 1
    return hits


def heuristic_score(
    candidate: MovieCandidate,
    threads: list[RedditThread],
    settings: dict[str, Any],
    overrides: dict[str, Any],
) -> MomScore:
    """Offline / no-API-key fallback scorer using real Reddit text + metadata signals."""
    corpus_parts = []
    for t in threads:
        corpus_parts.append(t.title)
        if t.selftext:
            corpus_parts.append(t.selftext)
        for c in t.top_comments:
            corpus_parts.append(c.get("body", ""))
    corpus = " ".join(corpus_parts).lower()

    pos = sum(1 for w in POSITIVE_WORDS if w in corpus)
    neg = sum(1 for w in NEGATIVE_WORDS if w in corpus)
    is_a_cert = candidate.age_certification.upper() in {"A", "18+", "NC-17"}
    gore_hits = _count_non_negated(corpus, GORE_WORDS)
    explicit_hits = _count_non_negated(corpus, EXPLICIT_WORDS)
    slow_hits = _count_non_negated(corpus, SLOW_WORDS)
    has_gore = gore_hits >= 2 or (is_a_cert and gore_hits >= 1)
    has_explicit = explicit_hits >= 2 or (is_a_cert and explicit_hits >= 1)
    is_slow = slow_hits >= 2

    base = float(candidate.imdb_rating or 7.0)
    if threads:
        sentiment_delta = max(-1.5, min(1.5, (pos - neg * 1.4) * 0.25))
        reddit_score = max(3.0, min(9.5, base * 0.6 + 2.8 + sentiment_delta))
        has_strong_main = any(t.is_official_megathread and len(t.top_comments) >= 5 for t in threads)
        confidence = "medium" if (has_strong_main or len(threads) >= 2) else "low"
    else:
        reddit_score = min(8.2, base) if candidate.is_evergreen_seed else max(5.5, base - 0.6)
        confidence = "medium" if candidate.is_evergreen_seed else "low"

    genres_l = {g.lower() for g in candidate.genres}
    buckets: list[str] = []
    if genres_l & {"comedy", "family", "kids & family", "romance", "drama"}:
        buckets.append("family_comedy")
    if genres_l & {"thriller", "mystery", "crime", "mystery & thriller"}:
        buckets.append("thrillers_mysteries")
    if genres_l & {"horror", "fantasy", "sci-fi", "science-fiction"} or (
        (genres_l & {"action", "action & adventure"})
        and not (genres_l & {"romance"} and "comedy" not in genres_l)
    ):
        buckets.append("fun_action_horror")
    if not buckets:
        buckets = ["family_comedy"]

    is_mindless = (
        ("action" in genres_l or "action & adventure" in genres_l)
        and not (genres_l & {"comedy", "drama", "family", "mystery", "thriller", "crime", "mystery & thriller", "romance"})
        and "comedy" not in corpus
    )

    ent_score = max(3.0, min(9.4, reddit_score - (1.2 if is_slow else 0.0)))
    fit_score = max(3.0, min(9.4, (reddit_score + ent_score) / 2.0))

    sub_names = sorted({f"r/{t.subreddit}" for t in threads})
    if threads:
        verdict = (
            f"Discussed on {', '.join(sub_names[:2])} ({len(threads)} thread{'s' if len(threads) != 1 else ''}): "
            f"{'positive audience buzz' if pos >= neg else 'mixed audience reactions'}."
        )
    else:
        verdict = "Curated Indian OTT pick (add GEMINI_API_KEY for full AI Reddit review summaries)."

    tags = [g for g in candidate.genres[:3]] or ["Entertainer"]
    raw = GeminiReviewOutput(
        original_language=(
            candidate.original_language
            if candidate.original_language in {"kn", "te", "hi", "ml", "ta"}
            else "other"
        ),
        reddit_score=reddit_score,
        entertainment_score=ent_score,
        mom_fit_score=fit_score,
        has_heavy_gore_or_extreme_violence=has_gore,
        has_explicit_or_vulgar_content=has_explicit,
        is_slow_depressing_arthouse=is_slow,
        is_mindless_action_only=is_mindless,
        mood_buckets=buckets[:2],  # type: ignore[arg-type]
        tags=tags,
        reddit_verdict=verdict,
        reject_reason="",
        confidence=confidence,  # type: ignore[arg-type]
    )
    return _apply_guardrails(candidate, raw, settings, overrides, threads, scored_with="heuristic")


class MovieScorer:
    """Scores movies in batches using Gemini 4 Hydrogen with low-latency thinking & smart fallbacks."""

    def __init__(
        self,
        settings: dict[str, Any],
        overrides: dict[str, Any],
        *,
        use_llm: bool = True,
        api_key: Optional[str] = None,
    ):
        self.settings = settings
        self.overrides = overrides
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "").strip() or None
        primary = os.getenv("GEMINI_MODEL") or settings["scoring"].get("gemini_model", "gemini-4-hydrogen")
        fallbacks = list(
            settings["scoring"].get("gemini_fallback_models")
            or ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-flash-latest"]
        )
        self.models = list(dict.fromkeys([primary, *fallbacks]))
        self.model = self.models[0]
        self.batch_size = max(1, int(settings["scoring"].get("gemini_batch_size", 5)))
        self.thinking_level = str(settings["scoring"].get("gemini_thinking_level", "HIGH")).upper()
        self._consecutive_unavailable: dict[str, int] = {}
        self._exhausted_models: set[str] = set()
        self._no_thinking_models: set[str] = set()
        self.use_search_fallback = bool(settings["scoring"].get("use_gemini_search_fallback", False))
        self._search_grounding_blocked = False
        self.client = None

        if use_llm and self.api_key:
            try:
                from google import genai
                self.client = genai.Client(api_key=self.api_key)
                log.info(
                    "Gemini scorer initialized (model=%s, batch=%d, thinking=%s, fallbacks=%s)",
                    self.model,
                    self.batch_size,
                    self.thinking_level,
                    self.models[1:],
                )
            except Exception as exc:
                log.warning("Could not initialize google-genai client (%s); using heuristic fallback", exc)
        elif use_llm:
            log.warning("GEMINI_API_KEY not set — running with heuristic Reddit scorer")

    def _active_models(self) -> list[str]:
        return [m for m in self.models if m not in self._exhausted_models]

    def _build_config(self, schema: Any, model: str, *, include_thinking: bool = True) -> Any:
        from google.genai import types

        kwargs: dict[str, Any] = {
            "system_instruction": SYSTEM_PROMPT,
            "temperature": 0.15,
            "response_mime_type": "application/json",
            "response_schema": schema,
        }
        if include_thinking and self.thinking_level and model not in self._no_thinking_models:
            try:
                kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=self.thinking_level)
            except Exception:
                pass
        return types.GenerateContentConfig(**kwargs)

    def _generate_with_schema(self, prompt: str, model: str, schema: Any) -> Optional[Any]:
        try:
            resp = self.client.models.generate_content(
                model=model,
                contents=prompt,
                config=self._build_config(schema, model, include_thinking=True),
            )
        except Exception as exc:
            msg = str(exc).lower()
            if "thinking" in msg and model not in self._no_thinking_models:
                self._no_thinking_models.add(model)
                resp = self.client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=self._build_config(schema, model, include_thinking=False),
                )
            else:
                raise
        if not resp or not resp.text:
            return None
        raw_text = resp.text.strip()
        if raw_text.startswith("```"):
            raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.S).strip()
        return schema.model_validate_json(raw_text)

    def _handle_model_error(self, model: str, label: str, exc: Exception) -> bool:
        """Record model error; return True if it was a service/quota outage (429/503/404)."""
        msg = str(exc)
        msg_l = msg.lower()
        log.warning("Gemini model '%s' failed for %s (%s); trying next fallback", model, label, msg[:150])

        # Permanently drop model for the rest of THIS run if daily free-tier RPD quota is exhausted or 404
        if any(
            k in msg_l
            for k in (
                "per day limit",
                "requests per day",
                "requestsperday",
                "perday",
                "per_day",
                "daily limit",
                "not found",
                "404",
            )
        ):
            self._exhausted_models.add(model)
            if model in self.models and len(self.models) > 1:
                self.models.remove(model)
            log.info(
                "Removing exhausted/unavailable model '%s' for rest of run; remaining=%s",
                model,
                self._active_models(),
            )
            return True

        if any(code in msg for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED")):
            count = self._consecutive_unavailable.get(model, 0) + 1
            self._consecutive_unavailable[model] = count
            # Brief pause on per-minute 429 spikes so fallback or next batch succeeds cleanly
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                m_wait = re.search(r"retry\s+in\s+(\d+(?:\.\d+)?)s", msg_l)
                wait_sec = min(10.0, float(m_wait.group(1))) if m_wait else 3.0
                if self.client is not None:
                    time.sleep(wait_sec)
            if count >= 2 and len(self.models) > 1 and self.models[0] == model:
                self.models.append(self.models.pop(0))
                log.info("Demoting overloaded model '%s' for rest of run; using '%s' first", model, self.models[0])
            return True

        return False

    def _call_gemini_structured(self, prompt: str, model: str) -> Optional[GeminiReviewOutput]:
        return self._generate_with_schema(prompt, model, GeminiReviewOutput)

    def _call_gemini_with_search(
        self, candidate: MovieCandidate, prompt: str, model: str
    ) -> Optional[GeminiReviewOutput]:
        """Optional Google Search grounding for brand-new OTT releases with 0 scraped threads."""
        from google.genai import types

        search_prompt = (
            f"First search Reddit (r/ChitraLoka, r/tollywood, r/MalayalamMovies, r/kollywood, "
            f"r/bollywood, r/IndianOTTbestof) for genuine audience reviews of the Indian movie "
            f"'{candidate.title}' ({candidate.year}).\n\n"
            f"{prompt}\n\n"
            f"Return ONLY a single raw JSON object matching these exact keys:\n"
            f"{json.dumps(list(GeminiReviewOutput.model_fields.keys()))}\n"
            f"mood_buckets must only contain values from ['family_comedy', 'thrillers_mysteries', 'fun_action_horror']."
        )
        resp = self.client.models.generate_content(
            model=model,
            contents=search_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.1,
                tools=[types.Tool(google_search=types.GoogleSearch())],
            ),
        )
        if not resp or not resp.text:
            return None
        text = resp.text.strip()
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return None
        return GeminiReviewOutput.model_validate_json(m.group(0))

    def score_batch(
        self, items: list[tuple[MovieCandidate, list[RedditThread]]]
    ) -> dict[str, MomScore]:
        """Score up to N movies in ONE Gemini call (5x fewer API calls, stays within free RPD)."""
        if not items:
            return {}
        if not self.client or len(items) == 1:
            return {c.imdb_id: self.score(c, t) for c, t in items}

        active = self._active_models()
        if not active:
            return {c.imdb_id: heuristic_score(c, t, self.settings, self.overrides) for c, t in items}

        sections = []
        for idx, (cand, threads) in enumerate(items, 1):
            sections.append(f"=== MOVIE #{idx} ===\n{_format_evidence(cand, threads)}")
        batch_prompt = (
            f"Evaluate ALL {len(items)} Indian movies below independently for Mom. "
            f"Return exactly {len(items)} items in `reviews`, each carrying the exact `imdb_id`.\n\n"
            + "\n\n".join(sections)
        )

        by_id = {c.imdb_id: (c, t) for c, t in items}
        results: dict[str, MomScore] = {}
        titles_label = f"batch[{len(items)}: {items[0][0].title}, ...]"
        all_service_errors = True
        batch_succeeded = False

        for model in active:
            try:
                batch_out: Optional[GeminiBatchOutput] = self._generate_with_schema(
                    batch_prompt, model, GeminiBatchOutput
                )
                if batch_out and batch_out.reviews:
                    self._consecutive_unavailable[model] = 0
                    batch_succeeded = True
                    all_service_errors = False
                    for rev in batch_out.reviews:
                        if rev.imdb_id in by_id and rev.imdb_id not in results:
                            cand, threads = by_id[rev.imdb_id]
                            results[rev.imdb_id] = _apply_guardrails(
                                cand,
                                rev,
                                self.settings,
                                self.overrides,
                                threads,
                                scored_with=f"gemini:{model}",
                            )
                    break
                all_service_errors = False
            except Exception as exc:
                is_service_err = self._handle_model_error(model, titles_label, exc)
                if not is_service_err:
                    all_service_errors = False

        # If ALL models failed due to a service/quota outage (429/503/RPD), avoid hammering them 5x more;
        # otherwise backfill any individual movies omitted from a partial batch response.
        for cand, threads in items:
            if cand.imdb_id not in results:
                if not batch_succeeded and all_service_errors:
                    results[cand.imdb_id] = heuristic_score(cand, threads, self.settings, self.overrides)
                else:
                    results[cand.imdb_id] = self.score(cand, threads)

        return results

    def score(self, candidate: MovieCandidate, threads: list[RedditThread]) -> MomScore:
        if not self.client:
            return heuristic_score(candidate, threads, self.settings, self.overrides)

        active = self._active_models()
        if not active:
            return heuristic_score(candidate, threads, self.settings, self.overrides)

        prompt = _format_evidence(candidate, threads)

        # Optional Google Search grounding for brand-new releases with 0 scraped threads
        if not threads and self.use_search_fallback and not self._search_grounding_blocked and active:
            try:
                raw = self._call_gemini_with_search(candidate, prompt, active[0])
                if raw:
                    return _apply_guardrails(
                        candidate,
                        raw,
                        self.settings,
                        self.overrides,
                        threads,
                        scored_with=f"gemini-search:{active[0]}",
                    )
            except Exception as exc:
                msg = str(exc).lower()
                if any(k in msg for k in ("permission", "billing", "not enabled", "quota", "tool", "403", "429")):
                    log.info("Gemini Search Grounding unavailable on this API tier; disabling for rest of run")
                    self._search_grounding_blocked = True
                else:
                    log.debug("Gemini search fallback failed for %s: %s", candidate.title, exc)

        # Primary structured Gemini call with automatic free-tier model fallback chain
        for model in active:
            try:
                raw = self._call_gemini_structured(prompt, model)
                if raw:
                    self._consecutive_unavailable[model] = 0
                    return _apply_guardrails(
                        candidate,
                        raw,
                        self.settings,
                        self.overrides,
                        threads,
                        scored_with=f"gemini:{model}",
                    )
            except Exception as exc:
                self._handle_model_error(model, candidate.title, exc)

        return heuristic_score(candidate, threads, self.settings, self.overrides)
