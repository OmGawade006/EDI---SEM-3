"""LLM planner (SPEC 7.9): text -> LLMPlan via the official ``anthropic`` SDK, then re-validated by OUR schema.

The LLM only produces the plan; every score and label still comes from the measured retrieval pipeline.
The API key is read from settings (ANTHROPIC_API_KEY) and is never logged or returned. Any SDK / validation problem
raises ``LLMFailure`` with a short reason (never containing the key); the caller falls back to the keyword parser.
"""

from __future__ import annotations

from typing import Any

import anthropic
from pydantic import ValidationError

from app.core.config import Settings
from app.core.logging import get_logger
from app.data.labels import BEN19
from app.nlq.gazetteer import COUNTRIES, region_for
from app.nlq.schema import SEASONS, LLMPlan, QueryPlan

log = get_logger("edi.nlq.llm")

TIMEOUT_S = 30.0
MAX_RETRIES = 2
MAX_TOKENS = 2048
BETAS = ["server-side-fallback-2026-07-01"]

SYSTEM_PROMPT = (
    "You convert a short natural-language request about satellite image patches into a structured search plan. "
    "Patches come from the BEN-GE-8K dataset (Sentinel-1 SAR = s1, Sentinel-2 optical = s2). "
    "Fill the fields exactly as the schema says.\n"
    "- include_classes / exclude_classes: ONLY names from this list of 19 land-cover classes, spelled exactly:\n"
    + "\n".join(f"  * {c}" for c in BEN19)
    + "\n- Map each concept to the closest class (e.g. crops/farmland/fields -> Arable land; river/lake/reservoir/water "
    "-> Inland waters; sea/coast -> Marine waters; town/city -> Urban fabric; forest without a qualifier -> all three "
    "forest classes). Negations (no, without, except, away from) go to exclude_classes. Never invent classes.\n"
    f"- season: any of {', '.join(SEASONS)} (months map to the meteorological season: Dec-Feb winter, Mar-May spring, "
    "Jun-Aug summer, Sep-Nov autumn). Empty list = any season.\n"
    "- target_modality: s1 for SAR/radar/Sentinel-1, s2 for optical/RGB/Sentinel-2/colour, otherwise null.\n"
    f"- country: one of {', '.join(COUNTRIES)} or null. If the text names any other place, set country to null and put "
    "that word in unmatched_terms.\n"
    "- top_k: the number of results if the text asks for one (1-50), otherwise null.\n"
    "- similar_to_patch_id: only if the text contains an explicit patch id, copied exactly, otherwise null.\n"
    "- unmatched_terms: every content word or phrase you could not map to any field (map to the closest class where "
    "reasonable; anything else goes here).\n"
    "- summary: one short plain sentence describing the plan."
)


class LLMFailure(Exception):
    """The LLM path could not produce a valid plan; ``str(exc)`` is a key-free reason for fallback_reason."""


_warned_no_beta = False


def make_client(settings: Settings) -> Any:
    """Anthropic client from settings (key never logged)."""
    key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key is not None else None
    return anthropic.Anthropic(api_key=key, timeout=TIMEOUT_S, max_retries=MAX_RETRIES)


def _call_parse(client: Any, model: str, text: str) -> Any:
    """The SPEC call; falls back to the non-beta ``messages.parse`` only if the SDK rejects the beta kwargs."""
    global _warned_no_beta
    kwargs = dict(
        model=model, max_tokens=MAX_TOKENS, output_format=LLMPlan, output_config={"effort": "low"},
        system=SYSTEM_PROMPT, messages=[{"role": "user", "content": text}],
    )
    try:
        return client.beta.messages.parse(betas=BETAS, fallbacks="default", **kwargs)
    except TypeError as exc:  # installed SDK does not know betas/fallbacks on parse
        if not _warned_no_beta:
            _warned_no_beta = True
            log.warning("anthropic SDK rejected beta/fallbacks kwargs; using messages.parse without them (%s)", exc)
        return client.messages.parse(**kwargs)


def _to_plan(p: LLMPlan) -> QueryPlan:
    unmatched = list(p.unmatched_terms)
    region = None
    if p.country:
        region = region_for(p.country)
        if region is None:
            unmatched.append(p.country)  # a place we do not know: never invent a box
    top_k = 10 if p.top_k is None else max(1, min(50, int(p.top_k)))
    plan = QueryPlan(
        target_modality=p.target_modality, include_classes=p.include_classes, exclude_classes=p.exclude_classes,
        season=p.season, region=region, top_k=top_k, similar_to_patch_id=p.similar_to_patch_id or None,
        unmatched_terms=unmatched, parser="llm", summary=(p.summary or "")[:500],
    )
    return plan


def parse_llm(text: str, settings: Settings, client: Any = None) -> QueryPlan:
    """Plan from the LLM. Raises LLMFailure with a reason on any recoverable problem."""
    client = client or make_client(settings)
    try:
        resp = _call_parse(client, settings.llm_model, text)
    except anthropic.RateLimitError:
        raise LLMFailure("LLM rate limited (429)") from None
    except anthropic.APIStatusError as exc:
        raise LLMFailure(f"LLM API error (HTTP {getattr(exc, 'status_code', '?')})") from None
    except anthropic.APIConnectionError:
        raise LLMFailure("LLM unreachable (connection error or timeout)") from None
    except ValidationError:
        raise LLMFailure("LLM output failed schema validation") from None
    except Exception as exc:  # any other SDK/client problem: never surface its message (could echo request details)
        raise LLMFailure(f"LLM call failed ({type(exc).__name__})") from None
    if getattr(resp, "stop_reason", None) == "refusal":
        raise LLMFailure("LLM refused the request")
    parsed = getattr(resp, "parsed_output", None)
    if parsed is None:
        raise LLMFailure("LLM returned no structured output")
    try:
        data = parsed if isinstance(parsed, LLMPlan) else LLMPlan.model_validate(parsed)
        return _to_plan(data)
    except (ValidationError, TypeError, ValueError):
        raise LLMFailure("LLM output failed schema validation") from None
