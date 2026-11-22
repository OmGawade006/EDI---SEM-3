"""Parse orchestration: LLM first when configured, keyword parser otherwise or on any LLM failure."""

from __future__ import annotations

from typing import Any

from app.core.config import Settings
from app.core.logging import get_logger
from app.nlq.keyword import parse_keywords
from app.nlq.llm import LLMFailure, parse_llm
from app.nlq.schema import QueryPlan

log = get_logger("edi.nlq")


def llm_status_note(settings: Settings) -> str:
    if not settings.llm_enabled:
        return "LLM disabled (EDI_LLM_ENABLED=false)"
    if settings.anthropic_api_key is None:
        return "LLM not configured"
    return f"LLM {settings.llm_model} available"


def parse_text(text: str, settings: Settings, client: Any = None) -> tuple[QueryPlan, str | None]:
    """(plan, fallback_reason). ``fallback_reason`` is set whenever the keyword parser was used instead of the LLM."""
    if not settings.llm_enabled:
        return parse_keywords(text), "LLM disabled (EDI_LLM_ENABLED=false); keyword parser used"
    if client is None and settings.anthropic_api_key is None:
        return parse_keywords(text), "LLM not configured (no ANTHROPIC_API_KEY); keyword parser used"
    try:
        return parse_llm(text, settings, client=client), None
    except LLMFailure as exc:
        log.warning("LLM parse failed, using keyword parser: %s", exc)
        return parse_keywords(text), f"{exc}; keyword parser used"
