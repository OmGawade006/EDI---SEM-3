"""LLM planner with a MOCKED client (no real API calls): SDK call shape, validation, refusal and error fallbacks."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import anthropic
import httpx
import pytest

from app.core.config import Settings
from app.nlq import llm as llm_mod
from app.nlq.llm import LLMFailure, parse_llm
from app.nlq.schema import LLMPlan
from app.nlq.service import llm_status_note, parse_text

KEY = "sk-ant-TEST-SECRET-0123456789"


def _settings(**kw) -> Settings:
    base = dict(_env_file=None, dataset_root=None, anthropic_api_key=None)
    base.update(kw)
    return Settings(**base)


def _keyed(**kw) -> Settings:
    s = _settings(**kw)
    return s.model_copy(update={"anthropic_api_key": __import__("pydantic").SecretStr(KEY)})


def _client(parsed=None, stop="end_turn", exc: Exception | None = None) -> MagicMock:
    c = MagicMock()
    if exc is not None:
        c.beta.messages.parse.side_effect = exc
    else:
        c.beta.messages.parse.return_value = SimpleNamespace(stop_reason=stop, parsed_output=parsed)
    return c


def _req():
    return httpx.Request("POST", "https://api.invalid/v1/messages")


def _status_exc(cls, code):
    return cls("boom", response=httpx.Response(code, request=_req()), body=None)


GOOD = LLMPlan(target_modality="s1", include_classes=["Arable land", "Inland waters"], season=["summer"],
               country="Finland", top_k=7, unmatched_terms=["quixotic"], summary="SAR summer cropland near water")


def test_success_uses_the_spec_call_and_revalidates():
    s = _keyed()
    c = _client(GOOD)
    plan = parse_llm("summer cropland near rivers, SAR", s, client=c)
    assert plan.parser == "llm" and plan.target_modality == "s1" and plan.top_k == 7
    assert plan.region.name == "Finland" and plan.unmatched_terms == ["quixotic"]
    kw = c.beta.messages.parse.call_args.kwargs
    assert kw["model"] == "claude-opus-5-5" and kw["max_tokens"] == 2048
    assert kw["output_format"] is LLMPlan and kw["output_config"] == {"effort": "low"}
    assert kw["betas"] == ["server-side-fallback-2026-07-01"] and kw["fallbacks"] == "default"
    assert kw["messages"] == [{"role": "user", "content": "summer cropland near rivers, SAR"}]
    for cls in ("Arable land", "Marine waters", "Urban fabric"):  # system prompt lists the official classes
        assert cls in kw["system"]
    assert "never invent" in kw["system"].lower()
    c.messages.parse.assert_not_called()


def test_unknown_country_is_never_given_a_box():
    p = LLMPlan(include_classes=["Pastures"], country="Atlantis", top_k=999)
    plan = parse_llm("x", _keyed(), client=_client(p))
    assert plan.region is None and "Atlantis" in plan.unmatched_terms and plan.top_k == 50


def test_refusal_and_empty_output_raise():
    with pytest.raises(LLMFailure, match="refused"):
        parse_llm("x", _keyed(), client=_client(GOOD, stop="refusal"))
    with pytest.raises(LLMFailure, match="no structured output"):
        parse_llm("x", _keyed(), client=_client(None))


def test_output_outside_schema_is_rejected_by_our_validation():
    with pytest.raises(LLMFailure, match="schema validation"):
        parse_llm("x", _keyed(), client=_client({"include_classes": ["Spaceport"]}))
    both = LLMPlan(include_classes=["Pastures"], exclude_classes=["Pastures"])
    with pytest.raises(LLMFailure, match="schema validation"):
        parse_llm("x", _keyed(), client=_client(both))


@pytest.mark.parametrize("exc,needle", [
    (lambda: _status_exc(anthropic.RateLimitError, 429), "rate limited"),
    (lambda: _status_exc(anthropic.InternalServerError, 500), "HTTP 500"),
    (lambda: _status_exc(anthropic.AuthenticationError, 401), "HTTP 401"),
    (lambda: anthropic.APIConnectionError(request=_req()), "unreachable"),
    (lambda: anthropic.APITimeoutError(request=_req()), "unreachable"),
])
def test_typed_errors_become_llmfailure_without_leaking_the_key(exc, needle):
    s = _keyed()
    with pytest.raises(LLMFailure, match=needle) as ei:
        parse_llm("x", s, client=_client(exc=exc()))
    assert KEY not in str(ei.value)


def test_parse_text_falls_back_to_keyword_with_reason():
    s = _keyed()
    plan, reason = parse_text("summer cropland near rivers, SAR", s,
                              client=_client(exc=_status_exc(anthropic.RateLimitError, 429)))
    assert plan.parser == "keyword" and plan.include_classes == ["Arable land", "Inland waters"]
    assert "rate limited" in reason and KEY not in reason
    plan, reason = parse_text("lakes", s, client=_client(GOOD, stop="refusal"))
    assert plan.parser == "keyword" and "refused" in reason


def test_parse_text_success_has_no_fallback_reason():
    plan, reason = parse_text("anything", _keyed(), client=_client(GOOD))
    assert plan.parser == "llm" and reason is None


def test_no_key_or_disabled_never_calls_the_client(monkeypatch):
    made = MagicMock()
    monkeypatch.setattr(llm_mod, "make_client", made)
    plan, reason = parse_text("lakes", _settings())
    assert plan.parser == "keyword" and "not configured" in reason
    plan, reason = parse_text("lakes", _keyed(llm_enabled=False), client=_client(GOOD))
    assert plan.parser == "keyword" and "disabled" in reason
    made.assert_not_called()


def test_sdk_without_beta_kwargs_falls_back_to_plain_parse(monkeypatch):
    monkeypatch.setattr(llm_mod, "_warned_no_beta", False)
    c = MagicMock()
    c.beta.messages.parse.side_effect = TypeError("unexpected keyword argument 'fallbacks'")
    c.messages.parse.return_value = SimpleNamespace(stop_reason="end_turn", parsed_output=GOOD)
    plan = parse_llm("x", _keyed(), client=c)
    assert plan.parser == "llm"
    kw = c.messages.parse.call_args.kwargs
    assert "betas" not in kw and "fallbacks" not in kw and kw["output_format"] is LLMPlan


def test_secret_never_in_repr_or_status_note():
    s = _keyed()
    assert KEY not in repr(s) and KEY not in str(s) and KEY not in s.model_dump_json()
    note = llm_status_note(s)
    assert KEY not in note and "claude-opus-5-5" in note
    assert llm_status_note(_settings()) == "LLM not configured"
    assert "disabled" in llm_status_note(_settings(llm_enabled=False))


def test_settings_defaults_and_blank_key():
    s = _settings()
    assert s.llm_model == "claude-opus-5-5" and s.llm_enabled is True and not s.llm_configured
    assert Settings(_env_file=None, ANTHROPIC_API_KEY="  ").anthropic_api_key is None
