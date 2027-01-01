"""Tests for structured LLM call via Instructor."""

import json
from unittest.mock import MagicMock, patch

import anthropic
import httpx2
import instructor
import pytest
from pydantic import BaseModel

from nthlayer_common.llm import BUILT_IN_MODEL, LLMError
from nthlayer_common.llm_structured import (
    StructuredCallResult,
    _anthropic_request,
    _parse_model,
    structured_call,
    structured_call_with_usage,
)


class EvalResult(BaseModel):
    outcome: str
    confidence: float
    reasoning: str


class TestParseModel:
    def test_explicit_provider(self):
        assert _parse_model("anthropic/claude-sonnet-5") == (
            "anthropic",
            "claude-sonnet-5",
        )

    def test_openai_provider(self):
        assert _parse_model("openai/gpt-4o") == ("openai", "gpt-4o")

    def test_bare_claude_guesses_anthropic(self):
        assert _parse_model("claude-sonnet-5") == (
            "anthropic",
            "claude-sonnet-5",
        )

    def test_bare_gpt_guesses_openai(self):
        assert _parse_model("gpt-4o") == ("openai", "gpt-4o")

    def test_unknown_defaults_to_openai(self):
        assert _parse_model("llama-3.1") == ("openai", "llama-3.1")


class TestAPIKeyGuard:
    def test_rejects_anthropic_key(self):
        with pytest.raises(LLMError, match="looks like an API key"):
            structured_call("sys", "user", EvalResult, model="sk-ant-abc123")

    def test_rejects_openai_key(self):
        with pytest.raises(LLMError, match="looks like an API key"):
            structured_call("sys", "user", EvalResult, model="sk-proj-abc123")

    def test_rejects_bearer_token(self):
        with pytest.raises(LLMError, match="looks like an API key"):
            structured_call("sys", "user", EvalResult, model="Bearer abc123")


class TestStructuredCallAnthropic:
    @patch("nthlayer_common.llm_structured._get_anthropic_client")
    def test_returns_validated_model(self, mock_get_client):
        expected = EvalResult(outcome="success", confidence=0.95, reasoning="Test")
        mock_client = MagicMock()
        mock_client.messages.create.return_value = expected
        mock_get_client.return_value = mock_client

        result = structured_call(
            "You are an evaluator",
            "Evaluate this",
            EvalResult,
            model="anthropic/claude-sonnet-5",
        )

        assert isinstance(result, EvalResult)
        assert result.outcome == "success"
        assert result.confidence == 0.95
        mock_client.messages.create.assert_called_once()

    @patch("nthlayer_common.llm_structured._get_anthropic_client")
    def test_passes_max_retries(self, mock_get_client):
        expected = EvalResult(outcome="ok", confidence=0.8, reasoning="r")
        mock_client = MagicMock()
        mock_client.messages.create.return_value = expected
        mock_get_client.return_value = mock_client

        structured_call("s", "u", EvalResult, model="anthropic/claude-sonnet-5", max_retries=5)

        call_kwargs = mock_client.messages.create.call_args
        assert call_kwargs.kwargs.get("max_retries") == 5 or call_kwargs[1].get("max_retries") == 5


# The models that answer 400 to tool_choice any or tool, whatever the thinking
# setting (read 2026-12-31):
# https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools#forcing-tool-use
REFUSES_A_FORCED_TOOL = {
    "claude-fable-5-1", "claude-fable-5-2", "claude-mythos-5-1", "claude-mythos-5-2",
    "claude-opus-5-5", "claude-opus-5-6", "claude-sonnet-5-5", "claude-sonnet-5-6",
}


FORCED = {"type": "tool", "name": "EvalResult"}
AUTO = {"type": "auto", "disable_parallel_tool_use": True}
_ANSWER = {"outcome": "success", "confidence": 0.9, "reasoning": "r"}


class _MessagesAPI:
    """The Messages API as documented, for one tool.

    A forced tool is refused with a 400 by the models that do so. With ``auto``
    the reply starts with thinking, and the first ``in_text`` replies answer in
    text, without the tool.
    """

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.in_text = 0

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        choice = body.get("tool_choice", {"type": "auto"})["type"]
        if choice in ("any", "tool") and body["model"] in REFUSES_A_FORCED_TOOL:
            return httpx2.Response(400, json={"type": "error", "error": {
                "type": "invalid_request_error",
                "message": 'tool_choice: type "tool" and "any" are not supported for this model.',
            }})
        content: list[dict] = []
        if choice == "auto":
            content.append({"type": "thinking", "thinking": "", "signature": "c2ln"})
        if choice == "auto" and len(self.requests) <= self.in_text:
            content.append({"type": "text", "text": "It went well."})
        else:
            content.append({"type": "tool_use", "id": "toolu_1",
                            "name": body["tools"][0]["name"], "input": _ANSWER})
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
            "content": content,
            "stop_reason": "tool_use" if content[-1]["type"] == "tool_use" else "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 7, "output_tokens": 3},
        })


@pytest.fixture
def api(monkeypatch) -> _MessagesAPI:
    """The real Instructor and SDK; only the network is replaced."""
    fake = _MessagesAPI()
    client = instructor.from_anthropic(anthropic.Anthropic(
        api_key="sk-ant-test",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(fake)),
    ))
    monkeypatch.setattr("nthlayer_common.llm_structured._get_anthropic_client", lambda: client)
    return fake


class TestBuiltInModel:
    @pytest.mark.parametrize("call", [structured_call, structured_call_with_usage])
    def test_is_what_a_call_that_names_no_model_sends(self, call, api, monkeypatch):
        # A name no source file holds, so only DEFAULT_MODEL can have supplied it.
        monkeypatch.setattr("nthlayer_common.llm_structured.DEFAULT_MODEL", "anthropic/claude-the-default")
        call("s", "u", EvalResult, max_retries=0)
        assert [body["model"] for body in api.requests] == ["claude-the-default"]

    def test_is_sent_a_forced_tool(self, api):
        """It answers without thinking first, so the callers' limits hold."""
        structured_call("s", "u", EvalResult, model=BUILT_IN_MODEL, max_retries=0)
        assert api.requests[0]["tool_choice"].items() >= FORCED.items()


def _data(result: EvalResult | StructuredCallResult) -> EvalResult:
    return result.data if isinstance(result, StructuredCallResult) else result


@pytest.mark.parametrize("call", [structured_call, structured_call_with_usage])
class TestToolChoice:
    """opensrm-8uria: the tool is forced only on a model known to accept that."""

    @pytest.mark.parametrize("model", [
        "claude-fable-5-1", "claude-fable-5-2", "claude-mythos-5-1", "claude-mythos-5-2",
        "claude-opus-5-5", "claude-opus-5-6", "claude-sonnet-5-5", "claude-sonnet-5-6",
        # Not released, or not known to this package: auto works on every model.
        "claude-opus-6", "claude-opus-5-7", "claude-sonnet-5-20270101", "claude-haiku-6", "claude-4",
    ])
    def test_auto(self, call, model, api):
        result = call("s", "u", EvalResult, model=f"anthropic/{model}", max_retries=0)
        assert _data(result).model_dump() == _ANSWER
        [body] = api.requests
        assert body["model"] == model
        # Instructor adds its own request for the tool for the models it knows.
        system = body["system"]
        assert (system if isinstance(system, str) else system[0]["text"]).startswith("s")
        assert body["tool_choice"] == AUTO
        assert body["messages"] == [{
            "role": "user",
            "content": "u\n\nGive your answer by calling the tool provided, not as text.",
        }]

    @pytest.mark.parametrize("model", [
        "claude-fable-5", "claude-mythos-5", "claude-opus-5", "claude-sonnet-5", "claude-haiku-5-5",
        "claude-opus-4-8", "claude-sonnet-4-6", "claude-haiku-4-5-20251001", "claude-3-7-sonnet-latest",
    ])
    def test_forced(self, call, model, api):
        result = call("s", "u", EvalResult, model=f"anthropic/{model}", max_retries=0)
        assert _data(result).model_dump() == _ANSWER
        [body] = api.requests
        assert (body["model"], body["system"]) == (model, "s")
        assert body["tool_choice"].items() >= FORCED.items()
        assert body["messages"] == [{"role": "user", "content": "u"}]

    def test_an_answer_in_text_is_asked_for_again(self, call, api):
        api.in_text = 1
        result = call("s", "u", EvalResult, model="claude-opus-5-5", max_retries=2)
        assert _data(result).model_dump() == _ANSWER
        assert [body["tool_choice"] for body in api.requests] == [AUTO, AUTO]
        # The reply goes back whole, thinking included, as the API requires.
        assert [block["type"] for block in api.requests[1]["messages"][1]["content"]] == [
            "thinking", "text"]

    def test_answers_only_in_text_are_an_error(self, call, api):
        api.in_text = 99
        with pytest.raises(LLMError, match="claude-opus-5-5"):
            call("s", "u", EvalResult, model="claude-opus-5-5", max_retries=1)
        assert len(api.requests) <= 2  # Instructor counts attempts or retries, by version


def test_auto_is_not_sent_as_an_argument():
    """Instructor before 1.16 replaces a tool_choice argument with the forced
    tool. The one installed here may not, so the tests above would not notice."""
    assert _anthropic_request("claude-opus-5-5", "s", "u") == {
        "model": "claude-opus-5-5",
        "system": "s",
        "messages": [{
            "role": "user",
            "content": "u\n\nGive your answer by calling the tool provided, not as text.",
        }],
        "extra_body": {"tool_choice": AUTO},
    }


def test_usage_counts_every_attempt(api):
    api.in_text = 1
    result = structured_call_with_usage("s", "u", EvalResult, model="claude-opus-5-5", max_retries=2)
    assert (result.usage.input_tokens, result.usage.output_tokens) == (14, 6)


class TestStructuredCallOpenAI:
    @patch("nthlayer_common.llm_structured._get_openai_client")
    def test_returns_validated_model(self, mock_get_client):
        expected = EvalResult(outcome="partial", confidence=0.6, reasoning="Partial match")
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = expected
        mock_get_client.return_value = mock_client

        result = structured_call(
            "You are an evaluator",
            "Evaluate this",
            EvalResult,
            model="openai/gpt-4o",
        )

        assert isinstance(result, EvalResult)
        assert result.outcome == "partial"
        mock_client.chat.completions.create.assert_called_once()


class TestErrorWrapping:
    @patch("nthlayer_common.llm_structured._get_anthropic_client")
    def test_wraps_provider_error_in_llm_error(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.messages.create.side_effect = RuntimeError("API down")
        mock_get_client.return_value = mock_client

        with pytest.raises(LLMError, match="Structured call failed"):
            structured_call("s", "u", EvalResult, model="anthropic/claude-sonnet-5")
