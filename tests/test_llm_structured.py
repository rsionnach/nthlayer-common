"""Tests for structured LLM call via Instructor."""

import json
from unittest.mock import MagicMock, patch

import anthropic
import httpx2
import instructor
import pytest
from pydantic import BaseModel

from nthlayer_common import llm, llm_structured
from nthlayer_common.llm import BUILT_IN_MODEL, LLMError
from nthlayer_common.llm_structured import (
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


def _messages_api(request: httpx2.Request) -> httpx2.Response:
    """The Messages API's answer to one structured call."""
    body = json.loads(request.content)
    return httpx2.Response(200, json={
        "id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
        "content": [{
            "type": "tool_use", "id": "toolu_1", "name": body["tools"][0]["name"],
            "input": {"outcome": "success", "confidence": 0.9, "reasoning": "r"},
        }],
        "stop_reason": "tool_use", "stop_sequence": None,
        "usage": {"input_tokens": 7, "output_tokens": 3},
    })


class TestBuiltInModel:
    """The default model through the real Instructor and SDK; only the network is replaced."""

    @pytest.fixture(autouse=True)
    def requests(self, monkeypatch) -> list[dict]:
        """Replace the network, and list the request bodies it was sent."""
        sent: list[dict] = []

        def answer(request: httpx2.Request) -> httpx2.Response:
            sent.append(json.loads(request.content))
            return _messages_api(request)

        client = instructor.from_anthropic(anthropic.Anthropic(
            api_key="sk-ant-test",
            max_retries=0,
            http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(answer)),
        ))
        monkeypatch.setattr("nthlayer_common.llm_structured._get_anthropic_client", lambda: client)
        return sent

    def test_accepts_a_forced_tool(self):
        # By name, not by what the installed Instructor sends: 1.18.0 avoids the
        # forced tool for some of these models, and the older versions this
        # package admits for none.
        provider, _, name = BUILT_IN_MODEL.partition("/")
        assert provider == "anthropic"
        assert name not in REFUSES_A_FORCED_TOOL

    @pytest.mark.parametrize("call", [structured_call, structured_call_with_usage])
    def test_is_what_a_call_that_names_no_model_sends(self, call, requests, monkeypatch):
        assert llm_structured.DEFAULT_MODEL is llm.DEFAULT_MODEL
        # A name no source file holds, so only DEFAULT_MODEL can have supplied it.
        monkeypatch.setattr("nthlayer_common.llm_structured.DEFAULT_MODEL", "anthropic/claude-the-default")
        call("s", "u", EvalResult, max_retries=0)
        assert [body["model"] for body in requests] == ["claude-the-default"]

    def test_structured_call_returns_the_model(self):
        result = structured_call("s", "u", EvalResult, model=BUILT_IN_MODEL, max_retries=0)
        assert isinstance(result, EvalResult)
        assert result.model_dump() == {"outcome": "success", "confidence": 0.9, "reasoning": "r"}

    def test_structured_call_with_usage_returns_both(self):
        result = structured_call_with_usage("s", "u", EvalResult, model=BUILT_IN_MODEL, max_retries=0)
        assert result.data.outcome == "success"
        assert (result.usage.input_tokens, result.usage.output_tokens) == (7, 3)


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
