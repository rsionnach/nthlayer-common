# tests/test_llm.py
"""Unit tests for the unified LLM wrapper."""
from __future__ import annotations

import os
import subprocess
import sys
from unittest.mock import patch

import httpx
import pytest

import nthlayer_common
from nthlayer_common.llm import (
    BUILT_IN_MODEL,
    LLMError,
    LLMResponse,
    _guess_provider,
    _is_transient,
    _parse_retry_after,
    llm_call,
)


def _mock_response(body: dict, status_code: int = 200) -> httpx.Response:
    """Build a mock httpx.Response."""
    resp = httpx.Response(
        status_code=status_code,
        json=body,
        request=httpx.Request("POST", "https://mock"),
    )
    return resp


class TestAnthropicPath:
    def test_successful_call(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        mock_resp = _mock_response({
            "content": [{"type": "text", "text": "hello from claude"}],
            "usage": {"input_tokens": 100, "output_tokens": 50},
        })

        with patch("nthlayer_common.llm.httpx.post", return_value=mock_resp) as mock_post:
            result = llm_call("system", "user", model="anthropic/claude-sonnet-5")

        assert result.text == "hello from claude"
        assert result.provider == "anthropic"
        assert result.model == "claude-sonnet-5"

        call_args = mock_post.call_args
        assert "api.anthropic.com/v1/messages" in call_args.args[0]
        assert call_args.kwargs["headers"]["x-api-key"] == "sk-ant-test"
        assert call_args.kwargs["headers"]["anthropic-version"] == "2023-06-01"
        assert call_args.kwargs["json"] == {
            "model": "claude-sonnet-5",
            "max_tokens": 4096,
            "system": "system",
            "messages": [{"role": "user", "content": "user"}],
        }

    def test_a_retired_model_is_an_error(self, monkeypatch):
        # https://platform.claude.com/docs/en/api/errors: a 404 not_found_error.
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        gone = _mock_response({"type": "error", "error": {
            "type": "not_found_error", "message": "model: claude-sonnet-4-20250514",
        }}, status_code=404)
        with patch("nthlayer_common.llm.httpx.post", return_value=gone) as mock_post, \
                pytest.raises(LLMError, match="HTTP 404") as exc:
            llm_call("system", "user", model="anthropic/claude-sonnet-4-20250514")
        assert exc.value.status_code == 404
        assert mock_post.call_count == 1


class TestDefaultModel:
    """The model used when nobody names one (opensrm-s6f4m)."""

    @staticmethod
    def _default_model_in_a_new_process(env_model: str | None, module: str = "llm") -> str:
        # Read at import, so each case needs a process of its own.
        env = {k: v for k, v in os.environ.items() if k != "NTHLAYER_MODEL"}
        if env_model is not None:
            env["NTHLAYER_MODEL"] = env_model
        done = subprocess.run(
            [sys.executable, "-c", f"from nthlayer_common.{module} import DEFAULT_MODEL; print(DEFAULT_MODEL)"],
            env=env, capture_output=True, text=True, check=True,
        )
        return done.stdout.strip()

    def test_is_sonnet_5(self):
        # A literal on purpose: changing the default is a decision, not a refactor.
        # Before changing it, read docs/llm-interface.md, "The default model".
        assert BUILT_IN_MODEL == "anthropic/claude-sonnet-5"

    @pytest.mark.parametrize("module", ["llm", "llm_structured"])
    def test_is_used_when_the_environment_names_none(self, module):
        assert self._default_model_in_a_new_process(None, module) == BUILT_IN_MODEL

    @pytest.mark.parametrize("module", ["llm", "llm_structured"])
    def test_is_used_when_the_variable_is_empty(self, module):
        # As a compose file's ${NTHLAYER_MODEL:-} leaves it.
        assert self._default_model_in_a_new_process("", module) == BUILT_IN_MODEL

    @pytest.mark.parametrize("module", ["llm", "llm_structured"])
    def test_gives_way_to_the_environment(self, module):
        assert self._default_model_in_a_new_process("openai/gpt-4o", module) == "openai/gpt-4o"

    def test_is_exported_for_the_other_members(self):
        assert nthlayer_common.BUILT_IN_MODEL == BUILT_IN_MODEL
        assert "BUILT_IN_MODEL" in nthlayer_common.__all__

    def test_is_what_a_call_that_names_no_model_sends(self, monkeypatch):
        # A name no source file holds, so only DEFAULT_MODEL can have supplied it.
        monkeypatch.setattr("nthlayer_common.llm.DEFAULT_MODEL", "anthropic/claude-the-default")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        reply = _mock_response({"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"})
        with patch("nthlayer_common.llm.httpx.post", return_value=reply) as mock_post:
            result = llm_call("system", "user")
        assert mock_post.call_args.kwargs["json"]["model"] == "claude-the-default"
        assert result.model == "claude-the-default"

    def test_is_the_example_when_a_key_is_given_as_the_model(self):
        with pytest.raises(LLMError, match=f"e.g. '{BUILT_IN_MODEL}'"):
            llm_call("system", "user", model="sk-ant-test")


# Response shapes from Anthropic's Messages API docs: every content block has a
# type, a thinking block's text is empty unless the request asks for it, and
# stop_details is null except on a refusal.
# https://platform.claude.com/docs/en/build-with-claude/thinking
# https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback
THINKING_BLOCK = {"type": "thinking", "thinking": "", "signature": "c2lnbmF0dXJl"}


class TestAnthropicContentBlocks:
    """Current models think by default, so the text is not always the first block."""

    @staticmethod
    def _call(monkeypatch, body: dict, **kwargs) -> LLMResponse:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        usage = {"input_tokens": 10, "output_tokens": 5}
        with patch(
            "nthlayer_common.llm.httpx.post",
            return_value=_mock_response({"stop_details": None, "usage": usage, **body}),
        ) as mock_post:
            try:
                return llm_call("system", "user", model="anthropic/claude-sonnet-5", **kwargs)
            finally:
                # A reply was received: asking again would pay for the same outcome.
                assert mock_post.call_count == 1
                assert mock_post.call_args.kwargs["json"]["max_tokens"] == kwargs.get("max_tokens", 4096)

    def test_text_after_a_thinking_block(self, monkeypatch):
        result = self._call(monkeypatch, {
            "content": [THINKING_BLOCK, {"type": "text", "text": " the answer\n"}],
            "stop_reason": "end_turn",
        })
        assert result.text == " the answer\n"

    def test_thinking_text_is_not_part_of_the_answer(self, monkeypatch):
        # The shape of display: "summarized".
        result = self._call(monkeypatch, {
            "content": [
                {**THINKING_BLOCK, "thinking": "Let me work it out."},
                {"type": "text", "text": "the answer"},
            ],
            "stop_reason": "end_turn",
        })
        assert result.text == "the answer"

    def test_every_text_block_in_order(self, monkeypatch):
        result = self._call(monkeypatch, {
            "content": [
                {"type": "text", "text": "first, "},
                THINKING_BLOCK,
                {"type": "text", "text": "second"},
            ],
            "stop_reason": "end_turn",
        })
        assert result.text == "first, second"

    def test_text_cut_off_at_max_tokens_is_still_returned(self, monkeypatch):
        result = self._call(monkeypatch, {
            "content": [THINKING_BLOCK, {"type": "text", "text": "half an ans"}],
            "stop_reason": "max_tokens",
        })
        assert result.text == "half an ans"

    def test_max_tokens_spent_on_thinking_is_an_error_naming_the_limit(self, monkeypatch):
        with pytest.raises(LLMError, match="max_tokens=123") as exc:
            self._call(
                monkeypatch, {"content": [THINKING_BLOCK], "stop_reason": "max_tokens"}, max_tokens=123,
            )
        assert exc.value.provider == "anthropic"
        assert exc.value.model == "claude-sonnet-5"

    @pytest.mark.parametrize(
        "content",
        [
            [],
            [THINKING_BLOCK],
            [{**THINKING_BLOCK, "thinking": "Let me work it out."}],
            [{"type": "text", "text": ""}],
            [{"type": "text", "text": "\n\n"}],
        ],
        ids=["none", "thinking", "thinking-with-text", "empty-text", "blank-text"],
    )
    def test_no_text_is_an_error_not_an_empty_answer(self, monkeypatch, content):
        with pytest.raises(LLMError, match="no text.*end_turn") as exc:
            self._call(monkeypatch, {"content": content, "stop_reason": "end_turn"})
        assert "max_tokens" not in str(exc.value)
        assert (exc.value.provider, exc.value.model) == ("anthropic", "claude-sonnet-5")

    @pytest.mark.parametrize(
        "content", [[], [{"type": "text", "text": "Here is how"}]], ids=["before-any-text", "part-way"],
    )
    def test_a_refusal_is_an_error_even_with_partial_text(self, monkeypatch, content):
        with pytest.raises(LLMError, match="declined.*cyber") as exc:
            self._call(monkeypatch, {
                "content": content,
                "stop_reason": "refusal",
                "stop_details": {"type": "refusal", "category": "cyber", "explanation": None},
            })
        assert "None" not in str(exc.value)
        assert (exc.value.provider, exc.value.model) == ("anthropic", "claude-sonnet-5")

    @pytest.mark.parametrize(
        "details", [None, {"type": "refusal", "category": None, "explanation": None}], ids=["no-details", "no-category"],
    )
    def test_a_refusal_without_a_category(self, monkeypatch, details):
        with pytest.raises(LLMError, match="declined.*no category given"):
            self._call(monkeypatch, {"content": [], "stop_reason": "refusal", "stop_details": details})


    def test_a_refusal_gives_the_explanation_it_came_with(self, monkeypatch):
        with pytest.raises(LLMError, match=r"declined the request \(bio\): Outside the usage policy\."):
            self._call(monkeypatch, {
                "content": [],
                "stop_reason": "refusal",
                "stop_details": {
                    "type": "refusal", "category": "bio", "explanation": "Outside the usage policy.",
                },
            })


class TestOpenAICompatibleReplyWithoutText:
    """The same rule for every other provider: no text is an error, asked once.

    Shapes from OpenAI's Chat Completions reference: content is null when the
    model refuses, and finish_reason is "length" at the token limit.
    https://platform.openai.com/docs/api-reference/chat/object
    """

    @staticmethod
    def _call(monkeypatch, choice: dict, model: str = "openai/gpt-4o", **kwargs) -> LLMResponse:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        with patch(
            "nthlayer_common.llm.httpx.post", return_value=_mock_response({"choices": [choice]}),
        ) as mock_post:
            try:
                return llm_call("system", "user", model=model, **kwargs)
            finally:
                assert mock_post.call_count == 1
                assert mock_post.call_args.kwargs["json"]["max_tokens"] == kwargs.get("max_tokens", 4096)

    @pytest.mark.parametrize("content", [None, "", "\n\n"], ids=["null", "empty", "blank"])
    def test_is_an_error_with_the_finish_reason(self, monkeypatch, content):
        with pytest.raises(LLMError, match="no text.*content_filter") as exc:
            self._call(monkeypatch, {
                "message": {"role": "assistant", "content": content}, "finish_reason": "content_filter",
            })
        assert "max_tokens" not in str(exc.value)
        assert (exc.value.provider, exc.value.model) == ("openai", "gpt-4o")

    @pytest.mark.parametrize("content", [None, "Here is how"], ids=["no-content", "after-some-text"])
    def test_a_refusal_gives_its_reason(self, monkeypatch, content):
        with pytest.raises(LLMError, match=r"declined the request: I can't help with that\.") as exc:
            self._call(monkeypatch, {
                "message": {"role": "assistant", "content": content, "refusal": "I can't help with that."},
                "finish_reason": "stop",
            })
        assert (exc.value.provider, exc.value.model) == ("openai", "gpt-4o")

    @pytest.mark.parametrize(
        "message",
        [{"role": "assistant", "content": ""}, {"role": "assistant", "content": None, "refusal": "No."}],
        ids=["no-text", "refusal"],
    )
    def test_the_error_names_the_provider_that_answered(self, monkeypatch, message):
        with pytest.raises(LLMError) as exc:
            self._call(monkeypatch, {"message": message, "finish_reason": "stop"}, model="ollama/llama3.1")
        assert (exc.value.provider, exc.value.model) == ("ollama", "llama3.1")

    def test_a_null_refusal_is_not_one(self, monkeypatch):
        result = self._call(monkeypatch, {
            "message": {"role": "assistant", "content": " the answer\n", "refusal": None},
            "finish_reason": "stop",
        })
        assert result.text == " the answer\n"

    def test_names_the_limit_when_it_was_reached(self, monkeypatch):
        with pytest.raises(LLMError, match="max_tokens=123") as exc:
            self._call(monkeypatch, {
                "message": {"role": "assistant", "content": ""}, "finish_reason": "length",
            }, max_tokens=123)
        assert (exc.value.provider, exc.value.model) == ("openai", "gpt-4o")

    def test_text_cut_off_at_the_limit_is_still_returned(self, monkeypatch):
        result = self._call(monkeypatch, {
            "message": {"role": "assistant", "content": "half an ans"}, "finish_reason": "length",
        })
        assert result.text == "half an ans"


class TestOpenAIPath:
    def test_successful_call(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        mock_resp = _mock_response({
            "choices": [{"message": {"content": "hello from gpt"}}],
            "usage": {"prompt_tokens": 80, "completion_tokens": 40},
        })

        with patch("nthlayer_common.llm.httpx.post", return_value=mock_resp) as mock_post:
            result = llm_call("system", "user", model="openai/gpt-4o")

        assert result.text == "hello from gpt"
        assert result.provider == "openai"
        assert result.model == "gpt-4o"

        call_args = mock_post.call_args
        assert "api.openai.com/v1/chat/completions" in call_args.args[0]
        assert "Bearer sk-test" in call_args.kwargs["headers"]["Authorization"]
        assert call_args.kwargs["json"] == {
            "model": "gpt-4o",
            "max_tokens": 4096,
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "user"},
            ],
        }

    @pytest.mark.parametrize(
        ("choices", "message"),
        [([], "empty choices"), ([{"message": None, "finish_reason": "stop"}], "no text")],
        ids=["no-choice", "no-message"],
    )
    def test_a_reply_without_a_message_is_an_error(self, monkeypatch, choices, message):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        reply = _mock_response({"choices": choices})
        with patch("nthlayer_common.llm.httpx.post", return_value=reply), \
                pytest.raises(LLMError, match=message):
            llm_call("system", "user", model="openai/gpt-4o")


class TestOllamaPath:
    def test_correct_url(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_BASE", raising=False)
        mock_resp = _mock_response({"choices": [{"message": {"content": "local response"}}]})

        with patch("nthlayer_common.llm.httpx.post", return_value=mock_resp) as mock_post:
            result = llm_call("system", "user", model="ollama/llama3.1")

        call_args = mock_post.call_args
        assert "localhost:11434/v1/chat/completions" in call_args.args[0]
        assert result.provider == "ollama"


class TestCustomBaseURL:
    def test_openai_api_base_override(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_BASE", "http://custom:1234/v1")
        mock_resp = _mock_response({"choices": [{"message": {"content": "custom"}}]})

        with patch("nthlayer_common.llm.httpx.post", return_value=mock_resp) as mock_post:
            llm_call("system", "user", model="custom/my-model")

        call_args = mock_post.call_args
        assert call_args.args[0] == "http://custom:1234/v1/chat/completions"


class TestMissingAPIKey:
    def test_anthropic_no_key_raises(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

        with pytest.raises(LLMError, match="ANTHROPIC_API_KEY not set"):
            llm_call("system", "user", model="anthropic/claude-sonnet-5")


class TestTimeout:
    def test_timeout_raises_llm_error(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

        with (
            patch("nthlayer_common.llm.httpx.post", side_effect=httpx.TimeoutException("timed out")),
            pytest.raises(LLMError, match="Timeout"),
        ):
            llm_call("system", "user", model="anthropic/claude-sonnet-5", timeout=5, retry=0)


class TestHTTPError:
    def test_429_raises_llm_error(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        resp = httpx.Response(
            status_code=429,
            text="Rate limit exceeded",
            request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
        )

        with (
            patch("nthlayer_common.llm.httpx.post", return_value=resp),
            pytest.raises(LLMError, match="HTTP 429"),
        ):
            llm_call("system", "user", model="openai/gpt-4o", retry=0)


class TestGuessProvider:
    def test_claude_is_anthropic(self):
        assert _guess_provider("claude-sonnet-5") == "anthropic"

    def test_gpt_is_openai(self):
        assert _guess_provider("gpt-4o") == "openai"

    def test_o_series_is_openai(self):
        assert _guess_provider("o1-preview") == "openai"
        assert _guess_provider("o3-mini") == "openai"

    def test_llama_is_ollama(self):
        assert _guess_provider("llama3.1") == "ollama"

    def test_unknown_defaults_to_openai(self):
        assert _guess_provider("some-unknown-model") == "openai"


class TestLLMResponseFields:
    def test_all_fields_populated(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        mock_resp = _mock_response({
            "choices": [{"message": {"content": "test output"}}],
            "usage": {"prompt_tokens": 80, "completion_tokens": 40},
        })

        with patch("nthlayer_common.llm.httpx.post", return_value=mock_resp):
            result = llm_call("system", "user", model="openai/gpt-4o")

        assert isinstance(result, LLMResponse)
        assert result.text == "test output"
        assert result.model == "gpt-4o"
        assert result.provider == "openai"
        assert result.input_tokens == 80
        assert result.output_tokens == 40

    def test_token_counts_from_anthropic(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        mock_resp = _mock_response({
            "content": [{"type": "text", "text": "hello"}],
            "usage": {"input_tokens": 150, "output_tokens": 75},
        })

        with patch("nthlayer_common.llm.httpx.post", return_value=mock_resp):
            result = llm_call("system", "user", model="anthropic/claude-sonnet-5")

        assert result.input_tokens == 150
        assert result.output_tokens == 75

    def test_missing_usage_returns_none(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        mock_resp = _mock_response({"choices": [{"message": {"content": "no usage"}}]})

        with patch("nthlayer_common.llm.httpx.post", return_value=mock_resp):
            result = llm_call("system", "user", model="openai/gpt-4o")

        assert result.input_tokens is None
        assert result.output_tokens is None


class TestStatusCodeClassification:
    def test_429_is_transient(self):
        assert _is_transient(429) is True

    def test_502_is_transient(self):
        assert _is_transient(502) is True

    def test_503_is_transient(self):
        assert _is_transient(503) is True

    def test_408_is_transient(self):
        assert _is_transient(408) is True

    def test_401_is_permanent(self):
        assert _is_transient(401) is False

    def test_400_is_permanent(self):
        assert _is_transient(400) is False

    def test_403_is_permanent(self):
        assert _is_transient(403) is False

    def test_404_is_permanent(self):
        assert _is_transient(404) is False

    def test_422_is_permanent(self):
        assert _is_transient(422) is False

    def test_500_is_transient(self):
        """500 assumed transient — some providers return 500 for internal errors."""
        assert _is_transient(500) is True

    def test_504_is_transient(self):
        assert _is_transient(504) is True

    def test_200_is_not_transient(self):
        assert _is_transient(200) is False


class TestParseRetryAfter:
    def test_integer_seconds(self):
        resp = httpx.Response(
            status_code=429, text="",
            headers={"Retry-After": "3"},
            request=httpx.Request("POST", "https://mock"),
        )
        assert _parse_retry_after(resp) == 3.0

    def test_missing_header_returns_zero(self):
        resp = httpx.Response(
            status_code=429, text="",
            request=httpx.Request("POST", "https://mock"),
        )
        assert _parse_retry_after(resp) == 0.0

    def test_invalid_header_returns_zero(self):
        resp = httpx.Response(
            status_code=429, text="",
            headers={"Retry-After": "not-a-number"},
            request=httpx.Request("POST", "https://mock"),
        )
        assert _parse_retry_after(resp) == 0.0

    def test_float_seconds(self):
        resp = httpx.Response(
            status_code=429, text="",
            headers={"Retry-After": "1.5"},
            request=httpx.Request("POST", "https://mock"),
        )
        assert _parse_retry_after(resp) == 1.5


class TestRetryTransient:
    def test_429_retries_then_succeeds(self, monkeypatch):
        """429 twice then 200 — llm_call returns successfully."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        fail_resp = httpx.Response(
            status_code=429, text="Rate limited",
            request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
        )
        ok_resp = _mock_response({
            "choices": [{"message": {"content": "finally"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        })
        call_count = {"n": 0}

        def mock_post(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] <= 2:
                raise httpx.HTTPStatusError("429", request=fail_resp.request, response=fail_resp)
            return ok_resp

        with (
            patch("nthlayer_common.llm.httpx.post", side_effect=mock_post),
            patch("nthlayer_common.llm.time.sleep"),
        ):
            result = llm_call("system", "user", model="openai/gpt-4o", retry=3)

        assert result.text == "finally"
        assert call_count["n"] == 3

    def test_permanent_401_fails_immediately(self, monkeypatch):
        """401 raises LLMError immediately — no retry."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        resp = httpx.Response(
            status_code=401, text="Unauthorized",
            request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
        )
        call_count = {"n": 0}

        def mock_post(*args, **kwargs):
            call_count["n"] += 1
            raise httpx.HTTPStatusError("401", request=resp.request, response=resp)

        with (
            patch("nthlayer_common.llm.httpx.post", side_effect=mock_post),
            pytest.raises(LLMError, match="HTTP 401"),
        ):
            llm_call("system", "user", model="openai/gpt-4o", retry=3)

        assert call_count["n"] == 1

    def test_retry_exhaustion_raises(self, monkeypatch):
        """503 on every attempt — raises LLMError after all retries."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        resp = httpx.Response(
            status_code=503, text="Service Unavailable",
            request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
        )

        def mock_post(*args, **kwargs):
            raise httpx.HTTPStatusError("503", request=resp.request, response=resp)

        with (
            patch("nthlayer_common.llm.httpx.post", side_effect=mock_post),
            patch("nthlayer_common.llm.time.sleep"),
            pytest.raises(LLMError, match="HTTP 503"),
        ):
            llm_call("system", "user", model="openai/gpt-4o", retry=2)

    def test_retry_zero_disables_retry(self, monkeypatch):
        """retry=0 raises on first transient failure."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        resp = httpx.Response(
            status_code=429, text="Rate limited",
            request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
        )
        call_count = {"n": 0}

        def mock_post(*args, **kwargs):
            call_count["n"] += 1
            raise httpx.HTTPStatusError("429", request=resp.request, response=resp)

        with (
            patch("nthlayer_common.llm.httpx.post", side_effect=mock_post),
            pytest.raises(LLMError, match="HTTP 429"),
        ):
            llm_call("system", "user", model="openai/gpt-4o", retry=0)

        assert call_count["n"] == 1

    def test_connect_error_retries(self, monkeypatch):
        """ConnectError is transient — retries then succeeds."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        ok_resp = _mock_response({
            "choices": [{"message": {"content": "recovered"}}],
        })
        call_count = {"n": 0}

        def mock_post(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise httpx.ConnectError("Connection refused")
            return ok_resp

        with (
            patch("nthlayer_common.llm.httpx.post", side_effect=mock_post),
            patch("nthlayer_common.llm.time.sleep"),
        ):
            result = llm_call("system", "user", model="openai/gpt-4o", retry=2)

        assert result.text == "recovered"
        assert call_count["n"] == 2

    def test_timeout_retries(self, monkeypatch):
        """TimeoutException is transient — retries then succeeds."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        ok_resp = _mock_response({
            "content": [{"type": "text", "text": "recovered"}],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        })
        call_count = {"n": 0}

        def mock_post(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise httpx.TimeoutException("timed out")
            return ok_resp

        with (
            patch("nthlayer_common.llm.httpx.post", side_effect=mock_post),
            patch("nthlayer_common.llm.time.sleep"),
        ):
            result = llm_call("system", "user", model="anthropic/claude-sonnet-5", retry=2)

        assert result.text == "recovered"


class TestRetryAfterRespected:
    def test_retry_after_header_used_as_floor(self, monkeypatch):
        """Retry-After header sets minimum delay."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        fail_resp = httpx.Response(
            status_code=429, text="Rate limited",
            headers={"Retry-After": "5"},
            request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
        )
        ok_resp = _mock_response({"choices": [{"message": {"content": "ok"}}]})
        call_count = {"n": 0}

        def mock_post(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise httpx.HTTPStatusError("429", request=fail_resp.request, response=fail_resp)
            return ok_resp

        sleep_times = []

        def mock_sleep(seconds):
            sleep_times.append(seconds)

        with (
            patch("nthlayer_common.llm.httpx.post", side_effect=mock_post),
            patch("nthlayer_common.llm.time.sleep", side_effect=mock_sleep),
        ):
            result = llm_call("system", "user", model="openai/gpt-4o", retry=2, timeout=30)

        assert result.text == "ok"
        assert sleep_times[0] >= 5.0


class TestTimeoutBudget:
    def test_skips_retry_when_budget_exhausted(self, monkeypatch):
        """Don't retry if remaining timeout is less than backoff delay."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        resp = httpx.Response(
            status_code=429, text="Rate limited",
            headers={"Retry-After": "60"},
            request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
        )

        def mock_post(*args, **kwargs):
            raise httpx.HTTPStatusError("429", request=resp.request, response=resp)

        with (
            patch("nthlayer_common.llm.httpx.post", side_effect=mock_post),
            pytest.raises(LLMError, match="429"),
        ):
            llm_call("system", "user", model="openai/gpt-4o", retry=3, timeout=5)


class TestLLMErrorStatusCode:
    def test_status_code_on_permanent_error(self, monkeypatch):
        """LLMError carries status_code for HTTP errors."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        resp = httpx.Response(
            status_code=401, text="Unauthorized",
            request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
        )

        with (
            patch("nthlayer_common.llm.httpx.post", return_value=resp),
            pytest.raises(LLMError) as exc_info,
        ):
            llm_call("system", "user", model="openai/gpt-4o", retry=0)

        assert exc_info.value.status_code == 401

    def test_status_code_on_transient_exhaustion(self, monkeypatch):
        """LLMError carries status_code after retry exhaustion."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        resp = httpx.Response(
            status_code=503, text="Unavailable",
            request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
        )

        def mock_post(*args, **kwargs):
            raise httpx.HTTPStatusError("503", request=resp.request, response=resp)

        with (
            patch("nthlayer_common.llm.httpx.post", side_effect=mock_post),
            patch("nthlayer_common.llm.time.sleep"),
            pytest.raises(LLMError) as exc_info,
        ):
            llm_call("system", "user", model="openai/gpt-4o", retry=1)

        assert exc_info.value.status_code == 503

    def test_status_code_none_on_timeout(self, monkeypatch):
        """LLMError has no status_code for timeout errors."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

        with (
            patch("nthlayer_common.llm.httpx.post", side_effect=httpx.TimeoutException("timed out")),
            patch("nthlayer_common.llm.time.sleep"),
            pytest.raises(LLMError) as exc_info,
        ):
            llm_call("system", "user", model="anthropic/claude-sonnet-5", retry=1)

        assert exc_info.value.status_code is None

    def test_backward_compat_no_status_code_attr(self):
        """LLMError without status_code defaults to None."""
        err = LLMError("test", "provider", "model")
        assert err.status_code is None
