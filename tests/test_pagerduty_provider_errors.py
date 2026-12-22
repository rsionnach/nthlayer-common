"""PagerDutyProvider wraps the HTTP errors of python-pagerduty's own library.

opensrm-gqx0: python-pagerduty 7 is built on httpx2, so the client returns
``httpx2.Response`` objects; ``raise_for_status()`` on a 4xx/5xx raises
``httpx2.HTTPStatusError``, which does not derive from ``httpx.HTTPError``.
python-pagerduty 6 is built on httpx. The provider's dependency range
(``pagerduty>=6,<8``) allows both, and callers catch PagerDutyProviderError.

The stand-in client returns real httpx2 (or httpx) responses, as
python-pagerduty's RestApiV2Client.get/post do: a non-2xx status is returned
for the caller to check, not raised.
"""

from __future__ import annotations

from typing import Any

import httpx
import httpx2
import pytest

import nthlayer_common.providers.pagerduty as pd_module
from nthlayer_common.providers.pagerduty import PagerDutyProvider, PagerDutyProviderError


class _Client:
    """Stands in for RestApiV2Client: answers every call with one outcome."""

    def __init__(self, outcome: Any, library: Any = httpx2) -> None:
        self.outcome = outcome
        self.library = library

    def _answer(self, method: str, path: str) -> Any:
        if isinstance(self.outcome, Exception):
            raise self.outcome
        status, body = self.outcome
        request = self.library.Request(method.upper(), f"https://api.pagerduty.com{path}")
        return self.library.Response(status, json=body, request=request)

    def get(self, path: str, **kwargs: Any) -> Any:
        return self._answer("get", path)

    def post(self, path: str, **kwargs: Any) -> Any:
        return self._answer("post", path)

    def close(self) -> None:
        pass


def _provider(client: _Client) -> PagerDutyProvider:
    return PagerDutyProvider("tok", client_factory=lambda *a, **k: client)


NOT_FOUND = (404, {"error": {"message": "Not Found", "code": 2100}})


@pytest.mark.parametrize(
    "outcome",
    [
        pytest.param(NOT_FOUND, id="404"),
        pytest.param((500, {"error": {"message": "Internal Server Error"}}), id="500"),
        pytest.param((429, {"error": {"message": "Rate Limit Exceeded"}}), id="429"),
        pytest.param(
            httpx2.ConnectError("connection refused"), id="transport-error"
        ),
    ],
)
async def test_httpx2_errors_are_wrapped(outcome: Any) -> None:
    with pytest.raises(PagerDutyProviderError) as caught:
        await _provider(_Client(outcome)).get_team("PTEAM01")

    assert isinstance(caught.value.__cause__, httpx2.HTTPError)


async def test_httpx_errors_are_still_wrapped() -> None:
    """python-pagerduty 6 returns httpx responses."""
    with pytest.raises(PagerDutyProviderError) as caught:
        await _provider(_Client(NOT_FOUND, library=httpx)).get_team("PTEAM01")

    assert isinstance(caught.value.__cause__, httpx.HTTPStatusError)


async def test_success_returns_the_body() -> None:
    team = {"team": {"id": "PTEAM01", "name": "Payments"}}

    assert await _provider(_Client((200, team))).get_team("PTEAM01") == team["team"]


async def test_health_check_reports_an_httpx2_error_as_unreachable() -> None:
    health = await _provider(_Client(NOT_FOUND)).health_check()

    assert health.status == "unreachable"


def _response_library() -> Any:
    """The HTTP library whose Response the installed python-pagerduty returns."""
    name = pd_module.pagerduty.api_client.Response.__module__.split(".")[0]
    return {"httpx": httpx, "httpx2": httpx2}[name]


def test_error_base_is_the_library_python_pagerduty_uses() -> None:
    assert pd_module._client_http_error() is _response_library().HTTPError


def test_error_base_falls_back_to_httpx_when_the_client_layout_moves(monkeypatch) -> None:
    monkeypatch.delattr(pd_module.pagerduty.api_client, "Response")

    assert pd_module._client_http_error() is httpx.HTTPError


class _NotAnException:
    pass


@pytest.mark.parametrize(
    "attribute",
    [pytest.param("HTTPError", id="not-a-type"), pytest.param(_NotAnException, id="not-an-exception")],
)
def test_error_base_falls_back_when_the_library_error_is_not_an_exception(
    monkeypatch, attribute
) -> None:
    monkeypatch.setattr(_response_library(), "HTTPError", attribute)

    assert pd_module._client_http_error() is pd_module.httpx.HTTPError
