"""CoreAPIClient against core's authentication [opensrm-rbwy, decision D3].

The fake core below is written from core's own auth contract (nthlayer-core
``auth.py`` and the ``/whoami`` OpenAPI entry, opensrm-xgm4), not from the
client:

- Every route but ``/health`` needs ``Authorization: Bearer <token>``; the
  scheme is case-insensitive and a token with surrounding space is refused.
- A missing, malformed or unknown token is 401 ``{"error": "unauthorized"}``
  with ``WWW-Authenticate: Bearer realm="nthlayer-core"``.
- A method outside GET/HEAD/OPTIONS needs the ``writer`` or ``operator`` role;
  otherwise 403 ``{"error": "forbidden", "detail": {"required_roles": [...]}}``.
- ``GET /whoami`` answers ``{"principal", "roles", "auth"}`` (the Whoami
  schema: additionalProperties false, roles in operator/reader/writer, auth in
  token/open/insecure-no-auth). Open mode: ``anonymous`` with every role.
"""

from __future__ import annotations

import dataclasses

import httpx
import pytest

from nthlayer_common import api_client as api_module
from nthlayer_common.api_client import (
    CORE_TOKEN_ENV,
    FORBIDDEN,
    INVALID_WHOAMI,
    UNAUTHORIZED,
    WHOAMI_AUTH_MODES,
    WHOAMI_ROLES,
    WHOAMI_WRITE_ROLES,
    CoreAPIClient,
    Whoami,
)

ROLES = {"reader", "writer", "operator"}
WRITE_ROLES = {"writer", "operator"}
READ_METHODS = {"GET", "HEAD", "OPTIONS"}


class FakeCore:
    """Core's AuthMiddleware and /whoami, as nthlayer-core documents them."""

    def __init__(self, tokens: dict[str, tuple[str, set[str]]] | None) -> None:
        self.tokens = tokens  # None: open mode (loopback, no tokens file)
        self.requests: list[httpx.Request] = []

    def _bearer(self, request: httpx.Request) -> str | None:
        value = request.headers.get("authorization")
        if value is None:
            return None
        scheme, _, token = value.partition(" ")
        if scheme.lower() != "bearer" or not token or token != token.strip():
            return None
        return token

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json={"status": "ok"})

        if self.tokens is None:
            principal, roles, mode = "anonymous", ROLES, "open"
        else:
            token = self._bearer(request)
            entry = self.tokens.get(token) if token is not None else None
            if entry is None:
                return httpx.Response(
                    401,
                    json={"error": "unauthorized"},
                    headers={"WWW-Authenticate": 'Bearer realm="nthlayer-core"'},
                )
            principal, roles = entry
            mode = "token"
            needed = ROLES if request.method in READ_METHODS else WRITE_ROLES
            if not roles & needed:
                return httpx.Response(
                    403, json={"error": "forbidden", "detail": {"required_roles": sorted(needed)}}
                )

        if path == "/whoami":
            return httpx.Response(
                200, json={"principal": principal, "roles": sorted(roles), "auth": mode}
            )
        if path == "/verdicts" and request.method == "POST":
            return httpx.Response(201, json={"id": "vrd-1"})
        return httpx.Response(404, json={"error": "not_found"})


@pytest.fixture
def route(monkeypatch: pytest.MonkeyPatch):
    """Send the client's traffic to a given handler (no network)."""
    real_client = httpx.AsyncClient

    def use(handler):
        def client(**kwargs):
            return real_client(transport=httpx.MockTransport(handler), **kwargs)

        monkeypatch.setattr(api_module.httpx, "AsyncClient", client)
        return handler

    return use


@pytest.fixture(autouse=True)
def no_ambient_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(CORE_TOKEN_ENV, raising=False)


def _client(**kwargs) -> CoreAPIClient:
    return CoreAPIClient(base_url="http://core", max_retries=0, **kwargs)


async def test_token_from_the_environment_is_sent_as_a_bearer(route, monkeypatch) -> None:
    core = route(FakeCore({"tok-writer": ("worker-1", {"writer"})}))
    monkeypatch.setenv(CORE_TOKEN_ENV, "tok-writer")

    async with _client() as client:
        result = await client.submit_verdict({"id": "vrd-1"})

    assert result.ok is True
    assert core.requests[0].headers["authorization"] == "Bearer tok-writer"


async def test_explicit_token_wins_over_the_environment(route, monkeypatch) -> None:
    core = route(FakeCore({"tok-op": ("bench-alice", {"operator"})}))
    monkeypatch.setenv(CORE_TOKEN_ENV, "tok-stale")

    async with _client(token="tok-op") as client:
        result = await client.whoami()

    assert result.ok is True
    assert core.requests[0].headers["authorization"] == "Bearer tok-op"


@pytest.mark.parametrize("env_value", [None, ""], ids=["unset", "empty"])
async def test_no_token_sends_no_header_and_open_core_admits(
    route, monkeypatch, env_value
) -> None:
    core = route(FakeCore(None))
    if env_value is not None:
        monkeypatch.setenv(CORE_TOKEN_ENV, env_value)

    async with _client() as client:
        result = await client.whoami()

    assert "authorization" not in core.requests[0].headers
    assert result.data == Whoami(principal="anonymous", roles=frozenset(ROLES), auth="open")


async def test_missing_token_is_typed_unauthorized(route) -> None:
    route(FakeCore({"tok": ("worker-1", {"writer"})}))

    async with _client() as client:
        result = await client.submit_verdict({"id": "vrd-1"})

    assert (result.ok, result.status_code, result.error) == (False, 401, UNAUTHORIZED)
    assert result.unauthorized is True
    assert result.forbidden is False
    assert result.detail == {"token_sent": False}


async def test_unknown_token_is_typed_unauthorized(route) -> None:
    route(FakeCore({"tok": ("worker-1", {"writer"})}))

    async with _client(token="tok-revoked") as client:
        result = await client.whoami()

    assert result.unauthorized is True
    assert result.detail == {"token_sent": True}


async def test_reader_writing_is_typed_forbidden_with_core_detail(route) -> None:
    route(FakeCore({"tok-read": ("dashboard", {"reader"})}))

    async with _client(token="tok-read") as client:
        result = await client.submit_verdict({"id": "vrd-1"})

    assert (result.ok, result.status_code, result.error) == (False, 403, FORBIDDEN)
    assert result.forbidden is True
    assert result.unauthorized is False
    assert result.detail == {"required_roles": ["operator", "writer"]}


@pytest.mark.parametrize(
    ("status", "body"),
    [
        pytest.param(401, "<html>Sign in</html>", id="proxy-401-html"),
        pytest.param(403, "<html>Denied</html>", id="proxy-403-html"),
        pytest.param(403, '{"error": "forbidden", "detail": "no"}', id="403-non-dict-detail"),
    ],
)
async def test_auth_refusal_is_typed_whatever_the_body(route, status, body) -> None:
    route(lambda request: httpx.Response(status, text=body))

    async with _client(token="tok") as client:
        result = await client.whoami()

    assert result.status_code == status
    assert result.error == (UNAUTHORIZED if status == 401 else FORBIDDEN)
    assert result.detail == ({"token_sent": True} if status == 401 else None)


async def test_auth_refusal_is_not_retried(route) -> None:
    core = route(FakeCore({"tok": ("worker-1", {"writer"})}))

    client = CoreAPIClient(base_url="http://core", max_retries=3, initial_backoff=0.0)
    async with client:
        result = await client.whoami()

    assert result.unauthorized is True
    assert result.detail == {"token_sent": False}
    assert len(core.requests) == 1


@pytest.mark.parametrize("status", [401, 403])
async def test_proxy_auth_refusal_is_typed_with_retries_on(route, status) -> None:
    """The default client retries; a 401/403 is still typed on the first answer."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status, text="<html>Denied</html>")

    route(handler)
    async with CoreAPIClient(base_url="http://core", initial_backoff=0.0, token="tok") as client:
        result = await client.whoami()

    assert result.error == (UNAUTHORIZED if status == 401 else FORBIDDEN)
    assert result.detail == ({"token_sent": True} if status == 401 else None)
    assert len(seen) == 1


async def test_health_needs_no_token(route) -> None:
    route(FakeCore({"tok": ("worker-1", {"writer"})}))

    async with _client() as client:
        result = await client.health()

    assert result.ok is True


async def test_whoami_returns_the_principal_core_authenticated(route) -> None:
    route(FakeCore({"tok-op": ("bench-alice", {"operator"})}))

    async with _client(token="tok-op") as client:
        result = await client.whoami()

    assert result.ok is True
    assert result.data == Whoami(principal="bench-alice", roles=frozenset({"operator"}), auth="token")


@pytest.mark.parametrize(
    "body",
    [
        pytest.param({"principal": "a", "roles": ["reader"]}, id="missing-auth"),
        pytest.param({"roles": ["reader"], "auth": "token", "user": "a"}, id="missing-principal"),
        pytest.param({"principal": "a", "auth": "token", "role": "reader"}, id="missing-roles"),
        pytest.param({"principal": "", "roles": ["reader"], "auth": "token"}, id="empty-principal"),
        pytest.param({"principal": 7, "roles": ["reader"], "auth": "token"}, id="principal-not-str"),
        pytest.param({"principal": "a", "roles": "reader", "auth": "token"}, id="roles-not-list"),
        pytest.param({"principal": "a", "roles": {"reader": 1}, "auth": "token"}, id="roles-object"),
        pytest.param({"principal": "a", "roles": [1], "auth": "token"}, id="role-not-str"),
        pytest.param({"principal": "a", "roles": [["reader"]], "auth": "token"}, id="role-nested-list"),
        pytest.param({"principal": "a", "roles": ["reader"], "auth": "basic"}, id="unknown-auth"),
        pytest.param({"principal": "a", "roles": ["reader"], "auth": "Token"}, id="auth-wrong-case"),
        pytest.param({"principal": "a", "roles": ["reader"], "auth": ["token"]}, id="auth-list"),
        pytest.param({"principal": "a", "roles": ["reader"], "auth": {"token": 1}}, id="auth-object"),
        pytest.param(["principal"], id="not-an-object"),
        pytest.param(["principal", "roles", "auth"], id="list-of-the-key-names"),
    ],
)
async def test_whoami_body_that_is_not_cores_shape_is_refused(route, body) -> None:
    route(lambda request: httpx.Response(200, json=body))

    async with _client() as client:
        result = await client.whoami()

    assert (result.ok, result.error) == (False, INVALID_WHOAMI)
    assert result.detail == {"body": body}


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param(
            {"principal": "a", "roles": ["reader"], "auth": "token", "token_expires": "2027-01-01"},
            Whoami(principal="a", roles=frozenset({"reader"}), auth="token"),
            id="extra-key",
        ),
        pytest.param(
            {"principal": "a", "roles": ["reader", "approver"], "auth": "token"},
            Whoami(principal="a", roles=frozenset({"reader", "approver"}), auth="token"),
            id="unknown-role-kept",
        ),
        pytest.param(
            {"principal": "a", "roles": [], "auth": "token"},
            Whoami(principal="a", roles=frozenset(), auth="token"),
            id="no-roles",
        ),
    ],
)
async def test_whoami_reads_a_newer_cores_body(route, body, expected) -> None:
    """A key or a role core adds later does not refuse the body (opensrm-w084)."""
    route(lambda request: httpx.Response(200, json=body))

    async with _client() as client:
        result = await client.whoami()

    assert (result.ok, result.data) == (True, expected)


@pytest.mark.parametrize(
    ("auth", "authenticated"),
    [
        # core's Whoami schema enum for auth (_openapi/paths_health.py)
        pytest.param("token", True, id="token"),
        pytest.param("open", False, id="open"),
        pytest.param("insecure-no-auth", False, id="insecure-no-auth"),
    ],
)
def test_only_a_token_caller_is_authenticated(auth, authenticated) -> None:
    whoami = Whoami(principal="anonymous", roles=frozenset(ROLES), auth=auth)

    assert whoami.authenticated is authenticated


def test_auth_modes_are_cores() -> None:
    """The modes match core's Whoami schema enum, as the cases above list them."""
    assert {"token", "open", "insecure-no-auth"} == WHOAMI_AUTH_MODES


def test_write_roles_are_cores() -> None:
    """Core's published Forbidden response (docs/api/openapi.json,
    components.responses.Forbidden): "reads need any role, every other method
    writer or operator", example ``required_roles: ["operator", "writer"]``
    (opensrm-ljut)."""
    assert frozenset({"operator", "writer"}) == WHOAMI_WRITE_ROLES
    assert WHOAMI_WRITE_ROLES <= WHOAMI_ROLES


@pytest.mark.parametrize(
    ("roles", "can_write"),
    [
        pytest.param({"writer"}, True, id="writer"),
        pytest.param({"operator"}, True, id="operator"),
        pytest.param({"reader"}, False, id="reader"),
        pytest.param(set(), False, id="no-roles"),
        pytest.param({"reader", "writer"}, True, id="reader-and-writer"),
        # A role this client does not know is kept (w084) but grants nothing.
        pytest.param({"approver"}, False, id="unknown-role-only"),
        pytest.param({"reader", "approver"}, False, id="reader-and-unknown"),
        pytest.param({"approver", "operator"}, True, id="unknown-and-operator"),
    ],
)
def test_can_write_holds_a_write_role(roles, can_write) -> None:
    whoami = Whoami(principal="svc", roles=frozenset(roles), auth="token")

    assert whoami.can_write is can_write


@pytest.mark.parametrize("auth", ["open", "insecure-no-auth"])
def test_anonymous_caller_of_an_open_core_can_write(auth) -> None:
    """Core's /whoami description: in those modes every caller is anonymous
    with every role, so core accepts its writes; can_write is not
    ``authenticated``."""
    whoami = Whoami(principal="anonymous", roles=frozenset(ROLES), auth=auth)

    assert whoami.can_write is True


@pytest.mark.parametrize(
    "roles",
    [
        pytest.param({"reader"}, id="reader"),
        pytest.param({"writer"}, id="writer"),
        pytest.param({"operator"}, id="operator"),
        pytest.param({"reader", "operator"}, id="reader-and-operator"),
    ],
)
async def test_can_write_agrees_with_core_accepting_a_write(route, roles) -> None:
    """For each token, can_write says whether core takes a POST."""
    route(FakeCore({"tok": ("svc", roles)}))

    async with _client(token="tok") as client:
        whoami = await client.whoami()
        write = await client.submit_verdict({"id": "vrd-1"})

    assert whoami.ok is True
    assert whoami.data.can_write is write.ok
    assert write.ok or write.forbidden


async def test_whoami_non_json_success_is_refused(route) -> None:
    """A 200 that is not JSON (a proxy's page) is not core's Whoami."""
    route(lambda request: httpx.Response(200, text="<html>Welcome</html>"))

    async with _client() as client:
        result = await client.whoami()

    assert (result.ok, result.error, result.detail) == (False, INVALID_WHOAMI, {"body": None})


async def test_whoami_on_a_core_without_it_passes_the_404_through(route) -> None:
    route(lambda request: httpx.Response(404, json={"error": "not_found"}))

    async with _client() as client:
        result = await client.whoami()

    assert (result.ok, result.status_code, result.error) == (False, 404, "not_found")


@pytest.mark.parametrize(
    "token",
    [
        pytest.param("", id="empty"),
        pytest.param(" tok", id="leading-space"),
        pytest.param("tok\n", id="trailing-newline"),
        pytest.param("to k", id="inner-space"),
        pytest.param("tök", id="non-ascii"),
        pytest.param("a\x00b", id="nul"),
        pytest.param("a\x7fb", id="del"),
        pytest.param("a\tb", id="tab"),
    ],
)
def test_token_core_could_never_accept_is_refused_at_construction(token) -> None:
    with pytest.raises(ValueError):
        _client(token=token)


def test_token_from_the_environment_is_checked_too(monkeypatch) -> None:
    monkeypatch.setenv(CORE_TOKEN_ENV, "tok\n")

    with pytest.raises(ValueError):
        _client()


def test_token_is_not_in_the_repr() -> None:
    assert "tok-secret" not in repr(_client(token="tok-secret"))


def test_token_cannot_be_changed_after_construction() -> None:
    client = _client(token="tok-a")

    with pytest.raises(AttributeError):
        client.token = "tok-b"
    with pytest.raises(AttributeError):
        del client.token
    assert client.token == "tok-a"


def test_replace_checks_the_new_token() -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(_client(token="tok-a"), token="tok b")


async def test_auth_refusal_after_a_transient_error_is_typed(route) -> None:
    answers = iter([httpx.Response(503, json={"error": "unavailable"})])

    def handler(request: httpx.Request) -> httpx.Response:
        return next(answers, httpx.Response(401, json={"error": "unauthorized"}))

    route(handler)
    client = CoreAPIClient(base_url="http://core", max_retries=2, initial_backoff=0.0, token="tok")
    async with client:
        result = await client.whoami()

    assert (result.status_code, result.unauthorized) == (401, True)
    assert result.detail == {"token_sent": True}
