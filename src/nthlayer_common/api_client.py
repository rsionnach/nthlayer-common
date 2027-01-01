"""HTTP client for the nthlayer-core API.

Workers and bench communicate with core exclusively through this client.
Provides typed methods for all core endpoints with retry on transient failures.

Canonical import: ``from nthlayer_common.api_client import CoreAPIClient``
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal, get_args
from urllib.parse import quote

import httpx

logger = logging.getLogger(__name__)

# Transient HTTP status codes that trigger retry
_TRANSIENT_CODES = frozenset({502, 503, 504, 429})

# The connection was open and broke. Usually it is a kept-alive one core had
# closed: uvicorn does that after a 500 from an unhandled exception, and the
# next request can still go out on it [opensrm-82m0o]. httpx has dropped it by
# the time it raises, so a resend gets a new connection.
_CONNECTION_BROKE = (
    httpx.ReadError, httpx.WriteError, httpx.CloseError, httpx.RemoteProtocolError,
)
# A call is cancelled again after this long (see _end). Long enough for it to
# have released its connection, which a second cancellation would interrupt.
_CANCEL_AGAIN_SECONDS = 0.1

# GET /verdicts order values, and the response header in which core names the
# order it applied [opensrm-6imd]. A core that predates the parameter ignores
# it and sends no header: its newest-first page must not pass for ascending.
VERDICT_ORDERS = frozenset({"asc", "desc"})
VERDICT_ORDER_HEADER = "X-Verdict-Order"

# Authentication to core [opensrm-rbwy, decision D3
# (nthlayer/docs/superpowers/decisions/authentication-and-identity.md)].
# The client sends ``Authorization: Bearer <token>`` when it has a token;
# core answers 401 for a missing, malformed or unknown token and 403 when the
# token's roles do not allow the route. Those two come back as APIResult
# errors named here, whatever body (or proxy page) carried them.
CORE_TOKEN_ENV = "NTHLAYER_CORE_TOKEN"
UNAUTHORIZED = "unauthorized"
FORBIDDEN = "forbidden"
INVALID_WHOAMI = "invalid_whoami"
# GET /whoami: how core admits callers, and the roles this client knows
# (core's OpenAPI Whoami schema, opensrm-xgm4). Nothing checks roles against
# WHOAMI_ROLES: a role a newer core sends is kept (see Whoami).
WhoamiAuth = Literal["token", "open", "insecure-no-auth"]
WHOAMI_AUTH_MODES: frozenset[str] = frozenset(get_args(WhoamiAuth))
WHOAMI_ROLES = frozenset({"operator", "reader", "writer"})
# The roles core lets call a method outside GET/HEAD/OPTIONS (core's
# OpenAPI Forbidden response; core's auth.WRITE_ROLES). Whoami.can_write
# tests for one, so consumers need not copy core's set [opensrm-ljut].
WHOAMI_WRITE_ROLES = frozenset({"operator", "writer"})


@dataclass
class APIResult:
    """Result from a core API call. Check ok before using data."""

    ok: bool
    status_code: int
    data: Any = None
    error: str | None = None
    detail: dict | None = None

    @property
    def unauthorized(self) -> bool:
        """Core refused the caller's token (401): missing, malformed or unknown."""
        return self.error == UNAUTHORIZED

    @property
    def forbidden(self) -> bool:
        """Core knows the caller, but its roles do not allow the route (403)."""
        return self.error == FORBIDDEN


# GET /events, the change feed (core's OpenAPI ``getEvents``, opensrm-8fn6).
EVENT_KINDS: frozenset[str] = frozenset({"verdict", "assessment", "case"})
# Core clamps ``wait`` above this silently.
EVENTS_MAX_WAIT = 30
# Core clamps ``limit`` above this silently, so a page never holds more.
EVENTS_MAX_LIMIT = 1000
# Seconds a long-poll's request timeout exceeds the wait core honours, so the
# server's answer at the end of the wait always arrives first.
_LONG_POLL_MARGIN = 10.0
INVALID_EVENTS_PAGE = "invalid_events_page"
# get_events with an empty ``kinds`` list: refused without a request.
NO_KINDS = "no_kinds"
# iter_events was given, or reached, a cursor above the newest seq core has.
CURSOR_AHEAD = "cursor_ahead"
# get_events(records=True) answered without the records: a core older than
# ``include=record`` ignores the parameter. Its rows would read as records
# that are all gone.
RECORDS_NOT_INCLUDED = "records_not_included"
# An id core's /assessments/{id} route cannot carry; see _path_segment.
INVALID_ASSESSMENT_ID = "invalid_assessment_id"
# A lease name core's /leases/{name} route cannot carry; see _path_segment.
# Refused without a request: core's routing 404 would read as "no one holds it".
INVALID_LEASE_NAME = "invalid_lease_name"


class CoreAPIError(Exception):
    """A core call failed where no :class:`APIResult` can be returned.

    Raised only by :meth:`CoreAPIClient.iter_events`, which yields events and
    so has no result to hand back: a failed call, a page that breaks the
    feed's contract or a cursor ahead of the feed ends the iteration with
    this, never silently. ``result`` is the call's :class:`APIResult`. Its
    ``error`` is ``invalid_events_page`` for a malformed page, with what was
    wrong in ``detail``, and ``cursor_ahead`` for a cursor above core's
    newest seq, with ``detail`` ``{after, last_seq}``.
    """

    def __init__(self, result: APIResult) -> None:
        self.result = result
        message = f"core call failed: {result.error} (status {result.status_code})"
        if result.detail is not None:
            message += f": {result.detail}"
        super().__init__(message)


def _describe(error: Exception | None) -> str:
    """*error* with its type: httpx's transport errors often have no text."""
    return f"{type(error).__name__}: {error}" if str(error) else type(error).__name__


async def _end(calls: set[asyncio.Task]) -> None:
    """Cancel *calls* and wait until they are over.

    More than once if need be: a cancellation that arrives just as a connection
    opens can be lost in the library that opens it.
    """
    while calls:
        for call in calls:
            call.cancel()
        _, calls = await asyncio.wait(calls, timeout=_CANCEL_AGAIN_SECONDS)


def _path_segment(value: str) -> str | None:
    """*value* quoted as one URL path segment, or None if core could not route
    it: it decodes ``%2F`` before routing, "." and ".." are dot segments, which
    normalise away to another route, and a lone surrogate has no UTF-8 form."""
    if not value or "/" in value or value in (".", ".."):
        return None
    try:
        return quote(value, safe="")
    except UnicodeEncodeError:
        return None


def _lacks_records(body: Any) -> bool:
    """Whether a page asked for with its records has a row without one."""
    events = body.get("events") if isinstance(body, dict) else None
    return isinstance(events, list) and any(
        isinstance(event, dict) and "record" not in event for event in events)


def _events_page_problem(body: Any, after: int) -> str | None:
    """Why *body* is not a GET /events page read after *after*, or None.

    The contract: ``events`` a list of objects with integer ``seq`` greater
    than ``after``, strictly increasing; ``next`` an integer, the last
    row's seq, or ``after`` when there are none; ``last_seq``, which an older
    core does not send, an integer not below the last row's seq. A cursor
    that a page cannot advance would loop, and one it moves backwards would
    re-deliver.
    """
    if not isinstance(body, dict):
        return "body is not an object"
    events, nxt = body.get("events"), body.get("next")
    if not isinstance(events, list):
        return "events is not a list"
    if isinstance(nxt, bool) or not isinstance(nxt, int):
        return "next is not an integer"
    last_seq = body.get("last_seq", nxt)
    if isinstance(last_seq, bool) or not isinstance(last_seq, int):
        return "last_seq is not an integer"
    last = after
    for event in events:
        seq = event.get("seq") if isinstance(event, dict) else None
        if isinstance(seq, bool) or not isinstance(seq, int):
            return "an event has no integer seq"
        if seq <= last:
            return "seq does not increase past the cursor"
        last = seq
    if nxt != last:
        return "next is not the last seq (or after, with no events)"
    # With no events it is a cursor ahead of the feed, not a broken page.
    if events and last_seq < nxt:
        return "last_seq is below the last event's seq"
    return None


@dataclass(frozen=True)
class Whoami:
    """The caller as core authenticated it (GET /whoami).

    ``auth`` is ``token``, ``open`` (loopback, no tokens file) or
    ``insecure-no-auth``; in the last two every caller is ``anonymous`` with
    every role, so an operator is only real when ``authenticated``.

    ``roles`` holds what core sent, a role this client does not know
    included (``WHOAMI_ROLES`` are the ones it does): test membership of the
    role you need, never that the set holds only known roles.
    """

    principal: str
    roles: frozenset[str]
    auth: WhoamiAuth

    @property
    def authenticated(self) -> bool:
        """Core admitted the caller by its token.

        False for the anonymous caller of an ``open`` or ``insecure-no-auth``
        core, which holds every role.
        """
        return self.auth == "token"

    @property
    def can_write(self) -> bool:
        """Core accepts the caller's writes: it holds a ``WHOAMI_WRITE_ROLES`` role.

        True for the anonymous caller of an ``open`` or ``insecure-no-auth``
        core, which holds every role; a role this client does not know grants
        nothing. Approving takes more (core's ``operator``), so this does not
        say the caller may approve.
        """
        return not self.roles.isdisjoint(WHOAMI_WRITE_ROLES)


def _whoami_from(body: Any) -> Whoami | None:
    """A Whoami from core's response body, or None if it is not one.

    A tolerant reader (opensrm-w084): a key or a role a newer core adds does
    not refuse the body, so core can grow /whoami without a common release.
    ``auth`` stays exact: it decides ``authenticated``, so a mode this client
    does not know is refused rather than guessed.
    """
    if not isinstance(body, dict) or not {"principal", "roles", "auth"} <= set(body):
        return None
    principal, roles, auth = body["principal"], body["roles"], body["auth"]
    if not isinstance(principal, str) or not principal:
        return None
    if not isinstance(roles, list) or not all(isinstance(r, str) for r in roles):
        return None
    # A list or object auth is unhashable: refuse it before the set lookup.
    if not isinstance(auth, str) or auth not in WHOAMI_AUTH_MODES:
        return None
    return Whoami(principal=principal, roles=frozenset(roles), auth=auth)


def _check_token(token: str) -> None:
    """Refuse a token core could never accept, before any request.

    Core reads ``Bearer <token>`` and refuses a token with surrounding
    whitespace. The token must also be one header value httpx can send:
    visible ASCII only (0x21-0x7e), so no space, control character or
    non-ASCII letter, any of which would raise from every request instead.
    """
    if not token or not all("\x21" <= c <= "\x7e" for c in token):
        raise ValueError(
            f"{CORE_TOKEN_ENV} (or token=) must be a non-empty token of visible ASCII characters"
        )


@dataclass
class CoreAPIClient:
    """Async HTTP client for nthlayer-core API.

    Retries on transient failures (any transport error or timeout, 502, 503,
    504, 429) up to ``max_retries`` times with exponential backoff; the first
    resend after a broken connection does not wait. Writes are resent like
    reads, though core may have stored one whose answer was lost. Never raises
    on API errors — returns APIResult; the one exception is iter_events, which
    has no result to return and raises CoreAPIError.

    ``token`` is sent as ``Authorization: Bearer <token>``. Left as None, it
    is read from ``NTHLAYER_CORE_TOKEN`` (unset or empty: no header, which an
    open core on loopback accepts). A token core could never accept is a
    ValueError at construction.
    """

    base_url: str = "http://localhost:8000"
    max_retries: int = 3
    initial_backoff: float = 1.0
    max_backoff: float = 30.0
    timeout: float = 30.0
    token: str | None = field(default=None, repr=False)
    _client: httpx.AsyncClient = field(default=None, init=False, repr=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)
    # The calls in flight, each a task of its own so that close() can end it.
    _in_flight: set[asyncio.Task] = field(default_factory=set, init=False, repr=False)

    def __post_init__(self):
        self.base_url = self.base_url.rstrip("/")
        if self.token is None:
            self.token = os.environ.get(CORE_TOKEN_ENV) or None
        if self.token is not None:
            _check_token(self.token)
        # Set last: until here __init__ and __post_init__ may still write token.
        self._token_fixed = True

    def _refuse_token_change(self, name: str) -> None:
        # The token goes into the cached httpx client's headers, so it is fixed
        # at construction: make a new client to use another token.
        if name == "token" and getattr(self, "_token_fixed", False):
            raise AttributeError("CoreAPIClient.token is fixed at construction")

    def __setattr__(self, name: str, value: Any) -> None:
        self._refuse_token_change(name)
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        self._refuse_token_change(name)
        super().__delattr__(name)

    async def __aenter__(self) -> CoreAPIClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def _get_client(self) -> httpx.AsyncClient:
        async with self._lock:
            if self._client is None or self._client.is_closed:
                headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
                self._client = httpx.AsyncClient(
                    base_url=self.base_url,
                    timeout=self.timeout,
                    headers=headers,
                )
            return self._client

    async def close(self) -> None:
        """Close the connections; a later call opens new ones.

        For the owner: it ends every call in flight, which returns
        ``connection_failed``; once this returns, core is sent nothing more for
        them. So a failed request never calls this [opensrm-xyfo]; httpx drops
        a dead connection by itself. Not one lost in httpcore, which happens when
        a caller is cancelled in the very step that assigns it: that one keeps
        its place, of 100, until this.
        """
        # Taken first, so that a call made while this waits gets a new client.
        async with self._lock:
            client, self._client = self._client, None
        # Closing httpx's client alone ends only the calls that hold a
        # connection: one still connecting would go on and be sent.
        try:
            await _end(set(self._in_flight))
        finally:  # even if this is cancelled meanwhile: nobody else has it now
            if client is not None:
                await client.aclose()

    async def _request(
        self,
        method: str,
        path: str,
        json: dict | None = None,
        params: dict | list[tuple[str, str]] | None = None,
        expect_header: tuple[str, str] | None = None,
        timeout: float | None = None,
    ) -> APIResult:
        """Make an HTTP request with retry on transient failures.

        ``expect_header`` is ``(name, value)``: a 2xx answer that does not
        carry that header with exactly that value is returned not-ok as
        ``order_not_applied``, its body dropped. ``timeout`` replaces the
        client's for this request (a long-poll needs longer than its wait).
        """
        call = asyncio.create_task(self._request_with_retries(
            method, path, json, params, expect_header, timeout))
        self._in_flight.add(call)
        call.add_done_callback(self._in_flight.discard)
        try:
            # Not "await call", which raises CancelledError for either one: here
            # it is the caller that was cancelled.
            await asyncio.wait({call})
        except asyncio.CancelledError:
            await _end({call})
            raise
        if call.cancelled():
            return APIResult(
                ok=False, status_code=0, error="connection_failed",
                detail={"message": "the client was closed during the call"},
            )
        return call.result()

    async def _request_with_retries(
        self,
        method: str,
        path: str,
        json: dict | None,
        params: dict | list[tuple[str, str]] | None,
        expect_header: tuple[str, str] | None,
        timeout: float | None,
    ) -> APIResult:
        """``_request``, without the end that close() puts to it."""
        backoff = self.initial_backoff
        last_error: Exception | None = None
        resend_at_once = True

        for attempt in range(self.max_retries + 1):
            try:
                client = await self._get_client()
                extra: dict[str, Any] = {} if timeout is None else {"timeout": timeout}
                response = await client.request(method, path, json=json, params=params, **extra)

                if response.status_code in _TRANSIENT_CODES and attempt < self.max_retries:
                    logger.warning(
                        "core_api_transient status=%d path=%s attempt=%d",
                        response.status_code, path, attempt + 1,
                    )
                    await asyncio.sleep(min(backoff, self.max_backoff))
                    backoff *= 2
                    continue

                # Parse response
                try:
                    body = response.json()
                except Exception:
                    body = None

                if 200 <= response.status_code < 300:
                    if expect_header is not None:
                        name, wanted = expect_header
                        applied = response.headers.get(name)
                        if applied != wanted:
                            logger.warning(
                                "core_api_order_not_applied path=%s requested=%s applied=%s",
                                path, wanted, applied,
                            )
                            return APIResult(
                                ok=False,
                                status_code=response.status_code,
                                error="order_not_applied",
                                detail={"requested": wanted, "applied": applied},
                            )
                    return APIResult(ok=True, status_code=response.status_code, data=body)

                if response.status_code in (401, 403):
                    return self._auth_refused(response.status_code, path, body)

                # Error path: extract meaningful error text
                if isinstance(body, dict):
                    error_msg = body.get("error", f"http_{response.status_code}")
                    detail = body.get("detail")
                else:
                    error_msg = (response.text[:500] if response.text else f"http_{response.status_code}")
                    detail = None

                return APIResult(
                    ok=False,
                    status_code=response.status_code,
                    error=error_msg,
                    detail=detail,
                )

            except (httpx.TransportError, OSError) as e:
                last_error = e
                if isinstance(e, httpx.UnsupportedProtocol):  # base_url: no resend can help
                    return APIResult(
                        ok=False, status_code=0, error="connection_failed",
                        detail={"message": _describe(e)},
                    )
                if attempt < self.max_retries:
                    # Core not reached at all is a connection error, timed out or not.
                    reached = not isinstance(e, httpx.ConnectTimeout)
                    event = ("core_api_timeout" if reached and isinstance(e, httpx.TimeoutException)
                             else "core_api_connection_error")
                    logger.warning(
                        "%s error=%s path=%s attempt=%d", event, _describe(e), path, attempt + 1)
                    if resend_at_once and isinstance(e, _CONNECTION_BROKE):
                        resend_at_once = False
                        continue
                    await asyncio.sleep(min(backoff, self.max_backoff))
                    backoff *= 2

        # All retries exhausted
        return APIResult(
            ok=False,
            status_code=0,
            error="connection_failed",
            detail={"message": f"All {self.max_retries + 1} attempts failed: {_describe(last_error)}"},
        )

    def _auth_refused(self, status: int, path: str, body: Any) -> APIResult:
        """A 401 or 403 as a typed result, whatever its body said.

        401 detail says whether a token was sent (none, or core refused it);
        403 detail is core's own (``required_roles``) when it sent one.
        """
        if status == 401:
            logger.warning(
                "core_api_unauthorized path=%s token_sent=%s%s", path, self.token is not None,
                "" if self.token is not None else f" (set {CORE_TOKEN_ENV})",
            )
            return APIResult(
                ok=False, status_code=401, error=UNAUTHORIZED,
                detail={"token_sent": self.token is not None},
            )
        logger.warning("core_api_forbidden path=%s", path)
        detail = body.get("detail") if isinstance(body, dict) else None
        return APIResult(
            ok=False, status_code=403, error=FORBIDDEN,
            detail=detail if isinstance(detail, dict) else None,
        )

    # -- Health --

    async def health(self) -> APIResult:
        return await self._request("GET", "/health")

    async def whoami(self) -> APIResult:
        """GET /whoami: the caller as core authenticated it [opensrm-rbwy].

        On success ``data`` is a ``Whoami``. Extra keys and unknown roles are
        accepted (opensrm-w084); a 2xx body missing a key, with a wrong type
        or an unknown ``auth`` is ``ok=False, error="invalid_whoami"``; a core
        older than /whoami answers 404, returned as is.
        """
        result = await self._request("GET", "/whoami")
        if not result.ok:
            return result
        whoami = _whoami_from(result.data)
        if whoami is None:
            return APIResult(
                ok=False, status_code=result.status_code, error=INVALID_WHOAMI,
                detail={"body": result.data},
            )
        return APIResult(ok=True, status_code=result.status_code, data=whoami)

    # -- Verdicts --

    async def submit_verdict(self, verdict: dict) -> APIResult:
        return await self._request("POST", "/verdicts", json=verdict)

    async def get_verdict(self, verdict_id: str) -> APIResult:
        return await self._request("GET", f"/verdicts/{verdict_id}")

    async def get_verdicts(
        self,
        *,
        service: str | None = None,
        verdict_type: str | None = None,
        created_after: str | None = None,
        created_before: str | None = None,
        limit: int = 100,
        order: Literal["asc", "desc"] | None = None,
    ) -> APIResult:
        """Query verdicts. Core serves newest first unless ``order`` says otherwise.

        ``order`` is ``"asc"`` or ``"desc"`` [opensrm-6imd]; anything else
        raises ValueError before a request is sent. When given, core must echo
        it in ``X-Verdict-Order``; a core that does not (one older than the
        parameter) yields ``APIResult(ok=False, error="order_not_applied")``.
        """
        if order is not None and (not isinstance(order, str) or order not in VERDICT_ORDERS):
            raise ValueError(f"order must be one of {sorted(VERDICT_ORDERS)}, got {order!r}")
        params = {"limit": str(limit)}
        if service:
            params["service"] = service
        if verdict_type:
            params["type"] = verdict_type
        if created_after:
            params["created_after"] = created_after
        if created_before:
            params["created_before"] = created_before
        if order is None:
            return await self._request("GET", "/verdicts", params=params)
        params["order"] = order
        return await self._request(
            "GET", "/verdicts", params=params, expect_header=(VERDICT_ORDER_HEADER, order)
        )

    async def get_ancestors(self, verdict_id: str, max_hops: int | None = None) -> APIResult:
        params = {}
        if max_hops is not None:
            params["max_hops"] = str(max_hops)
        return await self._request("GET", f"/verdicts/{verdict_id}/ancestors", params=params)

    async def get_descendants(self, verdict_id: str) -> APIResult:
        return await self._request("GET", f"/verdicts/{verdict_id}/descendants")

    async def resolve_outcome(self, verdict_id: str, outcome: dict) -> APIResult:
        return await self._request("POST", f"/verdicts/{verdict_id}/outcome", json=outcome)

    async def apply_override(
        self,
        verdict_id: str,
        payload: dict,
    ) -> APIResult:
        """Apply an operator override to a verdict (opensrm-jmy.18).

        Calls POST /verdicts/{verdict_id}/override on the core API.

        Status code mapping (interpret via result.status_code, not result.ok;
        for a 422, then by result.error and result.detail):
            200 - applied (including idempotent re-apply)
            404 - verdict_not_found (no record or concurrent delete)
            409 - conflict (existing override differs OR CAS miss)
            422 - not open: result.error is "override_not_open" (nthlayer-core
                  4.6.0+), or "validation_error" with result.detail None
                  (an older core) [opensrm-921s]. The outcome in effect is
                  not open for override.
                  Body refused: "validation_error" or "invalid_json" with a
                  result.detail (schema failure, or malformed JSON).
                  Any other result.error (http_422, or raw body text from a
                  non-JSON answer) did not come from core's handler: treat
                  it as unclassified, not as not open.
            0   - connection failed (transport layer; result.error populated)

        Does not raise; check result.ok and result.status_code.
        """
        return await self._request("POST", f"/verdicts/{verdict_id}/override", json=payload)

    # -- Assessments --

    async def submit_assessment(self, assessment: dict) -> APIResult:
        return await self._request("POST", "/assessments", json=assessment)

    async def get_assessments(
        self,
        *,
        service: str | None = None,
        kind: str | None = None,
        limit: int = 100,
    ) -> APIResult:
        params = {"limit": str(limit)}
        if service:
            params["service"] = service
        if kind:
            params["kind"] = kind
        return await self._request("GET", "/assessments", params=params)

    async def get_assessment(self, assessment_id: str) -> APIResult:
        """GET /assessments/{id}: 404 ``not_found`` for an unknown id
        [opensrm-bu2pg]. A core before 5.7.0 has no such route: its 404
        carries another ``error``.

        An id that is empty, "." or "..", or holds a "/" or a lone surrogate
        is refused without a request (``error="invalid_assessment_id"``,
        status 0): "." would answer with the whole list. To read an
        assessment whose id holds a "/", use ``get_events(records=True)``.
        """
        segment = _path_segment(assessment_id)
        if segment is None:
            return APIResult(
                ok=False, status_code=0, error=INVALID_ASSESSMENT_ID,
                detail={"id": assessment_id})
        return await self._request("GET", f"/assessments/{segment}")

    # -- Deploy and config changes (opensrm-l6qh.1) --

    async def submit_change(self, change: dict) -> APIResult:
        """POST /changes. 201 stored, 200 already stored with identical
        content, 409 ``change_conflict``, 422 ``change_invalid``.

        Does not raise; check result.ok and result.status_code.
        """
        return await self._request("POST", "/changes", json=change)

    async def get_changes(
        self,
        *,
        services: list[str],
        occurred_after: str,
        occurred_before: str,
        environment: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> APIResult:
        """GET /changes for a set of services in a time range.

        ``service`` is sent once per entry, so a service and its
        dependencies come back in one call. ``result.data`` is
        ``{"changes": [...], "truncated": bool, "next_offset": int | None}``;
        page with ``offset=next_offset`` while ``truncated`` is true.

        An empty ``services`` list is refused without a request
        (``error="no_services"``, status 0): with no ``service`` filter the
        query would return every service's changes.

        Does not raise; check result.ok and result.status_code.
        """
        if not services:
            return APIResult(ok=False, status_code=0, error="no_services")
        params: list[tuple[str, str]] = [("service", s) for s in services]
        params += [
            ("occurred_after", occurred_after),
            ("occurred_before", occurred_before),
            ("limit", str(limit)),
            ("offset", str(offset)),
        ]
        if environment is not None:
            params.append(("environment", environment))
        return await self._request("GET", "/changes", params=params)

    # -- Cases --

    async def create_case(self, case: dict) -> APIResult:
        return await self._request("POST", "/cases", json=case)

    async def get_case(self, case_id: str) -> APIResult:
        return await self._request("GET", f"/cases/{case_id}")

    async def get_cases(
        self,
        *,
        state: str | None = None,
        priority: str | None = None,
        service: str | None = None,
        limit: int = 100,
    ) -> APIResult:
        params = {"limit": str(limit)}
        if state:
            params["state"] = state
        if priority:
            params["priority"] = priority
        if service:
            params["service"] = service
        return await self._request("GET", "/cases", params=params)

    async def acquire_lease(self, case_id: str, holder: str, expires_at: str) -> APIResult:
        return await self._request(
            "PUT", f"/cases/{case_id}/lease",
            json={"holder": holder, "expires_at": expires_at},
        )

    async def release_lease(self, case_id: str) -> APIResult:
        return await self._request("DELETE", f"/cases/{case_id}/lease")

    async def resolve_case(self, case_id: str, resolution_id: str) -> APIResult:
        return await self._request(
            "PUT", f"/cases/{case_id}/resolve",
            json={"resolution_id": resolution_id},
        )

    # -- Change Freezes --

    async def create_change_freeze(self, freeze: dict) -> APIResult:
        return await self._request("POST", "/change-freezes", json=freeze)

    async def get_active_freezes(self) -> APIResult:
        return await self._request("GET", "/change-freezes")

    async def lift_change_freeze(self, name: str, lifted_by: str) -> APIResult:
        return await self._request(
            "PUT", f"/change-freezes/{name}/lift",
            json={"lifted_by": lifted_by},
        )

    # -- Heartbeats --

    async def heartbeat(self, component: str, instance_id: str, state: dict | None = None) -> APIResult:
        return await self._request(
            "POST", "/heartbeats",
            json={"component": component, "instance_id": instance_id, "state": state},
        )

    async def get_heartbeats(self, threshold: int = 30) -> APIResult:
        return await self._request("GET", "/heartbeats", params={"threshold": str(threshold)})

    # -- Manifests --

    async def get_manifests(self) -> APIResult:
        return await self._request("GET", "/manifests")

    async def get_manifest(self, service: str) -> APIResult:
        return await self._request("GET", f"/manifests/{service}")

    # -- Component State --

    async def put_component_state(self, component: str, state: dict) -> APIResult:
        return await self._request("PUT", f"/component-state/{component}", json=state)

    async def get_component_state(self, component: str) -> APIResult:
        return await self._request("GET", f"/component-state/{component}")

    # -- Monitoring --

    async def get_stuck_action_requests(self, threshold: int = 60) -> APIResult:
        return await self._request(
            "GET", "/monitoring/stuck-action-requests",
            params={"threshold": str(threshold)},
        )

    # -- Change feed --

    async def get_events(
        self,
        *,
        after: int = 0,
        kinds: list[str] | None = None,
        wait: int = 0,
        limit: int = 100,
        records: bool = False,
    ) -> APIResult:
        """GET /events: rows with ``seq`` greater than ``after``, oldest first.

        ``result.data`` is ``{"events": [{seq, kind, id, op, at}, ...],
        "next": int, "last_seq": int}``; pass ``next`` as ``after`` for the
        following call. ``last_seq`` is the newest seq of any kind: ``after``
        above it is a cursor ahead of the feed (a store restored from a
        backup), which reads nothing until new rows pass it, and which core
        answers at once, whatever ``wait`` says. A core before 5.6.4 sends no
        ``last_seq``.

        A row is a reference. With ``records`` each also has its ``record``,
        as the record's own route returns it now [opensrm-bu2pg]. It is None
        when the record no longer exists, holds what JSON cannot carry (NaN, a
        lone surrogate), or is of a kind this core does not know. A core before
        5.7.0 does not know the parameter: that yields ``ok=False,
        error="records_not_included"``.

        ``kinds`` is any of :data:`EVENT_KINDS` (``None``: every kind);
        an empty list is refused without a request (``error="no_kinds"``,
        status 0), since core reads it as 422. ``wait`` above 0 long-polls
        that many seconds when there are no rows; the request's timeout is
        ``wait`` plus a margin, so core's empty answer arrives first.

        Does not raise; check result.ok and result.status_code.
        """
        if kinds is not None and not kinds:
            return APIResult(ok=False, status_code=0, error=NO_KINDS)
        params: list[tuple[str, str]] = [
            ("after", str(after)), ("wait", str(wait)), ("limit", str(limit)),
        ]
        params += [("kinds", k) for k in kinds or ()]
        timeout = None
        if wait > 0:
            timeout = max(self.timeout, min(wait, EVENTS_MAX_WAIT) + _LONG_POLL_MARGIN)
        if records:
            params.append(("include", "record"))
        result = await self._request("GET", "/events", params=params, timeout=timeout)
        if records and _lacks_records(result.data):
            return APIResult(
                ok=False, status_code=result.status_code, error=RECORDS_NOT_INCLUDED,
                detail={"message": "core ignored include=record; "
                                   "it needs nthlayer-core 5.7.0 or newer"})
        return result

    async def iter_events(
        self,
        *,
        after: int = 0,
        kinds: list[str] | None = None,
        follow: bool = False,
        wait: int = EVENTS_MAX_WAIT,
        limit: int = 100,
        records: bool = False,
    ) -> AsyncIterator[dict]:
        """Yield change-feed rows after ``after``, in ``seq`` order; with
        ``records``, each with its record (see :meth:`get_events`).

        With ``follow`` false (the default) it reads to the end of the feed
        and stops: a page with fewer rows than ``limit`` means there is no
        more for now. With ``follow`` true it never stops, long-polling
        ``wait`` seconds whenever the feed is drained, so ``wait`` must be
        at least 1 (ValueError otherwise, before any request: with no wait a
        drained feed would be polled in a loop). Each row's ``seq`` is
        the cursor to persist: resuming with ``after=<last seq handled>``
        skips nothing that core committed.

        Raises :class:`CoreAPIError` when a call fails (retries exhausted, a
        4xx such as 401 or 422) or a page breaks the feed's contract (seq not
        increasing past the cursor, ``next`` not the last seq, ``last_seq``
        below it). It never
        ends silently on an error: a consumer that stopped quietly would
        read as one with nothing to do. A cursor ahead of the feed (see
        :meth:`get_events`) raises too, with ``error="cursor_ahead"`` and
        ``detail`` ``{after, last_seq}``. Most likely core's store was
        replaced and the consumer has to choose a new cursor; but until
        opensrm-ja4ai is fixed, a ``last_seq`` of 0 can also be a database
        error in core, so ask again before giving the cursor up.
        """
        if follow and wait < 1:
            raise ValueError(f"iter_events(follow=True) needs wait >= 1, not {wait}")
        # Asked for as core will serve it: core clamps a larger limit
        # silently, and a page shorter than the limit asked for would then
        # read as the end of the feed.
        page_size = min(limit, EVENTS_MAX_LIMIT)
        cursor = after
        while True:
            result = await self.get_events(
                after=cursor, kinds=kinds, wait=wait if follow else 0, limit=page_size,
                records=records,
            )
            if not result.ok:
                raise CoreAPIError(result)
            problem = _events_page_problem(result.data, cursor)
            if problem is not None:
                raise CoreAPIError(APIResult(
                    ok=False, status_code=result.status_code,
                    error=INVALID_EVENTS_PAGE,
                    detail={"problem": problem, "after": cursor},
                ))
            events = result.data["events"]
            last_seq = result.data.get("last_seq")
            if last_seq is not None and last_seq < cursor:
                raise CoreAPIError(APIResult(
                    ok=False, status_code=result.status_code, error=CURSOR_AHEAD,
                    detail={"after": cursor, "last_seq": last_seq},
                ))
            for event in events:
                yield event
            cursor = result.data["next"]
            if not follow and len(events) < page_size:
                return

    # -- Named leases (POST/GET/DELETE /leases/{name}, opensrm-s85o) --
    #
    # One holder per name, expiring ttl_seconds after its latest renewal by
    # core's clock. Not the case lease (acquire_lease / release_lease). A
    # name that _path_segment refuses is not sent
    # (``error="invalid_lease_name"``, status 0): a caller of get_named_lease
    # would read core's routing 404 as "no one holds it".

    @staticmethod
    def _lease_path(name: str) -> str | None:
        segment = _path_segment(name)
        return None if segment is None else f"/leases/{segment}"

    @staticmethod
    def _bad_lease_name(name: str) -> APIResult:
        return APIResult(ok=False, status_code=0, error=INVALID_LEASE_NAME, detail={"name": name})

    async def acquire_named_lease(self, name: str, holder: str, ttl_seconds: int) -> APIResult:
        """POST /leases/{name}: take the lease, or renew it if ``holder``
        already has it. 200 with the lease and ``status`` ``granted`` or
        ``renewed``; 409 ``lease_held`` (``detail`` is ``{name, holder,
        expires_at}``; retry after ``expires_at``); 422 for a blank or
        too-long holder or a ``ttl_seconds`` outside 1 to 3600.

        A renewal that comes back ``granted`` means the lease lapsed in
        between and was taken afresh: another holder may have had it.

        Does not raise; check result.ok and result.status_code.
        """
        path = self._lease_path(name)
        if path is None:
            return self._bad_lease_name(name)
        return await self._request(
            "POST", path, json={"holder": holder, "ttl_seconds": ttl_seconds},
        )

    async def get_named_lease(self, name: str) -> APIResult:
        """GET /leases/{name}: the lease while someone holds it; 404
        ``not_found`` when no one does (never taken, released or expired).

        Does not raise; check result.ok and result.status_code.
        """
        path = self._lease_path(name)
        if path is None:
            return self._bad_lease_name(name)
        return await self._request("GET", path)

    async def release_named_lease(self, name: str, holder: str) -> APIResult:
        """DELETE /leases/{name}?holder=: give the lease up. 200 released;
        404 ``not_found`` when no one holds it; 409 ``lease_held`` when
        another holder does. A 404 also answers a release retried after its
        response was lost, so read 404 as "not held", never as a failure.

        Does not raise; check result.ok and result.status_code.
        """
        path = self._lease_path(name)
        if path is None:
            return self._bad_lease_name(name)
        return await self._request("DELETE", path, params={"holder": holder})
