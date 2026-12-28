"""CoreAPIClient: the change feed (GET /events) and named leases (opensrm-4m8e).

The fake core below answers as nthlayer-core's published OpenAPI says
(docs/api/openapi.json, operations getEvents, postLease, getLease and
deleteLease; opensrm-8fn6, opensrm-s85o): an Event is {seq, kind, id, op, at},
a page is {events, next} with next the last row's seq or ``after`` when there
are none, and an error is the ErrorEnvelope {error, detail}. With
``include=record`` every Event also has ``record``, an object or null
(opensrm-ppv4y); a core from before that ignores the parameter. A page also
has ``last_seq``, the newest seq of any kind (opensrm-je63), which a core from
before that does not send.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

from nthlayer_common.api_client import (
    CURSOR_AHEAD,
    EVENT_KINDS,
    EVENTS_MAX_LIMIT,
    INVALID_ASSESSMENT_ID,
    INVALID_EVENTS_PAGE,
    INVALID_LEASE_NAME,
    NO_KINDS,
    RECORDS_NOT_INCLUDED,
    CoreAPIClient,
    CoreAPIError,
)


def _event(seq: int, kind: str = "verdict") -> dict:
    return {"seq": seq, "kind": kind, "id": f"{kind}-{seq}", "op": "created",
            "at": "2026-12-23T10:00:00Z"}


def _record(event: dict) -> dict | None:
    """Core sends null for a record that is gone, here every fourth."""
    return None if event["seq"] % 4 == 0 else {"id": event["id"]}


class FakeFeed:
    """GET /events over a fixed list of rows, honouring after, kinds and limit,
    which it clamps to 1000 silently as core does (paths_events.py), and
    ``include=record`` unless it is an older core (``knows_include=False``)."""

    def __init__(self, rows: list[dict], knows_include: bool = True) -> None:
        self.rows = rows
        self.knows_include = knows_include
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        q = request.url.params
        after, limit = int(q["after"]), min(int(q["limit"]), EVENTS_MAX_LIMIT)
        kinds = set(q.get_list("kinds")) or EVENT_KINDS
        page = [r for r in self.rows if r["seq"] > after and r["kind"] in kinds][:limit]
        if self.knows_include and "record" in q.get_list("include"):
            page = [r | {"record": _record(r)} for r in page]
        return httpx.Response(200, json={
            "events": page, "next": page[-1]["seq"] if page else after,
            "last_seq": self.rows[-1]["seq"] if self.rows else 0})


def _client(handler, **kw) -> CoreAPIClient:
    client = CoreAPIClient(base_url="http://core", max_retries=0, initial_backoff=0.0, **kw)

    async def yielding(request):
        # MockTransport never suspends on its own, so a client stuck
        # re-requesting would starve the event loop and _drain's bound.
        await asyncio.sleep(0)
        return handler(request)

    client._client = httpx.AsyncClient(transport=httpx.MockTransport(yielding), base_url="http://core")
    return client


async def _drain(it) -> list[dict]:
    """Every row the iterator yields, bounded: a regression that loops
    (a lost end-of-feed check, a follow with no wait) fails, never hangs."""
    async def collect():
        return [e async for e in it]

    return await asyncio.wait_for(collect(), timeout=10)


# -- get_events --------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_events_sends_the_cursor_and_each_kind():
    feed = FakeFeed([_event(1), _event(2, "case")])
    client = _client(feed)
    result = await client.get_events(after=0, kinds=["case", "assessment"], limit=50)
    assert result.ok
    assert [e["seq"] for e in result.data["events"]] == [2]
    params = feed.requests[0].url.params
    assert (params["after"], params["wait"], params["limit"]) == ("0", "0", "50")
    assert params.get_list("kinds") == ["case", "assessment"]
    await client.close()


@pytest.mark.asyncio
async def test_get_events_without_kinds_sends_no_kinds_filter():
    feed = FakeFeed([_event(1)])
    client = _client(feed)
    await client.get_events()
    assert "kinds" not in feed.requests[0].url.params
    await client.close()


@pytest.mark.asyncio
async def test_empty_kinds_is_refused_without_a_request():
    feed = FakeFeed([])
    client = _client(feed)
    result = await client.get_events(kinds=[])
    assert (result.ok, result.status_code, result.error) == (False, 0, NO_KINDS)
    assert feed.requests == []
    await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("client_timeout", "wait", "expected"), [
    # wait core honours (clamped to 30, paths_events.py) + a 10s margin...
    (5.0, 1, 11.0),
    (5.0, 25, 35.0),
    (5.0, 30, 40.0),
    (5.0, 300, 40.0),
    # ...unless the client's own timeout is already longer.
    (60.0, 1, 60.0),
    (60.0, 30, 60.0),
])
async def test_a_long_poll_times_out_after_its_wait(client_timeout, wait, expected):
    """A 30s long-poll on the client's 30s default timeout would time out at
    the moment core answers; the request's read timeout is the wait core
    honours plus a margin, never less than the client's own."""
    feed = FakeFeed([])
    client = _client(feed, timeout=client_timeout)
    await client.get_events(wait=wait)
    assert feed.requests[0].extensions["timeout"]["read"] == expected
    await client.close()


@pytest.mark.asyncio
async def test_no_wait_keeps_the_client_timeout():
    feed = FakeFeed([])
    client = _client(feed)
    client._client.timeout = httpx.Timeout(5.0)
    await client.get_events(wait=0)
    assert feed.requests[0].extensions["timeout"]["read"] == 5.0
    await client.close()


@pytest.mark.asyncio
async def test_get_events_without_records_asks_for_none():
    feed = FakeFeed([_event(1)])
    client = _client(feed)
    result = await client.get_events()
    assert result.data["events"] == [_event(1)]
    assert "include" not in feed.requests[0].url.params
    await client.close()


@pytest.mark.asyncio
async def test_get_events_with_records_gives_each_row_its_record_or_none():
    feed = FakeFeed([_event(3), _event(4)])
    client = _client(feed)
    result = await client.get_events(records=True)
    assert result.ok
    assert result.data == {"next": 4, "last_seq": 4, "events": [
        _event(3) | {"record": {"id": "verdict-3"}}, _event(4) | {"record": None}]}
    assert feed.requests[0].url.params.get_list("include") == ["record"]
    await client.close()


@pytest.mark.asyncio
async def test_a_core_that_ignores_include_is_refused():
    """Its rows, taken as they are, would read as records that are gone."""
    client = _client(FakeFeed([_event(1)], knows_include=False))
    result = await client.get_events(records=True)
    assert (result.ok, result.status_code, result.error, result.data) == (
        False, 200, RECORDS_NOT_INCLUDED, None)
    assert "5.7.0" in result.detail["message"]  # the release that has it
    with pytest.raises(CoreAPIError) as caught:
        await _drain(client.iter_events(records=True))
    assert caught.value.result.error == RECORDS_NOT_INCLUDED
    await client.close()


@pytest.mark.asyncio
async def test_one_row_without_its_record_is_enough():
    page = {"events": [_event(1) | {"record": None}, _event(2)], "next": 2}
    client = _client(lambda request: httpx.Response(200, json=page))
    assert (await client.get_events(records=True)).error == RECORDS_NOT_INCLUDED
    await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [[], {"next": 0}, {"events": None, "next": 0},
                                  {"events": ["x"], "next": 1}, {"events": [], "next": 0}])
async def test_a_body_with_no_row_to_judge_is_returned_as_it_came(body):
    """iter_events judges a broken page; an empty one says nothing of core's age."""
    client = _client(lambda request: httpx.Response(200, json=body))
    result = await client.get_events(records=True)
    assert (result.ok, result.data) == (True, body)
    await client.close()


@pytest.mark.asyncio
async def test_a_failed_call_with_records_keeps_its_error():
    client = _client(lambda request: httpx.Response(
        500, json={"error": "internal_error", "detail": {"events": [{}]}}))
    result = await client.get_events(records=True)
    assert (result.ok, result.status_code, result.error) == (False, 500, "internal_error")
    await client.close()


# -- iter_events ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_iter_events_with_records_asks_on_every_page():
    feed = FakeFeed([_event(s) for s in range(1, 6)])
    client = _client(feed)
    got = await _drain(client.iter_events(limit=2, records=True))
    assert [e["record"] and e["record"]["id"] for e in got] == [
        "verdict-1", "verdict-2", "verdict-3", None, "verdict-5"]
    assert [r.url.params.get_list("include") for r in feed.requests] == [["record"]] * 3
    await client.close()


@pytest.mark.asyncio
async def test_iter_events_pages_through_the_feed_and_stops_at_its_end():
    feed = FakeFeed([_event(s) for s in range(1, 8)])
    client = _client(feed)
    got = await _drain(client.iter_events(after=0, limit=3))
    assert [e["seq"] for e in got] == list(range(1, 8))
    # 3 + 3 + 1: the short page ends it; each call resumes at the last seq.
    assert [r.url.params["after"] for r in feed.requests] == ["0", "3", "6"]
    assert all(r.url.params["wait"] == "0" for r in feed.requests)
    await client.close()


@pytest.mark.asyncio
async def test_iter_events_on_a_full_last_page_reads_one_empty_page_then_stops():
    feed = FakeFeed([_event(s) for s in range(1, 5)])
    client = _client(feed)
    got = await _drain(client.iter_events(limit=2))
    assert [e["seq"] for e in got] == [1, 2, 3, 4]
    assert [r.url.params["after"] for r in feed.requests] == ["0", "2", "4"]
    await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [EVENTS_MAX_LIMIT + 1, 2000, 10**6])
async def test_a_limit_above_cores_cap_still_reads_the_whole_feed(limit):
    """Core clamps limit above 1000 silently, so a full page of 1000 rows must
    not read as the end of the feed for a caller that asked for more."""
    feed = FakeFeed([_event(s) for s in range(1, 2501)])
    client = _client(feed)
    got = await _drain(client.iter_events(limit=limit))
    assert [e["seq"] for e in got] == list(range(1, 2501))
    assert [r.url.params["limit"] for r in feed.requests] == [str(EVENTS_MAX_LIMIT)] * 3
    await client.close()


@pytest.mark.asyncio
async def test_iter_events_resumes_after_a_cursor_and_filters_kinds():
    rows = [_event(1), _event(2, "case"), _event(3), _event(4, "case")]
    client = _client(FakeFeed(rows))
    got = await _drain(client.iter_events(after=2, kinds=["case"]))
    assert [e["seq"] for e in got] == [4]
    await client.close()


@pytest.mark.asyncio
async def test_iter_events_with_follow_long_polls_and_keeps_going_past_an_empty_page():
    answers = [
        {"events": [_event(1)], "next": 1},
        {"events": [], "next": 1},  # the wait ran out
        {"events": [_event(5)], "next": 5},
    ]
    seen: list[httpx.Request] = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=answers[len(seen) - 1])

    client = _client(handler)
    got = []
    async for event in client.iter_events(follow=True, wait=7):
        got.append(event["seq"])
        if len(got) == 2:
            break
    assert got == [1, 5]
    assert [r.url.params["wait"] for r in seen] == ["7", "7", "7"]
    assert [r.url.params["after"] for r in seen] == ["0", "1", "1"]
    await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("follow", [True, False])
async def test_a_cursor_ahead_of_the_feed_raises(follow):
    """Core answers it at once, wait or not, so following it would re-request
    without end, and not following would read as nothing to do."""
    feed = FakeFeed([_event(1), _event(2)])
    client = _client(feed)
    with pytest.raises(CoreAPIError) as caught:
        await _drain(client.iter_events(after=3, follow=follow))
    assert (caught.value.result.error, caught.value.result.detail) == (
        CURSOR_AHEAD, {"after": 3, "last_seq": 2})
    assert len(feed.requests) == 1
    await client.close()


@pytest.mark.asyncio
async def test_a_store_replaced_under_a_follower_raises():
    feed = FakeFeed([_event(1), _event(2)])
    client = _client(feed)
    got = []

    async def replacing():
        async for event in client.iter_events(follow=True):
            got.append(event["seq"])
            feed.rows = [_event(1)]
            yield event

    with pytest.raises(CoreAPIError) as caught:
        await _drain(replacing())
    assert got == [1, 2]
    assert caught.value.result.error == CURSOR_AHEAD
    await client.close()


@pytest.mark.asyncio
async def test_a_cursor_at_the_feeds_end_is_not_ahead():
    """The newest row being of another kind does not make it so either."""
    client = _client(FakeFeed([_event(1, "case"), _event(2)]))
    assert await _drain(client.iter_events(after=2)) == []
    assert await _drain(client.iter_events(after=1, kinds=["case"])) == []
    assert await _drain(_client(FakeFeed([])).iter_events()) == []
    await client.close()


@pytest.mark.asyncio
async def test_a_core_without_last_seq_cannot_say_the_cursor_is_ahead():
    client = _client(lambda request: httpx.Response(200, json={"events": [], "next": 9}))
    assert await _drain(client.iter_events(after=9)) == []
    await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("status, error", [
    (422, "invalid_parameter"), (401, "unauthorized"), (403, "forbidden"), (500, "internal_error"),
])
async def test_iter_events_raises_on_a_failed_call(status, error):
    def handler(request):
        return httpx.Response(status, json={"error": error, "detail": {"param": "after"}})

    client = _client(handler)
    with pytest.raises(CoreAPIError) as caught:
        await _drain(client.iter_events())
    assert (caught.value.result.status_code, caught.value.result.error) == (status, error)
    await client.close()


@pytest.mark.asyncio
async def test_iter_events_raises_when_core_cannot_be_reached():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    client = _client(handler)
    with pytest.raises(CoreAPIError) as caught:
        await _drain(client.iter_events())
    assert caught.value.result.error == "connection_failed"
    await client.close()


@pytest.mark.asyncio
async def test_iter_events_raises_after_yielding_what_it_read():
    """A failure part way through ends the iteration loudly; rows already
    yielded stay yielded, so a consumer's cursor is the last one it handled."""
    answers = [httpx.Response(200, json={"events": [_event(1), _event(2)], "next": 2}),
               httpx.Response(500, json={"error": "internal_error"})]

    def handler(request):
        return answers.pop(0)

    client = _client(handler)
    got = []
    with pytest.raises(CoreAPIError):
        async for event in client.iter_events(limit=2):
            got.append(event["seq"])
    assert got == [1, 2]
    await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("body, problem", [
    ([], "body is not an object"),
    ({"next": 0}, "events is not a list"),
    ({"events": [], "next": "0"}, "next is not an integer"),
    ({"events": [], "next": True}, "next is not an integer"),
    ({"events": [{"kind": "verdict"}], "next": 1}, "an event has no integer seq"),
    ({"events": [_event(1) | {"seq": True}], "next": 1}, "an event has no integer seq"),
    ({"events": ["verdict-1"], "next": 1}, "an event has no integer seq"),
    ({"events": [_event(5)], "next": 5}, "seq does not increase past the cursor"),  # after=5
    ({"events": [_event(3)], "next": 3}, "seq does not increase past the cursor"),  # after=5
    ({"events": [_event(7), _event(6)], "next": 6}, "seq does not increase past the cursor"),
    ({"events": [_event(6), _event(6)], "next": 6}, "seq does not increase past the cursor"),
    ({"events": [_event(6), _event(7)], "next": 6}, "next is not the last seq (or after, with no events)"),
    ({"events": [], "next": 4}, "next is not the last seq (or after, with no events)"),
    ({"events": [], "next": 9}, "next is not the last seq (or after, with no events)"),
    ({"events": [], "next": 5, "last_seq": "9"}, "last_seq is not an integer"),
    ({"events": [], "next": 5, "last_seq": True}, "last_seq is not an integer"),
    ({"events": [], "next": 5, "last_seq": None}, "last_seq is not an integer"),
    ({"events": [_event(6), _event(7)], "next": 7, "last_seq": 0}, "last_seq is below the last event's seq"),
    ({"events": [_event(6), _event(7)], "next": 7, "last_seq": 6}, "last_seq is below the last event's seq"),
])
async def test_iter_events_refuses_a_page_that_breaks_the_feed_contract(body, problem):
    def handler(request):
        return httpx.Response(200, json=body)

    client = _client(handler)
    with pytest.raises(CoreAPIError) as caught:
        await _drain(client.iter_events(after=5))
    result = caught.value.result
    assert result.error == INVALID_EVENTS_PAGE
    assert result.detail == {"problem": problem, "after": 5}
    await client.close()


# -- named leases ----------------------------------------------------------------


_LEASE = {"name": "respond", "holder": "workers-a", "acquired_at": "2026-12-23T10:00:00Z",
          "renewed_at": "2026-12-23T10:00:20Z", "expires_at": "2026-12-23T10:01:20Z"}


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["granted", "renewed"])
async def test_acquire_named_lease_posts_holder_and_ttl(status):
    seen: list[httpx.Request] = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=_LEASE | {"status": status})

    client = _client(handler)
    result = await client.acquire_named_lease("respond", "workers-a", 60)
    assert result.ok and result.data["status"] == status
    (req,) = seen
    assert (req.method, req.url.raw_path) == ("POST", b"/leases/respond")
    assert req.read() == b'{"holder":"workers-a","ttl_seconds":60}'
    await client.close()


@pytest.mark.asyncio
async def test_a_held_lease_is_a_409_with_its_holder():
    def handler(request):
        return httpx.Response(409, json={"error": "lease_held", "detail": {
            "name": "respond", "holder": "workers-b", "expires_at": "2026-12-23T10:01:20Z"}})

    client = _client(handler)
    result = await client.acquire_named_lease("respond", "workers-a", 60)
    assert (result.ok, result.status_code, result.error) == (False, 409, "lease_held")
    assert result.detail["holder"] == "workers-b"
    await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("name, path", [
    ("respond", b"/leases/respond"),
    ("x?y#z", b"/leases/x%3Fy%23z"),
    ("50%", b"/leases/50%25"),
    ("with space", b"/leases/with%20space"),
])
async def test_lease_names_are_one_path_segment(name, path):
    seen: list[httpx.Request] = []

    def handler(request):
        seen.append(request)
        return httpx.Response(404, json={"error": "not_found"})

    client = _client(handler)
    await client.acquire_named_lease(name, "h", 10)
    await client.get_named_lease(name)
    await client.release_named_lease(name, "h")
    assert [r.url.raw_path.split(b"?")[0] for r in seen] == [path, path, path]
    await client.close()


@pytest.mark.asyncio
async def test_get_named_lease_reads_it_and_404_means_no_holder():
    answers = [httpx.Response(200, json=_LEASE), httpx.Response(404, json={"error": "not_found"})]
    seen: list[httpx.Request] = []

    def handler(request):
        seen.append(request)
        return answers.pop(0)

    client = _client(handler)
    held = await client.get_named_lease("respond")
    free = await client.get_named_lease("respond")
    assert held.ok and held.data["holder"] == "workers-a"
    assert (free.ok, free.status_code, free.error) == (False, 404, "not_found")
    assert [r.method for r in seen] == ["GET", "GET"]
    await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("status, body", [
    (200, {"released": True, "name": "respond"}),
    (404, {"error": "not_found"}),
    (409, {"error": "lease_held", "detail": {"name": "respond", "holder": "workers-b",
                                             "expires_at": "2026-12-23T10:01:20Z"}}),
])
async def test_release_named_lease_sends_its_holder(status, body):
    seen: list[httpx.Request] = []

    def handler(request):
        seen.append(request)
        return httpx.Response(status, json=body)

    client = _client(handler)
    result = await client.release_named_lease("respond", "workers a&b")
    assert result.status_code == status and result.ok == (status == 200)
    (req,) = seen
    assert req.method == "DELETE"
    assert req.url.params["holder"] == "workers a&b"
    await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["", "a/b", "/", "respond/", ".", "..", "a\ud800"])
async def test_a_name_the_route_cannot_carry_is_refused_unsent(name):
    """Core decodes %2F before routing, so a name with "/" reaches no route
    and gets the router's 404, which get_named_lease's caller would read as
    a free lease. Found against core's real app (opensrm-4m8e)."""
    seen: list[httpx.Request] = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={})

    client = _client(handler)
    results = [
        await client.acquire_named_lease(name, "h", 10),
        await client.get_named_lease(name),
        await client.release_named_lease(name, "h"),
    ]
    assert [(r.ok, r.status_code, r.error, r.detail) for r in results] == [
        (False, 0, INVALID_LEASE_NAME, {"name": name})] * 3
    assert seen == []
    await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("wait", [0, -1])
async def test_following_without_a_wait_is_refused_before_any_request(wait):
    """follow=True with no long-poll wait would poll a drained feed in a
    loop; it is refused up front instead (opensrm-4m8e edge-cases)."""
    feed = FakeFeed([_event(1)])
    client = _client(feed)
    with pytest.raises(ValueError):
        await _drain(client.iter_events(follow=True, wait=wait))
    assert feed.requests == []
    await client.close()


@pytest.mark.asyncio
async def test_not_following_ignores_wait_zero():
    feed = FakeFeed([_event(1), _event(2)])
    client = _client(feed)
    got = await _drain(client.iter_events(wait=0))
    assert [e["seq"] for e in got] == [1, 2]
    await client.close()


# -- one assessment (core's OpenAPI getAssessmentById, opensrm-ppv4y) ----------


@pytest.mark.asyncio
async def test_get_assessment_reads_one_by_id():
    seen: list[httpx.Request] = []
    record = {"id": "csn 1%a?b", "kind": "correlation_snapshot", "service": "checkout",
              "created_at": "2026-12-23T10:00:00Z"}

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=record)

    client = _client(handler)
    result = await client.get_assessment("csn 1%a?b")
    assert (result.ok, result.data) == (True, record)
    assert [(r.method, r.url.raw_path) for r in seen] == [
        ("GET", b"/assessments/csn%201%25a%3Fb")]
    await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["", ".", "..", "jse-team/pay-slo", "/", "asm-\ud800"])
async def test_an_id_the_route_cannot_carry_is_refused_without_a_request(bad):
    """Core stores such an id, but GET /assessments/. is the whole list."""
    client = _client(lambda request: pytest.fail(f"requested {request.url}"))
    result = await client.get_assessment(bad)
    assert (result.ok, result.status_code, result.error, result.detail) == (
        False, 0, INVALID_ASSESSMENT_ID, {"id": bad})
    await client.close()


@pytest.mark.asyncio
async def test_get_assessment_of_an_unknown_id():
    client = _client(lambda request: httpx.Response(
        404, json={"error": "not_found", "detail": {"id": "nope"}}))
    result = await client.get_assessment("nope")
    assert (result.ok, result.status_code, result.error) == (False, 404, "not_found")
    await client.close()
