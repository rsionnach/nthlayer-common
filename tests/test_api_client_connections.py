"""CoreAPIClient over real sockets: connections core closes, and calls in flight.

A mock transport has no connection pool, so it cannot show either.
"""
from __future__ import annotations

import asyncio
import json
import logging
import socket
import struct
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import httpx
import pytest

from nthlayer_common.api_client import CoreAPIClient

Answer = Callable[[int, str, asyncio.StreamWriter], Awaitable[bool]]


def _http(status: int, body: dict) -> bytes:
    data = json.dumps(body).encode()
    return (f"HTTP/1.1 {status} X\r\ncontent-type: application/json\r\n"
            f"content-length: {len(data)}\r\n\r\n").encode() + data


class _Core:
    """An HTTP/1.1 server with keep-alive.

    ``answer(connection, request_line, writer)`` handles one request and says
    whether the connection stays open. Connections count from 1.
    """

    def __init__(self, answer: Answer) -> None:
        self._answer = answer
        self.requests: list[tuple[int, str]] = []
        self.connections = 0
        self.closed_by_client = asyncio.Event()
        self.url = ""
        self.listener: asyncio.Server | None = None

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.connections += 1
        connection = self.connections
        try:
            while True:
                head = (await reader.readuntil(b"\r\n\r\n")).decode()
                length = [int(line.split(":")[1]) for line in head.lower().split("\r\n")
                          if line.startswith("content-length:")]
                await reader.readexactly(length[0] if length else 0)
                line = head.split(" HTTP/")[0]
                self.requests.append((connection, line))
                if not await self._answer(connection, line, writer):
                    break
                await writer.drain()
        except asyncio.IncompleteReadError:
            self.closed_by_client.set()
        finally:
            writer.close()


@asynccontextmanager
async def _core(answer: Answer) -> AsyncIterator[_Core]:
    core = _Core(answer)
    core.listener = await asyncio.start_server(core.handle, "127.0.0.1", 0)
    core.url = f"http://127.0.0.1:{core.listener.sockets[0].getsockname()[1]}"
    try:
        yield core
    finally:
        core.listener.close()


def _reset(writer: asyncio.StreamWriter) -> None:
    """Close with a TCP reset, as when unread data is left: httpx.ReadError.

    A plain close is httpx.RemoteProtocolError.
    """
    writer.get_extra_info("socket").setsockopt(
        socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))


@pytest.fixture
def waits(monkeypatch) -> list[float]:
    """The backoffs the client asked for, none of them waited."""
    asked: list[float] = []
    sleep = asyncio.sleep

    async def no_wait(seconds: float) -> None:
        asked.append(seconds)
        await sleep(0)

    monkeypatch.setattr("nthlayer_common.api_client.asyncio.sleep", no_wait)
    return asked


@pytest.mark.asyncio
@pytest.mark.parametrize("reset", [True, False], ids=["reset", "closed"])
@pytest.mark.parametrize("method", ["GET", "POST", "PUT"])
async def test_the_request_after_a_500_is_answered(method, reset, waits):
    """opensrm-82m0o: core answers 500 and closes the connection, but the next
    request is already on its way on it."""
    async def answer(connection, line, writer):
        if line == "GET /broken":
            writer.write(_http(500, {"error": "internal"}))
            return True
        if connection == 1:
            if reset:
                _reset(writer)
            return False
        writer.write(_http(200, {"stored": True}))
        return True

    async with _core(answer) as core, CoreAPIClient(base_url=core.url) as client:
        assert (await client._request("GET", "/broken")).status_code == 500
        body = None if method == "GET" else {"n": 1}
        result = await client._request(method, "/next", json=body)
        assert (result.ok, result.data) == (True, {"stored": True})
        assert core.requests == [
            (1, "GET /broken"), (1, f"{method} /next"), (2, f"{method} /next")]
        assert waits == []


@pytest.mark.asyncio
async def test_only_the_first_resend_does_not_wait(waits):
    """A core that breaks every connection is asked max_retries times more, with backoff."""
    async def answer(connection, line, writer):
        return False

    async with _core(answer) as core, CoreAPIClient(
            base_url=core.url, max_retries=3, initial_backoff=1.0) as client:
        result = await client._request("GET", "/x")
    assert len(core.requests) == 4
    assert waits == [1.0, 2.0]
    assert (result.ok, result.status_code, result.error) == (False, 0, "connection_failed")


@pytest.mark.asyncio
async def test_a_503_always_waits(waits):
    """Core is there and asks for time: no resend at once."""
    async def answer(connection, line, writer):
        writer.write(_http(503, {"error": "unavailable"}))
        return True

    async with _core(answer) as core, CoreAPIClient(
            base_url=core.url, max_retries=3, initial_backoff=1.0, max_backoff=3.0) as client:
        result = await client._request("GET", "/x")
    assert waits == [1.0, 2.0, 3.0]
    assert (result.status_code, result.error) == (503, "unavailable")


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["GET", "POST", "PUT", "DELETE"])
@pytest.mark.parametrize("failures, expected", [
    ([503, httpx.ReadError, 503], [1.0, 2.0]),
    ([httpx.ConnectError, httpx.ReadError, httpx.ReadError, httpx.ConnectError], [1.0, 2.0, 3.0]),
    ([httpx.ReadError, httpx.ConnectError, 503, httpx.ReadError], [1.0, 2.0, 3.0]),
    ([httpx.ReadTimeout, httpx.ConnectTimeout, httpx.WriteError, httpx.CloseError, 429],
     [1.0, 2.0, 3.0, 3.0]),
    ([httpx.PoolTimeout, httpx.RemoteProtocolError, 502, 504], [1.0, 2.0, 3.0]),
])
async def test_only_a_broken_connection_spends_the_resend_that_does_not_wait(
        method, failures, expected, waits):
    """Whatever failed before it; and every wait is capped at max_backoff (3)."""
    left = list(failures)
    requests = []

    async def core(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url, request.content,
                         request.extensions["timeout"]["read"]))
        if not left:
            return httpx.Response(200, json={})
        failure = left.pop(0)
        if isinstance(failure, int):
            return httpx.Response(failure, json={})
        raise failure("failed", request=request)

    async with CoreAPIClient(
            base_url="http://core", max_retries=5, initial_backoff=1.0, max_backoff=3.0) as client:
        client._client = httpx.AsyncClient(
            transport=httpx.MockTransport(core), base_url="http://core")
        assert (await client._request(
            method, "/x", json={"n": 1}, params={"p": "q"}, timeout=90.0)).ok
    assert requests == [
        (method, "http://core/x?p=q", b'{"n":1}', 90.0)] * (len(failures) + 1)
    assert waits == expected


@pytest.mark.asyncio
async def test_no_retries_means_one_request(waits):
    """max_retries=0 (a lease call, which has a deadline) holds for a broken connection too."""
    async def answer(connection, line, writer):
        return False

    async with _core(answer) as core, CoreAPIClient(base_url=core.url, max_retries=0) as client:
        result = await client._request("PUT", "/x", json={})
    assert len(core.requests) == 1
    assert result.error == "connection_failed"


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["GET", "POST", "PUT", "DELETE"])
@pytest.mark.parametrize("error, first_waits", [
    (httpx.ReadError, []),
    (httpx.WriteError, []),
    (httpx.CloseError, []),
    (httpx.RemoteProtocolError, []),
    (httpx.ConnectError, [0.5]),
    (httpx.ConnectTimeout, [0.5]),
    (httpx.ReadTimeout, [0.5]),
    (httpx.WriteTimeout, [0.5]),
    (httpx.PoolTimeout, [0.5]),
    (httpx.ProxyError, [0.5]),
    (OSError, [0.5]),
])
async def test_every_transport_error_is_resent(method, error, first_waits, waits):
    asked = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal asked
        asked += 1
        if asked == 1:
            raise error("")
        return httpx.Response(200, json={})

    async with CoreAPIClient(base_url="http://core", initial_backoff=0.5) as client:
        client._client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://core")
        result = await client._request(method, "/x")
    assert result.ok
    assert asked == 2
    assert waits == first_waits


@pytest.mark.asyncio
async def test_giving_up_names_the_last_failure(waits):
    failures = [httpx.ConnectError("refused"), httpx.ReadTimeout("slow"), httpx.ReadError("")]

    async def core(request: httpx.Request) -> httpx.Response:
        raise failures.pop(0)

    async with CoreAPIClient(base_url="http://core", max_retries=2) as client:
        client._client = httpx.AsyncClient(
            transport=httpx.MockTransport(core), base_url="http://core")
        result = await client._request("GET", "/x")
    assert result.detail == {"message": "All 3 attempts failed: ReadError"}


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["GET", "POST", "PUT", "DELETE"])
async def test_a_base_url_without_a_scheme_is_not_resent(method, waits):
    async with CoreAPIClient(base_url="core:8000") as client:
        result = await client._request(method, "/x")
    assert (result.ok, result.status_code, result.error) == (False, 0, "connection_failed")
    assert result.detail["message"].startswith("UnsupportedProtocol: ")
    assert waits == []


@pytest.mark.asyncio
@pytest.mark.parametrize("error, logged", [
    (httpx.ReadError(""), "core_api_connection_error error=ReadError path=/x attempt=1"),
    (httpx.ConnectTimeout("slow"),
     "core_api_connection_error error=ConnectTimeout: slow path=/x attempt=1"),
    (httpx.ReadTimeout(""), "core_api_timeout error=ReadTimeout path=/x attempt=1"),
])
async def test_an_error_without_text_is_named(error, logged, waits, caplog):
    async def handler(request: httpx.Request) -> httpx.Response:
        raise error

    async with CoreAPIClient(base_url="http://core", max_retries=1) as client:
        client._client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://core")
        with caplog.at_level(logging.WARNING, logger="nthlayer_common.api_client"):
            result = await client._request("GET", "/x")
    assert [record.getMessage() for record in caplog.records] == [logged]
    described = logged.split("error=")[1].split(" path=")[0]
    assert result.detail == {"message": f"All 2 attempts failed: {described}"}


@pytest.mark.asyncio
async def test_a_failed_connection_leaves_other_calls_alone():
    """opensrm-xyfo: one call cannot connect while another waits for its answer."""
    arrived, finish = asyncio.Event(), asyncio.Event()

    async def answer(connection, line, writer):
        arrived.set()
        await finish.wait()
        writer.write(_http(200, {"slow": True}))
        return True

    async with _core(answer) as core, CoreAPIClient(
            base_url=core.url, max_retries=1, initial_backoff=0) as client:
        slow = asyncio.create_task(client._request("GET", "/slow"))
        await arrived.wait()
        core.listener.close()  # no new connections; the open one stays
        refused = await client._request("GET", "/other")
        assert refused.error == "connection_failed"
        finish.set()
        result = await slow
    assert (result.ok, result.data) == (True, {"slow": True})
    assert core.requests == [(1, "GET /slow")]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [None, 503], ids=["waiting for core", "waiting to resend"])
async def test_closing_ends_a_call_in_flight(status):
    """Bench closes the client as it quits: a note on its way must not be sent
    again by a client nobody owns any more."""
    arrived = asyncio.Event()

    async def answer(connection, line, writer):
        if line == "GET /other":
            writer.write(_http(200, {}))
            return True
        if status is not None:
            writer.write(_http(status, {"error": "unavailable"}))
        arrived.set()
        return True

    async with _core(answer) as core:
        client = CoreAPIClient(base_url=core.url, initial_backoff=60)
        call = asyncio.create_task(client._request("POST", "/verdicts", json={"id": "v1"}))
        await arrived.wait()
        await asyncio.sleep(0.05)  # the client reads the 503 and starts its wait
        assert (await client._request("GET", "/other")).ok  # one that has ended
        await asyncio.wait_for(client.close(), 5)
        result = await asyncio.wait_for(call, 5)
    assert [line for _, line in core.requests] == ["POST /verdicts", "GET /other"]
    assert (result.ok, result.status_code, result.error) == (False, 0, "connection_failed")
    assert result.detail == {"message": "the client was closed during the call"}


@pytest.mark.asyncio
@pytest.mark.parametrize("warm", [False, True], ids=["no connection yet", "one kept alive"])
async def test_nothing_is_sent_after_closing(warm):
    """However far each call has got, and without waiting for core, which is silent."""
    async def answer(connection, line, writer):
        if line == "GET /warm":
            writer.write(_http(200, {}))
        return True

    sent_by_then = set()
    for turns in range(1, 31):  # at 0 no call has begun
        async with _core(answer) as core:
            client = CoreAPIClient(base_url=core.url)
            if warm:
                assert (await client._request("GET", "/warm")).ok
            calls = [asyncio.create_task(client._request("POST", f"/{n}", json={}))
                     for n in range(3)]
            for _ in range(turns):
                await asyncio.sleep(0)
            await asyncio.wait_for(client.close(), 5)
            # What was written before this server may still have to read.
            await asyncio.sleep(0.01)
            sent = len(core.requests)
            results = await asyncio.wait_for(asyncio.gather(*calls), 5)
            await asyncio.sleep(0.03)
            assert len(core.requests) == sent
            assert [result.error for result in results] == ["connection_failed"] * 3
            sent_by_then.add(sent - warm)
    assert {0, 3} <= sent_by_then  # closed both before and after the sending


@pytest.mark.asyncio
async def test_closing_ends_calls_waiting_for_a_free_connection():
    """httpx opens 100 connections at most; the 101st call queues."""
    async def answer(connection, line, writer):
        return True  # never answers

    async with _core(answer) as core:
        client = CoreAPIClient(base_url=core.url)
        calls = [asyncio.create_task(client._request("GET", "/x")) for _ in range(103)]
        while len(core.requests) < 100:
            await asyncio.sleep(0.001)
        await asyncio.gather(client.close(), client.close())
        results = await asyncio.wait_for(asyncio.gather(*calls), 5)
        await asyncio.sleep(0.01)
    assert len(core.requests) == 100
    assert {result.error for result in results} == {"connection_failed"}


@pytest.mark.asyncio
async def test_a_cancelled_call_is_cancelled():
    """Not taken for a closed client, and alone; close() does not wait for it."""
    arrived, answering = asyncio.Event(), asyncio.Event()

    async def answer(connection, line, writer):
        if line == "GET /other":
            await answering.wait()
            writer.write(_http(200, {}))
        else:
            arrived.set()
        return True

    async with _core(answer) as core:
        client = CoreAPIClient(base_url=core.url)
        other = asyncio.create_task(client._request("GET", "/other"))
        call = asyncio.create_task(client._request("GET", "/x"))
        await arrived.wait()
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        answering.set()
        assert (await asyncio.wait_for(other, 5)).ok
        await asyncio.wait_for(client.close(), 5)
    assert sorted(line for _, line in core.requests) == ["GET /other", "GET /x"]


@pytest.mark.asyncio
@pytest.mark.parametrize("closing", [False, True], ids=["answered", "closed"])
async def test_a_caller_cancelled_as_its_call_ends_is_cancelled(closing):
    """In the one step between the end of the call and the caller going on."""
    arrived, answering = asyncio.Event(), asyncio.Event()

    async def answer(connection, line, writer):
        arrived.set()
        await answering.wait()
        writer.write(_http(200, {}))
        return True

    async with _core(answer) as core:
        client = CoreAPIClient(base_url=core.url)
        caller = asyncio.create_task(client._request("GET", "/x"))
        await arrived.wait()
        [call] = client._in_flight
        call.add_done_callback(lambda _: caller.cancel())
        if closing:
            await asyncio.wait_for(client.close(), 5)
        answering.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(caller, 5)
        assert call.cancelled() is closing
        await client.close()


@pytest.mark.asyncio
async def test_a_caller_cancelled_while_the_client_closes_is_cancelled():
    """Bench closes its client, then cancels the workers still using it."""
    arrived = asyncio.Event()

    async def answer(connection, line, writer):
        arrived.set()
        return True

    async with _core(answer) as core:
        client = CoreAPIClient(base_url=core.url)
        call = asyncio.create_task(client._request("GET", "/x"))
        await arrived.wait()
        closing = asyncio.create_task(client.close())
        await asyncio.sleep(0)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        await asyncio.wait_for(closing, 5)


@pytest.mark.asyncio
@pytest.mark.parametrize("closing", [False, True], ids=["open", "closing"])
async def test_a_cancellation_not_yet_delivered_is_not_swallowed(closing):
    """Ctrl-C while the main task runs code: it arrives at its next await, this call."""
    async def answer(connection, line, writer):
        return True

    async with _core(answer) as core:
        client = CoreAPIClient(base_url=core.url)

        async def main():
            asyncio.current_task().cancel()
            return await client._request("GET", "/x")

        task = asyncio.create_task(main())
        if closing:
            await asyncio.create_task(client.close())
        with pytest.raises(asyncio.CancelledError):
            await task
    assert client._in_flight == set()


@pytest.mark.asyncio
async def test_a_call_raises_what_it_raised():
    """A failure that is no answer of core's, such as an argument httpx refuses."""
    client = CoreAPIClient(base_url="http://core")
    with pytest.raises(TypeError, match="not JSON serializable"):
        await client._request("POST", "/x", json={"at": object()})
    await client.close()


@pytest.mark.asyncio
async def test_a_cancelled_call_ends_when_its_cancellation_is_lost():
    sent = asyncio.Event()

    async def misses_one_cancellation(request: httpx.Request) -> httpx.Response:
        sent.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await asyncio.Event().wait()

    client = CoreAPIClient(base_url="http://core")
    client._client = httpx.AsyncClient(
        transport=httpx.MockTransport(misses_one_cancellation), base_url="http://core")
    call = asyncio.create_task(client._request("GET", "/x"))
    await sent.wait()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(call, 5)
    assert client._in_flight == set()
    await client.close()


@pytest.mark.asyncio
async def test_a_call_made_during_a_close_is_not_broken_by_it():
    """close() may have to wait for a call that missed its cancellation."""
    missed = asyncio.Event()

    async def misses_one_cancellation(request: httpx.Request) -> httpx.Response:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            missed.set()
        await asyncio.Event().wait()

    answering = asyncio.Event()

    async def answer(connection, line, writer):
        await answering.wait()
        writer.write(_http(200, {}))
        return True

    async with _core(answer) as core:
        client = CoreAPIClient(base_url=core.url)
        client._client = httpx.AsyncClient(
            transport=httpx.MockTransport(misses_one_cancellation), base_url=core.url)
        old = asyncio.create_task(client._request("GET", "/old"))
        await asyncio.sleep(0.01)
        closing = asyncio.create_task(client.close())
        await missed.wait()
        new = asyncio.create_task(client._request("POST", "/new", json={}))
        await asyncio.wait_for(closing, 5)
        answering.set()
        assert (await asyncio.wait_for(new, 5)).ok
        assert (await old).detail == {"message": "the client was closed during the call"}
        await client.close()
    assert core.requests == [(1, "POST /new")]


@pytest.mark.asyncio
async def test_a_cancelled_close_still_closes_the_connections():
    sent = asyncio.Event()

    async def never_answers(request: httpx.Request) -> httpx.Response:
        sent.set()
        await asyncio.Event().wait()

    client = CoreAPIClient(base_url="http://core")
    client._client = pool = httpx.AsyncClient(
        transport=httpx.MockTransport(never_answers), base_url="http://core")
    call = asyncio.create_task(client._request("GET", "/x"))
    await sent.wait()
    closing = asyncio.create_task(client.close())
    await asyncio.sleep(0)  # it now waits for the call
    assert not pool.is_closed
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing
    assert pool.is_closed
    assert (await asyncio.wait_for(call, 5)).error == "connection_failed"


@pytest.mark.asyncio
async def test_a_call_made_while_handling_a_cancellation_is_ended_by_close():
    """A task that saves its state on the way out: the earlier cancellation is not this call's."""
    arrived = asyncio.Event()

    async def answer(connection, line, writer):
        arrived.set()
        return True

    async with _core(answer) as core:
        client = CoreAPIClient(base_url=core.url)

        async def worker():
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return await client._request("PUT", "/state", json={})

        task = asyncio.create_task(worker())
        await asyncio.sleep(0)
        task.cancel()
        await arrived.wait()
        await asyncio.wait_for(client.close(), 5)
        result = await asyncio.wait_for(task, 5)
    assert result.detail == {"message": "the client was closed during the call"}


@pytest.mark.asyncio
async def test_a_closed_client_opens_new_connections():
    """And works as before: closing it again ends the calls of that time."""
    arrived = asyncio.Event()

    async def answer(connection, line, writer):
        if line == "GET /x":
            writer.write(_http(200, {}))
        else:
            arrived.set()
        return True

    async with _core(answer) as core:
        client = CoreAPIClient(base_url=core.url)
        for _ in range(2):
            core.closed_by_client.clear()
            arrived.clear()
            assert (await client._request("GET", "/x")).ok
            call = asyncio.create_task(client._request("GET", "/silent"))
            await arrived.wait()
            await asyncio.wait_for(client.close(), 5)
            await client.close()  # closing twice is harmless
            assert (await asyncio.wait_for(call, 5)).error == "connection_failed"
            await asyncio.wait_for(core.closed_by_client.wait(), 5)
    assert core.requests == [
        (1, "GET /x"), (1, "GET /silent"), (2, "GET /x"), (2, "GET /silent")]
