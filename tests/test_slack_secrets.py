"""opensrm-owg0r: the webhook URL and the bot token stay out of every log line."""
from __future__ import annotations

import asyncio
import logging
from http import HTTPStatus

import httpx
import pytest

from nthlayer_common.slack import SlackNotifier
from nthlayer_common.slack_web import SlackWebClient

SECRET_PATH = ("T00000000", "B11111111", "xyzSECRETxyz")
TOKEN = "xoxb-SECRET"


async def _serve(status: int | None) -> tuple[asyncio.Server, str]:
    """A server that answers *status*, or closes without an answer for None.
    A 302 repeats the path, as a redirect from http to https does."""
    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if not (head := await reader.read(65536)):  # the client gave up before sending
            writer.close()
            return
        if status is not None:
            path = head.split()[1].decode()
            moved = f"location: https://hooks.example{path}\r\n" if status == 302 else ""
            writer.write(f"HTTP/1.1 {status} {HTTPStatus(status).phrase}\r\n{moved}"
                         "content-length: 0\r\nconnection: close\r\n\r\n".encode())
            await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    return server, f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"


def _everything(caplog) -> str:
    """Every record as a handler writes it, traceback included."""
    formatter = logging.Formatter("%(name)s %(message)s")
    return "\n".join(formatter.format(record) for record in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize("status, logged", [
    (200, []),
    (404, ["Slack notification failed: HTTP 404"]),
    (500, ["Slack notification failed: HTTP 500"]),
    (302, ["Slack notification failed: HTTP 302"]),
    (None, ["Slack notification failed: RemoteProtocolError"]),
])
async def test_the_webhook_url_is_not_logged(status, logged, caplog):
    caplog.set_level(logging.DEBUG)
    server, base = await _serve(status)
    async with server:
        notifier = SlackNotifier("/".join((base, "services", *SECRET_PATH)))
        assert await notifier.send([], "hello") is None
    assert [r.getMessage() for r in caplog.records
            if r.name == "nthlayer_common.slack"] == logged
    for part in (*SECRET_PATH, "services"):
        assert part not in _everything(caplog)


@pytest.mark.asyncio
@pytest.mark.parametrize("url, logged", [
    ("http://127.0.0.1:1/services/" + "/".join(SECRET_PATH), "ConnectError"),
    ("/services/" + "/".join(SECRET_PATH), "UnsupportedProtocol"),
    ("http://127.0.0.1:port/services/" + "/".join(SECRET_PATH), "InvalidURL"),
])
async def test_an_unreachable_or_malformed_webhook_is_not_logged(url, logged, caplog):
    caplog.set_level(logging.DEBUG)
    assert await SlackNotifier(url).send([], "hello") is None
    assert [r.getMessage() for r in caplog.records
            if r.name == "nthlayer_common.slack"] == [f"Slack notification failed: {logged}"]
    for part in (*SECRET_PATH, "services"):
        assert part not in _everything(caplog)


@pytest.mark.asyncio
async def test_httpx_still_logs_other_requests(caplog):
    """Also those made while a webhook send is waiting, and after it."""
    caplog.set_level(logging.DEBUG)
    arrived, finish = asyncio.Event(), asyncio.Event()

    async def handle(reader, writer):
        await reader.readuntil(b"\r\n\r\n")
        arrived.set()
        await finish.wait()
        writer.write(b"HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n")
        await writer.drain()
        writer.close()

    slow = await asyncio.start_server(handle, "127.0.0.1", 0)
    other, other_url = await _serve(200)
    async with slow, other, httpx.AsyncClient() as client:
        port = slow.sockets[0].getsockname()[1]
        send = asyncio.create_task(
            SlackNotifier(f"http://127.0.0.1:{port}/services/x").send([], "hello"))
        await arrived.wait()
        await client.get(f"{other_url}/during")
        finish.set()
        await send
        await SlackNotifier(f"{other_url}/services/x").send([], "hello")
        await client.get(f"{other_url}/after")
        await SlackNotifier("http://127.0.0.1:1/services/x").send([], "hello")  # refused
        await client.get(f"{other_url}/after-a-failure")
    lines = [r.getMessage() for r in caplog.records if r.name == "httpx"]
    assert [line.split('"')[0].strip() for line in lines] == [
        f"HTTP Request: GET {other_url}/during", f"HTTP Request: GET {other_url}/after",
        f"HTTP Request: GET {other_url}/after-a-failure"]
    answers = [r for r in caplog.records if r.name == "httpcore.http11"
               and r.getMessage().startswith("receive_response_headers.complete")]
    assert len(answers) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("call", ["post_message", "update_message"])
async def test_a_refused_web_api_call_is_logged_by_status(call, caplog, monkeypatch):
    server, base = await _serve(500)
    monkeypatch.setattr("nthlayer_common.slack_web.SLACK_API_BASE", base)
    client = SlackWebClient(TOKEN)
    arguments = {"channel": "C1", "blocks": [], "text": "hello"}
    if call == "update_message":
        arguments["ts"] = "1.2"
    async with server:
        assert await getattr(client, call)(**arguments) is None
    await client.close()
    assert [r.getMessage() for r in caplog.records
            if r.name == "nthlayer_common.slack_web"] == [f"Slack {call} failed: HTTP 500"]


@pytest.mark.asyncio
@pytest.mark.parametrize("call", ["post_message", "update_message"])
async def test_the_bot_token_is_not_logged(call, caplog, monkeypatch):
    """A token read from a file with its newline is an illegal header value,
    which httpx quotes in its error. (So does httpcore's own DEBUG trace, which
    is not covered here.)"""
    caplog.set_level(logging.INFO)
    server, base = await _serve(200)
    monkeypatch.setattr("nthlayer_common.slack_web.SLACK_API_BASE", base)
    client = SlackWebClient(f"{TOKEN}\n")
    arguments = {"channel": "C1", "blocks": [], "text": "hello"}
    if call == "update_message":
        arguments["ts"] = "1.2"
    async with server:
        assert await getattr(client, call)(**arguments) is None
    await client.close()
    assert [r.getMessage() for r in caplog.records
            if r.name == "nthlayer_common.slack_web"] == [f"Slack {call} failed: LocalProtocolError"]
    assert TOKEN not in _everything(caplog)
