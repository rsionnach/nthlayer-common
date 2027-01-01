"""Slack notification transport — Block Kit messages via incoming webhook.

Fail-open: if Slack is unreachable, log a warning and return None.
Never block the incident pipeline for a notification failure.

Whoever has a webhook URL can post with it, so nothing here logs it
[opensrm-owg0r]: not through an exception's text, where httpx puts the request's
URL, nor through what httpx logs of each request.
"""
from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_in_a_webhook_send: ContextVar[bool] = ContextVar("_in_a_webhook_send", default=False)


def _outside_a_webhook_send(record: logging.LogRecord) -> bool:
    return not _in_a_webhook_send.get()


@contextmanager
def _httpx_silent() -> Iterator[None]:
    """Drop what httpx logs for the requests made in this block, and only those.

    Its INFO line has the URL. So can the headers of a redirect, which httpcore
    under it logs at DEBUG.
    """
    for name in ("httpx", "httpcore.http11"):
        logging.getLogger(name).addFilter(_outside_a_webhook_send)  # a no-op once it is there
    token = _in_a_webhook_send.set(True)
    try:
        yield
    finally:
        _in_a_webhook_send.reset(token)


def describe_failure(exc: Exception) -> str:
    """Why a send failed, without *exc*'s text, which can hold a secret: the
    request's URL, or the whole value of a header that is not legal."""
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    return type(exc).__name__


class SlackNotifier:
    """Send Slack Block Kit messages via incoming webhook."""

    def __init__(self, webhook_url: str) -> None:
        self.webhook_url = webhook_url

    async def send(
        self,
        blocks: list[dict[str, Any]],
        text: str,
        thread_ts: str | None = None,
    ) -> str | None:
        """Post a Slack message. Returns thread_ts for threading.

        Returns None if sending fails or webhook_url is empty.
        """
        if not self.webhook_url:
            return None

        payload: dict[str, Any] = {
            "text": text,
            "blocks": blocks,
        }
        if thread_ts:
            payload["thread_ts"] = thread_ts

        try:
            async with httpx.AsyncClient() as client:
                with _httpx_silent():
                    resp = await client.post(
                        self.webhook_url,
                        json=payload,
                        timeout=10.0,
                    )
                resp.raise_for_status()
                # Slack incoming webhooks return "ok" as text, not JSON with ts.
                # The ts is only returned by the chat.postMessage API.
                # For incoming webhooks, we use the message timestamp from headers
                # or return a synthetic ts for threading.
                if resp.headers.get("content-type", "").startswith("application/json"):
                    data = resp.json()
                    return data.get("ts")
                # Incoming webhook — no ts returned. Generate from response.
                return None
        except Exception as exc:
            logger.warning("Slack notification failed: %s", describe_failure(exc))
            return None
