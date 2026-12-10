"""Tests for CoreAPIClient.

Tests use a mock HTTP server (httpx MockTransport) to verify client behavior
without requiring a running core process.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from nthlayer_common.api_client import APIResult, CoreAPIClient


class TestAPIResult:
    def test_ok_result(self):
        r = APIResult(ok=True, status_code=200, data={"id": "v1"})
        assert r.ok
        assert r.data["id"] == "v1"

    def test_error_result(self):
        r = APIResult(ok=False, status_code=404, error="not_found")
        assert not r.ok
        assert r.error == "not_found"


class TestHealthEndpoint:
    @pytest.mark.asyncio
    async def test_health_success(self):
        client = CoreAPIClient(base_url="http://test", max_retries=0)
        with patch.object(client, "_request", new_callable=AsyncMock) as mock:
            mock.return_value = APIResult(ok=True, status_code=200, data={"status": "ok"})
            result = await client.health()
            assert result.ok
            mock.assert_called_once_with("GET", "/health")


class TestVerdictMethods:
    @pytest.mark.asyncio
    async def test_submit_verdict(self):
        client = CoreAPIClient(base_url="http://test", max_retries=0)
        with patch.object(client, "_request", new_callable=AsyncMock) as mock:
            mock.return_value = APIResult(ok=True, status_code=201, data={"id": "vrd-001"})
            verdict = {"id": "vrd-001", "type": "action_request", "created_at": "2026-04-23T00:00:00Z"}
            result = await client.submit_verdict(verdict)
            assert result.ok
            assert result.data["id"] == "vrd-001"
            mock.assert_called_once_with("POST", "/verdicts", json=verdict)

    @pytest.mark.asyncio
    async def test_get_verdict(self):
        client = CoreAPIClient(base_url="http://test", max_retries=0)
        with patch.object(client, "_request", new_callable=AsyncMock) as mock:
            mock.return_value = APIResult(ok=True, status_code=200, data={"id": "vrd-001"})
            result = await client.get_verdict("vrd-001")
            assert result.ok
            mock.assert_called_once_with("GET", "/verdicts/vrd-001")

    @pytest.mark.asyncio
    async def test_get_verdicts_with_filters(self):
        client = CoreAPIClient(base_url="http://test", max_retries=0)
        with patch.object(client, "_request", new_callable=AsyncMock) as mock:
            mock.return_value = APIResult(ok=True, status_code=200, data=[])
            await client.get_verdicts(service="fraud-detect", verdict_type="quality_breach", limit=50)
            call_args = mock.call_args
            params = call_args.kwargs.get("params") or call_args[1].get("params")
            assert params["service"] == "fraud-detect"
            assert params["type"] == "quality_breach"
            assert params["limit"] == "50"

    @pytest.mark.asyncio
    async def test_get_ancestors(self):
        client = CoreAPIClient(base_url="http://test", max_retries=0)
        with patch.object(client, "_request", new_callable=AsyncMock) as mock:
            mock.return_value = APIResult(ok=True, status_code=200, data=[])
            await client.get_ancestors("vrd-001", max_hops=2)
            call_args = mock.call_args
            assert call_args[0] == ("GET", "/verdicts/vrd-001/ancestors")
            params = call_args.kwargs.get("params") or call_args[1].get("params")
            assert params["max_hops"] == "2"

    @pytest.mark.asyncio
    async def test_resolve_outcome(self):
        client = CoreAPIClient(base_url="http://test", max_retries=0)
        with patch.object(client, "_request", new_callable=AsyncMock) as mock:
            mock.return_value = APIResult(ok=True, status_code=201, data={"id": "out-vrd-001"})
            result = await client.resolve_outcome("vrd-001", {"outcome_status": "confirmed"})
            assert result.ok
            mock.assert_called_once_with("POST", "/verdicts/vrd-001/outcome", json={"outcome_status": "confirmed"})


class TestCaseMethods:
    @pytest.mark.asyncio
    async def test_create_case(self):
        client = CoreAPIClient(base_url="http://test", max_retries=0)
        with patch.object(client, "_request", new_callable=AsyncMock) as mock:
            mock.return_value = APIResult(ok=True, status_code=201, data={"id": "c1", "priority": "P0"})
            result = await client.create_case({"id": "c1", "kind": "approval_required"})
            assert result.data["priority"] == "P0"

    @pytest.mark.asyncio
    async def test_acquire_lease(self):
        client = CoreAPIClient(base_url="http://test", max_retries=0)
        with patch.object(client, "_request", new_callable=AsyncMock) as mock:
            mock.return_value = APIResult(ok=True, status_code=200, data={"leased": True})
            result = await client.acquire_lease("c1", "op-1", "2026-04-23T01:00:00Z")
            assert result.data["leased"] is True
            call_args = mock.call_args
            assert call_args[1]["json"]["holder"] == "op-1"

    @pytest.mark.asyncio
    async def test_resolve_case(self):
        client = CoreAPIClient(base_url="http://test", max_retries=0)
        with patch.object(client, "_request", new_callable=AsyncMock) as mock:
            mock.return_value = APIResult(ok=True, status_code=200, data={"resolved": True})
            result = await client.resolve_case("c1", "vrd-resolution")
            assert result.data["resolved"] is True


class TestHeartbeatMethods:
    @pytest.mark.asyncio
    async def test_heartbeat(self):
        client = CoreAPIClient(base_url="http://test", max_retries=0)
        with patch.object(client, "_request", new_callable=AsyncMock) as mock:
            mock.return_value = APIResult(ok=True, status_code=200, data={"ok": True})
            await client.heartbeat("workers", "i-001", {"cycles": 42})
            call_args = mock.call_args
            body = call_args[1]["json"]
            assert body["component"] == "workers"
            assert body["instance_id"] == "i-001"
            assert body["state"]["cycles"] == 42


class TestRetryBehavior:
    @pytest.mark.asyncio
    async def test_retries_on_503_then_succeeds(self):
        """Client retries on 503 and succeeds on third attempt."""
        attempt = 0

        def handler(request):
            nonlocal attempt
            attempt += 1
            if attempt < 3:
                return httpx.Response(503, json={"error": "unavailable"})
            return httpx.Response(200, json={"status": "ok"})

        transport = httpx.MockTransport(handler)
        client = CoreAPIClient(base_url="http://test", max_retries=2, initial_backoff=0.01)
        client._client = httpx.AsyncClient(transport=transport, base_url="http://test")
        result = await client._request("GET", "/health")
        assert result.ok
        assert attempt == 3
        await client.close()

    @pytest.mark.asyncio
    async def test_retries_exhausted_returns_last_error(self):
        """When all retries fail with 503, returns the 503 result."""
        def handler(request):
            return httpx.Response(503, json={"error": "unavailable"})

        transport = httpx.MockTransport(handler)
        client = CoreAPIClient(base_url="http://test", max_retries=1, initial_backoff=0.01)
        client._client = httpx.AsyncClient(transport=transport, base_url="http://test")
        result = await client._request("GET", "/health")
        assert not result.ok
        assert result.status_code == 503
        await client.close()

    @pytest.mark.asyncio
    async def test_4xx_not_retried(self):
        """4xx errors are returned immediately, not retried."""
        attempt = 0

        def handler(request):
            nonlocal attempt
            attempt += 1
            return httpx.Response(422, json={"error": "missing_fields"})

        transport = httpx.MockTransport(handler)
        client = CoreAPIClient(base_url="http://test", max_retries=3, initial_backoff=0.01)
        client._client = httpx.AsyncClient(transport=transport, base_url="http://test")
        result = await client._request("POST", "/verdicts")
        assert not result.ok
        assert result.status_code == 422
        assert attempt == 1  # No retry
        await client.close()

    @pytest.mark.asyncio
    async def test_connection_refused_returns_error(self):
        """Connection refused after retries returns APIResult, never raises."""
        client = CoreAPIClient(base_url="http://localhost:1", max_retries=1, initial_backoff=0.01)
        result = await client._request("GET", "/health")
        assert not result.ok
        assert result.status_code == 0
        assert result.error == "connection_failed"
        assert "attempts failed" in result.detail["message"]
        await client.close()

    @pytest.mark.asyncio
    async def test_non_json_error_preserves_content(self):
        """Non-JSON error body (e.g., HTML from nginx) captures text, not 'None'."""
        def handler(request):
            return httpx.Response(
                502,
                content=b"<html>Bad Gateway</html>",
                headers={"content-type": "text/html"},
            )

        transport = httpx.MockTransport(handler)
        client = CoreAPIClient(base_url="http://test", max_retries=0, initial_backoff=0.01)
        client._client = httpx.AsyncClient(transport=transport, base_url="http://test")
        result = await client._request("GET", "/health")
        assert not result.ok
        assert result.status_code == 502
        assert "None" not in result.error
        assert "Bad Gateway" in result.error
        await client.close()


class TestManifestMethods:
    @pytest.mark.asyncio
    async def test_get_manifests(self):
        client = CoreAPIClient(base_url="http://test", max_retries=0)
        with patch.object(client, "_request", new_callable=AsyncMock) as mock:
            mock.return_value = APIResult(ok=True, status_code=200, data=[{"name": "fraud-detect"}])
            result = await client.get_manifests()
            assert result.ok
            assert len(result.data) == 1
            mock.assert_called_once_with("GET", "/manifests")

    @pytest.mark.asyncio
    async def test_get_manifest(self):
        client = CoreAPIClient(base_url="http://test", max_retries=0)
        with patch.object(client, "_request", new_callable=AsyncMock) as mock:
            mock.return_value = APIResult(ok=True, status_code=200, data={"name": "fraud-detect"})
            result = await client.get_manifest("fraud-detect")
            assert result.ok
            assert result.data["name"] == "fraud-detect"
            mock.assert_called_once_with("GET", "/manifests/fraud-detect")


class TestApplyOverride:
    """opensrm-jmy.18: CoreAPIClient.apply_override happy path + status mapping."""

    @pytest.mark.asyncio
    async def test_apply_override_success(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            assert request.method == "POST"
            assert request.url.path == "/verdicts/dec-1/override"
            assert json.loads(request.content) == {"reviewer": "h", "service": "s"}
            return httpx.Response(200, json={"id": "dec-1", "status": "overridden"})

        transport = httpx.MockTransport(handler)
        api = CoreAPIClient(base_url="http://test", max_retries=0)
        api._client = httpx.AsyncClient(transport=transport, base_url="http://test")
        result = await api.apply_override("dec-1", {"reviewer": "h", "service": "s"})

        assert result.ok is True
        assert result.status_code == 200
        assert result.data == {"id": "dec-1", "status": "overridden"}
        await api.close()

    @pytest.mark.asyncio
    async def test_apply_override_404_returned_as_apiresult(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(404, json={"error": "verdict_not_found"})

        transport = httpx.MockTransport(handler)
        api = CoreAPIClient(base_url="http://test", max_retries=0)
        api._client = httpx.AsyncClient(transport=transport, base_url="http://test")
        result = await api.apply_override("dec-missing", {"reviewer": "h"})

        assert result.ok is False
        assert result.status_code == 404
        await api.close()

    @pytest.mark.asyncio
    async def test_apply_override_connection_failed(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("simulated")

        transport = httpx.MockTransport(handler)
        api = CoreAPIClient(base_url="http://test", max_retries=0)
        api._client = httpx.AsyncClient(transport=transport, base_url="http://test")
        result = await api.apply_override("dec-1", {"reviewer": "h"})

        assert result.ok is False
        assert result.status_code == 0
        await api.close()


class TestContextManager:
    @pytest.mark.asyncio
    async def test_async_context_manager(self):
        """Client can be used as async context manager."""
        async with CoreAPIClient(base_url="http://test", max_retries=0) as client:
            assert client.base_url == "http://test"

    @pytest.mark.asyncio
    async def test_trailing_slash_stripped(self):
        """Trailing slash in base_url is normalized."""
        client = CoreAPIClient(base_url="http://test:8000/")
        assert client.base_url == "http://test:8000"
        await client.close()


class TestGetVerdictsOrder:
    """order= on GET /verdicts, with core's X-Verdict-Order echo (opensrm-6imd).

    Contract from the bead's ruling (Rob, 2026-12-06): the query parameter is
    ``order`` with values ``asc`` or ``desc``; core answers with header
    ``X-Verdict-Order`` naming the order it applied. A core that predates the
    parameter ignores it and sends no header, so its newest-first page must
    never be returned as if it were ascending.
    """

    @staticmethod
    def _client(handler) -> tuple[CoreAPIClient, list[httpx.Request]]:
        seen: list[httpx.Request] = []

        def recording(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return handler(request)

        client = CoreAPIClient(base_url="http://test", max_retries=0)
        client._client = httpx.AsyncClient(
            transport=httpx.MockTransport(recording), base_url="http://test"
        )
        return client, seen

    @pytest.mark.asyncio
    @pytest.mark.parametrize("order", ["asc", "desc"])
    async def test_order_sent_and_matching_echo_accepted(self, order):
        page = [{"id": "vrd-1"}, {"id": "vrd-2"}]
        client, seen = self._client(
            lambda _r: httpx.Response(200, json=page, headers={"X-Verdict-Order": order})
        )
        result = await client.get_verdicts(order=order)
        assert seen[0].url.params["order"] == order
        assert result.ok is True
        assert result.data == page
        await client.close()

    @pytest.mark.asyncio
    async def test_no_order_sends_no_param_and_needs_no_echo(self):
        """Default calls are unchanged and work against a core without the header."""
        client, seen = self._client(lambda _r: httpx.Response(200, json=[]))
        result = await client.get_verdicts()
        assert "order" not in seen[0].url.params
        assert result.ok is True
        assert result.data == []
        await client.close()

    @pytest.mark.asyncio
    async def test_missing_echo_is_order_not_applied(self):
        """An older core ignores order and sends newest first with no header."""
        newest_first = [{"id": "vrd-2"}, {"id": "vrd-1"}]
        client, _ = self._client(lambda _r: httpx.Response(200, json=newest_first))
        result = await client.get_verdicts(order="asc")
        assert result.ok is False
        assert result.status_code == 200
        assert result.error == "order_not_applied"
        assert result.data is None
        assert result.detail == {"requested": "asc", "applied": None}
        await client.close()

    @pytest.mark.asyncio
    async def test_mismatched_echo_is_order_not_applied(self):
        client, _ = self._client(
            lambda _r: httpx.Response(200, json=[{"id": "x"}], headers={"X-Verdict-Order": "desc"})
        )
        result = await client.get_verdicts(order="asc")
        assert result.ok is False
        assert result.error == "order_not_applied"
        assert result.data is None
        assert result.detail == {"requested": "asc", "applied": "desc"}
        await client.close()

    @pytest.mark.asyncio
    async def test_echo_header_name_is_case_insensitive(self):
        """HTTP header names are case-insensitive (RFC 9110 §5.1)."""
        client, _ = self._client(
            lambda _r: httpx.Response(200, json=[], headers={"x-verdict-order": "asc"})
        )
        result = await client.get_verdicts(order="asc")
        assert result.ok is True
        await client.close()

    @pytest.mark.asyncio
    async def test_echo_value_is_case_sensitive(self):
        """The ruling requires core to echo the applied value exactly."""
        client, _ = self._client(
            lambda _r: httpx.Response(200, json=[], headers={"X-Verdict-Order": "ASC"})
        )
        result = await client.get_verdicts(order="asc")
        assert result.ok is False
        assert result.error == "order_not_applied"
        assert result.detail == {"requested": "asc", "applied": "ASC"}
        await client.close()

    @pytest.mark.asyncio
    async def test_error_response_passes_through_unchanged(self):
        """A non-2xx answer keeps core's own error, not order_not_applied.

        Error token is core's ErrorEnvelope vocabulary (server.py
        _parse_int_param: "invalid_parameter"); 400 is the ruling's status.
        """
        client, _ = self._client(
            lambda _r: httpx.Response(
                400, json={"error": "invalid_parameter", "detail": {"param": "order"}}
            )
        )
        result = await client.get_verdicts(order="asc")
        assert result.ok is False
        assert result.status_code == 400
        assert result.error == "invalid_parameter"
        await client.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad", ["ASC", "ascending", "", "up", True, 1, ["asc"], {}])
    async def test_bad_order_raises_before_sending(self, bad):
        client, seen = self._client(lambda _r: httpx.Response(200, json=[]))
        with pytest.raises(ValueError):
            await client.get_verdicts(order=bad)
        assert seen == []
        await client.close()


class TestChangeMethods:
    """POST/GET /changes (opensrm-l6qh.1). Never raises; repeated service key."""

    @staticmethod
    def _client(handler) -> tuple[CoreAPIClient, list[httpx.Request]]:
        seen: list[httpx.Request] = []

        def recording(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return handler(request)

        client = CoreAPIClient(base_url="http://test", max_retries=0)
        client._client = httpx.AsyncClient(
            transport=httpx.MockTransport(recording), base_url="http://test"
        )
        return client, seen

    @pytest.mark.asyncio
    async def test_submit_change_posts_to_changes(self):
        change = {"id": "chg-1", "service": "checkout", "change_type": "deploy",
                  "occurred_at": "2026-12-10T10:00:00+00:00"}
        client, seen = self._client(lambda _r: httpx.Response(201, json={"id": "chg-1"}))
        result = await client.submit_change(change)
        assert seen[0].method == "POST"
        assert seen[0].url.path == "/changes"
        assert json.loads(seen[0].content) == change
        assert result.ok is True
        assert result.status_code == 201
        await client.close()

    @pytest.mark.asyncio
    async def test_submit_change_conflict_returned_as_apiresult(self):
        client, _ = self._client(
            lambda _r: httpx.Response(409, json={"error": "change_conflict"})
        )
        result = await client.submit_change({"id": "chg-1"})
        assert result.ok is False
        assert result.status_code == 409
        assert result.error == "change_conflict"
        await client.close()

    @pytest.mark.asyncio
    async def test_get_changes_repeats_service_param(self):
        body = {"changes": [], "truncated": False, "next_offset": None}
        client, seen = self._client(lambda _r: httpx.Response(200, json=body))
        result = await client.get_changes(
            services=["a", "b"],
            occurred_after="2026-12-10T09:30:00+00:00",
            occurred_before="2026-12-10T10:01:00+00:00",
            limit=50,
            offset=100,
        )
        request = seen[0]
        assert request.method == "GET"
        assert request.url.path == "/changes"
        params = request.url.params
        assert params.get_list("service") == ["a", "b"]
        assert "service=a&service=b" in str(request.url)
        assert params["occurred_after"] == "2026-12-10T09:30:00+00:00"
        assert params["occurred_before"] == "2026-12-10T10:01:00+00:00"
        assert params["limit"] == "50"
        assert params["offset"] == "100"
        assert "environment" not in params
        assert result.ok is True
        assert result.data == body
        await client.close()

    @pytest.mark.asyncio
    async def test_get_changes_defaults_and_environment(self):
        client, seen = self._client(
            lambda _r: httpx.Response(200, json={"changes": [], "truncated": False, "next_offset": None})
        )
        await client.get_changes(
            services=["checkout"],
            occurred_after="2026-12-10T09:30:00+00:00",
            occurred_before="2026-12-10T10:01:00+00:00",
            environment="staging",
        )
        params = seen[0].url.params
        assert params["environment"] == "staging"
        assert params["limit"] == "100"
        assert params["offset"] == "0"
        await client.close()

    @pytest.mark.asyncio
    async def test_get_changes_refuses_empty_services_without_a_request(self):
        client, seen = self._client(
            lambda _r: httpx.Response(200, json={"changes": [], "truncated": False, "next_offset": None})
        )
        result = await client.get_changes(
            services=[],
            occurred_after="2026-12-10T09:30:00+00:00",
            occurred_before="2026-12-10T10:01:00+00:00",
        )
        assert seen == []
        assert result.ok is False
        assert result.error == "no_services"
        await client.close()

    @pytest.mark.asyncio
    async def test_get_changes_never_raises_on_500(self):
        client, _ = self._client(lambda _r: httpx.Response(500, json={"error": "boom"}))
        result = await client.get_changes(
            services=["checkout"],
            occurred_after="2026-12-10T09:30:00+00:00",
            occurred_before="2026-12-10T10:01:00+00:00",
        )
        assert result.ok is False
        assert result.status_code == 500
        await client.close()

    @pytest.mark.asyncio
    async def test_get_changes_never_raises_on_connection_failure(self):
        def refuse(_r):
            raise httpx.ConnectError("simulated")

        client, _ = self._client(refuse)
        result = await client.get_changes(
            services=["checkout"],
            occurred_after="2026-12-10T09:30:00+00:00",
            occurred_before="2026-12-10T10:01:00+00:00",
        )
        assert result.ok is False
        assert result.status_code == 0
        await client.close()
