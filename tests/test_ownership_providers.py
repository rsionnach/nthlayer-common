"""Live ownership providers resolve against real collaborators [opensrm-tyid].

The three providers used to import ``nthlayer.*`` modules that stopped existing
at the repo split. Each import raised ModuleNotFoundError, which the resolver
dropped, so ``nthlayer-generate ownership --backstage-url`` and
``--pagerduty-token`` did nothing. These tests drive each provider through the
collaborator it really uses:

- PagerDuty: nthlayer-common's own PagerDutyProvider, with only the HTTP client
  replaced. Response bodies follow the PagerDuty REST API v2 reference
  (GET /services, GET /escalation_policies/{id}).
- Backstage and Kubernetes: the dependency provider the caller injects. The
  attribute dicts are the shapes nthlayer-generate's BackstageDepProvider and
  KubernetesDepProvider return from get_service_attributes
  (nthlayer_generate/dependencies/providers/backstage.py and kubernetes.py;
  nthlayer-workers carries the same two).
"""

from __future__ import annotations

import ast
import logging
from pathlib import Path
from typing import Any

import httpx2
import pagerduty
import pytest

import nthlayer_common
import nthlayer_common.providers.pagerduty as pd_module
from nthlayer_common.identity.ownership import (
    OwnershipResolver,
    OwnershipSource,
    create_demo_attribution,
)
from nthlayer_common.identity.ownership_providers import (
    BackstageOwnershipProvider,
    KubernetesOwnershipProvider,
    OwnershipProviderNotConfigured,
    PagerDutyOwnershipProvider,
)

SRC = Path(nthlayer_common.__file__).resolve().parent


# --- no module in the package imports the pre-split namespace ---------------


def _pre_split_imports() -> list[str]:
    found = []
    for path in sorted(SRC.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.level == 0:
                modules = [node.module or ""]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            else:
                continue
            for module in modules:
                if module == "nthlayer" or module.startswith("nthlayer."):
                    found.append(f"{path.relative_to(SRC)}:{node.lineno} {module}")
    return found


def test_the_scan_covers_the_ownership_providers():
    scanned = {p.name for p in (SRC / "identity" / "ownership_providers").glob("*.py")}
    assert {"backstage.py", "kubernetes.py", "pagerduty.py"} <= scanned


def test_no_module_imports_the_pre_split_nthlayer_namespace():
    assert _pre_split_imports() == []


# --- PagerDuty ---------------------------------------------------------------


class _FakePagerDutyClient:
    """Stands in for python-pagerduty's RestApiV2Client: GET only.

    Behaves as python-pagerduty 7 does: responses are httpx2 objects, a 401
    raises pagerduty.HttpError inside the client, and any other status is
    returned for the caller to check.
    """

    def __init__(self, token: str, default_from: str | None = None) -> None:
        self.routes: dict[str, dict[str, Any]] = {}
        self.status = 200
        self.requests: list[tuple[str, dict[str, Any]]] = []

    def get(self, path: str, **kwargs: Any) -> httpx2.Response:
        self.requests.append((path, kwargs.get("params") or {}))
        body = self.routes.get(path)
        request = httpx2.Request("GET", f"https://api.pagerduty.com{path}")
        if self.status == 401:
            error = {"error": {"message": "Unauthorized", "code": 2006}}
            response = httpx2.Response(401, json=error, request=request)
            raise pagerduty.HttpError("Received 401 Unauthorized response", response)
        if body is None:
            error = {"error": {"message": "Not Found", "code": 2100}}
            return httpx2.Response(404, json=error, request=request)
        return httpx2.Response(200, json=body, request=request)

    def close(self) -> None:
        pass


@pytest.fixture
def pd_client(monkeypatch: pytest.MonkeyPatch) -> _FakePagerDutyClient:
    client = _FakePagerDutyClient("token")
    monkeypatch.setattr(pd_module, "RestApiV2Client", lambda *a, **k: client)
    client.routes["/services"] = {
        "services": [
            {
                "id": "PSVC123",
                "name": "checkout-api",
                "escalation_policy": {
                    "id": "PPOL456",
                    "type": "escalation_policy_reference",
                    "summary": "Payments Escalation",
                },
            }
        ]
    }
    client.routes["/escalation_policies/PPOL456"] = {
        "escalation_policy": {
            "id": "PPOL456",
            "name": "Payments Escalation",
            "teams": [{"id": "PTEAM78", "type": "team_reference", "summary": "payments"}],
        }
    }
    return client


def test_pagerduty_builds_common_s_own_provider():
    provider = PagerDutyOwnershipProvider(api_token="token", base_url="https://pd.example")
    built = provider._get_provider()
    assert isinstance(built, pd_module.PagerDutyProvider)
    assert built._client._base_url == "https://pd.example"


@pytest.mark.asyncio
async def test_pagerduty_resolves_the_team_on_the_escalation_policy(pd_client):
    signal = await PagerDutyOwnershipProvider(api_token="token").get_owner("checkout-api")

    assert signal is not None
    assert (signal.source, signal.owner, signal.owner_type) == (
        OwnershipSource.PAGERDUTY,
        "payments",
        "team",
    )
    assert signal.metadata["escalation_policy_id"] == "PPOL456"
    assert pd_client.requests[0] == ("/services", {"query": "checkout-api", "limit": 5})


@pytest.mark.asyncio
async def test_pagerduty_health_reads_common_s_provider_health(pd_client):
    pd_client.routes["/users/me"] = {"user": {"id": "PUSER1"}}
    health = await PagerDutyOwnershipProvider(api_token="token").health_check()
    assert health.healthy is True


# --- Backstage and Kubernetes: the injected dependency provider ---------------


class _FakeDepProvider:
    """get_service_attributes and health_check, as the consumers' providers have."""

    def __init__(self, attributes: dict[str, dict[str, Any]]) -> None:
        self.attributes = attributes

    async def get_service_attributes(self, service: str) -> dict[str, Any]:
        return self.attributes.get(service, {})

    async def health_check(self) -> Any:
        class _Health:
            healthy = True
            message = "ok"
            latency_ms = 1.0

        return _Health()


def _backstage_attributes(owner: str) -> dict[str, Any]:
    # BackstageDepProvider.get_service_attributes: spec.owner is an entity
    # reference such as group:default/payments.
    return {
        "name": "checkout-api",
        "namespace": "default",
        "uid": "0b1c",
        "owner": owner,
        "type": "service",
        "lifecycle": "production",
        "system": "commerce",
        "tags": [],
        "annotations": {},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("owner", "expected"),
    [
        ("group:default/payments", ("payments", "group")),
        ("user:default/jdoe", ("jdoe", "individual")),
        ("payments", ("payments", "team")),
    ],
)
async def test_backstage_reads_spec_owner_from_the_injected_provider(owner, expected):
    dep = _FakeDepProvider({"checkout-api": _backstage_attributes(owner)})
    provider = BackstageOwnershipProvider(url="https://backstage.example", dep_provider=dep)

    signal = await provider.get_owner("checkout-api")

    assert signal is not None
    assert (signal.owner, signal.owner_type) == expected
    assert signal.metadata["system"] == "commerce"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("attributes", "expected"),
    [
        # KubernetesDepProvider flattens labels and annotations into these keys.
        ({"owner": "payments", "team": "core", "namespace": "shop"}, ("payments", "owner=payments")),
        ({"team": "core", "namespace": "shop"}, ("core", "team=core")),
    ],
)
async def test_kubernetes_reads_the_flat_attributes_its_provider_returns(attributes, expected):
    dep = _FakeDepProvider({"checkout-api": attributes})
    provider = KubernetesOwnershipProvider(dep_provider=dep)

    signal = await provider.get_owner("checkout-api")

    assert signal is not None
    assert (signal.owner, signal.metadata["attribute"]) == expected
    assert signal.metadata["namespace"] == "shop"
    # Labels and annotations arrive flattened, so both score the provider's
    # default; the old 0.9x annotation discount has nothing to apply to.
    assert signal.confidence == 0.75


@pytest.mark.asyncio
async def test_kubernetes_without_an_owner_attribute_resolves_nothing():
    dep = _FakeDepProvider({"checkout-api": {"tier": "critical", "namespace": "shop"}})
    assert await KubernetesOwnershipProvider(dep_provider=dep).get_owner("checkout-api") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider",
    [BackstageOwnershipProvider(url="https://backstage.example"), KubernetesOwnershipProvider()],
    ids=["backstage", "kubernetes"],
)
async def test_without_a_dep_provider_get_owner_refuses_and_health_says_so(provider):
    with pytest.raises(OwnershipProviderNotConfigured) as refused:
        await provider.get_owner("checkout-api")

    health = await provider.health_check()
    assert (health.healthy, health.message) == (False, str(refused.value))


@pytest.mark.asyncio
async def test_injected_provider_health_is_delegated():
    provider = KubernetesOwnershipProvider(dep_provider=_FakeDepProvider({}))
    health = await provider.health_check()
    assert (health.healthy, health.latency_ms) == (True, 1.0)


# --- the resolver reports a failing provider ---------------------------------


@pytest.mark.asyncio
async def test_resolver_logs_a_failing_provider_and_keeps_the_others(caplog):
    resolver = OwnershipResolver()
    resolver.add_provider(BackstageOwnershipProvider(url="https://backstage.example"))
    resolver.add_provider(
        KubernetesOwnershipProvider(
            dep_provider=_FakeDepProvider({"checkout-api": {"team": "core", "namespace": "shop"}})
        )
    )

    with caplog.at_level(logging.WARNING, logger="nthlayer_common.identity.ownership"):
        attribution = await resolver.resolve("checkout-api")

    assert [s.source for s in attribution.signals] == [OwnershipSource.KUBERNETES]
    failures = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(failures) == 1
    name, service, error = failures[0].args
    assert (name, service) == ("backstage", "checkout-api")
    assert isinstance(error, OwnershipProviderNotConfigured)


# --- a failing lookup is reported, not dropped -------------------------------


def _warnings(caplog, logger_name: str) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name == logger_name and r.levelno == logging.WARNING]


@pytest.mark.asyncio
async def test_pagerduty_401_resolves_nothing_and_logs_why(pd_client, caplog):
    # A wrong token: PagerDuty answers 401 to every call (REST API v2 errors).
    pd_client.routes.pop("/services")
    pd_client.status = 401

    with caplog.at_level(logging.WARNING):
        signal = await PagerDutyOwnershipProvider(api_token="wrong").get_owner("checkout-api")

    assert signal is None
    [failure] = _warnings(caplog, "nthlayer_common.identity.ownership_providers.pagerduty")
    assert failure.args[0] == "checkout-api"
    assert isinstance(failure.args[1], pd_module.PagerDutyProviderError)


class _SyncDepProvider:
    """A wiring mistake: get_service_attributes is not a coroutine."""

    def get_service_attributes(self, service: str) -> dict[str, Any]:
        return _backstage_attributes("group:default/payments")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "logger_name"),
    [
        (
            BackstageOwnershipProvider(url="https://backstage.example", dep_provider=_SyncDepProvider()),
            "nthlayer_common.identity.ownership_providers.backstage",
        ),
        (
            KubernetesOwnershipProvider(dep_provider=_SyncDepProvider),  # the class, not an instance
            "nthlayer_common.identity.ownership_providers.kubernetes",
        ),
    ],
    ids=["backstage-sync-method", "kubernetes-class-not-instance"],
)
async def test_a_malformed_dep_provider_resolves_nothing_and_logs_why(provider, logger_name, caplog):
    with caplog.at_level(logging.WARNING):
        assert await provider.get_owner("checkout-api") is None

    [failure] = _warnings(caplog, logger_name)
    assert failure.args[0] == "checkout-api"
    assert isinstance(failure.args[1], TypeError)


@pytest.mark.asyncio
async def test_kubernetes_empty_owner_falls_back_to_team():
    dep = _FakeDepProvider({"checkout-api": {"owner": "", "team": "core", "namespace": "shop"}})
    signal = await KubernetesOwnershipProvider(dep_provider=dep).get_owner("checkout-api")
    assert signal is not None
    assert signal.metadata["attribute"] == "team=core"


@pytest.mark.asyncio
async def test_pagerduty_escalation_policy_failure_falls_back_and_logs_why(pd_client, caplog):
    # The service is found but its escalation policy is not (404): the owner
    # falls back to the policy summary on the service, and the failed lookup
    # is reported.
    pd_client.routes.pop("/escalation_policies/PPOL456")

    with caplog.at_level(logging.WARNING):
        signal = await PagerDutyOwnershipProvider(api_token="token").get_owner("checkout-api")

    assert signal is not None
    assert (signal.owner, signal.metadata["fallback"]) == ("Payments Escalation", True)
    [failure] = _warnings(caplog, "nthlayer_common.identity.ownership_providers.pagerduty")
    assert failure.args[0] == "PPOL456"
    assert isinstance(failure.args[1], Exception)


@pytest.mark.asyncio
async def test_demo_kubernetes_signal_has_the_shape_the_provider_writes():
    """The demo's Kubernetes signal is what KubernetesOwnershipProvider returns
    for the same Service (opensrm-cz2u): same metadata keys and confidence."""
    demo = next(
        s for s in create_demo_attribution().signals if s.source is OwnershipSource.KUBERNETES
    )
    dep = _FakeDepProvider({"payments-api": {"team": "payments", "namespace": "default"}})
    real = await KubernetesOwnershipProvider(dep_provider=dep).get_owner("payments-api")

    assert real is not None
    assert demo.metadata == real.metadata
    assert (demo.owner, demo.confidence, demo.owner_type) == (
        real.owner,
        real.confidence,
        real.owner_type,
    )
