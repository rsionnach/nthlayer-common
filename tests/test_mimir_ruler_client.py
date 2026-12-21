"""MimirRulerProvider against the ruler's documented HTTP API [opensrm-nn35].

The fake ruler below is written from the Mimir and Cortex HTTP API
references (Ruler section), not from the client:

- Set rule group: POST <rules path>/{namespace}. "The request body must
  contain the definition of one and only one rule group" (Mimir), as YAML
  with Content-Type application/yaml; answers 202.
- Mimir's rules path is <prometheus-http-prefix>/config/v1/rules, prefix
  /prometheus by default; Cortex's is /api/v1/rules.
- List rule groups: GET <rules path> answers "a YAML dictionary with all the
  rule groups for each namespace".
- Delete rule group: DELETE <rules path>/{namespace}/{groupName}; delete
  namespace: DELETE <rules path>/{namespace}; both answer 202.

A body that is a whole rules file (a mapping with only `groups:`) has no
group name, which both servers refuse with "rule group name must not be
empty". Any other path answers 404, as Mimir 2.14 does for /api/v1/rules.
"""

from __future__ import annotations

from urllib.parse import unquote

import httpx
import pytest
import yaml

from nthlayer_common.clients import base as base_module
from nthlayer_common.clients.mimir import (
    CORTEX_RULES_API_PATH,
    MIMIR_RULES_API_PATH,
    MimirRulerError,
    MimirRulerProvider,
)

RULER_URL = "http://mimir:8080"

# A rules file as `nthlayer apply` writes alerts.yaml: a `groups:` list.
TWO_GROUP_FILE = """\
groups:
  - name: checkout-availability
    rules:
      - alert: CheckoutErrorBudgetBurn
        expr: sum(rate(http_requests_total{code=~"5.."}[5m])) > 0
        for: 5m
        labels:
          severity: page
  - name: checkout-latency
    rules:
      - alert: CheckoutSlow
        expr: histogram_quantile(0.99, sum by (le) (rate(http_duration_bucket[5m]))) > 0.5
"""


class FakeRuler:
    """The ruler's config API, as the Mimir and Cortex references describe it."""

    def __init__(self, rules_path: str = MIMIR_RULES_API_PATH, refuse: set[str] | None = None):
        self.rules_path = rules_path
        self.refuse = refuse or set()
        self.store: dict[str, dict[str, dict]] = {}
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        raw = request.url.raw_path.decode().split("?")[0]
        if not raw.startswith(self.rules_path):
            return httpx.Response(404, text="404 page not found")
        segments = [unquote(s) for s in raw[len(self.rules_path):].split("/") if s]

        if request.method == "GET" and not segments:
            body = yaml.safe_dump(
                {ns: list(groups.values()) for ns, groups in self.store.items()}
            )
            return httpx.Response(200, text=body, headers={"Content-Type": "application/yaml"})

        if request.method == "POST" and len(segments) == 1:
            if request.headers.get("content-type") != "application/yaml":
                return httpx.Response(400, text="unsupported content type")
            group = yaml.safe_load(request.content)
            name = group.get("name") if isinstance(group, dict) else None
            if not name:
                return httpx.Response(400, text="rule group name must not be empty")
            if name in self.refuse:
                return httpx.Response(400, text=f"invalid rule group {name}")
            self.store.setdefault(segments[0], {})[name] = group
            return httpx.Response(202)

        if request.method == "DELETE" and len(segments) == 2:
            if self.store.get(segments[0], {}).pop(segments[1], None) is None:
                return httpx.Response(404, text="group does not exist")
            return httpx.Response(202)

        if request.method == "DELETE" and len(segments) == 1:
            self.store.pop(segments[0], None)
            return httpx.Response(202)

        return httpx.Response(404, text="404 page not found")


@pytest.fixture
def ruler(monkeypatch: pytest.MonkeyPatch) -> FakeRuler:
    """Route the client's httpx traffic to a FakeRuler (no network)."""
    fake = FakeRuler()
    real_client = httpx.AsyncClient

    def client(**kwargs):
        return real_client(transport=httpx.MockTransport(lambda r: fake(r)), **kwargs)

    monkeypatch.setattr(base_module.httpx, "AsyncClient", client)
    return fake


def _provider(**kwargs) -> MimirRulerProvider:
    return MimirRulerProvider(RULER_URL, max_retries=1, **kwargs)


async def test_push_posts_each_group_alone_to_mimirs_path(ruler: FakeRuler) -> None:
    result = await _provider().push_rules("checkout", TWO_GROUP_FILE)

    assert result.success is True
    assert result.status_code == 202
    assert result.groups_pushed == 2
    assert result.failed_groups == []
    assert [r.url.path for r in ruler.requests] == [
        "/prometheus/config/v1/rules/checkout",
        "/prometheus/config/v1/rules/checkout",
    ]
    file_groups = yaml.safe_load(TWO_GROUP_FILE)["groups"]
    assert [yaml.safe_load(r.content) for r in ruler.requests] == file_groups
    assert set(ruler.store["checkout"]) == {"checkout-availability", "checkout-latency"}


async def test_push_to_cortex_uses_its_rules_path(ruler: FakeRuler) -> None:
    ruler.rules_path = CORTEX_RULES_API_PATH

    result = await _provider(rules_api_path=CORTEX_RULES_API_PATH).push_rules(
        "checkout", TWO_GROUP_FILE
    )

    assert result.groups_pushed == 2
    assert {r.url.path for r in ruler.requests} == {"/api/v1/rules/checkout"}


async def test_default_path_is_not_the_cortex_path(ruler: FakeRuler) -> None:
    """The old client's path, which Mimir answers 404."""
    ruler.rules_path = CORTEX_RULES_API_PATH

    with pytest.raises(MimirRulerError):
        await _provider().push_rules("checkout", TWO_GROUP_FILE)

    assert ruler.store == {}


async def test_rules_path_given_with_stray_slashes_is_normalised(ruler: FakeRuler) -> None:
    result = await _provider(rules_api_path="prometheus/config/v1/rules/").push_rules(
        "checkout", TWO_GROUP_FILE
    )

    assert result.groups_pushed == 2
    assert {r.url.path for r in ruler.requests} == {"/prometheus/config/v1/rules/checkout"}


async def test_groups_pushed_counts_groups_not_name_substrings(ruler: FakeRuler) -> None:
    """Flow-style YAML has no '- name:' at all; the count comes from the groups."""
    flow_file = "groups: [{name: a, rules: []}, {name: b, rules: []}, {name: c, rules: []}]\n"

    result = await _provider().push_rules("checkout", flow_file)

    assert result.groups_pushed == 3
    assert set(ruler.store["checkout"]) == {"a", "b", "c"}


async def test_some_groups_refused_reports_them(ruler: FakeRuler) -> None:
    ruler.refuse = {"checkout-latency"}

    result = await _provider().push_rules("checkout", TWO_GROUP_FILE)

    assert result.success is False
    assert result.groups_pushed == 1
    assert result.failed_groups == ["checkout-latency"]
    assert set(ruler.store["checkout"]) == {"checkout-availability"}


async def test_every_group_refused_raises(ruler: FakeRuler) -> None:
    ruler.refuse = {"checkout-availability", "checkout-latency"}

    with pytest.raises(MimirRulerError):
        await _provider().push_rules("checkout", TWO_GROUP_FILE)

    assert len(ruler.requests) == 2
    assert ruler.store == {}


@pytest.mark.parametrize(
    "rules_file",
    [
        pytest.param("groups: [\n", id="invalid-yaml"),
        pytest.param("", id="empty-file"),
        pytest.param("- name: a\n  rules: []\n", id="top-level-list"),
        pytest.param("name: a\nrules: []\n", id="single-group-not-a-file"),
        pytest.param("groups: []\n", id="no-groups"),
        pytest.param("groups:\n  - rules: []\n", id="unnamed-group"),
        pytest.param("groups:\n  - name: ''\n    rules: []\n", id="empty-name"),
        pytest.param("groups:\n  - name: '  '\n    rules: []\n", id="blank-name"),
        pytest.param("groups:\n  - name: ~\n    rules: []\n", id="null-name"),
        pytest.param("groups:\n  - name: a\n    name: b\n    rules: []\n", id="repeated-name-key"),
        pytest.param("groups:\n  - name: [a]\n    rules: []\n", id="list-name"),
        pytest.param(
            "groups:\n  - name: 7\n    rules: []\n  - name: '7'\n    rules: []\n",
            id="duplicate-name-as-the-ruler-reads-it",
        ),
        pytest.param("groups:\n  - just-a-string\n", id="group-not-a-mapping"),
        pytest.param(
            "groups:\n  - name: a\n    rules: []\n  - name: a\n    rules: []\n",
            id="duplicate-name",
        ),
    ],
)
async def test_unusable_file_is_refused_before_any_request(
    ruler: FakeRuler, rules_file: str
) -> None:
    with pytest.raises(MimirRulerError):
        await _provider().push_rules("checkout", rules_file)

    assert ruler.requests == []


async def test_list_rules_reads_the_yaml_listing(ruler: FakeRuler) -> None:
    provider = _provider()
    await provider.push_rules("checkout", TWO_GROUP_FILE)

    listing = await provider.list_rules()

    assert [g["name"] for g in listing["checkout"]] == [
        "checkout-availability",
        "checkout-latency",
    ]
    assert ruler.requests[-1].url.path == "/prometheus/config/v1/rules"


async def test_health_check_reads_the_rules_path(ruler: FakeRuler) -> None:
    assert await _provider().health_check() is True

    ruler.rules_path = CORTEX_RULES_API_PATH
    assert await _provider().health_check() is False


async def test_delete_group_and_namespace(ruler: FakeRuler) -> None:
    provider = _provider()
    await provider.push_rules("checkout", TWO_GROUP_FILE)

    assert await provider.delete_rules("checkout", "checkout-latency") is True
    assert set(ruler.store["checkout"]) == {"checkout-availability"}

    assert await provider.delete_rules("checkout") is True
    assert "checkout" not in ruler.store
    assert [r.url.path for r in ruler.requests[-2:]] == [
        "/prometheus/config/v1/rules/checkout/checkout-latency",
        "/prometheus/config/v1/rules/checkout",
    ]


async def test_group_name_with_a_slash_stays_one_path_segment(ruler: FakeRuler) -> None:
    provider = _provider()
    await provider.push_rules("checkout", "groups:\n  - name: team/latency\n    rules: []\n")

    assert await provider.delete_rules("checkout", "team/latency") is True
    assert ruler.requests[-1].url.raw_path.decode() == (
        "/prometheus/config/v1/rules/checkout/team%2Flatency"
    )
    assert ruler.store["checkout"] == {}


def _plain_scalars(text: str) -> dict[str, str]:
    """Each plain mapping value in a YAML text, as the source wrote it.

    This is how a YAML 1.2 reader such as the ruler's sees an unquoted
    scalar bound for a string field: the text, not a 1.1 bool or int.
    """
    found: dict[str, str] = {}

    def walk(node: yaml.Node) -> None:
        if isinstance(node, yaml.MappingNode):
            for key, value in node.value:
                if isinstance(value, yaml.ScalarNode):
                    found[key.value] = value.value
                walk(value)
        elif isinstance(node, yaml.SequenceNode):
            for item in node.value:
                walk(item)

    walk(yaml.compose(text))
    return found


async def test_group_is_sent_as_written_not_reread_as_yaml_1_1(ruler: FakeRuler) -> None:
    """`yes`, `010` and `1:30` are strings to the ruler; YAML 1.1 reads them otherwise."""
    rules_file = (
        "groups:\n"
        "  - name: checkout-paging\n"
        "    rules:\n"
        "      - alert: CheckoutDown\n"
        "        expr: up == 0\n"
        "        labels: {page: yes, code: 010, window: 1:30}\n"
        "  # a comment between groups\n"
        "  - name: checkout-other\n"
        "    rules: []\n"
    )

    await _provider().push_rules("checkout", rules_file)

    first = _plain_scalars(ruler.requests[0].content.decode())
    assert (first["page"], first["code"], first["window"]) == ("yes", "010", "1:30")
    assert [yaml.safe_load(r.content) for r in ruler.requests] == yaml.safe_load(rules_file)["groups"]


async def test_group_that_cannot_stand_alone_is_refused_before_any_request(
    ruler: FakeRuler,
) -> None:
    rules_file = (
        "shared: &labels {team: checkout}\n"
        "groups:\n"
        "  - name: a\n"
        "    rules:\n"
        "      - alert: X\n"
        "        expr: up == 0\n"
        "        labels: *labels\n"
    )

    with pytest.raises(MimirRulerError):
        await _provider().push_rules("checkout", rules_file)

    assert ruler.requests == []


async def test_repeated_groups_key_uses_the_one_the_loader_keeps(ruler: FakeRuler) -> None:
    rules_file = "groups: [{name: old, rules: []}]\ngroups: [{name: a, rules: []}, {name: b, rules: []}]\n"

    result = await _provider().push_rules("checkout", rules_file)

    assert result.groups_pushed == 2
    assert set(ruler.store["checkout"]) == {"a", "b"}


async def test_malformed_yaml_listing_is_a_ruler_error(monkeypatch: pytest.MonkeyPatch) -> None:
    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(
        lambda r: httpx.Response(200, text="checkout: [\n", headers={"Content-Type": "application/yaml"})
    )
    monkeypatch.setattr(
        base_module.httpx, "AsyncClient", lambda **kw: real_client(transport=transport, **kw)
    )

    with pytest.raises(MimirRulerError):
        await _provider().list_rules()
    assert await _provider().health_check() is False


async def test_groups_merged_in_from_an_anchor_is_refused_before_any_request(
    ruler: FakeRuler,
) -> None:
    rules_file = "base: &b\n  groups:\n    - name: a\n      rules: []\n<<: *b\n"

    with pytest.raises(MimirRulerError):
        await _provider().push_rules("checkout", rules_file)

    assert ruler.requests == []


@pytest.mark.parametrize(
    "rules_file",
    [
        pytest.param(
            "﻿groups:\r\n  - name: a\r\n    rules:\r\n      - alert: X\r\n        expr: up == 0\r\n"
            "  - name: b\r\n    rules: []\r\n",
            id="bom-and-crlf",
        ),
        pytest.param(
            "---\ngroups: [\n  {name: a,\n   rules: [{alert: X, expr: up == 0}]},\n  {name: b, rules: []}\n]\n...\n",
            id="multi-line-flow-with-document-markers",
        ),
    ],
)
async def test_each_group_arrives_whole_from_other_file_layouts(
    ruler: FakeRuler, rules_file: str
) -> None:
    result = await _provider().push_rules("checkout", rules_file)

    assert result.groups_pushed == 2
    expected = yaml.safe_load(rules_file.lstrip("﻿"))["groups"]
    assert [yaml.safe_load(r.content) for r in ruler.requests] == expected


async def test_numeric_group_name_is_a_name_as_the_ruler_reads_it(ruler: FakeRuler) -> None:
    """Go's YAML reads `name: 7` into the group's string name as "7"."""
    result = await _provider().push_rules("checkout", "groups:\n  - name: 7\n    rules: []\n")

    assert result.groups_pushed == 1
    assert _plain_scalars(ruler.requests[0].content.decode())["name"] == "7"


async def test_namespace_with_a_slash_stays_one_path_segment(ruler: FakeRuler) -> None:
    provider = _provider()
    await provider.push_rules("team/checkout", TWO_GROUP_FILE)
    assert await provider.delete_rules("team/checkout") is True

    assert [r.url.raw_path.decode() for r in ruler.requests] == [
        "/prometheus/config/v1/rules/team%2Fcheckout",
        "/prometheus/config/v1/rules/team%2Fcheckout",
        "/prometheus/config/v1/rules/team%2Fcheckout",
    ]
    assert ruler.store == {}


@pytest.mark.parametrize(
    "body",
    [pytest.param("", id="empty"), pytest.param("- a\n- b\n", id="list")],
)
async def test_yaml_listing_that_is_not_a_mapping_reads_as_empty(
    monkeypatch: pytest.MonkeyPatch, body: str
) -> None:
    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(
        lambda r: httpx.Response(200, text=body, headers={"Content-Type": "application/yaml"})
    )
    monkeypatch.setattr(
        base_module.httpx, "AsyncClient", lambda **kw: real_client(transport=transport, **kw)
    )

    assert await _provider().list_rules() == {}
