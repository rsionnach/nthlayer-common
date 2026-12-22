"""Mimir Ruler API client — push alert/recording rules to Mimir/Cortex.

This is a BaseHTTPClient subclass (standalone HTTP client with retry +
circuit breaker), NOT a Provider protocol implementer.
"""
from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

import yaml

from nthlayer_common.clients.base import (
    BaseHTTPClient,
    PermanentHTTPError,
    RetryableHTTPError,
)
from nthlayer_common.errors import ProviderError

DEFAULT_USER_AGENT = "nthlayer-provider-mimir/0.1.0"

# The ruler's rule-group configuration API [opensrm-nn35]. Both servers take
# ONE rule group per POST ({namespace} in the path, the group as YAML in the
# body) and answer 202:
#   Mimir:  <prometheus-http-prefix>/config/v1/rules, prefix /prometheus by
#           default (-http.prometheus-http-prefix); Mimir HTTP API, Ruler.
#   Cortex: /api/v1/rules (legacy <legacy-http-prefix>/rules); Cortex HTTP
#           API, Ruler.
MIMIR_RULES_API_PATH = "/prometheus/config/v1/rules"
CORTEX_RULES_API_PATH = "/api/v1/rules"


class MimirRulerError(ProviderError):
    """Error communicating with Mimir Ruler API."""


@dataclass
class RulerPushResult:
    """Result of pushing rules to Mimir."""

    success: bool
    namespace: str
    status_code: int = 0
    message: str = ""
    groups_pushed: int = 0
    # Names of the groups the ruler refused, when some were accepted.
    failed_groups: list[str] = field(default_factory=list)


def _rule_groups(rules_yaml: str) -> list[tuple[str, str]]:
    """The (name, YAML text) of each group in a rules file, checked before any request.

    The ruler stores a group under its name, so a group without one is
    refused by the server ("rule group name must not be empty") and two
    groups with one name would overwrite each other.

    Each group is sent as its own text from the file, not re-serialised:
    PyYAML reads YAML 1.1, where an unquoted ``yes``, ``010`` or ``1:30``
    is a bool or an int, while the ruler (Go, YAML 1.2) reads them as the
    strings the author wrote.
    """
    try:
        document = yaml.safe_load(rules_yaml)
        root = yaml.compose(rules_yaml)
    except yaml.YAMLError as e:
        raise MimirRulerError(f"Rules file is not valid YAML: {e}") from e
    groups = document.get("groups") if isinstance(document, dict) else None
    if not isinstance(groups, list) or not groups:
        raise MimirRulerError("Rules file has no rule groups (expected a non-empty 'groups' list)")
    # The loaded document is a mapping with a list under 'groups', so the
    # composed one is too, with one node per group in the same order (the
    # last 'groups' key, the one the loader kept).
    groups_values = [value for key, value in root.value if key.value == "groups"]
    if not groups_values:
        # 'groups' came from a merge key (<<: *anchor), so no group's text
        # stands on its own in the file.
        raise MimirRulerError("Rule groups cannot be sent on their own ('groups' is merged in)")
    group_item_nodes = groups_values[-1].value

    result: list[tuple[str, str]] = []
    seen: set[str] = set()
    for index, (group, node) in enumerate(zip(groups, group_item_nodes, strict=True)):
        name = _group_name(node)
        if not name.strip():
            raise MimirRulerError(
                f"Rule group {index + 1} of {len(groups)} has no name (add a 'name:' key)"
            )
        if name in seen:
            raise MimirRulerError(f"Rule group name {name!r} appears more than once")
        seen.add(name)
        text = _node_text(rules_yaml, node)
        try:
            extracted = yaml.safe_load(text)
        except yaml.YAMLError:
            extracted = None
        if extracted != group:
            # e.g. an alias to an anchor outside the group.
            raise MimirRulerError(f"Rule group {name!r} cannot be sent on its own")
        result.append((name, text))
    return result


def _group_name(node: yaml.Node) -> str:
    """A group's name as the ruler reads it: the scalar's text.

    The ruler (Go, YAML 1.2) reads an unquoted ``name: 7`` into its string
    field as "7", so a number is a name; a null, a missing key or a
    non-scalar is no name (empty).
    """
    if not isinstance(node, yaml.MappingNode):
        return ""
    values = [value for key, value in node.value if key.value == "name"]
    if len(values) > 1:
        # YAML 1.2 requires unique keys, and the ruler's parser refuses a
        # repeated one; PyYAML would silently keep the last.
        raise MimirRulerError("A rule group repeats its 'name' key")
    if not values or not isinstance(values[0], yaml.ScalarNode):
        return ""
    if values[0].tag == "tag:yaml.org,2002:null":
        return ""
    return values[0].value


def _node_text(source: str, node: yaml.Node) -> str:
    """The source text of a node, as a document of its own."""
    column = node.start_mark.column
    # Blank out what precedes the node on its first line (the "- " of a
    # sequence item), so every line keeps its indentation, then dedent.
    text = " " * column + source[node.start_mark.index : node.end_mark.index]
    return textwrap.dedent(text).strip("\n") + "\n"


class MimirRulerProvider(BaseHTTPClient):
    """Push alert rules to Mimir/Cortex Ruler API.

    API endpoints, under ``rules_api_path`` (MIMIR_RULES_API_PATH by default;
    pass CORTEX_RULES_API_PATH for Cortex, or Mimir's path under a
    non-default prometheus HTTP prefix):
        POST {path}/{namespace} - Create/update ONE rule group
        DELETE {path}/{namespace}/{groupName} - Delete rule group
        DELETE {path}/{namespace} - Delete namespace
        GET {path} - List all rule groups (YAML)
    """

    def __init__(
        self,
        ruler_url: str,
        *,
        tenant_id: str | None = None,
        api_key: str | None = None,
        username: str | None = None,
        password: str | None = None,
        timeout: float = 30.0,
        user_agent: str = DEFAULT_USER_AGENT,
        max_retries: int = 3,
        backoff_factor: float = 2.0,
        rules_api_path: str = MIMIR_RULES_API_PATH,
    ) -> None:
        super().__init__(
            base_url=ruler_url,
            timeout=timeout,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
        )
        self._tenant_id = tenant_id
        self._api_key = api_key
        self._user_agent = user_agent
        self._auth = (username, password) if username and password else None
        self._rules_api_path = "/" + rules_api_path.strip("/")

    def _namespace_path(self, namespace: str) -> str:
        return f"{self._rules_api_path}/{quote(namespace, safe='')}"

    def _auth_tuple(self) -> tuple[str, str] | None:
        """Provide basic auth credentials if configured."""
        return self._auth

    def _headers(self) -> dict[str, str]:
        """Build request headers including tenant ID and API key credentials."""
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "User-Agent": self._user_agent,
        }
        if self._tenant_id:
            headers["X-Scope-OrgID"] = self._tenant_id
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    async def push_rules(self, namespace: str, rules_yaml: str) -> RulerPushResult:
        """Push each rule group of a rules file to a namespace, one per request.

        Raises MimirRulerError when any group cannot be pushed (no name, a
        repeated name, text that cannot stand alone; nothing is sent) or when
        the ruler refuses every group. When it refuses only
        some, returns a failed result naming them.
        """
        groups = _rule_groups(rules_yaml)
        path = self._namespace_path(namespace)
        pushed: list[str] = []
        failures: dict[str, str] = {}
        for name, text in groups:
            try:
                await self._request(
                    "POST",
                    path,
                    content=text,
                    headers={"Content-Type": "application/yaml"},
                )
                pushed.append(name)
            except (RetryableHTTPError, PermanentHTTPError) as e:
                failures[name] = str(e)

        detail = "; ".join(f"{name}: {error}" for name, error in failures.items())
        if not pushed:
            raise MimirRulerError(f"Mimir push failed for {self._base_url}: {detail}")
        if failures:
            return RulerPushResult(
                success=False,
                namespace=namespace,
                message=f"Pushed {len(pushed)} of {len(groups)} rule groups; refused: {detail}",
                groups_pushed=len(pushed),
                failed_groups=list(failures),
            )
        return RulerPushResult(
            success=True,
            namespace=namespace,
            # The ruler's documented success status for every group; the
            # base client does not return the observed one.
            status_code=202,
            message="Rules pushed successfully",
            groups_pushed=len(pushed),
        )

    async def delete_rules(
        self, namespace: str, group_name: str | None = None
    ) -> bool:
        """Delete a rule group, or a whole namespace when no group is named."""
        path = self._namespace_path(namespace)
        if group_name:
            path = f"{path}/{quote(group_name, safe='')}"
        try:
            await self._request("DELETE", path)
            return True
        except (RetryableHTTPError, PermanentHTTPError) as e:
            raise MimirRulerError(f"Failed to delete rules: {e}") from e

    async def list_rules(self) -> dict[str, Any]:
        """List all rule groups, keyed by namespace (the ruler answers in YAML)."""
        try:
            return await self._request("GET", self._rules_api_path)
        except (RetryableHTTPError, PermanentHTTPError) as e:
            raise MimirRulerError(f"Failed to list rules: {e}") from e

    async def health_check(self) -> bool:
        """Check if Mimir Ruler is reachable."""
        try:
            await self.list_rules()
            return True
        except MimirRulerError:
            return False
