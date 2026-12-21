"""
Backstage ownership provider.

Extracts ownership from Backstage catalog entity owner field.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from nthlayer_common.identity.ownership import OwnershipSignal, OwnershipSource
from nthlayer_common.identity.ownership_providers.base import (
    BaseOwnershipProvider,
    OwnershipProviderHealth,
    OwnershipProviderNotConfigured,
)

logger = logging.getLogger(__name__)


@dataclass
class BackstageOwnershipProvider(BaseOwnershipProvider):
    """
    Ownership provider that queries Backstage catalog.

    Wraps the existing BackstageDepProvider to extract spec.owner field.

    Attributes:
        url: Backstage base URL
        token: Bearer token for authentication (optional)
        namespace: Filter by namespace (optional)
        dep_provider: The Backstage dependency provider get_owner reads,
            built by the caller for the same catalog (required to resolve).
            url, token and namespace describe that catalog; this class does
            not read them, the dependency provider does.
    """

    url: str
    token: str | None = None
    namespace: str | None = None

    # What get_owner reads: an object with async get_service_attributes() and
    # health_check(), such as nthlayer-generate's or nthlayer-workers'
    # BackstageDepProvider. Those live in the consumers, which nthlayer-common cannot
    # import, so the caller passes one in [opensrm-tyid].
    dep_provider: Any = field(default=None, repr=False)

    @property
    def name(self) -> str:
        return "backstage"

    @property
    def source(self) -> OwnershipSource:
        return OwnershipSource.BACKSTAGE

    @property
    def default_confidence(self) -> float:
        return 0.90

    def _get_provider(self) -> Any:
        """The injected dependency provider; refuses when there is none."""
        if self.dep_provider is None:
            raise OwnershipProviderNotConfigured(
                "BackstageOwnershipProvider has no dep_provider: pass the BackstageDepProvider "
                "to query as dep_provider="
            )
        return self.dep_provider

    async def get_owner(self, service: str) -> OwnershipSignal | None:
        """Get ownership from Backstage catalog."""
        # Outside the try on purpose: a missing dep_provider is a wiring
        # mistake, so it reaches the resolver's log as a typed error
        # rather than reading as "no owner found" [opensrm-tyid].
        provider = self._get_provider()

        try:
            # Use get_service_attributes which extracts owner
            attrs = await provider.get_service_attributes(service)

            if not attrs:
                return None

            owner = attrs.get("owner")
            if not owner:
                return None

            # Determine owner type from format
            owner_type = "team"
            if owner.startswith("user:"):
                owner_type = "individual"
                owner = owner.replace("user:", "").split("/")[-1]
            elif owner.startswith("group:"):
                owner_type = "group"
                owner = owner.replace("group:", "").split("/")[-1]

            return OwnershipSignal(
                source=self.source,
                owner=owner,
                confidence=self.default_confidence,
                owner_type=owner_type,
                metadata={
                    "namespace": attrs.get("namespace", "default"),
                    "lifecycle": attrs.get("lifecycle"),
                    "system": attrs.get("system"),
                },
            )

        except Exception as e:
            # One provider's failure must not stop resolution, but it is
            # reported: a silent None is what hid this provider [opensrm-tyid].
            logger.warning("backstage ownership lookup failed for %s: %r", service, e)
            return None

    async def health_check(self) -> OwnershipProviderHealth:
        """Check Backstage API connectivity."""
        try:
            provider = self._get_provider()
        except OwnershipProviderNotConfigured as e:
            return OwnershipProviderHealth(healthy=False, message=str(e))
        return await self._delegate_health_check(provider)
