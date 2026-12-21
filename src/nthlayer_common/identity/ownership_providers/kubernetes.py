"""
Kubernetes ownership provider.

Extracts ownership from Kubernetes resource labels and annotations.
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

# Attributes to read an owner from, in priority order. The dependency
# provider has already searched the Service's labels and annotations under
# its own prefixes (bare and app.kubernetes.io/ in both consumers, plus
# nthlayer_generate.io/ in nthlayer-generate and nthlayer.io/ in
# nthlayer-workers) and returns each key flat
# (KubernetesDepProvider.get_service_attributes) [opensrm-tyid].
OWNER_ATTRIBUTES = ("owner", "team")


logger = logging.getLogger(__name__)


@dataclass
class KubernetesOwnershipProvider(BaseOwnershipProvider):
    """
    Ownership provider that queries Kubernetes resources.

    Reads the owner or team attribute the injected Kubernetes dependency
    provider resolves from a Service's labels and annotations.

    Attributes:
        namespace: Kubernetes namespace to search (None = all)
        dep_provider: The Kubernetes dependency provider get_owner reads,
            built by the caller (required to resolve). namespace describes
            it; this class does not read it, the dependency provider does.
    """

    namespace: str | None = None

    # What get_owner reads: an object with async get_service_attributes() and
    # health_check(), such as nthlayer-generate's or nthlayer-workers'
    # KubernetesDepProvider. Those live in the consumers, which nthlayer-common cannot
    # import, so the caller passes one in [opensrm-tyid].
    dep_provider: Any = field(default=None, repr=False)

    @property
    def name(self) -> str:
        return "kubernetes"

    @property
    def source(self) -> OwnershipSource:
        return OwnershipSource.KUBERNETES

    @property
    def default_confidence(self) -> float:
        return 0.75

    def _get_provider(self) -> Any:
        """The injected dependency provider; refuses when there is none."""
        if self.dep_provider is None:
            raise OwnershipProviderNotConfigured(
                "KubernetesOwnershipProvider has no dep_provider: pass the KubernetesDepProvider "
                "to query as dep_provider="
            )
        return self.dep_provider

    async def get_owner(self, service: str) -> OwnershipSignal | None:
        """Get ownership from the Service's owner or team attribute."""
        # Outside the try on purpose: a missing dep_provider is a wiring
        # mistake, so it reaches the resolver's log as a typed error
        # rather than reading as "no owner found" [opensrm-tyid].
        provider = self._get_provider()

        try:
            # Flat attributes, already resolved from labels and annotations
            attrs = await provider.get_service_attributes(service)

            if not attrs:
                return None

            for key in OWNER_ATTRIBUTES:
                owner = attrs.get(key)
                if owner:
                    return OwnershipSignal(
                        source=self.source,
                        owner=owner,
                        confidence=self.default_confidence,
                        owner_type="team",
                        metadata={
                            "attribute": f"{key}={owner}",
                            "namespace": attrs.get("namespace", "default"),
                        },
                    )

            return None

        except Exception as e:
            # One provider's failure must not stop resolution, but it is
            # reported: a silent None is what hid this provider [opensrm-tyid].
            logger.warning("kubernetes ownership lookup failed for %s: %r", service, e)
            return None

    async def health_check(self) -> OwnershipProviderHealth:
        """Check Kubernetes API connectivity."""
        try:
            provider = self._get_provider()
        except OwnershipProviderNotConfigured as e:
            return OwnershipProviderHealth(healthy=False, message=str(e))
        return await self._delegate_health_check(provider)
