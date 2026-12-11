"""Human override ingestion — canonical event schema, privacy, and verdict binding.

Models the override event (emitted as OpenSRM A1's
``nthlayer.reversal``) and binds incoming overrides
to the verdict store. nthlayer-measure consumes overrides via OTel;
this module is what the consumer calls when an event arrives.

Canonical import: ``from nthlayer_common.overrides import OverrideEvent``.
"""

from nthlayer_common.overrides.ingestion import (
    OPEN_FOR_OVERRIDE,
    apply_override_to_verdict,
    build_override,
)
from nthlayer_common.overrides.models import (
    REVERSAL_EVENT_NAME,
    OverrideEvent,
    OverridePrivacyConfig,
    hash_reviewer,
    map_webhook_to_override,
)

__all__ = [
    "OPEN_FOR_OVERRIDE",
    "REVERSAL_EVENT_NAME",
    "OverrideEvent",
    "OverridePrivacyConfig",
    "apply_override_to_verdict",
    "build_override",
    "hash_reviewer",
    "map_webhook_to_override",
]
