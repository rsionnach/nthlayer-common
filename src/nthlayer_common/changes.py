"""Deploy and config change records (opensrm-l6qh.1).

A change is something that happened to a running system: a deploy, a config
push, a flag flip. Any tool posts one to core; correlate attaches the changes
shortly before a breach to its snapshot. Changes are observations, never
triggers: one on its own opens no session window and no case.

These are not OpenSRM §10 change events, which describe changes to manifests.
Docs say "deploy and config changes" to keep the two apart.

Spec: nthlayer/docs/superpowers/specs/2026-12-09-change-ingestion-design.md
("Change record"). Core validates every posted change through
``parse_change``, and senders and workers can use it too, so none of them
can disagree on what a valid change is. ``CoreAPIClient.submit_change``
sends what it is given; core is the gate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

CHANGE_TYPES: frozenset[str] = frozenset({"deploy", "config", "flag", "infra", "other"})
SUMMARY_MAX_CHARS = 500
DETAILS_MAX_BYTES = 16384
DEFAULT_ENVIRONMENT = "production"

_REQUIRED_FIELDS = ("id", "service", "change_type", "occurred_at")
_COMPONENT_PREFIX = "component:"


class ServiceRefError(ValueError):
    """A ``component:`` service ref that is not ``component:<namespace>/<name>``.

    OpenSRM names a service by a Backstage entity ref (spec/v2/AUTHORING.md
    §6.5), and a short ``component:checkout`` is refused rather than guessed
    at (opensrm-pmmz).
    """


class ChangeValidationError(ValueError):
    """A change record failed validation. ``field`` names the failing field."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(f"{field}: {message}")
        self.field = field


@dataclass(frozen=True)
class ChangeEvent:
    """A validated change; ``change_type`` is one of ``CHANGE_TYPES``.

    ``occurred_at`` is when the change took effect, always timezone-aware UTC.
    ``received_at`` is set by core on storage and never taken from a sender.
    """

    id: str
    service: str
    change_type: str
    occurred_at: datetime
    environment: str = DEFAULT_ENVIRONMENT
    summary: str | None = None
    source: str | None = None
    details: dict[str, Any] | None = None
    received_at: datetime | None = None


def _details_size(details: dict[str, Any]) -> int:
    """Bytes of the compact JSON, the measure DETAILS_MAX_BYTES caps."""
    return len(json.dumps(details, separators=(",", ":"), allow_nan=False).encode())


def _parse_occurred_at(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ChangeValidationError("occurred_at", "not an ISO 8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ChangeValidationError("occurred_at", "timezone required")
    try:
        return parsed.astimezone(UTC)
    except OverflowError as exc:
        # e.g. 0001-01-01T00:00:00+01:00, which has no UTC equivalent
        raise ChangeValidationError("occurred_at", "out of range in UTC") from exc


def _optional_str(record: dict[str, Any], field: str) -> str | None:
    value = record.get(field)
    if value is not None and not isinstance(value, str):
        raise ChangeValidationError(field, "must be a string")
    return value


def parse_change(record: dict[str, Any]) -> ChangeEvent:
    """Validate a change record and return a ``ChangeEvent``.

    Checks run in a fixed order (required fields, then the service ref, type,
    timestamp, environment, summary, source, details) so the field an error
    names is deterministic. A ``received_at`` in the input is ignored: only
    core sets it.

    Raises:
        ChangeValidationError: naming the first field that fails.
    """
    if not isinstance(record, dict):
        raise ChangeValidationError("record", "must be an object")

    for field in _REQUIRED_FIELDS:
        value = record.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ChangeValidationError(field, "required, a non-blank string")

    try:
        validate_service_ref(record["service"])
    except ServiceRefError as exc:
        raise ChangeValidationError("service", str(exc)) from exc

    change_type = record["change_type"]
    if change_type not in CHANGE_TYPES:
        raise ChangeValidationError(
            "change_type", f"must be one of {', '.join(sorted(CHANGE_TYPES))}"
        )

    occurred_at = _parse_occurred_at(record["occurred_at"])

    environment = _optional_str(record, "environment")
    if environment == "":
        raise ChangeValidationError("environment", "must not be empty")

    summary = _optional_str(record, "summary")
    if summary is not None and len(summary) > SUMMARY_MAX_CHARS:
        raise ChangeValidationError("summary", f"longer than {SUMMARY_MAX_CHARS} characters")

    source = _optional_str(record, "source")

    details = record.get("details")
    if details is not None:
        if not isinstance(details, dict):
            raise ChangeValidationError("details", "must be an object")
        try:
            size = _details_size(details)
        except (TypeError, ValueError, RecursionError) as exc:
            raise ChangeValidationError("details", "not serializable as JSON") from exc
        if size > DETAILS_MAX_BYTES:
            raise ChangeValidationError("details", f"larger than {DETAILS_MAX_BYTES} bytes")

    return ChangeEvent(
        id=record["id"],
        service=record["service"],
        change_type=change_type,
        occurred_at=occurred_at,
        environment=environment or DEFAULT_ENVIRONMENT,
        summary=summary,
        source=source,
        details=details,
    )


def change_to_dict(change: ChangeEvent) -> dict[str, Any]:
    """Serialize a change. Timestamps are UTC ISO strings with ``+00:00``.

    Optional fields that are unset are left out; ``environment`` is always
    written. ``received_at`` is written when set (core's stored record) and
    is ignored again by ``parse_change``.
    """
    record: dict[str, Any] = {
        "id": change.id,
        "service": change.service,
        "change_type": change.change_type,
        "occurred_at": change.occurred_at.astimezone(UTC).isoformat(),
        "environment": change.environment,
    }
    for field in ("summary", "source", "details"):
        value = getattr(change, field)
        if value is not None:
            record[field] = value
    if change.received_at is not None:
        record["received_at"] = change.received_at.astimezone(UTC).isoformat()
    return record


def validate_service_ref(name: str) -> None:
    """Refuse a ``component:`` ref that is not ``component:<namespace>/<name>``.

    For ingest (``parse_change``, ``wrap_change``); read paths use
    ``normalize_service_ref``, which never raises. A name that does not start
    with ``component:`` (after leading whitespace, in any case) is a bare
    name and is not checked here.

    Raises:
        ServiceRefError: the name starts with ``component:`` but is not
            exactly ``component:<namespace>/<name>``, lowercase kind, with
            both parts non-blank: ``component:checkout`` (no namespace),
            ``component:/checkout``, ``component:default/``,
            ``component:default/ ``, ``component:a/b/c``,
            ``Component:default/checkout`` or `` component:default/checkout``.
            AUTHORING §6.5 has one ref form, and a short one is refused, not
            read as a guess (opensrm-pmmz).
    """
    if not name.lstrip().lower().startswith(_COMPONENT_PREFIX):
        return
    expected = "component:<namespace>/<name> (e.g. component:default/checkout)"
    if not name.startswith(_COMPONENT_PREFIX):
        raise ServiceRefError(
            f"{name!r} is not a service ref of the form {expected}: the kind "
            "must be lowercase component: with no leading whitespace"
        )
    parts = name[len(_COMPONENT_PREFIX):].split("/")
    if len(parts) != 2 or not all(part and part.strip() == part for part in parts):
        raise ServiceRefError(f"{name!r} is not a service ref of the form {expected}")


def normalize_service_ref(name: str) -> str:
    """Strip a leading ``component:<namespace>/``; other names are unchanged.

    CloudEvents subjects and Backstage refs name a service as
    ``component:default/checkout``; manifests and changes name it
    ``checkout``. Total, for read paths, as stored rows from before the
    ingest refusal must not raise (opensrm-pmmz): a short ref
    (``component:checkout``) is returned unchanged and so matches no service.
    Other refs ``validate_service_ref`` refuses may still be stripped
    (``component:/checkout`` gives ``checkout``).
    """
    if name.startswith(_COMPONENT_PREFIX):
        _, sep, rest = name[len(_COMPONENT_PREFIX):].partition("/")
        if sep and rest:
            return rest
    return name
