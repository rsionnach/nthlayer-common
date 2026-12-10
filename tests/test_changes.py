"""Deploy and config change records (opensrm-l6qh.1).

Fixtures follow the field table in
nthlayer/docs/superpowers/specs/2026-12-09-change-ingestion-design.md
("Change record"), not the implementation.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from nthlayer_common.changes import (
    CHANGE_TYPES,
    DETAILS_MAX_BYTES,
    SUMMARY_MAX_CHARS,
    ChangeEvent,
    ChangeValidationError,
    change_to_dict,
    normalize_service_ref,
    parse_change,
)

# The spec's field table, literally; not derived from CHANGE_TYPES.
_SPEC_CHANGE_TYPES = ["deploy", "config", "flag", "infra", "other"]

def _minimal(**overrides) -> dict:
    record = {
        "id": "chg-1",
        "service": "checkout",
        "change_type": "deploy",
        "occurred_at": "2026-12-10T10:00:00Z",
    }
    record.update(overrides)
    return record


def _details_of_bytes(n: int) -> dict:
    """A details object whose compact JSON is exactly n bytes."""
    overhead = len(json.dumps({"k": ""}, separators=(",", ":")).encode())
    details = {"k": "x" * (n - overhead)}
    assert len(json.dumps(details, separators=(",", ":")).encode()) == n
    return details


def test_spec_constants():
    assert frozenset(_SPEC_CHANGE_TYPES) == CHANGE_TYPES
    assert SUMMARY_MAX_CHARS == 500
    assert DETAILS_MAX_BYTES == 16384


def test_parse_minimal_change():
    change = parse_change(_minimal())
    assert change.id == "chg-1"
    assert change.service == "checkout"
    assert change.change_type == "deploy"
    assert change.environment == "production"
    assert change.occurred_at == datetime(2026, 12, 10, 10, 0, tzinfo=UTC)
    assert change.occurred_at.utcoffset().total_seconds() == 0
    assert change.summary is None
    assert change.source is None
    assert change.details is None
    assert change.received_at is None


def test_parse_full_change():
    change = parse_change(_minimal(
        environment="staging",
        summary="checkout v2.14.0",
        source="github-actions",
        details={"version": "v2.14.0", "commit": "abc123"},
    ))
    assert change.environment == "staging"
    assert change.summary == "checkout v2.14.0"
    assert change.source == "github-actions"
    assert change.details == {"version": "v2.14.0", "commit": "abc123"}


@pytest.mark.parametrize("change_type", _SPEC_CHANGE_TYPES)
def test_every_change_type_accepted(change_type):
    assert parse_change(_minimal(change_type=change_type)).change_type == change_type


def test_parse_normalizes_offset_to_utc():
    change = parse_change(_minimal(occurred_at="2026-12-10T10:00:00+01:00"))
    assert change.occurred_at == datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
    assert change.occurred_at.tzinfo is UTC


@pytest.mark.parametrize("field", ["id", "service", "change_type", "occurred_at"])
def test_missing_required_field_names_it(field):
    record = _minimal()
    del record[field]
    with pytest.raises(ChangeValidationError) as exc:
        parse_change(record)
    assert exc.value.field == field


@pytest.mark.parametrize("field", ["id", "service", "change_type", "occurred_at"])
@pytest.mark.parametrize("value", [None, "", " ", "\n\t", 7])
def test_required_field_must_be_nonempty_string(field, value):
    with pytest.raises(ChangeValidationError) as exc:
        parse_change(_minimal(**{field: value}))
    assert exc.value.field == field


def test_validation_error_is_a_value_error():
    with pytest.raises(ValueError):
        parse_change(_minimal(change_type="rollout"))


def test_unknown_change_type_rejected():
    with pytest.raises(ChangeValidationError) as exc:
        parse_change(_minimal(change_type="rollout"))
    assert exc.value.field == "change_type"


def test_naive_timestamp_rejected():
    with pytest.raises(ChangeValidationError) as exc:
        parse_change(_minimal(occurred_at="2026-12-10T10:00:00"))
    assert exc.value.field == "occurred_at"


@pytest.mark.parametrize("value", ["yesterday", "2026-13-01T00:00:00Z", "2026-12-10"])
def test_unparseable_timestamp_rejected(value):
    with pytest.raises(ChangeValidationError) as exc:
        parse_change(_minimal(occurred_at=value))
    assert exc.value.field == "occurred_at"


def test_timestamp_with_no_utc_equivalent_rejected():
    with pytest.raises(ChangeValidationError) as exc:
        parse_change(_minimal(occurred_at="0001-01-01T00:00:00+01:00"))
    assert exc.value.field == "occurred_at"


def test_summary_over_500_rejected():
    with pytest.raises(ChangeValidationError) as exc:
        parse_change(_minimal(summary="s" * 501))
    assert exc.value.field == "summary"


def test_summary_of_500_accepted():
    assert parse_change(_minimal(summary="s" * 500)).summary == "s" * 500


def test_details_over_16kb_rejected():
    with pytest.raises(ChangeValidationError) as exc:
        parse_change(_minimal(details=_details_of_bytes(16385)))
    assert exc.value.field == "details"


def test_details_of_16kb_accepted():
    details = _details_of_bytes(16384)
    assert parse_change(_minimal(details=details)).details == details


def test_details_size_counts_bytes_not_characters():
    # "é" is one character but two UTF-8 bytes; json.dumps escapes it by
    # default, so measure what the plan names: the encoded compact JSON.
    details = {"k": "é" * 3000}
    size = len(json.dumps(details, separators=(",", ":")).encode())
    assert size > DETAILS_MAX_BYTES
    with pytest.raises(ChangeValidationError) as exc:
        parse_change(_minimal(details=details))
    assert exc.value.field == "details"


@pytest.mark.parametrize("details", [["a"], "text", 3])
def test_details_must_be_an_object(details):
    with pytest.raises(ChangeValidationError) as exc:
        parse_change(_minimal(details=details))
    assert exc.value.field == "details"


def test_details_must_be_json():
    with pytest.raises(ChangeValidationError) as exc:
        parse_change(_minimal(details={"ratio": float("nan")}))
    assert exc.value.field == "details"


def test_details_too_deep_to_serialize_rejected():
    details: dict = {}
    node = details
    for _ in range(100_000):
        node["k"] = {}
        node = node["k"]
    with pytest.raises(ChangeValidationError) as exc:
        parse_change(_minimal(details=details))
    assert exc.value.field == "details"


@pytest.mark.parametrize("field", ["environment", "summary", "source"])
def test_optional_string_fields_must_be_strings(field):
    with pytest.raises(ChangeValidationError) as exc:
        parse_change(_minimal(**{field: 5}))
    assert exc.value.field == field


def test_empty_environment_rejected():
    with pytest.raises(ChangeValidationError) as exc:
        parse_change(_minimal(environment=""))
    assert exc.value.field == "environment"


def test_null_environment_takes_default():
    assert parse_change(_minimal(environment=None)).environment == "production"


def test_required_fields_checked_before_type():
    record = _minimal(change_type="rollout")
    del record["occurred_at"]
    with pytest.raises(ChangeValidationError) as exc:
        parse_change(record)
    assert exc.value.field == "occurred_at"


def test_non_dict_record_rejected():
    with pytest.raises(ChangeValidationError):
        parse_change(["not", "a", "record"])  # type: ignore[arg-type]


def test_sender_received_at_ignored():
    change = parse_change(_minimal(received_at="2026-12-10T11:00:00Z"))
    assert change.received_at is None


def test_round_trip():
    change = parse_change(_minimal(
        occurred_at="2026-12-10T10:00:00+01:00",
        summary="checkout v2.14.0",
        source="github-actions",
        details={"version": "v2.14.0"},
    ))
    assert parse_change(change_to_dict(change)) == change


def test_change_to_dict_writes_utc_offset():
    record = change_to_dict(parse_change(_minimal(occurred_at="2026-12-10T10:00:00+01:00")))
    assert record["occurred_at"] == "2026-12-10T09:00:00+00:00"
    assert record["environment"] == "production"


def test_change_to_dict_omits_unset_optional_fields():
    record = change_to_dict(parse_change(_minimal()))
    assert set(record) == {"id", "service", "change_type", "occurred_at", "environment"}


def test_change_to_dict_writes_received_at_when_set():
    change = ChangeEvent(
        id="chg-1",
        service="checkout",
        change_type="deploy",
        occurred_at=datetime(2026, 12, 10, 9, 0, tzinfo=UTC),
        received_at=datetime(2026, 12, 10, 9, 0, 5, tzinfo=UTC),
    )
    assert change_to_dict(change)["received_at"] == "2026-12-10T09:00:05+00:00"


@pytest.mark.parametrize(("name", "expected"), [
    ("component:default/checkout", "checkout"),
    ("component:payments/ledger", "ledger"),
    ("checkout", "checkout"),
    ("component:checkout", "component:checkout"),
])
def test_normalize_service_ref(name, expected):
    assert normalize_service_ref(name) == expected
