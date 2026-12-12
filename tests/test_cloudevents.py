"""Tests for CloudEvents envelope helpers."""

import pytest

from nthlayer_common.changes import change_to_dict, normalize_service_ref, parse_change
from nthlayer_common.cloudevents import (
    _ce_type_for_assessment,
    _ce_type_for_verdict,
    parse_cloudevent,
    validate_cloudevent,
    wrap_assessment,
    wrap_change,
    wrap_verdict,
)
from nthlayer_common.verdicts import create as verdict_create
from nthlayer_common.verdicts import to_dict

# The spec's field table, literally; not derived from CHANGE_TYPES.
_SPEC_CHANGE_TYPES = ["deploy", "config", "flag", "infra", "other"]

def _verdict(**overrides):
    base = {
        "id": "vrd-test-001",
        "type": "action_request",
        "service": "payment-api",
        "created_at": "2026-04-23T00:00:00Z",
    }
    base.update(overrides)
    return base


def _assessment(**overrides):
    base = {
        "id": "asm-test-001",
        "kind": "slo_status",
        "service": "payment-api",
        "created_at": "2026-04-23T00:00:00Z",
    }
    base.update(overrides)
    return base


class TestTypeMapping:
    def test_known_verdict_type(self):
        assert _ce_type_for_verdict("action_request") == "io.nthlayer.verdict.action_request.v1"

    def test_all_verdict_types_produce_valid_pattern(self):
        """Every type in _VERDICT_TYPES maps to a known CloudEvents type."""
        from nthlayer_common.cloudevents import _VERDICT_TYPES

        for vtype in _VERDICT_TYPES:
            result = _ce_type_for_verdict(vtype)
            assert result.startswith("io.nthlayer.verdict.")
            assert result.endswith(".v1")
            assert "unknown" not in result

    def test_unknown_verdict_type_maps_to_unknown(self):
        assert _ce_type_for_verdict("bogus") == "io.nthlayer.verdict.unknown.v1"

    def test_known_assessment_kind(self):
        assert _ce_type_for_assessment("slo_status") == "io.nthlayer.assessment.slo_status.v1"

    def test_unknown_assessment_kind_maps_to_unknown(self):
        assert _ce_type_for_assessment("bogus") == "io.nthlayer.assessment.unknown.v1"

    def test_correlate_types_are_assessment_kinds(self):
        """correlation_snapshot, topology_drift, contract_divergence are assessments."""
        for kind in ("correlation_snapshot", "topology_drift", "contract_divergence"):
            result = _ce_type_for_assessment(kind)
            assert result == f"io.nthlayer.assessment.{kind}.v1"
            # Not verdict types
            vresult = _ce_type_for_verdict(kind)
            assert "unknown" in vresult

    def test_assessment_kinds_public_constant(self):
        from nthlayer_common.cloudevents import ASSESSMENT_KINDS

        assert "slo_status" in ASSESSMENT_KINDS
        assert "correlation_snapshot" in ASSESSMENT_KINDS
        assert "topology_drift" in ASSESSMENT_KINDS
        assert "contract_divergence" in ASSESSMENT_KINDS


class TestWrapVerdict:
    def test_required_ce_attributes_present(self):
        ce = wrap_verdict(_verdict())
        assert ce["specversion"] == "1.0"
        assert ce["type"] == "io.nthlayer.verdict.action_request.v1"
        assert ce["source"].startswith("urn:nthlayer:")
        assert ce["id"] == "vrd-test-001"
        assert ce["time"] == "2026-04-23T00:00:00Z"
        assert ce["datacontenttype"] == "application/json"

    def test_data_contains_original_verdict(self):
        v = _verdict()
        ce = wrap_verdict(v)
        assert ce["data"] == v

    def test_subject_set_from_service(self):
        ce = wrap_verdict(_verdict(service="fraud-detect"))
        assert ce["subject"] == "component:default/fraud-detect"

    def test_no_subject_when_no_service(self):
        v = _verdict()
        del v["service"]
        ce = wrap_verdict(v)
        assert "subject" not in ce

    def test_custom_component(self):
        ce = wrap_verdict(_verdict(), component="respond")
        assert "urn:nthlayer:respond:" in ce["source"]

    def test_custom_deployment_id(self):
        ce = wrap_verdict(_verdict(), deployment_id="eu-west-prod")
        assert ce["source"].endswith("eu-west-prod")

    def test_envelope_is_json_serializable(self):
        import json
        ce = wrap_verdict(_verdict())
        serialized = json.dumps(ce)
        assert isinstance(serialized, str)


class TestWrapAssessment:
    def test_required_ce_attributes_present(self):
        ce = wrap_assessment(_assessment())
        assert ce["specversion"] == "1.0"
        assert ce["type"] == "io.nthlayer.assessment.slo_status.v1"
        assert ce["id"] == "asm-test-001"
        assert ce["datacontenttype"] == "application/json"

    def test_data_contains_original_assessment(self):
        a = _assessment()
        ce = wrap_assessment(a)
        assert ce["data"] == a


class TestParseCloudEvent:
    def test_extracts_data(self):
        ce = wrap_verdict(_verdict())
        data = parse_cloudevent(ce)
        assert data["id"] == "vrd-test-001"
        assert data["type"] == "action_request"

    def test_roundtrip_verdict(self):
        v = _verdict()
        ce = wrap_verdict(v)
        data = parse_cloudevent(ce)
        assert data == v

    def test_roundtrip_assessment(self):
        a = _assessment()
        ce = wrap_assessment(a)
        data = parse_cloudevent(ce)
        assert data == a

    def test_missing_required_raises(self):
        with pytest.raises(ValueError, match="missing required attributes"):
            parse_cloudevent({"data": {}})

    def test_wrong_specversion_raises(self):
        ce = wrap_verdict(_verdict())
        ce["specversion"] = "0.3"
        with pytest.raises(ValueError, match="Unsupported"):
            parse_cloudevent(ce)

    def test_missing_data_returns_empty_dict(self):
        ce = {"specversion": "1.0", "type": "io.nthlayer.verdict.test.v1", "source": "urn:nthlayer:test:x", "id": "1"}
        data = parse_cloudevent(ce)
        assert data == {}


class TestValidateCloudEvent:
    def test_valid_returns_empty(self):
        ce = wrap_verdict(_verdict())
        issues = validate_cloudevent(ce)
        assert issues == []

    def test_missing_attributes(self):
        issues = validate_cloudevent({"data": {}})
        assert len(issues) >= 4  # specversion, type, source, id

    def test_bad_type_pattern(self):
        ce = wrap_verdict(_verdict())
        ce["type"] = "com.example.custom"
        issues = validate_cloudevent(ce)
        assert any("io.nthlayer" in i for i in issues)

    def test_bad_source_pattern(self):
        ce = wrap_verdict(_verdict())
        ce["source"] = "https://example.com"
        issues = validate_cloudevent(ce)
        assert any("urn:nthlayer" in i for i in issues)

    def test_bad_content_type(self):
        ce = wrap_verdict(_verdict())
        ce["datacontenttype"] = "text/xml"
        issues = validate_cloudevent(ce)
        assert any("datacontenttype" in i for i in issues)

    def test_non_dict_returns_issue(self):
        issues = validate_cloudevent("not a dict")
        assert len(issues) == 1
        assert "Expected dict" in issues[0]

    def test_none_returns_issue(self):
        issues = validate_cloudevent(None)
        assert len(issues) == 1


class TestEdgeCases:
    def test_verdict_missing_id_raises(self):
        v = {"type": "action_request", "service": "test"}
        with pytest.raises(ValueError, match="must have an 'id'"):
            wrap_verdict(v)

    def test_assessment_missing_id_raises(self):
        a = {"kind": "slo_status", "service": "test"}
        with pytest.raises(ValueError, match="must have an 'id'"):
            wrap_assessment(a)

    def test_parse_non_dict_raises(self):
        with pytest.raises(ValueError, match="Expected dict"):
            parse_cloudevent("not a dict")

    def test_parse_none_raises(self):
        with pytest.raises(ValueError, match="Expected dict"):
            parse_cloudevent(None)


# -----------------------------------------------------------------------------
# Integration with the real Verdict model (opensrm-saun.1.2)
# -----------------------------------------------------------------------------
#
# The fixtures above (_verdict, _assessment) are synthetic dicts. They
# happen to match the canonical wire shape, but a parser-spec divergence
# in to_dict(Verdict) can pass these tests yet still break production.
# These tests instead use the real Verdict model so the integration cannot
# silently drift.


class TestWrapRealVerdict:
    """wrap_verdict on real to_dict(Verdict) output.

    Locks the end-to-end contract: a Verdict constructed via the public
    create() factory, serialised by to_dict(), and wrapped by
    wrap_verdict() must produce a CloudEvents envelope with a known
    domain type — never falling through to .unknown.v1 due to a missing
    field-name rename.
    """

    def test_quality_breach_envelope_type_matches(self):
        v = verdict_create(
            subject={"type": "evaluation", "ref": "fraud-detect", "summary": "breach"},
            judgment={"action": "flag", "confidence": 0.9},
            producer={"system": "nthlayer-measure"},
        )
        v.verdict_type = "quality_breach"
        v.service = "fraud-detect"
        env = wrap_verdict(to_dict(v), component="measure")
        assert env["type"] == "io.nthlayer.verdict.quality_breach.v1"
        assert env["id"] == v.id
        # Envelope subject derives from the inner service.
        assert env["subject"] == "component:default/fraud-detect"

    @pytest.mark.parametrize("role", ["triage", "investigation", "communication", "remediation"])
    def test_respond_role_envelope_type_matches(self, role):
        # The opensrm-saun.1.2 taxonomy extension: respond agent roles
        # are valid verdict types, so the envelope picks them up cleanly
        # rather than falling through to .unknown.v1.
        v = verdict_create(
            subject={"type": role, "ref": "INC-1", "summary": "test"},
            judgment={"action": "flag", "confidence": 0.85},
            producer={"system": "nthlayer-respond"},
        )
        v.verdict_type = role
        env = wrap_verdict(to_dict(v), component="respond")
        assert env["type"] == f"io.nthlayer.verdict.{role}.v1"

    def test_envelope_carries_canonical_field_names(self):
        # to_dict produces "type" and "created_at" (HTTP-canonical), not
        # the dataclass-internal "verdict_type" and "timestamp". This test
        # is the regression guard for that rename.
        v = verdict_create(
            subject={"type": "evaluation", "ref": "x", "summary": "y"},
            judgment={"action": "approve", "confidence": 1.0},
            producer={"system": "test"},
        )
        v.verdict_type = "operator_note"
        d = to_dict(v)
        assert "type" in d and "created_at" in d
        assert "verdict_type" not in d and "timestamp" not in d


class TestEnvelopeRoundTrip:
    """End-to-end envelope wrap → unwrap → unmarshal contract."""

    def test_round_trip_preserves_inner_record(self):
        v = verdict_create(
            subject={"type": "remediation", "ref": "INC-1", "summary": "rollback"},
            judgment={"action": "flag", "confidence": 0.7},
            producer={"system": "nthlayer-respond"},
        )
        v.verdict_type = "remediation"
        v.service = "fraud-detect"
        original = to_dict(v)
        envelope = wrap_verdict(original, component="respond")
        unwrapped = parse_cloudevent(envelope)
        assert unwrapped == original

    def test_round_trip_assessment_preserves_inner_record(self):
        a = {
            "id": "asm-rt-001",
            "kind": "slo_status",
            "service": "fraud-detect",
            "created_at": "2026-04-23T00:00:00Z",
            "data": {"status": "HEALTHY", "value": 0.999},
        }
        envelope = wrap_assessment(a, component="observe")
        unwrapped = parse_cloudevent(envelope)
        assert unwrapped == a


def _change(**overrides):
    base = {
        "id": "chg-test-001",
        "service": "checkout",
        "change_type": "deploy",
        "occurred_at": "2026-12-10T10:00:00+00:00",
        "environment": "production",
    }
    base.update(overrides)
    return base


class TestWrapChange:
    """Deploy and config changes (opensrm-l6qh.1): io.nthlayer.change.<change_type>.v1."""

    def test_wrap_change_type_and_subject(self):
        ce = wrap_change(_change(), component="ci", deployment_id="dep-1")
        assert ce["specversion"] == "1.0"
        assert ce["type"] == "io.nthlayer.change.deploy.v1"
        assert ce["subject"] == "component:default/checkout"
        assert ce["time"] == "2026-12-10T10:00:00+00:00"
        assert ce["id"] == "chg-test-001"
        assert ce["source"] == "urn:nthlayer:ci:dep-1"
        assert ce["datacontenttype"] == "application/json"
        assert ce["data"] == _change()

    @pytest.mark.parametrize("change_type", _SPEC_CHANGE_TYPES)
    def test_wrap_change_every_type(self, change_type):
        ce = wrap_change(_change(change_type=change_type))
        assert ce["type"] == f"io.nthlayer.change.{change_type}.v1"

    @pytest.mark.parametrize("service", ["checkout", "component:default/checkout", "component:payments/checkout"])
    def test_wrap_change_subject_never_double_prefixed(self, service):
        # spec "Name normalization": a ref-form service is matched by
        # stripping on both sides, so the subject must reduce to the bare name
        ce = wrap_change(_change(service=service))
        assert ce["subject"] == "component:default/checkout"
        assert normalize_service_ref(ce["subject"]) == "checkout"

    def test_wrap_change_refuses_a_short_component_ref(self):
        # opensrm-pmmz: a short ref has no bare name to put in the subject.
        from nthlayer_common.changes import ServiceRefError

        with pytest.raises(ServiceRefError):
            wrap_change(_change(service="component:checkout"))

    @pytest.mark.parametrize("missing", ["absent", None, ""])
    def test_wrap_change_without_a_service_has_no_subject(self, missing):
        # The ref check runs only on a service that is there: a change
        # with none still wraps, with no subject (opensrm-pmmz).
        change = _change()
        if missing == "absent":
            del change["service"]
        else:
            change["service"] = missing
        assert "subject" not in wrap_change(change)

    def test_wrap_change_unknown_type(self):
        assert wrap_change(_change(change_type="rollout"))["type"] == "io.nthlayer.change.unknown.v1"

    def test_wrap_change_missing_id_raises(self):
        c = _change()
        del c["id"]
        with pytest.raises(ValueError):
            wrap_change(c)

    def test_wrap_change_missing_occurred_at_raises(self):
        # time is when the change took effect; "now" would mis-rank it
        c = _change()
        del c["occurred_at"]
        with pytest.raises(ValueError):
            wrap_change(c)

    def test_wrap_change_round_trips_through_parse(self):
        change = parse_change(_change(occurred_at="2026-12-10T11:00:00+01:00", summary="v2"))
        envelope = wrap_change(change_to_dict(change))
        assert validate_cloudevent(envelope) == []
        assert parse_change(parse_cloudevent(envelope)) == change
