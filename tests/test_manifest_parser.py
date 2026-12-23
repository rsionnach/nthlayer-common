"""Tests for manifest parsers (v1, v2, OpenSLO, loader)."""

import warnings
from pathlib import Path

import pytest
import yaml

from nthlayer_common.manifest import (
    Dependency,
    ManifestLoadError,
    OpenSRMParseError,
    OpenSRMV2ParseError,
    ReliabilityManifest,
    extract_declared_dependencies,
    load_manifest,
)
from nthlayer_common.manifest.models import SourceFormat
from nthlayer_common.manifest.openslo.parser import OpenSLOParseError as OpenSLOError
from nthlayer_common.manifest.openslo.parser import parse_openslo_slos
from nthlayer_common.manifest.parser.v1 import parse_srm_v1
from nthlayer_common.manifest.parser.v2 import parse_opensrm_v2
from nthlayer_common.manifest.target_validation import TargetConventionWarning

# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def v1_manifest_data():
    return {
        "apiVersion": "srm/v1",
        "kind": "ServiceReliabilityManifest",
        "metadata": {
            "name": "payment-api",
            "team": "payments",
            "tier": "critical",
        },
        "spec": {
            "type": "api",
            "slos": {
                "availability": {
                    "target": 99.99,
                    "window": "30d",
                    "indicator": {
                        "type": "availability",
                        "query": 'sum(rate(http_requests_total{status=~"2.."}[5m])) / sum(rate(http_requests_total[5m]))',
                    },
                },
            },
            "dependencies": [
                {"name": "fraud-detect", "type": "ai-gate", "critical": True},
            ],
        },
    }


@pytest.fixture
def v1_ai_gate_data():
    return {
        "apiVersion": "srm/v1",
        "kind": "ServiceReliabilityManifest",
        "metadata": {
            "name": "fraud-detect",
            "team": "payments-ml",
            "tier": "critical",
        },
        "spec": {
            "type": "ai-gate",
            "slos": {
                # 98.5, not 0.015. v1 targets are 0-100 percentages (hard
                # rule 1); 0.015 was a RATIO, a shape derived from what the
                # parser accepts rather than what the spec requires, and v1
                # parses it verbatim so it would trip TargetConventionWarning
                # on any load_manifest path. No assertion here reads the
                # target, which is why it survived [opensrm-ocvu].
                "reversal_rate": {"target": 98.5, "window": "2m"},
                "availability": {"target": 99.9, "window": "30d"},
            },
        },
    }


@pytest.fixture
def v2_manifest_data():
    return {
        "apiVersion": "opensrm.nthlayer.io/v2",
        "kind": "ServiceManifest",
        "metadata": {
            "name": "payment-service",
            "namespace": "payments",
            "labels": {"tier": "critical", "type": "api"},
        },
        "spec": {
            "owner": {"group": "group:default/sre-payments"},
            "service": {"name": "payment-service", "type": "api", "description": "Payments"},
            "slo": [
                {
                    "apiVersion": "openslo/v1",
                    "kind": "SLO",
                    "metadata": {"name": "payment-availability"},
                    "spec": {
                        "indicator": {
                            "metadata": {"name": "availability"},
                            "spec": {
                                "ratioMetric": {
                                    "total": {"metricSource": {"type": "Prometheus", "spec": {"query": "rate(http_requests_total[5m])"}}},
                                    "good": {"metricSource": {"type": "Prometheus", "spec": {"query": 'rate(http_requests_total{status=~"2.."}[5m])'}}},
                                }
                            },
                        },
                        "objectives": [{"target": 0.9999}],
                    },
                }
            ],
            "contracts": [
                {
                    "name": "payment-api",
                    "promise": {"availability": 0.999},
                }
            ],
            "dependencies": [
                {
                    "service": "component:default/fraud-detect",
                    "expected_availability": 0.995,
                    "expected_latency_p99": "100ms",
                    "fallback": {
                        "type": "graceful_degradation",
                        "description": "Proceed with reduced fraud confidence",
                    },
                }
            ],
        },
    }


@pytest.fixture
def v2_ai_gate_data():
    return {
        "apiVersion": "opensrm.nthlayer.io/v2",
        "kind": "ServiceManifest",
        "metadata": {
            "name": "fraud-detect",
            "labels": {"tier": "critical"},
        },
        "spec": {
            "owner": {"group": "group:default/payments-ml"},
            "service": {"name": "fraud-detect", "type": "ai-gate"},
            "judgment_slo": [
                {
                    "judgment_type": "reversal_rate",
                    "measurement": {"window": "7d", "source": "lineage"},
                    "target": {"maximum_reversal_rate": 0.05},
                    "breach_actions": [
                        {"notify": "group:default/sre-payments"},
                        {"create_case": {"priority": "P2"}},
                        {"reduce_autonomy": {"agent": "fraud-agent", "new_autonomy_level": "advisor"}},
                    ],
                }
            ],
        },
    }


# =============================================================================
# V1 Parser
# =============================================================================


class TestV1Parser:
    def test_parse_basic(self, v1_manifest_data):
        m = parse_srm_v1(v1_manifest_data)
        assert m.name == "payment-api"
        assert m.team == "payments"
        assert m.tier == "critical"
        assert m.type == "api"
        assert m.source_format == SourceFormat.SRM_V1

    def test_slo_type_inferred(self, v1_manifest_data):
        m = parse_srm_v1(v1_manifest_data)
        assert m.slos[0].slo_type == "availability"

    def test_judgment_slo_detection(self, v1_ai_gate_data):
        m = parse_srm_v1(v1_ai_gate_data)
        judgment = m.get_judgment_slos()
        assert len(judgment) == 1
        assert judgment[0].judgment_type == "reversal_rate"
        assert judgment[0].measurement is not None
        assert judgment[0].measurement.source == "lineage"
        assert judgment[0].statistical_requirements is not None
        assert judgment[0].statistical_requirements.confidence_interval_pct == 95.0

    def test_dependencies_parsed(self, v1_manifest_data):
        m = parse_srm_v1(v1_manifest_data)
        assert len(m.dependencies) == 1
        assert m.dependencies[0].name == "fraud-detect"
        assert m.dependencies[0].critical is True

    def test_contract_conversion(self):
        data = {
            "apiVersion": "srm/v1",
            "kind": "ServiceReliabilityManifest",
            "metadata": {"name": "svc", "team": "t", "tier": "critical"},
            "spec": {
                "type": "api",
                "slos": {"availability": {"target": 99.9}},
                "contract": {
                    "availability": 0.999,
                    "latency": {"p99": "500ms"},
                    "judgment": {"reversal_rate": 0.05},
                },
            },
        }
        m = parse_srm_v1(data)
        assert len(m.contracts) == 1
        assert m.contracts[0].name == "svc-api"
        assert m.contracts[0].promise.availability == 0.999
        assert m.contracts[0].promise.latency_p99 == "500ms"
        assert len(m.contracts[0].promise.judgment) == 1
        # reversal_rate declares maximum_reversal_rate, a CEILING, so the
        # threshold is complemented into SLI-floor space and compared upward
        # [opensrm-ocvu]. This assertion previously read direction == "below"
        # and did not check the threshold at all, which is why it stayed green
        # while v1 emitted a raw 0.05 against 0-100 targets and reported every
        # judgment SLO as looser than its contract.
        assert m.contracts[0].promise.judgment[0].threshold == 95.0
        assert m.contracts[0].promise.judgment[0].direction == "above"

    def test_missing_name_raises(self):
        data = {
            "apiVersion": "srm/v1",
            "kind": "ServiceReliabilityManifest",
            "metadata": {"team": "t", "tier": "critical"},
            "spec": {"type": "api"},
        }
        with pytest.raises(OpenSRMParseError, match="metadata.name"):
            parse_srm_v1(data)

    def test_slo_type_inference_fails_loudly(self):
        data = {
            "apiVersion": "srm/v1",
            "kind": "ServiceReliabilityManifest",
            "metadata": {"name": "svc", "team": "t", "tier": "critical"},
            "spec": {
                "type": "api",
                "slos": {"mysterious_metric": {"target": 42.0}},
            },
        }
        with pytest.raises(OpenSRMParseError, match="Cannot infer slo_type"):
            parse_srm_v1(data)


# =============================================================================
# V2 Parser
# =============================================================================


class TestV2Parser:
    def test_parse_basic(self, v2_manifest_data):
        m = parse_opensrm_v2(v2_manifest_data)
        assert m.name == "payment-service"
        assert m.namespace == "payments"
        assert m.team == "sre-payments"
        assert m.tier == "critical"
        assert m.type == "api"
        assert m.source_format == SourceFormat.OPENSRM_V2

    def test_ownership_backstage_refs(self, v2_manifest_data):
        m = parse_opensrm_v2(v2_manifest_data)
        assert m.ownership.group_ref == "group:default/sre-payments"

    def test_openslo_translation(self, v2_manifest_data):
        m = parse_opensrm_v2(v2_manifest_data)
        assert len(m.slos) == 1
        slo = m.slos[0]
        assert slo.name == "payment-availability"
        assert slo.slo_type == "availability"
        # 0.9999 declared as an OpenSLO ratio -> 99.99 canonical (opensrm-ocvu)
        assert slo.target == pytest.approx(99.99)
        assert slo.total_query is not None
        assert slo.good_query is not None

    def test_judgment_slo_parsing(self, v2_ai_gate_data):
        m = parse_opensrm_v2(v2_ai_gate_data)
        judgment = m.get_judgment_slos()
        assert len(judgment) == 1
        j = judgment[0]
        assert j.judgment_type == "reversal_rate"
        # reversal_rate is a MAXIMUM: "at most 5% reversed" is an SLI floor of
        # 95% not-reversed (opensrm-ocvu)
        assert j.target == pytest.approx(95.0)
        assert j.measurement.source == "lineage"
        assert j.measurement.window == "7d"
        assert len(j.breach_actions) == 3
        assert j.breach_actions[0].action_type == "notify"
        assert j.breach_actions[1].action_type == "create_case"
        assert j.breach_actions[2].action_type == "reduce_autonomy"

    def test_service_type_inferred_from_judgment_slo(self, v2_ai_gate_data):
        m = parse_opensrm_v2(v2_ai_gate_data)
        assert m.type == "ai-gate"

    def test_contracts_parsed(self, v2_manifest_data):
        m = parse_opensrm_v2(v2_manifest_data)
        assert len(m.contracts) == 1
        assert m.contracts[0].name == "payment-api"
        assert m.contracts[0].promise.availability == 0.999

    def test_dependencies_with_fallback(self, v2_manifest_data):
        m = parse_opensrm_v2(v2_manifest_data)
        assert len(m.dependencies) == 1
        d = m.dependencies[0]
        assert d.name == "fraud-detect"
        assert d.service_ref == "component:default/fraud-detect"
        assert d.slo.availability == 0.995
        assert d.slo.latency_p99 == "100ms"
        assert d.fallback.kind == "graceful_degradation"
        # v2 has no criticality, so nothing marks a v2 dependency critical.
        assert d.critical is False
        assert d.criticality is None

    # opensrm/spec/v2/AUTHORING.md 4.7: "There is no `critical:` flag in v2
    # ... Express criticality through `fallback` instead." The schema's
    # Dependency defines no criticality key. Every value, the four the v1
    # enum knew included, is refused (opensrm-ely6, Rob 2026-12-21).
    @pytest.mark.parametrize("value", ["critical", "high", "medium", "low", "bogus", None, True])
    def test_dependency_criticality_key_is_refused(self, v2_manifest_data, value):
        v2_manifest_data["spec"]["dependencies"][0]["criticality"] = value
        with pytest.raises(OpenSRMV2ParseError, match="no 'criticality' key.*fallback"):
            parse_opensrm_v2(v2_manifest_data)

    # opensrm/spec/v2/AUTHORING.md 7.5: "`type: database` is carried by the
    # entity ref kind"; the schema's Dependency defines no type key. Any value
    # written is refused, as criticality is (opensrm-fyo4.3; warned on in
    # 6.5.0 under opensrm-fyo4.1). The values include v1's four, the parser's
    # own default and two nothing ever accepted.
    @pytest.mark.parametrize("value", ["database", "cache", "queue", "external", "api", "bogus", None])
    def test_dependency_type_key_is_refused(self, v2_manifest_data, value):
        v2_manifest_data["spec"]["dependencies"][0]["type"] = value
        with pytest.raises(OpenSRMV2ParseError, match="'fraud-detect'.*no 'type' key"):
            parse_opensrm_v2(v2_manifest_data)

    def test_a_later_typed_dependency_is_refused_by_name(self, v2_manifest_data):
        deps = v2_manifest_data["spec"]["dependencies"]
        deps.append({"service": "component:default/ledger"})
        deps.append({"service": "resource:default/orders-db", "type": "database"})
        with pytest.raises(OpenSRMV2ParseError, match="'orders-db'.*no 'type' key"):
            parse_opensrm_v2(v2_manifest_data)

    def test_dependency_without_type_loads_as_api_with_no_warning(self, v2_manifest_data):
        assert "type" not in v2_manifest_data["spec"]["dependencies"][0]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            m = parse_opensrm_v2(v2_manifest_data)
        assert m.dependencies[0].type == "api"

    def test_dependency_type_warning_stays_public_and_a_user_warning(self):
        """No longer emitted, but still importable until the next major
        (hard rule 3: a consumer filtering it must not break)."""
        import nthlayer_common.manifest as manifest

        assert "DependencyTypeDeprecationWarning" in manifest.__all__
        assert issubclass(manifest.DependencyTypeDeprecationWarning, UserWarning)

    def test_missing_owner_raises(self):
        data = {
            "apiVersion": "opensrm.nthlayer.io/v2",
            "kind": "ServiceManifest",
            "metadata": {"name": "svc", "labels": {"tier": "critical", "type": "api"}},
            "spec": {"service": {"name": "svc", "type": "api"}},
        }
        with pytest.raises(OpenSRMV2ParseError, match="spec.owner"):
            parse_opensrm_v2(data)

    @staticmethod
    def _tierless(labels=None, *, with_labels=True):
        metadata = {"name": "svc"}
        if with_labels:
            metadata["labels"] = labels if labels is not None else {}
        return {
            "apiVersion": "opensrm.nthlayer.io/v2",
            "kind": "ServiceManifest",
            "metadata": metadata,
            "spec": {
                "owner": {"group": "group:default/team"},
                "service": {"name": "svc", "type": "api"},
            },
        }

    # The v2 schema's Metadata requires only name; labels is a StringMap with
    # no required key (opensrm/spec/v2/schema.json). So a manifest with no
    # tier label is schema-valid and loads as standard (opensrm-ely6).
    @pytest.mark.parametrize(
        ("labels", "with_labels"),
        [(None, False), ({}, True), ({"domain": "commerce"}, True)],
        ids=["no-labels", "empty-labels", "labels-without-tier"],
    )
    def test_absent_tier_label_loads_as_standard(self, labels, with_labels):
        manifest = parse_opensrm_v2(self._tierless(labels, with_labels=with_labels))
        assert manifest.tier == "standard"

    def test_declared_tier_is_kept(self):
        assert parse_opensrm_v2(self._tierless({"tier": "high"})).tier == "high"

    @pytest.mark.parametrize("tier", ["", None], ids=["empty", "null"])
    def test_empty_tier_label_is_refused(self, tier):
        # A label that is present but empty is a mistake, not an omission.
        with pytest.raises(OpenSRMV2ParseError, match="metadata.labels.tier"):
            parse_opensrm_v2(self._tierless({"tier": tier}))

    def test_unknown_tier_label_is_refused(self):
        with pytest.raises(ValueError, match="Invalid tier 'gold'"):
            parse_opensrm_v2(self._tierless({"tier": "gold"}))

    # labels is the schema's StringMap: a non-string tier is a type error.
    @pytest.mark.parametrize("tier", [0, False, 1, ["high"]])
    def test_non_string_tier_label_is_refused(self, tier):
        with pytest.raises(OpenSRMV2ParseError, match="tier must be a string"):
            parse_opensrm_v2(self._tierless({"tier": tier}))

    def test_missing_service_type_raises(self):
        """Was ``test_type_inference_fails_without_signals`` pre-opensrm-ih0v.

        The parser no longer infers a type from any signal, so the "without
        signals" framing no longer means anything: the field is required
        outright, and its absence is the only case left.
        """
        data = {
            "apiVersion": "opensrm.nthlayer.io/v2",
            "kind": "ServiceManifest",
            "metadata": {"name": "svc", "labels": {"tier": "critical"}},
            "spec": {
                "owner": {"group": "group:default/team"},
                "service": {"name": "svc"},
            },
        }
        with pytest.raises(OpenSRMV2ParseError, match=r"spec\.service\.type is required"):
            parse_opensrm_v2(data)

    def test_invalid_judgment_type_raises(self):
        data = {
            "apiVersion": "opensrm.nthlayer.io/v2",
            "kind": "ServiceManifest",
            "metadata": {"name": "svc", "labels": {"tier": "critical"}},
            "spec": {
                "owner": {"group": "group:default/team"},
                "service": {"name": "svc", "type": "ai-gate"},
                "judgment_slo": [
                    {
                        "judgment_type": "nonexistent_type",
                        "target": {"something": 0.1},
                    }
                ],
            },
        }
        with pytest.raises(OpenSRMV2ParseError, match="Unknown judgment_type"):
            parse_opensrm_v2(data)


# All five judgment SLO types declared in OPENSRM-CORE-v2 §5.2 (opensrm-b22.1;
# three of its original eight left the SLO concept in opensrm-l33e). Each type
# has a distinct target field name; both parsers map them via
# target_validation.JUDGMENT_TARGET_FIELDS. (Was _extract_judgment_target's
# local target_fields dict, which opensrm-ocvu replaced with the shared map so
# v1 and v2 could not disagree.)
# (judgment_type, target_field, declared_value, expected_target)
#
# expected_target is the canonical 0-100 SLI floor, NOT the declared value.
# These cases asserted `slo.target == target_value` until opensrm-ocvu — a
# straight passthrough assertion written from the implementation, which
# therefore agreed with it. It contradicted this repo's own CLAUDE.md hard
# rule 1 ("reversal_rate target=98.5"), and nothing noticed because no test
# compared the v1 and v2 parsers against each other.
#
# Three conversions, by polarity:
#   MAXIMA  (1 - x) * 100   reversal_rate, high_confidence_failure, escalation
#   FLOORS  x * 100         audit_sampling, outcomes
#
# escalation 0.10 and outcomes 0.90 both land on 90.0 by DIFFERENT rules.
# Applying the wrong one gives 10.0 for either, so the pair does not mask a
# polarity mistake.
_JUDGMENT_TYPE_TARGETS = [
    ("reversal_rate", "maximum_reversal_rate", 0.05, 95.0),
    ("high_confidence_failure", "maximum_failure_rate", 0.01, 99.0),
    ("audit_sampling", "audit_completion_rate", 0.95, 95.0),
    ("outcomes", "desired_outcome_rate", 0.90, 90.0),
    ("escalation", "maximum_escalation_rate", 0.10, 90.0),
    # segments / stability / calibration rows retired (opensrm-l33e): replaced by
    # test_threshold_migration_errors.py::test_departing_type_under_judgment_slo_shows_the_threshold_form
]


@pytest.mark.parametrize(
    "judgment_type,target_field,target_value,expected_target", _JUDGMENT_TYPE_TARGETS
)
def test_v2_parser_handles_each_judgment_slo_type(
    judgment_type: str, target_field: str, target_value: float, expected_target: float
) -> None:
    """Every judgment_type in OPENSRM-CORE-v2 §5.2 parses via the v2 parser.

    All five judgment SLO types (opensrm-b22.1; three left the SLO concept in opensrm-l33e).
    Each type carries its own target field name; verifies the type survives the
    round-trip and that its target is converted to the canonical 0-100 SLI
    floor by the rule its polarity requires (opensrm-ocvu).
    """
    data = {
        "apiVersion": "opensrm.nthlayer.io/v2",
        "kind": "ServiceManifest",
        "metadata": {"name": "svc", "labels": {"tier": "critical"}},
        "spec": {
            "owner": {"group": "group:default/team"},
            "service": {"name": "svc", "type": "ai-gate"},
            "judgment_slo": [
                {
                    "judgment_type": judgment_type,
                    "measurement": {"window": "7d", "source": "lineage"},
                    "target": {target_field: target_value},
                }
            ],
        },
    }
    if judgment_type == "outcomes":
        # schema.json requires it on outcomes (opensrm-ecna); the value is
        # spec/v2/examples/judgment-slos/04-outcomes.yaml's.
        data["spec"]["judgment_slo"][0]["outcome_signal"] = {
            "source": "retrospective-analysis", "window": "1h"
        }
    manifest = parse_opensrm_v2(data)
    judgment_slos = manifest.get_judgment_slos()
    assert len(judgment_slos) == 1
    slo = judgment_slos[0]
    assert slo.judgment_type == judgment_type
    assert slo.target == pytest.approx(expected_target)
    assert slo.is_judgment_slo() is True


# =============================================================================
# OpenSLO Parser
# =============================================================================


class TestV2RequiredByTheSchema:
    """opensrm-xktw.1: the v2 parser holds three positions to what the spec
    says rather than to what it used to accept. Fixtures from
    spec/v2/schema.json (ServiceIdentity requires name; required_metrics
    items require name and a type from counter|gauge|histogram|summary) and
    AUTHORING 7.1 (v1's observability block has no v2 key)."""

    @pytest.mark.parametrize("value", [{}, {"prometheus_job": "payments"}, None])
    def test_observability_is_refused(self, v2_manifest_data, value):
        v2_manifest_data["spec"]["observability"] = value
        with pytest.raises(OpenSRMV2ParseError, match=r"spec\.observability is not a v2 field"):
            parse_opensrm_v2(v2_manifest_data)

    def test_without_observability_the_field_is_none(self, v2_manifest_data):
        assert parse_opensrm_v2(v2_manifest_data).observability is None

    @pytest.mark.parametrize("value", ["", None, 123, ["payment-service"], {"name": "x"}])
    def test_a_service_name_that_is_not_a_non_empty_string_is_refused(
        self, v2_manifest_data, value
    ):
        v2_manifest_data["spec"]["service"]["name"] = value
        with pytest.raises(OpenSRMV2ParseError, match=r"spec\.service\.name is required"):
            parse_opensrm_v2(v2_manifest_data)

    def test_a_missing_service_name_does_not_fall_back_to_metadata_name(
        self, v2_manifest_data
    ):
        del v2_manifest_data["spec"]["service"]["name"]
        assert v2_manifest_data["metadata"]["name"] == "payment-service"
        with pytest.raises(OpenSRMV2ParseError, match=r"spec\.service\.name is required"):
            parse_opensrm_v2(v2_manifest_data)

    def test_an_empty_name_is_quoted_in_the_refusal(self, v2_manifest_data):
        v2_manifest_data["spec"]["service"]["name"] = ""
        with pytest.raises(OpenSRMV2ParseError, match=r"a non-empty string, not ''\."):
            parse_opensrm_v2(v2_manifest_data)

    def test_the_declared_service_name_is_the_manifest_name(self, v2_manifest_data):
        v2_manifest_data["metadata"]["name"] = "payments"
        assert parse_opensrm_v2(v2_manifest_data).name == "payment-service"

    @pytest.mark.parametrize(
        ("item", "position"),
        [
            ("payments_total", r"required_metrics\[0\]"),
            (None, r"required_metrics\[0\]"),
            ({}, r"required_metrics\[0\]\.name"),
            ({"type": "counter"}, r"required_metrics\[0\]\.name"),
            ({"name": "", "type": "counter"}, r"required_metrics\[0\]\.name"),
            ({"name": 7, "type": "counter"}, r"required_metrics\[0\]\.name"),
            ({"name": "payments_total"}, r"required_metrics\[0\]\.type"),
            ({"name": "payments_total", "type": "timer"}, r"required_metrics\[0\]\.type"),
            ({"name": "payments_total", "type": "Counter"}, r"required_metrics\[0\]\.type"),
        ],
    )
    def test_a_required_metric_the_schema_refuses_is_refused(
        self, v2_manifest_data, item, position
    ):
        v2_manifest_data["spec"]["instrumentation"] = {"required_metrics": [item]}
        with pytest.raises(OpenSRMV2ParseError, match=position):
            parse_opensrm_v2(v2_manifest_data)

    def test_a_later_bad_metric_is_named_by_its_index(self, v2_manifest_data):
        v2_manifest_data["spec"]["instrumentation"] = {
            "required_metrics": [
                {"name": "payments_total", "type": "counter"},
                {"name": "latency_seconds"},
            ]
        }
        with pytest.raises(OpenSRMV2ParseError, match=r"required_metrics\[1\]\.type"):
            parse_opensrm_v2(v2_manifest_data)

    @pytest.mark.parametrize("metric_type", ["counter", "gauge", "histogram", "summary"])
    def test_each_schema_metric_type_loads_as_declared(self, v2_manifest_data, metric_type):
        v2_manifest_data["spec"]["instrumentation"] = {
            "required_metrics": [
                {"name": "payments_total", "type": metric_type, "labels": ["status"]}
            ]
        }
        (metric,) = parse_opensrm_v2(v2_manifest_data).instrumentation.required_metrics
        assert (metric.name, metric.metric_type, metric.labels) == (
            "payments_total", metric_type, ["status"],
        )


class TestOpenSLOParser:
    def test_parse_inline_slo(self):
        slo_data = [
            {
                "apiVersion": "openslo/v1",
                "kind": "SLO",
                "metadata": {"name": "test-availability"},
                "spec": {
                    "indicator": {
                        "metadata": {"name": "avail"},
                        "spec": {
                            "ratioMetric": {
                                "total": {"metricSource": {"type": "Prometheus", "spec": {"query": "total"}}},
                                "good": {"metricSource": {"type": "Prometheus", "spec": {"query": "good"}}},
                            }
                        },
                    },
                    "objectives": [{"target": 0.999}],
                },
            }
        ]
        results = parse_openslo_slos(slo_data)
        assert len(results) == 1
        assert results[0].name == "test-availability"
        assert results[0].slo_type == "availability"
        assert results[0].total_query == "total"
        assert results[0].good_query == "good"

    def test_parse_ref_slo(self, tmp_path):
        slo_file = tmp_path / "avail.yaml"
        slo_file.write_text(yaml.dump({
            "apiVersion": "openslo/v1",
            "kind": "SLO",
            "metadata": {"name": "ref-availability"},
            "spec": {
                "indicator": {
                    "metadata": {"name": "avail"},
                    "spec": {
                        "ratioMetric": {
                            "total": {"metricSource": {"type": "Prometheus", "spec": {"query": "total"}}},
                            "good": {"metricSource": {"type": "Prometheus", "spec": {"query": "good"}}},
                        }
                    },
                },
                "objectives": [{"target": 0.999}],
            },
        }))

        results = parse_openslo_slos([{"$ref": "avail.yaml"}], base_dir=tmp_path)
        assert len(results) == 1
        assert results[0].name == "ref-availability"
        assert results[0].source_ref == "avail.yaml"

    def test_missing_ref_raises(self, tmp_path):
        with pytest.raises(OpenSLOError, match="not found"):
            parse_openslo_slos([{"$ref": "missing.yaml"}], base_dir=tmp_path)

    def test_missing_objectives_raises(self):
        with pytest.raises(OpenSLOError, match="no objectives"):
            parse_openslo_slos([{
                "apiVersion": "openslo/v1",
                "kind": "SLO",
                "metadata": {"name": "bad"},
                "spec": {"objectives": []},
            }])


# =============================================================================
# Loader (Auto-Detection)
# =============================================================================


class TestLoader:
    def test_load_v1_manifest(self, tmp_path):
        manifest_file = tmp_path / "service.yaml"
        manifest_file.write_text(yaml.dump({
            "apiVersion": "srm/v1",
            "kind": "ServiceReliabilityManifest",
            "metadata": {"name": "svc", "team": "t", "tier": "standard"},
            "spec": {
                "type": "api",
                "slos": {"availability": {"target": 99.9}},
            },
        }))
        m = load_manifest(manifest_file)
        assert m.source_format == SourceFormat.SRM_V1

    def test_load_v2_manifest(self, tmp_path):
        manifest_file = tmp_path / "service.yaml"
        manifest_file.write_text(yaml.dump({
            "apiVersion": "opensrm.nthlayer.io/v2",
            "kind": "ServiceManifest",
            "metadata": {"name": "svc", "labels": {"tier": "standard", "type": "api"}},
            "spec": {
                "owner": {"group": "group:default/team"},
                "service": {"name": "svc", "type": "api"},
            },
        }))
        m = load_manifest(manifest_file)
        assert m.source_format == SourceFormat.OPENSRM_V2

    def test_load_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_manifest("/nonexistent/file.yaml")

    def test_load_invalid_yaml_raises(self, tmp_path):
        bad_file = tmp_path / "bad.yaml"
        bad_file.write_text("{{invalid yaml")
        with pytest.raises(ManifestLoadError, match="Invalid YAML"):
            load_manifest(bad_file)

    def test_load_invalid_type_raises_manifest_error(self, tmp_path):
        """ValueError from __post_init__ must be wrapped in ManifestLoadError."""
        manifest_file = tmp_path / "bad.yaml"
        manifest_file.write_text(yaml.dump({
            "apiVersion": "srm/v1",
            "kind": "ServiceReliabilityManifest",
            "metadata": {"name": "svc", "team": "t", "tier": "critical"},
            "spec": {"type": "nonexistent_type"},
        }))
        with pytest.raises(ManifestLoadError, match="Invalid type"):
            load_manifest(manifest_file)

    def test_load_v2_invalid_type_raises_manifest_error(self, tmp_path):
        """An invalid type on the v2 path must surface as ManifestLoadError.

        Post-opensrm-ih0v the parser validates the type itself and raises
        OpenSRMV2ParseError, where it previously let the model's ValueError
        through. The loader catches both, so this still guards the wrapping —
        see test_load_v2_invalid_tier_wraps_model_value_error for a trigger
        that still reaches the loader as a ValueError.
        """
        manifest_file = tmp_path / "bad.yaml"
        manifest_file.write_text(yaml.dump({
            "apiVersion": "opensrm.nthlayer.io/v2",
            "kind": "ServiceManifest",
            "metadata": {"name": "svc", "labels": {"tier": "critical"}},
            "spec": {
                "owner": {"group": "group:default/team"},
                # The invalid value now belongs on the field, not the label:
                # post-opensrm-ih0v labels.type is neither read nor written,
                # so putting it there would test nothing.
                "service": {"name": "svc", "type": "nonexistent_type"},
            },
        }))
        with pytest.raises(ManifestLoadError, match="Invalid type"):
            load_manifest(manifest_file)

    def test_load_v2_with_template_resolves(self, tmp_path):
        """Template resolution must happen via load_manifest, not just parse_opensrm_v2_file."""
        # Create template
        templates_dir = tmp_path / "templates"
        templates_dir.mkdir()
        (templates_dir / "base.yaml").write_text(yaml.dump({
            "apiVersion": "opensrm.nthlayer.io/v2",
            "kind": "ServiceManifestTemplate",
            "metadata": {"name": "base"},
            "spec": {
                "instrumentation": {
                    "required_metrics": [
                        {"name": "from_template", "type": "counter"},
                    ],
                },
            },
        }))

        # Create manifest that extends template
        manifest_file = tmp_path / "svc.yaml"
        manifest_file.write_text(yaml.dump({
            "apiVersion": "opensrm.nthlayer.io/v2",
            "kind": "ServiceManifest",
            "metadata": {"name": "svc", "labels": {"tier": "standard", "type": "api"}},
            "spec": {
                "owner": {"group": "group:default/team"},
                "service": {"name": "svc", "type": "api"},
                "template": {"extends": "template:default/base"},
            },
        }))

        m = load_manifest(manifest_file)
        assert m.instrumentation is not None
        assert len(m.instrumentation.required_metrics) == 1
        assert m.instrumentation.required_metrics[0].name == "from_template"

    def test_a_service_name_the_template_supplies_is_kept(self, tmp_path):
        """schema.json's TemplateServiceIdentity lets a template supply
        spec.service.name (it is merged in before parse_opensrm_v2 checks
        the name, opensrm-xktw.1), so a manifest that relies on it loads with
        the template's name, not metadata.name."""
        templates_dir = tmp_path / "templates"
        templates_dir.mkdir()
        (templates_dir / "base.yaml").write_text(yaml.dump({
            "apiVersion": "opensrm.nthlayer.io/v2",
            "kind": "ServiceManifestTemplate",
            "metadata": {"name": "base"},
            "spec": {"service": {"name": "from-template"}},
        }))
        manifest_file = tmp_path / "svc.yaml"
        manifest_file.write_text(yaml.dump({
            "apiVersion": "opensrm.nthlayer.io/v2",
            "kind": "ServiceManifest",
            "metadata": {"name": "svc", "labels": {"tier": "standard"}},
            "spec": {
                "owner": {"group": "group:default/team"},
                "service": {"type": "api"},
                "template": {"extends": "template:default/base"},
            },
        }))

        assert load_manifest(manifest_file).name == "from-template"

    def test_openslo_ref_path_traversal_blocked(self, tmp_path):
        """$ref with ../ outside manifest dir must be rejected."""
        from nthlayer_common.manifest.openslo.parser import OpenSLOParseError as OError
        from nthlayer_common.manifest.openslo.parser import parse_openslo_slos

        with pytest.raises(OError, match="outside manifest directory"):
            parse_openslo_slos([{"$ref": "../../etc/passwd"}], base_dir=tmp_path)

    def test_load_demo_specs(self):
        """Verify loader works with actual demo specs.

        The path was `parent.parent.parent / "demo" / "specs"`, which omits the
        `nthlayer` component and so resolved to `<ecosystem>/demo/specs` — a
        directory that exists in no layout. This test had therefore been
        SKIPPING SILENTLY in both a worktree and the main checkout, almost
        certainly since the repo split moved demo/ into the front door. It is
        the only test here that loads REAL shipped manifests through
        load_manifest, which is also the only path that emits
        TargetConventionWarning, and a real demo spec is what exposed the
        migration CRITICAL in this bead's gate [opensrm-ocvu].

        Asserts a non-zero count rather than trusting the glob: an empty
        directory would otherwise make the loop body vanish and the test pass
        having loaded nothing, which is the same silent pass the skip produced.

        It reads the snapshot in ``tests/fixtures/demo-specs/`` (its README
        names the front-door commit), not the front door's live
        ``demo/specs``. The live path resolved only in an ecosystem checkout,
        so in CI, which checks out no front door, this test skipped: 8 tests
        that read a real shipped manifest never ran there [opensrm-46rb].
        Rob's choice on opensrm-t93o was a snapshot over a second cross-repo
        CI coupling at floating main; the live check, that the demo's current
        specs load through this package, is the front door's (opensrm-gx3e).
        There is no skip: a missing snapshot fails.

        WHAT THIS DOES **NOT** COVER, stated because the first version of this
        docstring overclaimed it. All four shipped specs are v1, so the
        TargetConventionWarning assertion below does NOT bind the v2 INBOUND
        boundary and is not the bead's acceptance criterion ("the warning does
        not fire on a valid v2 manifest"). Kill-checked: neutralising
        judgment_target_percent entirely leaves this test PASSING while 19
        others fail. Its value is real but narrower — the v1 path and
        load_manifest, exercised against artefacts nobody wrote for a test.
        The v2 side is covered by tests/test_target_unit_equivalence.py.
        """
        demo_dir = Path(__file__).resolve().parent / "fixtures" / "demo-specs"

        specs = sorted(demo_dir.glob("*.yaml"))
        assert len(specs) == 4, f"expected the four demo specs, found {specs}"

        for spec_file in specs:
            # No TargetConventionWarning on a REAL shipped spec. This is the
            # bead's own acceptance criterion, and load_manifest is the only
            # path that emits the warning — so this is the one assertion in the
            # suite that checks the convention against artefacts nobody wrote
            # for a test [opensrm-ocvu].
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", TargetConventionWarning)
                m = load_manifest(spec_file)
            convention = [
                str(w.message)
                for w in caught
                if issubclass(w.category, TargetConventionWarning)
            ]
            assert not convention, f"{spec_file.name}: {convention}"

            assert m.name
            assert m.source_format == SourceFormat.SRM_V1


class TestExtractDeclaredDependencies:
    """opensrm-dpws: shared declared-dep extraction across CLI (Manifest
    dataclasses) and worker (raw HTTP dicts) retrospective paths."""

    def test_extract_declared_dependencies_from_manifests(self):
        """Manifest-dataclass input → {service: [dep_name, ...]}."""
        m_a = ReliabilityManifest(
            name="svc-a", team="t", tier="standard", type="api",
            dependencies=[
                Dependency(name="svc-b", type="api"),
                Dependency(name="svc-c", type="api"),
            ],
        )
        m_b = ReliabilityManifest(
            name="svc-b", team="t", tier="standard", type="api",
            dependencies=None,
        )

        result = extract_declared_dependencies(
            from_manifests={"svc-a": m_a, "svc-b": m_b},
        )
        assert result == {"svc-a": ["svc-b", "svc-c"], "svc-b": []}

    def test_extract_declared_dependencies_from_dicts(self):
        """HTTP dict input (GET /manifests wire shape) → same output shape."""
        manifest_dicts = [
            {"name": "svc-a", "dependencies": [
                {"name": "svc-b", "type": "api"},
                {"name": "svc-c", "type": "api"},
            ]},
            {"name": "svc-b", "dependencies": []},
            {"name": "svc-c"},  # missing dependencies key entirely
        ]
        result = extract_declared_dependencies(from_dicts=manifest_dicts)
        assert result == {
            "svc-a": ["svc-b", "svc-c"],
            "svc-b": [],
            "svc-c": [],
        }

    def test_extract_declared_dependencies_requires_exactly_one_input(self):
        """Neither / both supplied → ValueError."""
        with pytest.raises(ValueError, match="exactly one"):
            extract_declared_dependencies()
        with pytest.raises(ValueError, match="exactly one"):
            extract_declared_dependencies(
                from_manifests={}, from_dicts=[],
            )

    def test_extract_declared_dependencies_skips_dict_with_no_name(self):
        """Dict entries without a name key are silently skipped (mirrors
        the _extract_service_slos precedent in observe/worker.py)."""
        manifest_dicts = [
            {"name": "svc-a", "dependencies": [{"name": "svc-b"}]},
            {"dependencies": [{"name": "svc-x"}]},  # no name → skip
            {"name": "", "dependencies": []},  # empty-string name → skip
        ]
        result = extract_declared_dependencies(from_dicts=manifest_dicts)
        assert result == {"svc-a": ["svc-b"]}


def test_load_v2_invalid_tier_wraps_model_value_error(tmp_path):
    """The loader must still wrap a ValueError raised by the MODEL.

    opensrm-ih0v moved service-type validation into the parser, so the type
    path no longer exercises that wrapping. Tier validation still lives only
    in ReliabilityManifest.__post_init__, so it keeps the ValueError branch
    of loader.py's `except (OpenSRMV2ParseError, ValueError)` covered.
    """
    manifest_file = tmp_path / "bad-tier.yaml"
    manifest_file.write_text(yaml.dump({
        "apiVersion": "opensrm.nthlayer.io/v2",
        "kind": "ServiceManifest",
        "metadata": {"name": "svc", "labels": {"tier": "nonexistent_tier"}},
        "spec": {
            "owner": {"group": "group:default/team"},
            "service": {"name": "svc", "type": "api"},
        },
    }))
    with pytest.raises(ManifestLoadError, match="Invalid tier"):
        load_manifest(manifest_file)
