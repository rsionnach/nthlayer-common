"""OpenSLO latency SLOs: the bound is the latency-threshold annotation (opensrm-8jpp).

Expected behaviour follows OPENSRM-CORE-v2.md §4.2.1:

- ``metadata.annotations["opensrm.nthlayer.io/latency-threshold"]`` is a
  Duration (``^[0-9]+(ms|s|m|h|d|w)$``) greater than zero;
- it declares the SLO a latency SLO, whatever its name or indicator suggest;
- the bound is never read from ``displayName`` or ``objectives[].target``;
- a ``$ref``'d document is not schema-checked, so the loader checks it.

The bug this replaces: "99% under 200ms" in displayName set unit='ms', and the
99 objective became a 99ms bound downstream.
"""
from pathlib import Path

import pytest
import yaml
from conftest import opensrm_spec_dir

from nthlayer_common.manifest import load_manifest
from nthlayer_common.manifest.openslo.parser import (
    LATENCY_THRESHOLD_ANNOTATION,
    OpenSLOParseError,
    parse_openslo_slos,
)

OPENSRM = opensrm_spec_dir()
V2_EXAMPLES = OPENSRM / "spec" / "v2" / "examples"


def _slo(name="checkout-latency-p99", annotations=None, display="99% under 300ms",
         indicator=None):
    metadata = {"name": name}
    if annotations is not None:
        metadata["annotations"] = annotations
    spec = {"service": "checkout-api", "objectives": [{"displayName": display, "target": 0.99}]}
    if indicator is not None:
        spec["indicator"] = indicator
    return {"apiVersion": "openslo/v1", "kind": "SLO", "metadata": metadata, "spec": spec}


def _parse(doc):
    (slo,) = parse_openslo_slos([doc])
    return slo


_AVAILABILITY_RATIO = {
    "metadata": {"name": "checkout-ok"},
    "spec": {"ratioMetric": {
        "counter": True,
        "good": {"metricSource": {"type": "Prometheus", "spec": {
            "query": 'sum(rate(http_requests_total{code!~"5.."}[5m]))'}}},
        "total": {"metricSource": {"type": "Prometheus", "spec": {
            "query": "sum(rate(http_requests_total[5m]))"}}},
    }},
}


@pytest.mark.parametrize("value, ms", [
    ("300ms", 300.0), ("7ms", 7.0), ("2s", 2000.0), ("15m", 900_000.0),
    ("1h", 3_600_000.0), ("1d", 86_400_000.0), ("1w", 604_800_000.0), ("0300ms", 300.0),
])
def test_annotation_sets_threshold_ms_exactly(value, ms):
    slo = _parse(_slo(annotations={LATENCY_THRESHOLD_ANNOTATION: value}))
    assert (slo.slo_type, slo.threshold_ms, slo.unit) == ("latency", ms, None)


def test_annotation_declares_latency_whatever_the_name_and_indicator():
    # A ratio named "availability" infers availability; the annotation overrides both.
    plain = _parse(_slo(name="checkout-availability", indicator=_AVAILABILITY_RATIO))
    assert plain.slo_type == "availability"
    declared = _parse(_slo(name="checkout-availability", indicator=_AVAILABILITY_RATIO,
                           annotations={LATENCY_THRESHOLD_ANNOTATION: "300ms"}))
    assert (declared.slo_type, declared.threshold_ms) == ("latency", 300.0)


def test_annotation_declares_latency_on_an_slo_nothing_else_types():
    # No indicator and a name with no type word: refused without the annotation.
    with pytest.raises(OpenSLOParseError):
        _parse(_slo(name="checkout-speed"))
    slo = _parse(_slo(name="checkout-speed", annotations={LATENCY_THRESHOLD_ANNOTATION: "300ms"}))
    assert (slo.slo_type, slo.threshold_ms) == ("latency", 300.0)


@pytest.mark.parametrize("display", [
    "99% under 200ms", "99% of decisions returned under 2 seconds", "p99 under 5 s here",
])
def test_display_name_is_never_read_for_a_unit_or_bound(display):
    slo = _parse(_slo(display=display))
    assert (slo.slo_type, slo.unit, slo.threshold_ms) == ("latency", None, None)


def test_other_annotations_are_ignored():
    slo = _parse(_slo(annotations={"backstage.io/component-ref": "component:default/x"}))
    assert slo.threshold_ms is None


@pytest.mark.parametrize("value", [
    "0.3",      # seconds as a bare number (spec n100)
    "0ms",      # zero (spec n101)
    "00ms",     # zero, more digits (spec n102)
    300,        # YAML integer, not a string (spec n103)
    "1min",     # trailing text (spec n104)
    "300 ms", " 300ms", "-1ms", "", None, True, 1.5,
])
def test_a_value_that_is_not_a_positive_duration_is_refused(value):
    with pytest.raises(OpenSLOParseError, match="latency-threshold"):
        _parse(_slo(annotations={LATENCY_THRESHOLD_ANNOTATION: value}))


def test_a_bound_too_large_to_represent_is_refused():
    with pytest.raises(OpenSLOParseError, match="too large"):
        _parse(_slo(annotations={LATENCY_THRESHOLD_ANNOTATION: "9" * 400 + "ms"}))


@pytest.mark.parametrize("annotations", [None, "x", ["a"], 3])
def test_annotations_must_be_a_mapping(annotations):
    doc = _slo()
    doc["metadata"]["annotations"] = annotations
    with pytest.raises(OpenSLOParseError, match="metadata.annotations"):
        _parse(doc)


def test_a_refd_document_is_checked_on_load(tmp_path: Path):
    # CORE §4.2.1: the schema does not open a $ref'd document; the loader checks it.
    (tmp_path / "slos").mkdir()
    (tmp_path / "slos" / "bad.yaml").write_text(
        yaml.safe_dump(_slo(annotations={LATENCY_THRESHOLD_ANNOTATION: "0ms"})))
    (tmp_path / "slos" / "good.yaml").write_text(
        yaml.safe_dump(_slo(annotations={LATENCY_THRESHOLD_ANNOTATION: "250ms"})))
    (slo,) = parse_openslo_slos([{"$ref": "./slos/good.yaml"}], base_dir=tmp_path)
    assert slo.threshold_ms == 250.0
    with pytest.raises(OpenSLOParseError, match="greater than zero"):
        parse_openslo_slos([{"$ref": "./slos/bad.yaml"}], base_dir=tmp_path)


# The spec's own annotated examples (opensrm spec/v2/examples), with the bound
# each one declares in its annotation.
_SPEC_LATENCY_SLOS = [
    ("service-manifest-full.yaml", "payment-latency-p99", 500.0),
    ("migration/api-full-v2.yaml", "payment-api-latency", 200.0),
    ("services/api.yaml", "checkout-latency-p99", 300.0),
    ("services/ai-gate.yaml", "refund-approver-latency-p99", 2000.0),
    ("services/worker.yaml", "reconciliation-processing-time", 900_000.0),
]
assert _SPEC_LATENCY_SLOS, "the spec example list must not be empty"


@pytest.mark.parametrize("path, name, ms", _SPEC_LATENCY_SLOS)
def test_spec_examples_load_their_declared_bound(path, name, ms):
    manifest = load_manifest(V2_EXAMPLES / path, ref_root=V2_EXAMPLES)
    (slo,) = [s for s in manifest.slos if s.name == name]
    assert (slo.slo_type, slo.threshold_ms, slo.unit) == ("latency", ms, None)
