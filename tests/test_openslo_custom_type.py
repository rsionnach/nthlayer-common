"""OpenSLO documents whose indicator matches no NthLayer convention load as
``custom`` (opensrm-47tt).

OpenSLO has no SLO type; ``SLODefinition.slo_type`` is NthLayer's own, and
the v2 parser infers it. An SLO it could not type was refused ("Cannot
infer slo_type"), which refused the spec's own worker and stream examples.
Rob's ruling (2026-11-23):

- an SLO that HAS an indicator, with a query, matching no convention loads
  as ``custom`` with nothing assumed about it;
- an SLO with NO indicator and no matching name stays an error, and the
  error says OpenSLO requires ``indicator`` or ``indicatorRef`` (it used to
  advise an ``slo-type`` annotation that nothing reads);
- name matching stays for names that match today: nothing that loads
  changes type.

Rob, 2026-11-23: "has an indicator" means an indicator with a usable query;
a malformed thresholdMetric must not load as custom. Read here as: its
objective also needs OpenSLO's ``op`` and ``value``, because for a custom SLO
they are all that says what a good reading is. Only custom SLOs are checked,
so nothing that loaded before is refused.

The document shapes are OpenSLO's, from the excerpts vendored in
``tests/fixtures/openslo/`` (``threshold-metric-v1.md`` for the indicator
requirement, ``thresholdMetric`` and the objective's ``op``/``value``;
``ratio-metric-v1.md`` for ratios), not from what the parser accepts.
"""

from __future__ import annotations

import pytest

from nthlayer_common.manifest.openslo.parser import OpenSLOParseError, parse_openslo_slos
from nthlayer_common.manifest.parser.v2 import parse_opensrm_v2


def _slo(name: str, *, indicator: dict | None = None, objective: dict | None = None, **spec):
    document = {
        "apiVersion": "openslo/v1",
        "kind": "SLO",
        "metadata": {"name": name},
        "spec": {"service": "svc", "objectives": [objective or {"target": 0.99}], **spec},
    }
    if indicator is not None:
        document["spec"]["indicator"] = indicator
    return document


def _threshold(query) -> dict:
    """OpenSLO's thresholdMetric: metricSource with a free-form spec."""
    return {
        "metadata": {"name": "reading"},
        "spec": {"thresholdMetric": {"metricSource": {"type": "Prometheus", "spec": {"query": query}}}},
    }


def _ratio(good: str, total: str) -> dict:
    source = lambda query: {"metricSource": {"type": "Prometheus", "spec": {"query": query}}}  # noqa: E731
    return {"metadata": {"name": "ratio"}, "spec": {"ratioMetric": {"good": source(good), "total": source(total)}}}


LAG = "max(stream_consumer_lag_seconds)"
BELOW_30 = {"displayName": "lag stays under 30", "op": "lt", "value": 30, "target": 0.99}


def _parse(document: dict):
    (slo,) = parse_openslo_slos([document])
    return slo


# =============================================================================
# custom
# =============================================================================


def test_a_threshold_metric_matching_no_convention_is_custom():
    slo = _parse(_slo("enrichment-consumer-lag", indicator=_threshold(LAG), objective=BELOW_30))

    assert (slo.slo_type, slo.indicator_query, slo.target) == ("custom", LAG, 99.0)


def test_nothing_is_assumed_about_a_custom_slo():
    """No ratio queries, no latency threshold, no percentile: only what the
    document declares."""
    slo = _parse(_slo("enrichment-consumer-lag", indicator=_threshold(LAG), objective=BELOW_30))

    assert (slo.good_query, slo.total_query, slo.bad_query) == (None, None, None)
    assert (slo.threshold_ms, slo.percentile, slo.judgment_type) == (None, None, None)


def test_a_custom_slo_loads_in_a_v2_manifest():
    manifest = parse_opensrm_v2(
        {
            "apiVersion": "opensrm.nthlayer.io/v2",
            "kind": "ServiceManifest",
            "metadata": {"name": "enricher", "labels": {"tier": "standard"}},
            "spec": {
                "owner": {"group": "group:default/streaming"},
                "service": {"name": "enricher", "type": "stream"},
                "slo": [_slo("enrichment-consumer-lag", indicator=_threshold(LAG), objective=BELOW_30)],
            },
        }
    )

    assert [(s.name, s.slo_type) for s in manifest.slos] == [("enrichment-consumer-lag", "custom")]


# =============================================================================
# Nothing that loads changes type
# =============================================================================

HTTP_GOOD = 'sum(rate(http_requests_total{code!~"5.."}[5m]))'
HTTP_TOTAL = "sum(rate(http_requests_total[5m]))"
P99 = "histogram_quantile(0.99, sum(rate(http_request_duration_seconds_bucket[5m])) by (le))"

# (document, slo_type): each document loaded before opensrm-47tt, and the
# type is the one the parser gave it then. Recorded by running the list
# against nthlayer-common adaa35b, the commit before this change.
TYPED_BEFORE = [
    pytest.param(_slo("checkout-availability"), "availability", id="name-avail-no-indicator"),
    pytest.param(_slo("checkout-errors"), "error_rate", id="name-error-no-indicator"),
    pytest.param(_slo("ingest-throughput"), "throughput", id="name-throughput-no-indicator"),
    pytest.param(_slo("checkout-latency-p99"), "latency", id="name-latency-no-indicator"),
    pytest.param(_slo("job-duration"), "latency", id="name-duration-no-indicator"),
    pytest.param(
        _slo("reconciliation-success-rate", indicator=_ratio(HTTP_GOOD, HTTP_TOTAL)),
        "availability",
        id="ratio",
    ),
    pytest.param(_slo("checkout-speed", indicator=_threshold(P99)), "latency", id="quantile-query"),
    pytest.param(
        _slo("enrichment-throughput", indicator=_threshold("sum(rate(events_total[5m]))")),
        "throughput",
        id="name-throughput-with-threshold",
    ),
    pytest.param(
        _slo("checkout-availability", indicator=_threshold(LAG)),
        "availability",
        id="name-avail-with-threshold",
    ),
]


@pytest.mark.parametrize(("document", "slo_type"), TYPED_BEFORE)
def test_an_slo_that_loaded_before_keeps_its_type(document, slo_type):
    assert _parse(document).slo_type == slo_type


# =============================================================================
# Still an error: nothing to measure
# =============================================================================


def test_no_indicator_and_no_matching_name_says_what_openslo_requires():
    with pytest.raises(OpenSLOParseError) as raised:
        _parse(_slo("reconciliation-success-rate"))

    message = str(raised.value)
    assert "reconciliation-success-rate" in message
    assert "indicator or indicatorRef" in message
    # The old advice named an annotation that nothing reads.
    assert "slo-type" not in message and "annotation" not in message


@pytest.mark.parametrize(
    "indicator",
    [
        pytest.param({"metadata": {"name": "reading"}, "spec": {"thresholdMetric": {}}}, id="empty"),
        pytest.param(
            {"spec": {"thresholdMetric": {"metricSrc": {"spec": {"query": LAG}}}}}, id="misnamed"
        ),
        pytest.param({"spec": {"thresholdMetric": {"metricSource": {"spec": {}}}}}, id="no-query"),
        pytest.param(_threshold("   "), id="blank-query"),
        pytest.param(_threshold(None), id="null-query"),
        pytest.param(_threshold(30), id="number-for-a-query"),
        pytest.param(_threshold(["max(stream_consumer_lag_seconds)"]), id="list-for-a-query"),
        pytest.param(_threshold({"promql": LAG}), id="mapping-for-a-query"),
        pytest.param(_threshold(True), id="boolean-for-a-query"),
        pytest.param(
            {"spec": {"ratioMetric": {"raw": {"metricSource": {"spec": {"query": LAG}}}, "rawType": "success"}}},
            id="raw-ratio",
        ),
    ],
)
def test_an_indicator_with_no_query_to_carry_is_not_custom(indicator):
    """custom carries a query and assumes nothing else; with no query there
    is nothing to carry, so the SLO is refused as before."""
    with pytest.raises(OpenSLOParseError) as raised:
        _parse(_slo("enrichment-consumer-lag", indicator=indicator, objective=BELOW_30))

    message = str(raised.value)
    assert "enrichment-consumer-lag" in message
    assert "slo-type" not in message
    # The document does declare an indicator: the refusal must not say it
    # has none.
    assert "has no indicator" not in message


_RAW_RATIO = {"raw": {"metricSource": {"spec": {"query": LAG}}}, "rawType": "success"}


@pytest.mark.parametrize(
    "indicator_spec",
    [
        pytest.param({"thresholdMetric": {}, "query": LAG}, id="empty-threshold"),
        pytest.param(
            {"thresholdMetric": {"metricSrc": {"spec": {"query": LAG}}}, "query": LAG},
            id="misnamed-threshold",
        ),
        pytest.param(
            {"thresholdMetric": {"metricSource": {"spec": {"query": "  "}}}, "query": LAG},
            id="blank-threshold-query",
        ),
        pytest.param(
            {"thresholdMetric": {}, "metricSource": {"spec": {"query": LAG}}},
            id="empty-threshold-beside-a-metric-source",
        ),
        pytest.param({"ratioMetric": _RAW_RATIO, "query": LAG}, id="raw-ratio"),
        pytest.param(
            {"ratioMetric": _RAW_RATIO, "metricSource": {"spec": {"query": LAG}}},
            id="raw-ratio-beside-a-metric-source",
        ),
    ],
)
def test_a_direct_query_does_not_make_a_malformed_metric_custom(indicator_spec):
    """``indicator.spec.query`` is this parser's own extension. Written
    beside a ratioMetric or thresholdMetric that gave no query, it must not
    turn the SLO custom: the declared metric is malformed, with or without a
    usable comparison on the objective."""
    document = _slo(
        "enrichment-consumer-lag", indicator={"spec": indicator_spec}, objective=BELOW_30
    )

    with pytest.raises(OpenSLOParseError) as raised:
        _parse(document)

    assert "enrichment-consumer-lag" in str(raised.value)


@pytest.mark.parametrize(
    "indicator_spec",
    [
        pytest.param({"query": LAG}, id="query"),
        pytest.param({"metricSource": {"spec": {"query": LAG}}}, id="metric-source"),
    ],
)
def test_a_direct_query_alone_is_custom_and_needs_no_comparison(indicator_spec):
    """No thresholdMetric is declared, so OpenSLO's op and value rule for
    one does not apply."""
    slo = _parse(_slo("enrichment-consumer-lag", indicator={"spec": indicator_spec}))

    assert (slo.slo_type, slo.indicator_query) == ("custom", LAG)


def test_an_indicator_ref_alone_is_not_custom():
    """OpenSLO allows indicatorRef in place of indicator; this parser does
    not resolve one, so there is no query to carry."""
    with pytest.raises(OpenSLOParseError) as raised:
        _parse(_slo("enrichment-consumer-lag", indicatorRef="consumer-lag-sli", objective=BELOW_30))

    message = str(raised.value)
    # It is told the reference is not resolved, not that it declared nothing.
    assert "an indicatorRef is not resolved" in message
    assert "has no indicator" not in message


def test_the_two_refusals_say_different_things():
    """Ruling (b): only the SLO that declares neither indicator nor
    indicatorRef is told OpenSLO requires one of them."""
    with pytest.raises(OpenSLOParseError) as nothing_declared:
        _parse(_slo("enrichment-consumer-lag", objective=BELOW_30))
    with pytest.raises(OpenSLOParseError) as nothing_readable:
        _parse(
            _slo(
                "enrichment-consumer-lag",
                indicator={"spec": {"thresholdMetric": {}}},
                objective=BELOW_30,
            )
        )

    assert "has no indicator" in str(nothing_declared.value)
    assert "OpenSLO requires indicator or indicatorRef" in str(nothing_declared.value)
    assert "has no indicator" not in str(nothing_readable.value)
    assert "no query could be read" in str(nothing_readable.value)


# =============================================================================
# A custom threshold SLO needs its comparison
# =============================================================================


@pytest.mark.parametrize("op", ["lte", "gte", "lt", "gt"])
def test_each_openslo_op_is_accepted(op):
    """OpenSLO: ``op: lte | gte | lt | gt``."""
    objective = {**BELOW_30, "op": op}

    slo = _parse(_slo("enrichment-consumer-lag", indicator=_threshold(LAG), objective=objective))

    assert slo.slo_type == "custom"


@pytest.mark.parametrize("value", [30, 0, -5, 0.5, 20000, 10**400])
def test_a_numeric_value_is_accepted(value):
    objective = {**BELOW_30, "value": value}

    slo = _parse(_slo("enrichment-consumer-lag", indicator=_threshold(LAG), objective=objective))

    assert slo.slo_type == "custom"


_MISSING = object()


def _objective_with(key: str, value) -> dict:
    objective = dict(BELOW_30)
    if value is _MISSING:
        del objective[key]
    else:
        objective[key] = value
    return objective


@pytest.mark.parametrize(
    "op",
    [
        pytest.param(_MISSING, id="absent"),
        pytest.param(None, id="null"),
        pytest.param("approximately", id="not-an-op"),
        pytest.param("LT", id="upper-case"),
        pytest.param("<", id="symbol"),
        pytest.param("", id="blank"),
        pytest.param("lt ", id="trailing-space"),
        pytest.param(True, id="boolean"),
        pytest.param(1, id="number"),
        pytest.param(["lt"], id="list"),
        pytest.param({"lt": 30}, id="mapping"),
        pytest.param("x" * 200_000, id="very-long"),
    ],
)
def test_a_custom_threshold_slo_without_a_usable_op_is_refused(op):
    document = _slo(
        "enrichment-consumer-lag", indicator=_threshold(LAG), objective=_objective_with("op", op)
    )

    with pytest.raises(OpenSLOParseError) as raised:
        _parse(document)

    message = str(raised.value)
    assert "enrichment-consumer-lag" in message
    assert len(message) < 400


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(_MISSING, id="absent"),
        pytest.param(None, id="null"),
        pytest.param("30", id="string"),
        pytest.param("30s", id="duration"),
        pytest.param(True, id="boolean"),
        pytest.param(float("nan"), id="nan"),
        pytest.param(float("inf"), id="infinity"),
        pytest.param(float("-inf"), id="minus-infinity"),
        pytest.param([30], id="list"),
        pytest.param({"seconds": 30}, id="mapping"),
    ],
)
def test_a_custom_threshold_slo_without_a_numeric_value_is_refused(value):
    document = _slo(
        "enrichment-consumer-lag", indicator=_threshold(LAG), objective=_objective_with("value", value)
    )

    with pytest.raises(OpenSLOParseError) as raised:
        _parse(document)

    assert "enrichment-consumer-lag" in str(raised.value)


@pytest.mark.parametrize(
    ("document", "slo_type"),
    [
        pytest.param(
            _slo("enrichment-throughput", indicator=_threshold("sum(rate(events_total[5m]))")),
            "throughput",
            id="typed-by-name",
        ),
        pytest.param(_slo("checkout-speed", indicator=_threshold(P99)), "latency", id="typed-by-query"),
        pytest.param(
            _slo(
                "checkout-speed",
                indicator=_threshold(P99),
                objective={"op": "approximately", "value": "fast", "target": 0.99},
            ),
            "latency",
            id="typed-by-query-with-a-bad-op",
        ),
    ],
)
def test_an_slo_typed_by_a_convention_is_not_checked_for_op_and_value(document, slo_type):
    """These loaded before opensrm-47tt, with or without a comparison, and
    still do: the check is on custom SLOs only."""
    assert _parse(document).slo_type == slo_type
