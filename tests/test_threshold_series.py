"""THRESHOLD_SERIES: the bound -> metric contract (opensrm-g32d)."""

import pytest
from conftest import opensrm_spec_dir

from nthlayer_common.manifest.threshold_series import (
    FEEDBACK_LATENCY_WINDOW,
    THRESHOLD_SERIES,
    ThresholdSeries,
)
from nthlayer_common.manifest.thresholds import THRESHOLD_BOUNDS

# The types with no data source yet (spec §2). Pinned: when a source is
# added, this set and the metrics contract change together.
_UNSOURCED = {"segments", "stability", "audit_backlog"}


def test_covers_every_threshold_type():
    assert set(THRESHOLD_SERIES) == set(THRESHOLD_BOUNDS)


def test_every_series_names_a_real_bound():
    for t, series in THRESHOLD_SERIES.items():
        assert set(series) <= set(THRESHOLD_BOUNDS[t]), t


def test_a_sourced_type_covers_all_its_bounds():
    for t, series in THRESHOLD_SERIES.items():
        if t not in _UNSOURCED:
            assert set(series) == set(THRESHOLD_BOUNDS[t]), t


def test_unsourced_types_are_exactly_these():
    assert {t for t, s in THRESHOLD_SERIES.items() if not s} == _UNSOURCED


def test_calibration_series_carry_bins_and_window():
    for s in THRESHOLD_SERIES["calibration"].values():
        assert s.kind == "gauge"
        assert s.labels == ("service", "bins", "window")


def test_feedback_latency_is_one_histogram_two_quantiles():
    p50 = THRESHOLD_SERIES["feedback_latency"]["maximum_p50"]
    p90 = THRESHOLD_SERIES["feedback_latency"]["maximum_p90"]
    assert p50.metric == p90.metric == "nthlayer_feedback_latency_seconds"
    assert (p50.kind, p50.quantile) == ("histogram_quantile", 0.5)
    assert (p90.kind, p90.quantile) == ("histogram_quantile", 0.9)
    assert FEEDBACK_LATENCY_WINDOW == "30d"


def test_quantile_set_only_for_histograms():
    for series in THRESHOLD_SERIES.values():
        for s in series.values():
            assert isinstance(s, ThresholdSeries)
            assert (s.quantile is not None) == (s.kind == "histogram_quantile")


def test_threshold_series_is_read_only():
    with pytest.raises(TypeError):
        THRESHOLD_SERIES["x"] = {}
    with pytest.raises(TypeError):
        THRESHOLD_SERIES["calibration"]["x"] = None
    with pytest.raises(TypeError):
        THRESHOLD_SERIES["segments"]["x"] = None


# Kinds and labels transcribed from nthlayer/docs/metrics-contract.md,
# "Judgment threshold metrics (opensrm-g32d)" (not read at test time); the
# names are OPENSRM-TELEMETRY-ADDENDUM-v2 §4.5's (opensrm-wo62.3.1), which
# test_names_are_the_addendum_names reads from the spec. The histogram is
# stored by base name; the contract's query appends _bucket.
_CONTRACT = {
    ("calibration", "maximum_expected_calibration_error"):
        ("nthlayer_calibration_ece", "gauge", ("service", "bins", "window"), None),
    ("calibration", "maximum_brier_score"):
        ("nthlayer_calibration_brier", "gauge", ("service", "bins", "window"), None),
    ("feedback_latency", "maximum_p50"):
        ("nthlayer_feedback_latency_seconds", "histogram_quantile", ("service",), 0.5),
    ("feedback_latency", "maximum_p90"):
        ("nthlayer_feedback_latency_seconds", "histogram_quantile", ("service",), 0.9),
}


def test_series_match_the_front_door_metrics_contract():
    actual = {
        (t, b): (s.metric, s.kind, s.labels, s.quantile)
        for t, series in THRESHOLD_SERIES.items() for b, s in series.items()
    }
    assert actual == _CONTRACT
    for t in ("segments", "stability", "audit_backlog"):
        assert not THRESHOLD_SERIES[t]


# OPENSRM-TELEMETRY-ADDENDUM-v2 §4.5's table, read from the spec checkout:
# quantity (first column) -> name (last column). Rows are matched by quantity,
# so a renamed row in the spec turns this red rather than passing vacuously.
_ADDENDUM = opensrm_spec_dir() / "OPENSRM-TELEMETRY-ADDENDUM-v2.md"
_SECTION = _ADDENDUM.read_text(encoding="utf-8").split("### 4.5 Metric names", 1)[1].split("\n### ", 1)[0]
_ADDENDUM_NAMES = {
    cells[0]: cells[-1].strip("`")
    for line in _SECTION.splitlines()
    if line.startswith("| ") and not line.startswith("| Quantity")
    for cells in [[c.strip() for c in line.strip("|").split("|")]]
}
assert _ADDENDUM_NAMES

# Which §4.5 quantity each THRESHOLD_SERIES bound measures.
_QUANTITY = {
    ("calibration", "maximum_expected_calibration_error"): "Expected calibration error (§5.5.3 core)",
    ("calibration", "maximum_brier_score"): "Brier score (§5.5.3 core)",
    ("feedback_latency", "maximum_p50"): "Feedback latency (§5.5.5 core)",
    ("feedback_latency", "maximum_p90"): "Feedback latency (§5.5.5 core)",
}


def test_names_are_the_addendum_names():
    actual = {(t, b): s.metric for t, series in THRESHOLD_SERIES.items() for b, s in series.items()}
    assert set(actual) == set(_QUANTITY)
    for key, quantity in _QUANTITY.items():
        assert actual[key] == _ADDENDUM_NAMES[quantity], key


def test_no_series_uses_the_gen_ai_prefix():
    # Addendum §4.5 N1: a series OpenSRM defines MUST NOT use gen_ai_.
    for series in THRESHOLD_SERIES.values():
        for s in series.values():
            assert s.metric.startswith("nthlayer_"), s.metric
