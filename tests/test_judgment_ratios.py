"""The shared judgment ratio contract (opensrm-wo62.3).

Fixtures follow spec/v2/AUTHORING.md §4's judgment_slo example
(``service: refund-approver``, ``judgment_type: reversal_rate``,
``window: 7d``) and schema.json's Duration (``^[0-9]+(ms|s|m|h|d|w)$``).
"""

import pytest
from test_judgment_series import _QUANTITY
from test_threshold_series import _addendum_kinds

import nthlayer_common.manifest as manifest
from nthlayer_common.manifest import V2_JUDGMENT_SLO_TYPES
from nthlayer_common.manifest.judgment_series import (
    JUDGMENT_RATIOS,
    JudgmentRatio,
    judgment_ratio_query,
    judgment_ratio_terms,
    window_increase,
)

SERVICE = "refund-approver"
WINDOW = "7d"
DECISIONS = 'sum(increase(nthlayer_decisions_total{service="refund-approver"}[7d]))'
REVERSALS = 'sum(increase(nthlayer_reversals_total{service="refund-approver"}[7d]))'


def test_every_kind_is_a_v2_judgment_slo_type():
    assert set(JUDGMENT_RATIOS) <= V2_JUDGMENT_SLO_TYPES


def test_the_kinds_with_rules():
    # high_confidence_failure stays out until opensrm-9v3o moves it to §4.5.
    assert set(JUDGMENT_RATIOS) == {"reversal_rate"}


def test_reversal_rate_is_reversals_over_decisions_by_service():
    assert JUDGMENT_RATIOS["reversal_rate"] == JudgmentRatio(
        numerator=_QUANTITY["Reversals"],
        denominator=_QUANTITY["Decisions"],
        labels=("service",),
    )


def test_every_ratio_divides_addendum_counters():
    by_name = {name: q for q, name in _QUANTITY.items()}
    kinds = _addendum_kinds()
    for kind, ratio in JUDGMENT_RATIOS.items():
        for series in (ratio.numerator, ratio.denominator):
            assert kinds[by_name[series]] == "counter", (kind, series)


def test_the_table_is_read_only():
    with pytest.raises(TypeError):
        JUDGMENT_RATIOS["high_confidence_failure"] = JudgmentRatio("a", "b")  # type: ignore[index]


def test_window_increase_is_the_count_in_the_window():
    assert window_increase("nthlayer_decisions_total", SERVICE, WINDOW) == DECISIONS


def test_terms_put_a_zero_numerator_where_only_decisions_exist():
    # A counter has no series before its first event: decisions and no
    # reversal yet must read 0, not no data.
    assert judgment_ratio_terms("reversal_rate", SERVICE, WINDOW) == (
        f"({REVERSALS} or (0 * {DECISIONS}))",
        DECISIONS,
    )


def test_query_drops_a_zero_denominator():
    # No decisions in the window: no sample, not 0/0 = NaN.
    assert judgment_ratio_query("reversal_rate", SERVICE, WINDOW) == (
        f"({REVERSALS} or (0 * {DECISIONS})) / ({DECISIONS} > 0)"
    )


@pytest.mark.parametrize("window", ["500ms", "30s", "5m", "1h", "7d", "4w"])
def test_every_schema_duration_unit_is_a_window(window):
    assert window_increase("s", SERVICE, window).endswith(f"[{window}]))")


@pytest.mark.parametrize(
    "window",
    ["", "7", "d", "0d", "0ms", "1h30m", "7D", "7 d", "1y", "-7d", "7.5d", "²d"],
)
def test_a_window_that_is_not_a_positive_duration_is_refused(window):
    with pytest.raises(ValueError):
        window_increase("s", SERVICE, window)
    with pytest.raises(ValueError):
        judgment_ratio_query("reversal_rate", SERVICE, window)


def test_a_service_cannot_close_the_selector():
    assert window_increase("s", 'a"b\\c', WINDOW) == (
        'sum(increase(s{service="a\\"b\\\\c"}[7d]))'
    )


def test_an_empty_service_is_refused():
    # service="" selects series without the label, not none.
    with pytest.raises(ValueError):
        window_increase("s", "", WINDOW)
    with pytest.raises(ValueError):
        judgment_ratio_query("reversal_rate", "", WINDOW)


@pytest.mark.parametrize("kind", ["high_confidence_failure", "calibration", ""])
def test_a_kind_without_rules_is_a_key_error(kind):
    with pytest.raises(KeyError):
        judgment_ratio_terms(kind, SERVICE, WINDOW)
    with pytest.raises(KeyError):
        judgment_ratio_query(kind, SERVICE, WINDOW)


def test_exported_from_the_manifest_package():
    names = (
        "JUDGMENT_RATIOS",
        "JudgmentRatio",
        "judgment_ratio_query",
        "judgment_ratio_terms",
        "window_increase",
    )
    for name in names:
        assert name in manifest.__all__
    assert manifest.JUDGMENT_RATIOS is JUDGMENT_RATIOS
    assert manifest.judgment_ratio_query is judgment_ratio_query
    assert manifest.judgment_ratio_terms is judgment_ratio_terms
    assert manifest.window_increase is window_increase
    assert manifest.JudgmentRatio is JudgmentRatio
