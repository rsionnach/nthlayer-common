"""The shared judgment ratio contract (opensrm-wo62.3).

Fixtures follow spec/v2/AUTHORING.md §4's judgment_slo example
(``service: refund-approver``, ``judgment_type: reversal_rate``,
``window: 7d``) and schema.json's Duration (``^[0-9]+(ms|s|m|h|d|w)$``).
"""

import pytest
import yaml
from test_judgment_series import _QUANTITY
from test_threshold_series import _ADDENDUM, _addendum_kinds

import nthlayer_common.manifest as manifest
from nthlayer_common.manifest import V2_JUDGMENT_SLO_TYPES, load_manifest
from nthlayer_common.manifest.judgment_series import (
    JUDGMENT_RATIOS,
    OUTCOME_VALUE_LABEL,
    JudgmentRatio,
    guarded_ratio,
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
    assert set(JUDGMENT_RATIOS) == {"reversal_rate", "outcomes"}


def test_reversal_rate_is_reversals_over_decisions_by_service():
    assert JUDGMENT_RATIOS["reversal_rate"] == JudgmentRatio(
        numerator=_QUANTITY["Reversals"],
        denominator=_QUANTITY["Decisions"],
        label="service",
    )


def test_every_ratio_divides_addendum_counters():
    by_name = {name: q for q, name in _QUANTITY.items()}
    kinds = _addendum_kinds()
    for kind, ratio in JUDGMENT_RATIOS.items():
        for series in (ratio.numerator, ratio.denominator):
            assert kinds[by_name[series]] == "counter", (kind, series)


def test_the_builders_select_on_the_ratio_label(monkeypatch):
    # The label is the table's, not a literal in the builder.
    import nthlayer_common.manifest.judgment_series as js

    monkeypatch.setattr(js, "JUDGMENT_RATIOS", {
        "reversal_rate": JudgmentRatio(_QUANTITY["Reversals"], _QUANTITY["Decisions"], "svc"),
    })
    numerator, denominator = js.judgment_ratio_terms("reversal_rate", SERVICE, WINDOW)
    assert denominator == 'sum(increase(nthlayer_decisions_total{svc="refund-approver"}[7d]))'
    assert '{service=' not in numerator


def test_guarded_ratio_drops_a_zero_denominator():
    # Generate divides its recorded series with this; no traffic, no sample.
    assert guarded_ratio("a:rec", "b:rec") == "a:rec / (b:rec > 0)"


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


@pytest.mark.parametrize("service", ["", "a\nb", "a\tb", "a\x00b", 123, None])
def test_a_service_that_is_not_a_printable_name_is_refused(service):
    # service="" selects series WITHOUT the label, not none; a control
    # character cannot sit in a PromQL string; a non-string is a parse slip.
    with pytest.raises(ValueError):
        window_increase("s", service, WINDOW)
    with pytest.raises(ValueError):
        judgment_ratio_query("reversal_rate", service, WINDOW)


def _srm_v1(tmp_path, name, window):
    # srm/v1's flat judgment SLO (as in test_target_unit_equivalence.py).
    # The parser takes window and name as written, unchecked.
    path = tmp_path / "svc.yaml"
    path.write_text(yaml.safe_dump({
        "apiVersion": "srm/v1",
        "kind": "ServiceReliabilityManifest",
        "metadata": {"name": name, "team": "payments", "tier": "critical"},
        "spec": {
            "type": "ai-gate",
            "slos": {"reversal_rate": {"target": 98.5, "window": window}},
        },
    }))
    manifest = load_manifest(path)
    (slo,) = [s for s in manifest.slos if s.judgment_type == "reversal_rate"]
    return manifest.name, slo.window


@pytest.mark.parametrize(
    ("name", "window"),
    [("svc", "1h30m"), ("svc", "0d"), ("svc", 30), ("svc", "P7D"), (123, "7d")],
)
def test_a_parsed_manifest_can_carry_values_the_builder_refuses(tmp_path, name, window):
    # The contract callers rely on: these load, and the builder raises
    # ValueError (never AttributeError), for the caller to report the SLO
    # as not evaluable.
    service, slo_window = _srm_v1(tmp_path, name, window)
    assert (service, slo_window) == (name, window)
    with pytest.raises(ValueError):
        judgment_ratio_query("reversal_rate", service, slo_window)


def test_a_parsed_manifest_with_a_duration_window_builds(tmp_path):
    service, slo_window = _srm_v1(tmp_path, "svc", "7d")
    assert judgment_ratio_query("reversal_rate", service, slo_window).count("[7d]") == 3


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
        "guarded_ratio",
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
    assert manifest.guarded_ratio is guarded_ratio


# --- outcomes (opensrm-90xp) ---------------------------------------------------
#
# A1 §4.5: the outcomes judgment SLO counts decisions whose outcome is correct
# or incorrect; one awaiting its outcome, or resolved indeterminate, is in
# neither count. Read from the collector's counter of nthlayer.outcome events
# (N5). The service is copied from spec/v2/examples/judgment-slos/
# 04-outcomes.yaml's metadata.name, the series' service label (N3).

OUTCOMES_SERVICE = "remediation-agent-outcomes"
OUTCOMES_WINDOW = "30d"
INCORRECT = (
    'sum(increase(nthlayer_outcomes_total'
    '{service="remediation-agent-outcomes",outcome_value="incorrect"}[30d]))'
)
RESOLVED = (
    'sum(increase(nthlayer_outcomes_total'
    '{service="remediation-agent-outcomes",outcome_value=~"correct|incorrect"}[30d]))'
)


# A1 §4.3's attribute table columns: Attribute, Type, Req., Description.
_VALUES_COLUMN = 3


def _outcome_value_row() -> list[str]:
    """A1 §4.3's attribute row for nthlayer.outcome.value."""
    text = _ADDENDUM.read_text(encoding="utf-8")
    rows = [line for line in text.splitlines() if line.startswith("| `nthlayer.outcome.value`")]
    assert len(rows) == 1, f"one nthlayer.outcome.value row expected in {_ADDENDUM}"
    return [c.strip() for c in rows[0].strip("|").split("|")]


def test_outcome_values_are_the_addendum_values():
    # The matchers name A1 §4.3's values; indeterminate is the one left out.
    values = _outcome_value_row()[_VALUES_COLUMN]
    assert "`correct`, `incorrect`, `indeterminate`" in values


def test_the_outcome_label_is_n3s_name_for_the_attribute():
    # N3: the attribute without the nthlayer. prefix, dots as underscores.
    attribute = _outcome_value_row()[0].strip("`")
    assert attribute.removeprefix("nthlayer.").replace(".", "_") == OUTCOME_VALUE_LABEL


def test_outcomes_is_incorrect_over_resolved_outcomes():
    assert JUDGMENT_RATIOS["outcomes"] == JudgmentRatio(
        numerator=_QUANTITY["Outcomes"],
        denominator=_QUANTITY["Outcomes"],
        label="service",
        numerator_matchers=(("outcome_value", "=", "incorrect"),),
        denominator_matchers=(("outcome_value", "=~", "correct|incorrect"),),
    )


def test_outcomes_query():
    assert judgment_ratio_query("outcomes", OUTCOMES_SERVICE, OUTCOMES_WINDOW) == (
        f"({INCORRECT} or (0 * {RESOLVED})) / ({RESOLVED} > 0)"
    )


def test_reversal_rate_has_no_matchers():
    # Its queries are byte for byte what they were before matchers existed.
    ratio = JUDGMENT_RATIOS["reversal_rate"]
    assert (ratio.numerator_matchers, ratio.denominator_matchers) == ((), ())


def test_a_matcher_value_is_escaped_like_the_service():
    assert window_increase("s", SERVICE, WINDOW, matchers=(("l", "=", 'x"y\\z'),)) == (
        'sum(increase(s{service="refund-approver",l="x\\"y\\\\z"}[7d]))'
    )


@pytest.mark.parametrize("operator", ["!=", "!~", "==", ""])
def test_a_matcher_operator_other_than_equal_or_match_is_refused(operator):
    with pytest.raises(ValueError):
        window_increase("s", SERVICE, WINDOW, matchers=(("l", operator, "v"),))
