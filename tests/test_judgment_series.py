"""The judgment series names (opensrm-l3rp), pinned to A1 §4.5."""

from test_threshold_series import _addendum_kinds, _addendum_names

import nthlayer_common.manifest as manifest
from nthlayer_common.manifest.judgment_series import (
    DECISION_CONFIDENCE_SERIES,
    DECISIONS_SERIES,
    OUTCOME_VALUE_LABEL,
    OUTCOMES_SERIES,
    REVERSALS_SERIES,
)

# Which §4.5 quantity each name is. Rows are matched by quantity, so a
# renamed row in the spec turns these tests red rather than passing.
_QUANTITY = {
    "Decisions": DECISIONS_SERIES,
    "Reversals": REVERSALS_SERIES,
    "Outcomes": OUTCOMES_SERIES,
    "Decision confidence": DECISION_CONFIDENCE_SERIES,
}


def test_names_are_the_addendum_names():
    names = _addendum_names()
    for quantity, name in _QUANTITY.items():
        assert name == names[quantity], quantity


def test_kinds_are_the_addendum_kinds():
    assert {q: _addendum_kinds()[q] for q in _QUANTITY} == {
        "Decisions": "counter",
        "Reversals": "counter",
        "Outcomes": "counter",
        "Decision confidence": "gauge",
    }


def test_a_counter_ends_total_and_a_gauge_does_not():
    # N2: `_total` on counters (and only counters).
    kinds = _addendum_kinds()
    for quantity, name in _QUANTITY.items():
        assert name.endswith("_total") == (kinds[quantity] == "counter"), name


def test_every_name_uses_the_nthlayer_prefix():
    # N1: a series OpenSRM defines uses nthlayer_, and so not gen_ai_.
    for name in _QUANTITY.values():
        assert name.startswith("nthlayer_"), name


def test_exported_from_the_manifest_package():
    for attr in (
        "DECISIONS_SERIES", "REVERSALS_SERIES", "OUTCOMES_SERIES",
        "OUTCOME_VALUE_LABEL", "DECISION_CONFIDENCE_SERIES",
    ):
        assert attr in manifest.__all__
    assert manifest.DECISIONS_SERIES is DECISIONS_SERIES
    assert manifest.REVERSALS_SERIES is REVERSALS_SERIES
    assert manifest.OUTCOMES_SERIES is OUTCOMES_SERIES
    assert manifest.OUTCOME_VALUE_LABEL is OUTCOME_VALUE_LABEL
    assert manifest.DECISION_CONFIDENCE_SERIES is DECISION_CONFIDENCE_SERIES
