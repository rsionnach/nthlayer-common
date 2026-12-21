"""v2 fields the spec declares that the parser used to drop (opensrm-8i66).

Two members of one batch, each read against the spec rather than the parser:

- opensrm-tko8.2: the runbook and documentation pointers. v2's ``spec.owner``
  has no field for them; AUTHORING.md §7.2 moves them to
  ``metadata.annotations`` under ``opensrm.nthlayer.io/runbook`` and
  ``opensrm.nthlayer.io/documentation``, and the spec's migration example
  (examples/migration/api-full-v2.yaml) declares both. The parser now fills
  ``Ownership.runbook`` / ``.documentation`` from them, so a consumer reads one
  field whichever format the manifest was written in.
- opensrm-ecna: an outcomes judgment SLO's ``outcome_signal``, which
  schema.json's JudgmentSLOSpec requires for ``judgment_type: outcomes``
  (source: string, window: Duration). It is kept on
  ``SLODefinition.measurement.outcome_signal``.

The positive fixtures are the LIVE spec files, not copies, so a parser bug
cannot co-evolve with them. The negative cases come from the schema:
``annotations`` is a StringMap (``additionalProperties: {type: string}``), and
the outcomes branch's ``required`` and property types.
"""
from __future__ import annotations

import copy
from typing import Any

import pytest
import yaml
from conftest import opensrm_spec_dir

from nthlayer_common.manifest import OutcomeSignal
from nthlayer_common.manifest.parser.v2 import OpenSRMV2ParseError, parse_opensrm_v2

EXAMPLES = opensrm_spec_dir() / "spec" / "v2" / "examples"
MIGRATION = EXAMPLES / "migration" / "api-full-v2.yaml"
OUTCOMES = EXAMPLES / "judgment-slos" / "04-outcomes.yaml"

RUNBOOK = "opensrm.nthlayer.io/runbook"
DOCUMENTATION = "opensrm.nthlayer.io/documentation"


def _owner_only(annotations: Any) -> dict[str, Any]:
    """The smallest manifest the v2 parser loads, with *annotations*."""
    return {
        "apiVersion": "opensrm.nthlayer.io/v2",
        "kind": "ServiceManifest",
        "metadata": {"name": "svc", "labels": {"tier": "critical"}, "annotations": annotations},
        "spec": {
            "owner": {"group": "group:default/t"},
            "service": {"name": "svc", "type": "api"},
        },
    }


# --------------------------------------------------------------------------
# opensrm-tko8.2: runbook and documentation
# --------------------------------------------------------------------------


def test_the_migration_example_declares_both_pointers():
    """Asserted first, so a moved or emptied spec file fails here, named,
    instead of turning the next test into a check of two Nones."""
    annotations = yaml.safe_load(MIGRATION.read_text())["metadata"]["annotations"]

    assert annotations[RUNBOOK] == "https://wiki.example.com/payment-api-runbook"
    assert annotations[DOCUMENTATION] == "https://docs.example.com/payment-api"


def test_the_spec_example_fills_ownership_runbook_and_documentation():
    document = yaml.safe_load(MIGRATION.read_text())

    manifest = parse_opensrm_v2(document, base_dir=MIGRATION.parent)

    assert manifest.ownership is not None
    assert (manifest.ownership.runbook, manifest.ownership.documentation) == (
        "https://wiki.example.com/payment-api-runbook",
        "https://docs.example.com/payment-api",
    )
    # The annotations themselves are still passed through whole.
    assert manifest.annotations == document["metadata"]["annotations"]


@pytest.mark.parametrize(
    "annotations",
    [
        {},
        {"backstage.io/techdocs-ref": "dir:."},
        {RUNBOOK: ""},
        {DOCUMENTATION: ""},
    ],
    ids=["none", "other-keys-only", "empty-runbook", "empty-documentation"],
)
def test_no_pointer_is_none(annotations):
    """Absent, or the empty string (a valid StringMap value that points at
    nothing), leaves the field None."""
    manifest = parse_opensrm_v2(_owner_only(annotations), base_dir=None)

    assert manifest.ownership is not None
    assert (manifest.ownership.runbook, manifest.ownership.documentation) == (None, None)


def test_no_annotations_block_is_none():
    document = _owner_only({})
    del document["metadata"]["annotations"]

    manifest = parse_opensrm_v2(document, base_dir=None)

    assert manifest.ownership is not None
    assert (manifest.ownership.runbook, manifest.ownership.documentation) == (None, None)
    assert manifest.annotations == {}


def test_each_pointer_is_read_from_its_own_key():
    manifest = parse_opensrm_v2(
        _owner_only({RUNBOOK: "https://r.example", DOCUMENTATION: "https://d.example"}),
        base_dir=None,
    )

    assert manifest.ownership is not None
    assert manifest.ownership.runbook == "https://r.example"
    assert manifest.ownership.documentation == "https://d.example"


# One value per non-string type YAML can build: the schema's StringMap refuses
# every one of them.
NON_STRINGS = [7, 1.5, True, None, ["x"], {"x": 1}]
assert NON_STRINGS, "empty parametrize source: NON_STRINGS"


@pytest.mark.parametrize("key", [RUNBOOK, DOCUMENTATION])
@pytest.mark.parametrize("value", NON_STRINGS, ids=repr)
def test_a_non_string_pointer_is_refused(key, value):
    with pytest.raises(OpenSRMV2ParseError) as excinfo:
        parse_opensrm_v2(_owner_only({key: value}), base_dir=None)

    assert key in str(excinfo.value)


@pytest.mark.parametrize("annotations", [None, ["x"], "text", 7], ids=repr)
def test_annotations_that_are_not_a_mapping_are_refused(annotations):
    """schema.json ObjectMeta.annotations is a StringMap, an object."""
    with pytest.raises(OpenSRMV2ParseError) as excinfo:
        parse_opensrm_v2(_owner_only(annotations), base_dir=None)

    assert "metadata.annotations" in str(excinfo.value)


# --------------------------------------------------------------------------
# opensrm-ecna: outcome_signal on an outcomes judgment SLO
# --------------------------------------------------------------------------


def _ai_gate(judgment_spec: dict[str, Any]) -> dict[str, Any]:
    """A minimal ai-gate manifest carrying one inline judgment SLO, under the
    service the example document names (CORE §5.1)."""
    return {
        "apiVersion": "opensrm.nthlayer.io/v2",
        "kind": "ServiceManifest",
        "metadata": {"name": "svc", "labels": {"tier": "critical"}},
        "spec": {
            "owner": {"group": "group:default/t"},
            "service": {"name": judgment_spec["service"], "type": "ai-gate"},
            "judgment_slo": [judgment_spec],
        },
    }


def _outcomes_spec() -> dict[str, Any]:
    return yaml.safe_load(OUTCOMES.read_text())["spec"]


def test_the_outcomes_example_declares_an_outcome_signal():
    spec = _outcomes_spec()

    assert spec["judgment_type"] == "outcomes"
    assert spec["outcome_signal"] == {"source": "retrospective-analysis", "window": "1h"}


def test_the_spec_example_keeps_its_outcome_signal():
    manifest = parse_opensrm_v2(_ai_gate(_outcomes_spec()), base_dir=None)

    (slo,) = manifest.slos
    assert slo.measurement is not None
    assert slo.measurement.outcome_signal == OutcomeSignal(
        source="retrospective-analysis", window="1h"
    )


def test_the_outcome_wait_may_be_zero():
    """Duration is ``^[0-9]+(ms|s|m|h|d|w)$``: ``0s`` matches it."""
    spec = _outcomes_spec()
    spec["outcome_signal"]["window"] = "0s"

    (slo,) = parse_opensrm_v2(_ai_gate(spec), base_dir=None).slos

    assert slo.measurement is not None
    assert slo.measurement.outcome_signal == OutcomeSignal(
        source="retrospective-analysis", window="0s"
    )


def test_another_judgment_type_has_no_outcome_signal():
    """Only the outcomes branch defines it; the schema does not close the
    other branches, so a stray one is ignored, not kept."""
    reversal = yaml.safe_load(
        (EXAMPLES / "judgment-slos" / "01-reversal-rate.yaml").read_text()
    )["spec"]
    reversal["outcome_signal"] = {"source": "s", "window": "1h"}

    (slo,) = parse_opensrm_v2(_ai_gate(reversal), base_dir=None).slos

    assert slo.measurement is not None
    assert slo.measurement.outcome_signal is None


def _without(key: str) -> dict[str, Any]:
    spec = _outcomes_spec()
    del spec["outcome_signal"][key]
    return spec


def _with_signal(signal: Any) -> dict[str, Any]:
    spec = _outcomes_spec()
    spec["outcome_signal"] = signal
    return spec


def _without_signal() -> dict[str, Any]:
    spec = _outcomes_spec()
    del spec["outcome_signal"]
    return spec


# Each case breaks one rule of the schema's outcomes branch.
REFUSED = {
    "absent": (_without_signal, "outcome_signal"),
    "null": (lambda: _with_signal(None), "outcome_signal"),
    "a-string": (lambda: _with_signal("retrospective-analysis"), "outcome_signal"),
    "a-list": (lambda: _with_signal(["x"]), "outcome_signal"),
    "no-source": (lambda: _without("source"), "source"),
    "no-window": (lambda: _without("window"), "window"),
    "numeric-source": (
        lambda: _with_signal({"source": 5, "window": "1h"}), "source"),
    "spelled-window": (
        lambda: _with_signal({"source": "s", "window": "1 hour"}), "window"),
    "numeric-window": (
        lambda: _with_signal({"source": "s", "window": 3600}), "window"),
    "unitless-window": (
        lambda: _with_signal({"source": "s", "window": "60"}), "window"),
}
assert sorted(REFUSED), "empty parametrize source: sorted(REFUSED)"


@pytest.mark.parametrize("case", sorted(REFUSED))
def test_a_signal_the_schema_refuses_is_refused(case):
    build, named = REFUSED[case]
    spec = build()

    with pytest.raises(OpenSRMV2ParseError) as excinfo:
        parse_opensrm_v2(_ai_gate(copy.deepcopy(spec)), base_dir=None)

    assert named in str(excinfo.value)
