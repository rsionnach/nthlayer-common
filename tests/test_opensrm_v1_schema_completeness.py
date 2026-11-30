"""Every opensrm/v1 schema property is converted or reported (opensrm-pnmv).

Read from opensrm/spec/v1/schema.json, so a field the schema gains is caught
here rather than dropped silently by the converter. Both ways: the converter
may not claim a key the schema does not define.

A ``_SECTIONS`` key is a schema definition name, optionally followed by a
dotted path of inline properties (``"Instrumentation.events"`` is the
``events`` property of the ``Instrumentation`` definition; a ``[]`` suffix
names an array property's item object, ``"SLOs.openslo[]"``).
"""
import json

import pytest
from conftest import opensrm_spec_dir

from nthlayer_common.manifest.opensrm_v1 import _SECTIONS

V1_SCHEMA = opensrm_spec_dir() / "spec" / "v1" / "schema.json"
DEFINITIONS = json.loads(V1_SCHEMA.read_text())["definitions"]


def _deref(node: dict) -> dict:
    while "$ref" in node:
        node = DEFINITIONS[node["$ref"].removeprefix("#/definitions/")]
    return node


def _schema_properties(section: str) -> set[str]:
    """The property names the schema defines at *section*; KeyError if it does not resolve."""
    head, *rest = section.split(".")
    node = _deref(DEFINITIONS[head])
    for key in rest:
        items = key.endswith("[]")  # "openslo[]" is the item object of the openslo array
        node = _deref(node["properties"][key.removesuffix("[]")])
        if items:
            node = _deref(node["items"])
    return set(node.get("properties", {}))


def test_the_v1_schema_is_present_and_the_sections_are_not_vacuous():
    # Every section resolving in the schema is asserted per section below.
    assert V1_SCHEMA.is_file()
    assert len(_SECTIONS) == 24


# Guards: each collection-time parametrize source is asserted non-empty at
# import, so an empty list fails here, named, rather than relying only on
# pyproject's fail_at_collect. Round 0's unguarded_parametrize check
# (nthlayer/scripts/r5_provenance_checks.py) requires them.
assert sorted(_SECTIONS), "empty parametrize source: sorted(_SECTIONS)"

@pytest.mark.parametrize("section", sorted(_SECTIONS))
def test_section_covers_the_schema_both_ways(section):
    converted, unmapped = _SECTIONS[section]
    assert not converted & set(unmapped)
    assert converted | set(unmapped) == _schema_properties(section), section


@pytest.mark.parametrize("definition", ["Spec", "Metadata", "SLOs", "JudgmentSLOs", "Contract",
                                        "Dependency", "Ownership", "Observability", "Instrumentation"])
def test_the_sections_the_spec_names_are_covered(definition):
    assert definition in _SECTIONS


@pytest.mark.parametrize("section", ["Ownership.pagerduty", "Dependency.expects",
                                     "Dependency.expects.latency", "Instrumentation.events",
                                     "SLOs.openslo[]"])
def test_the_inline_sections_the_converter_walks_are_covered(section):
    assert section in _SECTIONS
