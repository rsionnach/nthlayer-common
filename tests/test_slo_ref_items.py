"""A $ref item in spec.slo carries no other key (opensrm-ku6i).

Expected behaviour follows OPENSRM-CORE-v2.md §4.1 and §5.1: a ``$ref`` item
in ``slo`` or ``judgment_slo`` carries no key other than ``$ref``, and an
implementation MUST reject one that does rather than ignore the key. The
judgment_slo side was already refused (test_judgment_slo_items.py); before
this, a spec.slo ``$ref`` item's sibling keys were silently dropped, so a
sibling latency-threshold annotation looked declared and was never read.

The negative fixtures are the spec's own: spec/v2/tests/invalid/n105-n108.
"""
from pathlib import Path

import pytest
import yaml
from conftest import opensrm_spec_dir

from nthlayer_common.manifest import ManifestLoadError, load_manifest
from nthlayer_common.manifest.openslo.parser import (
    LATENCY_THRESHOLD_ANNOTATION,
    OpenSLOParseError,
    parse_openslo_slos,
)

OPENSRM = opensrm_spec_dir()
V2 = OPENSRM / "spec" / "v2"
INVALID = V2 / "tests" / "invalid"

_SLO = {
    "apiVersion": "openslo/v1",
    "kind": "SLO",
    "metadata": {
        "name": "checkout-latency-p99",
        "annotations": {LATENCY_THRESHOLD_ANNOTATION: "300ms"},
    },
    "spec": {
        "service": "checkout-api",
        "objectives": [{"displayName": "99% under 300ms", "target": 0.99}],
    },
}


def _write_ref(tmp_path: Path) -> str:
    (tmp_path / "slos").mkdir()
    (tmp_path / "slos" / "checkout-latency-p99.yaml").write_text(yaml.safe_dump(_SLO))
    return "./slos/checkout-latency-p99.yaml"


def test_a_bare_ref_item_loads(tmp_path: Path):
    (slo,) = parse_openslo_slos([{"$ref": _write_ref(tmp_path)}], base_dir=tmp_path)
    assert (slo.name, slo.threshold_ms) == ("checkout-latency-p99", 300.0)


@pytest.mark.parametrize("siblings, named", [
    # spec n105: a sibling annotation block, with a valid bound.
    ({"metadata": {"annotations": {LATENCY_THRESHOLD_ANNOTATION: "500ms"}}}, "metadata"),
    # spec n106: a $ref beside a whole inline document.
    ({k: v for k, v in _SLO.items()}, "apiVersion, kind, metadata, spec"),
    # A null sibling is still a key.
    ({"metadata": None}, "metadata"),
])
def test_a_ref_item_with_other_keys_is_refused(tmp_path: Path, siblings, named):
    ref = _write_ref(tmp_path)
    good = {"$ref": ref}
    with pytest.raises(OpenSLOParseError) as caught:
        parse_openslo_slos([good, {"$ref": ref, **siblings}], base_dir=tmp_path)
    assert str(caught.value) == f"spec.slo[1]: a $ref item has no other keys, found {named}"


def test_the_siblings_are_refused_before_the_ref_is_opened(tmp_path: Path):
    # The item is wrong whatever it points at, so no file is read for it.
    with pytest.raises(OpenSLOParseError, match="no other keys"):
        parse_openslo_slos([{"$ref": "./missing.yaml", "x": 1}], base_dir=tmp_path)


# The spec's negative fixtures for the rule, both lists. Each is rejected by
# spec/v2/schema.json, and the loader must reject it too.
_SPEC_FIXTURES = [
    "n105-slo-ref-with-sibling-annotations.yaml",
    "n106-slo-ref-beside-inline-document.yaml",
    "n107-judgment-slo-ref-beside-inline-spec.yaml",
    "n108-judgment-slo-ref-with-sibling-key.yaml",
]
assert _SPEC_FIXTURES, "the spec fixture list must not be empty"


@pytest.mark.parametrize("name", _SPEC_FIXTURES)
def test_spec_negative_fixtures_are_refused_on_load(tmp_path: Path, name):
    path = INVALID / name
    assert path.is_file(), f"{path} is missing from the opensrm checkout"
    document = yaml.safe_load(path.read_text())
    # The loader requires metadata.labels.tier, which the schema does not, so
    # the fixture gains that one label and is otherwise the spec's own. The
    # $refs need not resolve: the item is refused before its file is opened.
    document["metadata"]["labels"] = {"tier": "standard"}
    (tmp_path / name).write_text(yaml.safe_dump(document, sort_keys=False))
    with pytest.raises(ManifestLoadError, match=r"\[0\]: a \$ref item has no other keys"):
        load_manifest(tmp_path / name)
