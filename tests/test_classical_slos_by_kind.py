"""get_classical_slos(): select SLOs by kind without picking up judgment SLOs.

opensrm-5r2q (Rob, 2026-12-19, option A). A judgment SLO carries slo_type
"availability", because its indicator is a rate (SLODefinition's docstring),
so a consumer that selects by comparing slo_type gets judgment SLOs too unless
it remembers to exclude them. opensrm-wdhy found one that did not: a 5%
reversal limit simulated as 95% uptime. The typing stays; the guarded
selection becomes the easy path.

The fixture is the LIVE spec file opensrm/spec/v2/examples/service-manifest-full.yaml,
not a copy: it declares classical availability and latency SLOs and two
judgment SLOs (reversal_rate, high_confidence_failure) on one service, which is
exactly the mix the hazard needs. The expected names are written out from that
file, so the selection is checked against something this code did not write.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest
from conftest import opensrm_spec_dir

from nthlayer_common.manifest import load_manifest

FULL_EXAMPLE = opensrm_spec_dir() / "spec" / "v2" / "examples" / "service-manifest-full.yaml"

SRC = Path(__file__).resolve().parents[1] / "src" / "nthlayer_common"


@pytest.fixture(scope="module")
def manifest():
    return load_manifest(FULL_EXAMPLE)


def test_the_example_has_judgment_slos_typed_availability(manifest):
    """The premise, asserted first: without judgment SLOs whose slo_type is
    "availability", every exclusion test below would pass vacuously."""
    by_name = {s.name: s for s in manifest.slos}

    assert set(by_name) == {
        "payment-availability",
        "payment-latency-p99",
        "payment-service-reversal_rate",
        "payment-service-hcf",
    }
    for name in ("payment-service-reversal_rate", "payment-service-hcf"):
        assert by_name[name].is_judgment_slo()
        assert by_name[name].slo_type == "availability"


def test_availability_leaves_out_judgment_slos(manifest):
    assert [s.name for s in manifest.get_classical_slos("availability")] == [
        "payment-availability"
    ]


def test_latency_selects_the_latency_slo(manifest):
    assert [s.name for s in manifest.get_classical_slos("latency")] == [
        "payment-latency-p99"
    ]


@pytest.mark.parametrize("kind", ["Availability", " availability ", "AVAILABILITY\n"])
def test_kind_is_matched_without_regard_to_case_or_whitespace(manifest, kind):
    assert [s.name for s in manifest.get_classical_slos(kind)] == [
        "payment-availability"
    ]


def test_slo_type_is_matched_without_regard_to_case():
    """srm/v1 stores an explicit ``type`` as written (opensrm-kgec), so the
    SLO side is normalised as well as the argument. A fresh load, so the
    shared fixture is not mutated."""
    manifest = load_manifest(FULL_EXAMPLE)
    target = next(s for s in manifest.slos if s.name == "payment-availability")
    target.slo_type = " Availability"

    assert [s.name for s in manifest.get_classical_slos("availability")] == [
        "payment-availability"
    ]


def test_a_kind_no_slo_has_selects_nothing(manifest):
    assert manifest.get_classical_slos("throughput") == []


def test_judgment_is_not_a_kind(manifest):
    """"judgment" is not a valid slo_type (SLODefinition), so asking for it
    selects nothing; get_judgment_slos() is the way to judgment SLOs."""
    assert manifest.get_classical_slos("judgment") == []
    assert len(manifest.get_judgment_slos()) == 2


@pytest.mark.parametrize("kind", ["", "   ", None, 1])
def test_a_kind_that_could_select_nothing_is_refused(manifest, kind):
    with pytest.raises(ValueError, match="kind must be a non-empty slo_type"):
        manifest.get_classical_slos(kind)


def _slo_type_comparisons(path: Path) -> list[int]:
    """Lines in *path* that compare an ``.slo_type`` attribute directly."""
    tree = ast.parse(path.read_text(), filename=str(path))
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            if any(isinstance(o, ast.Attribute) and o.attr == "slo_type" for o in operands):
                lines.append(node.lineno)
    return lines


def test_common_selects_by_kind_only_through_the_helper():
    """No module in nthlayer-common compares ``<slo>.slo_type`` itself: a
    selection by kind goes through get_classical_slos(). Consumers in other
    repos are not scanned here (a test in this repo reads only this repo);
    that seam is a front-door test."""
    sources = sorted(SRC.rglob("*.py"))
    assert sources, f"no sources under {SRC}"

    hits = {
        str(p.relative_to(SRC)): lines
        for p in sources
        if (lines := _slo_type_comparisons(p))
    }

    assert hits == {}, f"compare slo_type through get_classical_slos(): {hits}"
