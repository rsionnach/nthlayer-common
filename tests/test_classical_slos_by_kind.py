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


def test_an_slo_with_no_string_slo_type_is_skipped():
    """A non-string slo_type never matches and never raises."""
    manifest = load_manifest(FULL_EXAMPLE)
    target = next(s for s in manifest.slos if s.name == "payment-availability")
    target.slo_type = None

    assert manifest.get_classical_slos("availability") == []


@pytest.mark.parametrize("kind", ["", "   ", None, 1])
def test_a_kind_that_could_select_nothing_is_refused(manifest, kind):
    with pytest.raises(ValueError, match="kind must be a non-empty slo_type"):
        manifest.get_classical_slos(kind)


# The functions allowed to read ``.slo_type``: the helper itself, and the
# target-convention warning, which reads it after excluding judgment SLOs to
# label its message (it selects nothing). Keyed (module, qualified name).
SLO_TYPE_READERS = {
    ("manifest/models.py", "ReliabilityManifest.get_classical_slos"),
    ("manifest/target_validation.py", "_check_one"),
}


def _is_slo_type_name(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value == "slo_type"


def _slo_type_reads(source: str) -> list[tuple[int, str]]:
    """Every read of an ``.slo_type`` attribute in *source*, with the
    qualified name of the function it is in ("" at module level).

    Any read counts, not only a comparison: a comparison is easy to hide
    (``s.slo_type.strip().lower() == ...``, ``match s.slo_type``, a variable
    bound from it, a dict keyed by it, ``getattr(s, "slo_type")``), and each
    of those starts with a read this finds; so does naming it as a string
    (``getattr``, ``attrgetter``, ``vars(s)[...]``). Writes (``s.slo_type = ...``) and
    the ``slo_type=`` keyword that builds an SLODefinition are not reads.
    """
    tree = ast.parse(source)
    reads: list[tuple[int, str]] = []

    def visit(node: ast.AST, scope: list[str]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope = [*scope, node.name]
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "slo_type"
            and isinstance(node.ctx, ast.Load)
        ) or (
            # getattr(s, "slo_type"), attrgetter("slo_type"), vars(s)["slo_type"],
            # s.__dict__["slo_type"]: the name as a string, passed or subscripted.
            isinstance(node, ast.Call)
            and any(_is_slo_type_name(a) for a in node.args)
        ) or (
            isinstance(node, ast.Subscript) and _is_slo_type_name(node.slice)
        ):
            reads.append((node.lineno, ".".join(scope)))
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(tree, [])
    return reads


# Each hides a selection by kind from a comparison-only scan (edge-cases
# review, opensrm-5r2q). The guard must find a read in every one.
EVASIONS = {
    "bare": 's.slo_type == "availability"',
    "normalised": 's.slo_type.strip().lower() == "availability"',
    "casefold_in": 's.slo_type.casefold() in ("availability",)',
    "getattr": 'getattr(s, "slo_type") == "availability"',
    "bound": 't = s.slo_type\nt == "availability"',
    "match": 'match s.slo_type:\n    case "availability":\n        pass',
    "dict_key": "FAMILIES.get(s.slo_type)",
    "attrgetter": 'attrgetter("slo_type")(s) == "availability"',
    "vars": 'vars(s)["slo_type"] == "availability"',
    "dunder_dict": 's.__dict__["slo_type"] == "availability"',
}

assert sorted(EVASIONS), "empty parametrize source: sorted(EVASIONS)"


@pytest.mark.parametrize("name", sorted(EVASIONS))
def test_the_guard_finds_every_way_to_select_by_slo_type(name):
    source = "def pick(s):\n" + "\n".join(
        "    " + line for line in EVASIONS[name].splitlines()
    )
    assert _slo_type_reads(source) == [(2, "pick")]


def test_the_guard_ignores_writes_and_the_constructor_keyword():
    source = 's.slo_type = "latency"\nSLODefinition(name="a", slo_type="latency")\n'
    assert _slo_type_reads(source) == []


def test_common_reads_slo_type_only_where_allowed():
    """In nthlayer-common, ``.slo_type`` is read only by get_classical_slos()
    and the convention warning: a selection by kind goes through the helper.
    Consumers in other repos are not scanned here (a test in this repo reads
    only this repo); that seam is a front-door test."""
    sources = sorted(SRC.rglob("*.py"))
    assert sources, f"no sources under {SRC}"

    found = {
        (str(p.relative_to(SRC)), qualname, line)
        for p in sources
        for line, qualname in _slo_type_reads(p.read_text())
    }
    allowed_seen = {(module, qualname) for module, qualname, _ in found}

    stray = sorted(f for f in found if (f[0], f[1]) not in SLO_TYPE_READERS)
    assert stray == [], f"select SLOs by kind through get_classical_slos(): {stray}"
    # Both allowed readers still exist; a rename would otherwise leave a
    # stale entry that quietly allows a new reader of the same name.
    assert allowed_seen == SLO_TYPE_READERS
