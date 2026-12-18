"""The schema-vs-parser seam: every shipped v2 archetype example must both
validate against ``spec/v2/schema.json`` AND parse to a ReliabilityManifest.

The divergence this file exists to catch (opensrm-ih0v): ``opensrm-6w9d``
made ``spec.service.type`` a required first-class field, and
``spec/v2/validate.sh`` went green on every archetype example. But
nthlayer-common's v2 parser still read ``metadata.labels.type`` and, failing
that, *inferred* ai-gate from the presence of ``judgment_slo`` — the exact
inversion 6w9d exists to correct. So the examples were simultaneously green
against the schema and red against the reference implementation, and nothing
in either test suite noticed, because no test crossed the two.

That is the whole point of this module: it is the only place where the
schema's verdict and the parser's verdict on the same bytes are compared.
Neither half alone would have caught it. Do not split them.

The fixtures are the live shipped examples, not copies — that is
load-bearing, exactly as in ``test_manifest_real_specs.py``. A copy could
co-evolve with a parser bug; these cannot.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest
import yaml
from conftest import opensrm_spec_dir

from nthlayer_common.manifest import ReliabilityManifest, load_manifest
from nthlayer_common.manifest.parser.v2 import OpenSRMV2ParseError, parse_opensrm_v2

# The spec checkout comes from tests/conftest.py: OPENSRM_SPEC_DIR, else the
# opensrm_spec_dir ini option (the sibling checkout). When it is missing,
# importing this module fails, so the module errors at collection. It used
# to skip itself, which left the suite green with the seam untested.
SPEC_V2_DIR = opensrm_spec_dir() / "spec" / "v2"
EXAMPLES_DIR = SPEC_V2_DIR / "examples" / "services"
SCHEMA_PATH = SPEC_V2_DIR / "schema.json"
# The examples $ref each other across directories (services/ai-gate.yaml
# names ../judgment-slos/03-audit-sampling.yaml), so they load with the
# examples tree as the $ref root, not the manifest's own directory
# (opensrm-a742, parser/_refs.py).
REF_ROOT = SPEC_V2_DIR / "examples"


def _archetype_paths() -> list[Path]:
    return sorted(p for p in EXAMPLES_DIR.iterdir() if p.suffix in (".yaml", ".yml"))


# Every parametrize list below is built from this. An examples directory
# with no examples in it must not read as "nothing to test".
assert _archetype_paths(), f"no archetype examples in {EXAMPLES_DIR}"


def _schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text())


@pytest.mark.parametrize("spec_path", _archetype_paths(), ids=lambda p: p.name)
def test_archetype_validates_against_schema(spec_path: Path):
    """Half one of the seam: the schema accepts the shipped example.

    This half already passed before opensrm-ih0v — validate.sh is green.
    It is here so that a future change breaking the schema half fails in
    the same file as the parser half, rather than only in opensrm's CI.
    """
    document = yaml.safe_load(spec_path.read_text())
    validator = jsonschema.Draft7Validator(_schema())
    errors = sorted(validator.iter_errors(document), key=lambda e: e.path)

    assert not errors, (
        f"{spec_path.name}: schema rejected a shipped example:\n"
        + "\n".join(f"  {list(e.path)}: {e.message}" for e in errors)
    )


# A LEDGER OF KNOWN SCHEMA-vs-PARSER DIVERGENCE.
#
# Each entry is an example that validates green against schema.json and is
# rejected by the reference parser — the exact seam this module exists to
# make visible. opensrm-ih0v fixed the service-type limb of it; the seven
# entries below trace to four separate root causes it uncovered on the way,
# each with its own bead.
#
# Two of those four causes are the same disease opensrm-6w9d and
# opensrm-ih0v cured:
# inference standing in for declaration. None of them is caught by
# spec/v2/validate.sh, which never resolves $refs and never consults a
# parser.
#
# strict=True is load-bearing. When a bead below lands, its example starts
# passing, the xfail becomes an XPASS, and the suite FAILS — forcing the
# entry's removal. Never downgrade these to plain skips: a skip rots
# silently into permanent missing coverage, which is precisely the failure
# mode that let the original divergence ship.
# Empty since opensrm-b0uy added the OpenSLO documents api.yaml $refs
# (opensrm-1qy1). Keep the mechanism for the next divergence.
_KNOWN_DIVERGENCE: dict[str, str] = {}


def _parse_case(path: Path) -> Any:
    reason = _KNOWN_DIVERGENCE.get(path.name)
    if reason is not None:
        return pytest.param(path, marks=pytest.mark.xfail(strict=True, reason=reason))
    return path


@pytest.mark.parametrize("spec_path", _archetype_paths(), ids=lambda p: p.name)
def test_archetype_declares_a_type_nthlayer_common_accepts(spec_path: Path):
    """ih0v's own contract, asserted on every shipped archetype.

    This is the one half of the seam that holds for all seven today, and it
    is deliberately independent of full parsing: every entry in
    ``_KNOWN_DIVERGENCE`` above is blocked on some *other* field, so without
    this test the module would consist entirely of xfails and assert nothing
    positive about the service type at all.

    What it pins: nthlayer-common's accepted type set is neither narrower
    than the spec's (which would reject valid manifests) nor wider (which
    would accept manifests validate.sh refuses).
    """
    declared = yaml.safe_load(spec_path.read_text())["spec"]["service"]["type"]

    manifest = ReliabilityManifest(
        name="probe", team="t", tier="critical", type=declared
    )

    assert manifest.type == declared, (
        f"{spec_path.name} declares type={declared!r}, which nthlayer-common "
        f"normalised to {manifest.type!r} — a shipped spec value must never "
        f"be treated as an alias"
    )


@pytest.mark.parametrize(
    "spec_path",
    [_parse_case(p) for p in _archetype_paths()],
    ids=lambda p: p.name,
)
def test_archetype_parses_with_declared_type(spec_path: Path):
    """Half two of the seam: the parser accepts the same bytes, and the
    ``type`` it produces is the one the manifest *declared* — not one it
    inferred from surrounding content.

    Asserting equality with the declared value (rather than merely that
    parsing succeeded) is what makes this a regression guard. The old
    ``_infer_service_type`` would have happily parsed ai-gate.yaml and
    returned ``ai-gate`` — by reading judgment_slo, not the field. Only
    comparing against the declared value distinguishes reading from guessing.
    """
    document = yaml.safe_load(spec_path.read_text())
    declared = document["spec"]["service"]["type"]

    manifest = load_manifest(spec_path, ref_root=REF_ROOT)

    assert manifest.type == declared, (
        f"{spec_path.name}: declared spec.service.type={declared!r} but "
        f"parser produced type={manifest.type!r}"
    )


# =============================================================================
# stream.yaml: each part the parser depends on, broken one at a time
# =============================================================================
#
# opensrm-n5rq gave stream.yaml its indicators and a valid tier, but no
# check in the spec repo reads them (validate.sh stays green whatever they
# say), and until opensrm-47tt the parser refused the file before reaching
# them. These are the mutations that gate could not run. Each takes the
# shipped file, changes one thing in memory and asserts the parser notices;
# the first test is the control, so a file that stopped loading for another
# reason cannot make the refusals pass.

STREAM = EXAMPLES_DIR / "stream.yaml"
_CUSTOM_SLO = "enrichment-consumer-lag"


def _stream_document() -> dict[str, Any]:
    return yaml.safe_load(STREAM.read_text())


def _stream_slo(document: dict[str, Any], name: str) -> dict[str, Any]:
    (slo,) = [s for s in document["spec"]["slo"] if s["metadata"]["name"] == name]
    return slo


def _tier_back_to_important(document: dict[str, Any]) -> None:
    document["metadata"]["labels"]["tier"] = "important"


def _rename_metric_source(document: dict[str, Any]) -> None:
    threshold = _stream_slo(document, _CUSTOM_SLO)["spec"]["indicator"]["spec"]["thresholdMetric"]
    threshold["metricSrc"] = threshold.pop("metricSource")


def _wrong_op(document: dict[str, Any]) -> None:
    (objective,) = _stream_slo(document, _CUSTOM_SLO)["spec"]["objectives"]
    assert objective["op"] == "lt"
    objective["op"] = "approximately"


def _remove_indicator(document: dict[str, Any]) -> None:
    del _stream_slo(document, _CUSTOM_SLO)["spec"]["indicator"]


def test_stream_example_loads_with_its_lag_slo_as_custom():
    manifest = parse_opensrm_v2(_stream_document())

    assert {slo.name: slo.slo_type for slo in manifest.slos} == {
        "enrichment-consumer-lag": "custom",
        "enrichment-throughput": "throughput",
    }
    assert manifest.tier == "standard"


# The tier is refused by the manifest model, the three SLO mutations by the
# parser.
@pytest.mark.parametrize(
    ("mutate", "refusal"),
    [
        (_tier_back_to_important, ValueError),
        (_rename_metric_source, OpenSRMV2ParseError),
        (_wrong_op, OpenSRMV2ParseError),
        (_remove_indicator, OpenSRMV2ParseError),
    ],
    ids=["tier_back_to_important", "rename_metric_source", "wrong_op", "remove_indicator"],
)
def test_stream_example_is_refused_once_mutated(mutate, refusal):
    document = _stream_document()
    mutate(document)

    with pytest.raises(refusal):
        parse_opensrm_v2(document)


# =============================================================================
# The OTHER schema seam: a DEFINITION against a PREDICATE
# =============================================================================
#
# Everything above compares the two verdicts on the same *documents*. This
# section compares the two statements of the *rule* itself.
#
# `is_valid_service_type` is documented as mirroring schema.json's
# ServiceType, and downstream code leans on that: nthlayer-generate asserts
# service-type validity through the predicate rather than the schema,
# because generate's CI has no opensrm checkout and a schema-based test
# would pytest.skip there — silently (opensrm-8qpd).
#
# That makes the parity load-bearing, and until now it was asserted only by
# a docstring. If the spec gains a seventh type, or tightens the extension
# pattern, the predicate can drift and every downstream test keeps passing
# while testing the wrong rule.
#
# The enum and pattern are READ FROM THE SCHEMA rather than hardcoded here,
# so a spec change fails this test instead of being absorbed by it.


def _service_type_definition() -> tuple[list[str], str]:
    """The six enum values and the extension pattern, straight from the spec."""
    branches = _schema()["definitions"]["ServiceType"]["oneOf"]
    enum = next(b["enum"] for b in branches if "enum" in b)
    pattern = next(b["pattern"] for b in branches if "pattern" in b)
    return enum, pattern


def test_valid_service_types_matches_the_schema_enum():
    """The six are the spec's six — no more, no fewer.

    Catches the drift that matters most: the spec adding or removing a
    standard type while nthlayer-common's set stays as it was.
    """
    from nthlayer_common.manifest.models import VALID_SERVICE_TYPES

    enum, _ = _service_type_definition()

    assert set(enum) == VALID_SERVICE_TYPES, (
        f"VALID_SERVICE_TYPES={sorted(VALID_SERVICE_TYPES)} but schema.json's "
        f"ServiceType enum is {sorted(enum)}"
    )


# Probes chosen to straddle every boundary in the rule: the enum itself, the
# extension branch and its near-misses, the alias values (which are inputs,
# never valid types), and the newline cases where regex engines disagree.
_PARITY_PROBES = [
    # enum
    "api", "worker", "stream", "ai-gate", "batch", "database",
    # extension branch — valid
    "x-web", "x-a", "x-ml", "x-edge-cache", "x-web-", "x-a1",
    # extension branch — near misses
    "x-", "x-1a", "x-Web", "X-web", "xweb", "x_web", "x-web!",
    # aliases: accepted as INPUT by resolve_service_type, never valid types
    "web", "background-job", "pipeline", "stream-processor",
    # the newline cases: `$` matches before a trailing newline in Python's
    # re but not in ECMA-262, which is why the predicate uses fullmatch and
    # the schema carries a `not: {pattern: "\n"}` guard
    "x-web\n", "x-we\nb", "\nx-web",
    # whitespace and empty
    " x-web", "x-web ", "", " ",
    # things that are not types at all
    "ml", "nonsense", "API", "Worker",
]


@pytest.mark.parametrize("value", _PARITY_PROBES, ids=lambda v: repr(v))
def test_predicate_agrees_with_the_schema_definition(value: str):
    """``is_valid_service_type`` accepts exactly what ServiceType accepts.

    Verified against the schema's own enum and pattern, applied the way a
    STRICT (ECMA-262) validator would: full-string match, and no newline
    anywhere. spec/v2/validate.sh runs the strict engine, so agreeing with
    the lax reading would let nthlayer-common accept manifests the spec's
    own gate refuses.
    """
    import re

    from nthlayer_common.manifest.models import is_valid_service_type

    enum, pattern = _service_type_definition()
    body = pattern.removeprefix("^").removesuffix("$")
    schema_accepts = value in enum or (
        re.fullmatch(body, value) is not None and "\n" not in value
    )

    assert is_valid_service_type(value) == schema_accepts, (
        f"{value!r}: schema {'accepts' if schema_accepts else 'rejects'} it, "
        f"is_valid_service_type says {is_valid_service_type(value)}"
    )


def test_aliases_resolve_to_something_the_schema_accepts():
    """Every alias target must itself be a valid type.

    SERVICE_TYPE_ALIASES is an nthlayer-common convenience with no standing
    in the spec, so nothing external checks it. An alias pointing at a value
    the schema rejects would silently produce invalid manifests from valid
    input — the write path most likely to go unnoticed, since the author
    wrote something the tool accepted.
    """
    from nthlayer_common.manifest.models import (
        SERVICE_TYPE_ALIASES,
        is_valid_service_type,
    )

    enum, _ = _service_type_definition()

    for alias, target in SERVICE_TYPE_ALIASES.items():
        assert is_valid_service_type(target), (
            f"alias {alias!r} -> {target!r}, which the schema rejects"
        )
        assert alias not in enum, (
            f"alias {alias!r} is also a standard type; it must not be aliased away"
        )


# --- required_traces[].emitted_by (Addendum A1 §8, opensrm-5vil) ------------


def _emitted_by_definition() -> dict[str, Any]:
    items = _schema()["definitions"]["Instrumentation"]["properties"]["required_traces"]["items"]
    return items["properties"]["emitted_by"]


def _instrumentation_block(path: Path) -> dict[str, Any]:
    """The example's own instrumentation block, unparsed.

    These tests parse the real block with the function under test, not
    load_manifest and not a shape written for the test.
    """
    return yaml.safe_load(path.read_text())["spec"]["instrumentation"]


def _parse_traces_by_name(block: dict[str, Any]) -> dict[str, Any]:
    from nthlayer_common.manifest.parser.v2 import _parse_instrumentation

    instrumentation = _parse_instrumentation(block)
    return {t.span_name: t for t in instrumentation.required_traces}


def test_trace_emitters_match_the_schema_enum():
    from nthlayer_common.manifest.models import (
        DEFAULT_TRACE_EMITTER,
        VALID_TRACE_EMITTERS,
        RequiredTrace,
    )

    definition = _emitted_by_definition()
    assert set(definition["enum"]) == VALID_TRACE_EMITTERS
    assert definition["default"] == DEFAULT_TRACE_EMITTER
    # The dataclass default too: the parser always passes emitted_by, so
    # nothing else exercises it.
    assert RequiredTrace(span_name="x").emitted_by == definition["default"]


def test_ai_gate_example_declares_a_provider_span_and_defaults_the_rest():
    traces = _parse_traces_by_name(_instrumentation_block(EXAMPLES_DIR / "ai-gate.yaml"))
    assert traces["anthropic.model_request"].emitted_by == "provider"
    # refund.decide omits the field, so it takes the schema default.
    assert traces["refund.decide"].emitted_by == "application"


def test_full_example_declares_application_explicitly():
    block = _instrumentation_block(SPEC_V2_DIR / "examples" / "service-manifest-full.yaml")
    assert _parse_traces_by_name(block)["payment.authorise"].emitted_by == "application"


# Each value is outside the schema's enum, which matches exactly and by type:
# n93's unknown name, a case variant, the empty string, an explicit null, an
# unquoted YAML bool, and a list (unhashable, so it needs the isinstance guard).
@pytest.mark.parametrize(
    "value", ["sdk", "Provider", "", None, True, ["provider"]], ids=repr
)
def test_unknown_emitter_is_rejected(value: Any):
    from nthlayer_common.manifest.parser.v2 import OpenSRMV2ParseError

    # The ai-gate example's block, which parses (the test above), with only
    # emitted_by changed. "sdk" mirrors
    # opensrm/spec/v2/tests/invalid/n93-required-trace-unknown-emitter.yaml.
    block = _instrumentation_block(EXAMPLES_DIR / "ai-gate.yaml")
    trace = next(t for t in block["required_traces"] if t["span_name"] == "anthropic.model_request")
    trace["emitted_by"] = value

    with pytest.raises(OpenSRMV2ParseError, match="emitted_by"):
        _parse_traces_by_name(block)


# --- judgment_slo items: inline, $ref, and ownership (opensrm-a742) ---------
#
# CORE §5.1 (opensrm-2027): an item is an inline JudgmentSLOSpec or a $ref to
# a standalone JudgmentSLO document, and either way belongs to the manifest's
# service. An inline item is named {service}-{judgment_type} (Rob,
# 2026-12-15); a $ref'd document keeps its metadata.name. The expected names
# below follow from those rules and the example files, not from the parser.

FULL_EXAMPLE = REF_ROOT / "service-manifest-full.yaml"


def test_ai_gate_example_loads_its_three_judgment_slo_forms():
    manifest = load_manifest(EXAMPLES_DIR / "ai-gate.yaml", ref_root=REF_ROOT)

    assert [(s.name, s.judgment_type, s.source_ref) for s in manifest.get_judgment_slos()] == [
        # inline, service set (and equal to the manifest's)
        ("refund-approver-reversal_rate", "reversal_rate", None),
        # inline, service omitted
        ("refund-approver-high_confidence_failure", "high_confidence_failure", None),
        # $ref to judgment-slos/03-audit-sampling.yaml (metadata.name)
        ("refund-approver-audit", "audit_sampling", "../judgment-slos/03-audit-sampling.yaml"),
    ]


def test_ai_gate_example_is_refused_without_a_wider_ref_root():
    """The default root is the manifest's own directory, and the example's
    ../ $ref leaves it."""
    from nthlayer_common.manifest import ManifestLoadError

    with pytest.raises(ManifestLoadError, match="outside manifest directory"):
        load_manifest(EXAMPLES_DIR / "ai-gate.yaml")


def test_full_example_loads_with_its_refd_openslo_document():
    """spec.slo $refs ./slos/payment-availability.yaml (opensrm-b0uy) and
    lists payment-latency-p99 inline."""
    manifest = load_manifest(FULL_EXAMPLE, ref_root=REF_ROOT)

    classical = [s for s in manifest.slos if s.judgment_type is None]
    assert [s.name for s in classical] == ["payment-availability", "payment-latency-p99"]


def _appended_slo_paths(spec: dict) -> list[str]:
    """spec.template.overrides.slo[].append paths: CORE §9's example verb,
    illustrated rather than specified (AUTHORING §4.8), so nothing else
    checks that they resolve (opensrm-8ykh)."""
    overrides = ((spec.get("template") or {}).get("overrides") or {}).get("slo") or []
    paths = [entry.get("append") or [] for entry in overrides]
    # A string would be read one character at a time; CORE §9 writes a list.
    assert all(isinstance(p, list) for p in paths), f"overrides.slo append is not a list: {paths}"
    return [path for entry_paths in paths for path in entry_paths]


def _openslo_refs() -> list[tuple[Path, str, str]]:
    """Every spec.slo $ref, and every overrides.slo[].append path, in the v2
    examples, as (manifest, ref, owner).

    The owner is the manifest's spec.service.name; a template has none, so
    its refs belong to the service of each example that extends it
    (template:<namespace>/<metadata.name>, AUTHORING §4.8).
    """
    documents = {path: yaml.safe_load(path.read_text()) for path in sorted(REF_ROOT.rglob("*.yaml"))}
    refs = []
    for path, document in documents.items():
        spec = document.get("spec") or {}
        # overrides sit on the extending ServiceManifest (template.extends),
        # never on a template (one level, CORE §9), so the owner is its own.
        appended = _appended_slo_paths(spec)
        refs += [(path, ref, spec["service"]["name"]) for ref in appended]
        items = [i for i in spec.get("slo") or [] if isinstance(i, dict) and "$ref" in i]
        if not items:
            continue
        if document["kind"] == "ServiceManifestTemplate":
            meta = document["metadata"]
            name = f"template:{meta['namespace']}/{meta['name']}"
            owners = [
                d["spec"]["service"]["name"]
                for d in documents.values()
                if ((d.get("spec") or {}).get("template") or {}).get("extends") == name
            ]
        else:
            owners = [spec["service"]["name"]]
        # A template nobody extends would otherwise drop its refs silently.
        assert owners, f"{path.name}: no example extends this template, so its $refs have no owner"
        refs += [(path, item["$ref"], owner) for item in items for owner in owners]
    return refs


_OPENSLO_REFS = _openslo_refs()
assert _OPENSLO_REFS, "no spec.slo $ref or overrides.slo append found in the v2 examples"
# opensrm-b0uy added a document for each of these; the template's is only
# reachable through the example that extends it. payment-latency-p99 is
# template-extension.yaml's overrides.slo append (opensrm-8ykh).
assert {Path(ref).name for _, ref, _ in _OPENSLO_REFS} == {
    "payment-availability.yaml",
    "baseline-availability.yaml",
    "checkout-latency-p99.yaml",
    "payment-latency-p99.yaml",
}, _OPENSLO_REFS


@pytest.mark.parametrize(
    ("manifest", "ref", "owner"), _OPENSLO_REFS, ids=lambda v: getattr(v, "name", str(v))
)
def test_refd_openslo_documents_belong_to_their_service_and_say_what_they_promise(
    manifest: Path, ref: str, owner: str
):
    """Each spec.slo $ref names an OpenSLO v1 SLO (CORE §4.3) owned by the
    service that lists it, with an indicator to measure, and a target that
    matches the percent its displayName states. The document's
    objectives[].target is a ratio in (0, 1] (OpenSLO v1); the parsed
    SLODefinition holds it as a percent (0-100), so that is what is compared."""
    from nthlayer_common.manifest.openslo.parser import parse_openslo_slos

    (slo,) = parse_openslo_slos([{"$ref": ref}], base_dir=manifest.parent, ref_root=REF_ROOT)
    document = yaml.safe_load((manifest.parent / ref).read_text())

    # The examples name each document's file after its SLO.
    assert slo.name == Path(ref).stem
    assert document["spec"]["service"] == owner
    assert slo.good_query and slo.total_query
    (objective,) = document["spec"]["objectives"]
    stated = float(objective["displayName"].split("%", 1)[0])
    assert slo.target == pytest.approx(stated)


def test_full_example_judgment_slos_load():
    manifest = load_manifest(FULL_EXAMPLE, ref_root=REF_ROOT)

    assert [(s.name, s.judgment_type, s.source_ref) for s in manifest.get_judgment_slos()] == [
        ("payment-service-reversal_rate", "reversal_rate", None),
        (
            "payment-service-hcf",
            "high_confidence_failure",
            "./judgment-slos/02-high-confidence-failure.yaml",
        ),
    ]
