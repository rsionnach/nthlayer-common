"""spec.judgment_slo items: inline, $ref, embedded, and ownership (opensrm-a742).

Every rule here traces to the spec or to a ruling, not to the parser:

- CORE §5.1 and schema.json's JudgmentSLOItem (opensrm-2027): an item is an
  inline JudgmentSLOSpec or ``{$ref: path}`` to a standalone JudgmentSLO
  document. Either way it belongs to the manifest's ``spec.service.name``,
  compared as an exact string; an inline ``service`` may be omitted, is
  never empty, and when set must name the manifest's service; a standalone
  document must declare ``spec.service``.
- Rob, 2026-12-15: an inline item is named ``{service}-{judgment_type}`` and
  a manifest declares each judgment type once; ``service`` is optional on a
  template's items too; the embedded ``kind: JudgmentSLO`` document (the
  only form this parser read before a742) still loads, with a
  warning (EmbeddedJudgmentSLOWarning, a FutureWarning so that it shows);
  one ``$ref`` rule for OpenSLO and judgment documents
  (relative, may use ``../``, inside the load root, which defaults to the
  manifest's directory; absolute paths and URIs refused).

The judgment specs are the spec's own: the inline items of
examples/services/ai-gate.yaml and the standalone documents in
examples/judgment-slos/, read live; the negative documents are the spec's
n94, n95 and n96 fixtures.
"""
from __future__ import annotations

import copy
import shutil
import warnings
from pathlib import Path
from typing import Any

import pytest
import yaml
from conftest import opensrm_spec_dir

from nthlayer_common.manifest import EmbeddedJudgmentSLOWarning, ManifestLoadError, load_manifest

SPEC_V2 = opensrm_spec_dir() / "spec" / "v2"
AI_GATE = SPEC_V2 / "examples" / "services" / "ai-gate.yaml"
JUDGMENT_DOCS = SPEC_V2 / "examples" / "judgment-slos"
INVALID = SPEC_V2 / "tests" / "invalid"
OWNER = "refund-approver"


def _ai_gate() -> dict[str, Any]:
    """The spec's ai-gate manifest, with only its two inline judgment SLOs."""
    document = yaml.safe_load(AI_GATE.read_text())
    assert document["spec"]["service"]["name"] == OWNER, "spec example changed"
    document["spec"]["judgment_slo"] = [
        item for item in document["spec"]["judgment_slo"] if "$ref" not in item
    ]
    return document


def _inline(judgment_type: str) -> dict[str, Any]:
    (item,) = [i for i in _ai_gate()["spec"]["judgment_slo"] if i["judgment_type"] == judgment_type]
    return copy.deepcopy(item)


def _write(directory: Path, document: dict[str, Any], name: str = "service.yaml") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return path


def _with_items(items: list[Any]) -> dict[str, Any]:
    document = _ai_gate()
    document["spec"]["judgment_slo"] = items
    return document


def _copy_doc(source: Path, directory: Path) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copy(source, directory / source.name)
    return source.name


# Guards the parametrize lists below against reading as "nothing to test".
assert _ai_gate()["spec"]["judgment_slo"], "the ai-gate example lost its inline items"


# --- inline items --------------------------------------------------------------


def test_inline_items_are_named_service_dash_type(tmp_path):
    manifest = load_manifest(_write(tmp_path, _ai_gate()))

    assert [(s.name, s.judgment_type) for s in manifest.get_judgment_slos()] == [
        (f"{OWNER}-reversal_rate", "reversal_rate"),
        (f"{OWNER}-high_confidence_failure", "high_confidence_failure"),
    ]
    # JudgmentSLOSpec has no displayName, so an inline item has no description.
    assert [s.description for s in manifest.get_judgment_slos()] == [None, None]


def test_the_example_covers_both_inline_cases():
    """One item sets service, one omits it; the tests above rely on both."""
    items = _ai_gate()["spec"]["judgment_slo"]
    assert [item.get("service") for item in items] == [OWNER, None]


def test_a_non_string_service_name_is_not_shown_as_the_item_s(tmp_path):
    """spec.service.name: 123 (unquoted, so an int) against an item's "123":
    refused, and the message must not read '123' against '123'."""
    document = _ai_gate()
    document["spec"]["service"]["name"] = 123
    document["spec"]["judgment_slo"] = [{**_inline("reversal_rate"), "service": "123"}]

    with pytest.raises(ManifestLoadError, match=r"names service '123', but this manifest is service 123\."):
        load_manifest(_write(tmp_path, document))


@pytest.mark.parametrize(
    "service",
    [
        "payment-service",  # another service
        "Refund-Approver",  # exact string: no case folding (CORE §5.1)
        " refund-approver",  # no whitespace folding
        "refund-approver ",
    ],
)
def test_inline_item_naming_another_service_is_refused(tmp_path, service):
    item = _inline("reversal_rate")
    item["service"] = service

    with pytest.raises(ManifestLoadError, match="belongs to the manifest's service"):
        load_manifest(_write(tmp_path, _with_items([item])))


def test_spec_n96_inline_empty_service_is_refused():
    """An empty value is not an omitted one (CORE §5.1)."""
    with pytest.raises(ManifestLoadError, match="non-empty string"):
        load_manifest(INVALID / "n96-judgment-slo-inline-empty-service.yaml")


@pytest.mark.parametrize("service", [None, 7, ["refund-approver"], {"name": "refund-approver"}])
def test_inline_service_that_is_not_a_string_is_refused(tmp_path, service):
    item = _inline("reversal_rate")
    item["service"] = service

    with pytest.raises(ManifestLoadError, match="non-empty string"):
        load_manifest(_write(tmp_path, _with_items([item])))


def test_a_repeated_judgment_type_is_refused(tmp_path):
    first = _inline("reversal_rate")
    second = _inline("reversal_rate")
    second["target"]["maximum_reversal_rate"] = 0.1

    with pytest.raises(ManifestLoadError, match=r"repeats judgment_type 'reversal_rate'.*\[0\]"):
        load_manifest(_write(tmp_path, _with_items([first, second])))


def test_spec_falls_back_to_metadata_name_for_the_owner(tmp_path):
    """The parser's service name falls back to metadata.name; ownership and
    naming use the same name, so an item naming it loads."""
    document = _ai_gate()
    del document["spec"]["service"]["name"]
    assert document["metadata"]["name"] == OWNER

    manifest = load_manifest(_write(tmp_path, document))

    assert manifest.get_judgment_slos()[0].name == f"{OWNER}-reversal_rate"


# --- $ref items ----------------------------------------------------------------


def _ref_manifest(tmp_path: Path, owner: str, ref: str) -> Path:
    document = _with_items([{"$ref": ref}])
    document["metadata"]["name"] = owner
    document["spec"]["service"]["name"] = owner
    return _write(tmp_path / "services", document)


def test_ref_to_a_standalone_document_keeps_its_name(tmp_path):
    source = JUDGMENT_DOCS / "03-audit-sampling.yaml"
    spec_doc = yaml.safe_load(source.read_text())
    _copy_doc(source, tmp_path / "services")

    manifest = load_manifest(_ref_manifest(tmp_path, spec_doc["spec"]["service"], f"./{source.name}"))

    (slo,) = manifest.get_judgment_slos()
    assert (slo.name, slo.judgment_type, slo.source_ref) == (
        spec_doc["metadata"]["name"],
        "audit_sampling",
        f"./{source.name}",
    )


def test_ref_to_a_document_owned_by_another_service_is_refused(tmp_path):
    source = JUDGMENT_DOCS / "02-high-confidence-failure.yaml"
    assert yaml.safe_load(source.read_text())["spec"]["service"] != OWNER
    _copy_doc(source, tmp_path / "services")

    with pytest.raises(ManifestLoadError, match="belongs to the manifest's service"):
        load_manifest(_ref_manifest(tmp_path, OWNER, f"./{source.name}"))


@pytest.mark.parametrize(
    ("fixture", "refusal"),
    [
        ("n94-judgment-slo-document-without-service.yaml", "must declare spec.service"),
        ("n95-judgment-slo-document-empty-service.yaml", "non-empty string"),
    ],
)
def test_spec_negative_documents_are_refused_through_a_ref(tmp_path, fixture, refusal):
    owner = yaml.safe_load((INVALID / fixture).read_text())["metadata"]["name"].removesuffix(
        "-reversal-rate"
    )
    _copy_doc(INVALID / fixture, tmp_path / "services")

    with pytest.raises(ManifestLoadError, match=refusal):
        load_manifest(_ref_manifest(tmp_path, owner, f"./{fixture}"))


def test_ref_to_a_document_that_is_not_a_judgment_slo_is_refused(tmp_path):
    """An OpenSLO document is a $ref target too, but not here."""
    _write(tmp_path / "services", yaml.safe_load(AI_GATE.read_text()), "other.yaml")

    with pytest.raises(ManifestLoadError, match="kind JudgmentSLO") as caught:
        load_manifest(_ref_manifest(tmp_path, OWNER, "./other.yaml"))
    assert "spec.judgment_slo[0] ($ref './other.yaml')" in str(caught.value)


def _ref_to_edited_doc(tmp_path: Path, edit) -> Path:
    """$ref a copy of spec document 03, owned by OWNER, after *edit*."""
    document = yaml.safe_load((JUDGMENT_DOCS / "03-audit-sampling.yaml").read_text())
    document["spec"]["service"] = OWNER
    edit(document)
    _write(tmp_path / "services", document, "edited.yaml")
    return _ref_manifest(tmp_path, OWNER, "./edited.yaml")


def test_ref_to_a_document_of_another_api_version_is_refused(tmp_path):
    """schema.json JudgmentSLODocument: apiVersion const opensrm.nthlayer.io/v2."""
    path = _ref_to_edited_doc(tmp_path, lambda d: d.update(apiVersion="opensrm.nthlayer.io/v1"))

    with pytest.raises(ManifestLoadError, match="kind JudgmentSLO") as caught:
        load_manifest(path)
    assert "spec.judgment_slo[0] ($ref './edited.yaml')" in str(caught.value)


def test_a_document_without_judgment_type_names_the_spec_field(tmp_path):
    """A document carries judgment_type under spec (JudgmentSLODocument.spec
    is a JudgmentSLOSpec)."""
    path = _ref_to_edited_doc(tmp_path, lambda d: d["spec"].pop("judgment_type"))

    with pytest.raises(ManifestLoadError, match=r"missing spec\.judgment_type$"):
        load_manifest(path)


def test_a_document_without_metadata_name_names_the_item(tmp_path):
    path = _ref_to_edited_doc(tmp_path, lambda d: d["metadata"].pop("name"))

    with pytest.raises(
        ManifestLoadError, match=r"spec\.judgment_slo\[0\].*missing metadata\.name"
    ):
        load_manifest(path)


def _set_target_scalar(document: dict[str, Any]) -> None:
    document["spec"]["target"] = 5


def _drop_target_field(document: dict[str, Any]) -> None:
    document["spec"]["target"] = {}


@pytest.mark.parametrize(
    ("edit", "refusal"),
    [
        (lambda d: d["spec"].update(judgment_type="nonesuch"), "Unknown judgment_type"),
        (lambda d: d["spec"].update(service="someone-else"), "names service"),
        (lambda d: d["spec"].update(service=""), "non-empty string, not an empty string"),
        (lambda d: d["spec"].update(service=["refund-approver"]), "non-empty string, not a list"),
        (lambda d: d.update(spec=5), "spec must be a mapping"),
        (_set_target_scalar, "target must be a mapping"),
        (_drop_target_field, "missing target."),
        (lambda d: d["spec"]["target"].update(audit_completion_rate="lots"), "must be a number"),
    ],
    ids=[
        "type", "owner", "empty-owner", "list-owner", "spec-scalar",
        "target-scalar", "target-field", "target-value",
    ],
)
def test_errors_in_a_refd_document_keep_its_path_and_name(tmp_path, edit, refusal):
    """Once metadata.name is read, a $ref'd document's errors still say which
    item and which file (opensrm-9qks): the location is what the author
    needs to find it, the name alone is not."""
    document = yaml.safe_load((JUDGMENT_DOCS / "03-audit-sampling.yaml").read_text())
    assert "audit_completion_rate" in document["spec"]["target"], "spec document 03 changed"
    path = _ref_to_edited_doc(tmp_path, edit)

    with pytest.raises(ManifestLoadError, match=refusal) as caught:
        load_manifest(path)
    message = str(caught.value)
    assert "spec.judgment_slo[0] ($ref './edited.yaml')" in message
    assert f"'{document['metadata']['name']}'" in message


def test_errors_in_an_inline_item_name_its_location(tmp_path):
    item = _inline("reversal_rate")
    item["target"] = {}

    with pytest.raises(ManifestLoadError, match="missing target.") as caught:
        load_manifest(_write(tmp_path, _with_items([item])))
    assert f"spec.judgment_slo[0] '{OWNER}-reversal_rate'" in str(caught.value)


def test_ref_item_with_other_keys_is_refused(tmp_path):
    """The schema's Ref is {$ref}; an item cannot be a ref and a spec."""
    source = JUDGMENT_DOCS / "03-audit-sampling.yaml"
    _copy_doc(source, tmp_path / "services")
    document = _with_items([{"$ref": f"./{source.name}", "judgment_type": "audit_sampling"}])

    with pytest.raises(ManifestLoadError, match="no other keys"):
        load_manifest(_write(tmp_path / "services", document))


def test_one_document_reached_twice_repeats_its_type(tmp_path):
    source = JUDGMENT_DOCS / "03-audit-sampling.yaml"
    _copy_doc(source, tmp_path / "services")
    document = _with_items([{"$ref": f"./{source.name}"}, {"$ref": f"./{source.name}"}])

    with pytest.raises(ManifestLoadError, match="repeats judgment_type 'audit_sampling'"):
        load_manifest(_write(tmp_path / "services", document))


# --- the $ref path rule, both kinds --------------------------------------------


def _climbing_layout(tmp_path: Path) -> Path:
    """services/service.yaml $refs ../judgment-slos/03-audit-sampling.yaml,
    the spec's own layout."""
    _copy_doc(JUDGMENT_DOCS / "03-audit-sampling.yaml", tmp_path / "judgment-slos")
    return _ref_manifest(tmp_path, OWNER, "../judgment-slos/03-audit-sampling.yaml")


def test_a_climbing_ref_is_refused_under_the_default_root(tmp_path):
    with pytest.raises(ManifestLoadError, match="outside manifest directory"):
        load_manifest(_climbing_layout(tmp_path))


def test_a_climbing_ref_loads_inside_a_wider_root(tmp_path):
    manifest = load_manifest(_climbing_layout(tmp_path), ref_root=tmp_path)

    assert [s.judgment_type for s in manifest.get_judgment_slos()] == ["audit_sampling"]


def test_a_ref_leaving_the_wider_root_is_refused(tmp_path):
    """The root is wider than the manifest's directory, and the $ref climbs
    past it."""
    _copy_doc(JUDGMENT_DOCS / "03-audit-sampling.yaml", tmp_path / "judgment-slos")
    path = _ref_manifest(tmp_path / "team", OWNER, "../../judgment-slos/03-audit-sampling.yaml")

    with pytest.raises(ManifestLoadError, match="outside the load root"):
        load_manifest(path, ref_root=tmp_path / "team")
    assert load_manifest(path, ref_root=tmp_path).get_judgment_slos()


def test_a_root_that_does_not_contain_the_manifest_is_a_value_error(tmp_path):
    path = _climbing_layout(tmp_path)

    with pytest.raises(ValueError, match="does not contain the manifest"):
        load_manifest(path, ref_root=tmp_path / "judgment-slos")


@pytest.mark.parametrize(
    ("ref", "refusal"),
    [
        ("/etc/opensrm/03-audit-sampling.yaml", "absolute path"),
        ("C:/opensrm/03-audit-sampling.yaml", "absolute path"),
        ("https://example.com/03-audit-sampling.yaml", "is a URI"),
        ("file:///tmp/03-audit-sampling.yaml", "is a URI"),
        ("", "must not be empty"),
        ("./missing.yaml", "not found"),
        # Each is a ValueError inside urlsplit / Path.resolve; the refusal
        # still names the $ref (gate-2 edge-cases).
        ("//[x/03-audit-sampling.yaml", r"\$ref '//\[x/03-audit-sampling.yaml' is not a valid path"),
        ("a\0b.yaml", r"\$ref 'a\x00b.yaml' is not a valid path"),
    ],
)
def test_ref_paths_the_rule_refuses(tmp_path, ref, refusal):
    with pytest.raises(ManifestLoadError, match=refusal):
        load_manifest(_ref_manifest(tmp_path, OWNER, ref), ref_root=tmp_path)


def test_a_symlinked_ref_pointing_outside_the_root_is_refused(tmp_path):
    """Containment is checked on the resolved target, so a link inside the
    manifest's directory does not carry a $ref out of it."""
    outside = tmp_path / "elsewhere" / _copy_doc(JUDGMENT_DOCS / "03-audit-sampling.yaml", tmp_path / "elsewhere")
    path = _ref_manifest(tmp_path, OWNER, "./linked.yaml")  # services/service.yaml
    (path.parent / "linked.yaml").symlink_to(outside)

    with pytest.raises(ManifestLoadError, match="resolves outside manifest directory"):
        load_manifest(path)
    assert load_manifest(path, ref_root=tmp_path).get_judgment_slos()


def test_a_ref_that_is_not_a_string_is_refused(tmp_path):
    with pytest.raises(ManifestLoadError, match=r"\$ref must be a string"):
        load_manifest(_write(tmp_path, _with_items([{"$ref": 7}])))


def test_openslo_refs_follow_the_same_rule(tmp_path):
    """One rule for one keyword: a climbing spec.slo $ref loads inside a
    wider root and is refused under the default one."""
    openslo = copy.deepcopy(yaml.safe_load(AI_GATE.read_text())["spec"]["slo"][0])
    _write(tmp_path / "slos", openslo, "decision-latency.yaml")
    document = _ai_gate()
    document["spec"]["slo"] = [{"$ref": "../slos/decision-latency.yaml"}]
    path = _write(tmp_path / "services", document)

    with pytest.raises(ManifestLoadError, match="outside manifest directory"):
        load_manifest(path)
    manifest = load_manifest(path, ref_root=tmp_path)
    assert [s.source_ref for s in manifest.slos if s.judgment_type is None] == [
        "../slos/decision-latency.yaml"
    ]


# --- the embedded document (deprecated) ----------------------------------------


def _embedded(source: Path, service: str | None) -> dict[str, Any]:
    document = yaml.safe_load(source.read_text())
    if service is None:
        del document["spec"]["service"]
    else:
        document["spec"]["service"] = service
    return document


def test_an_embedded_document_loads_with_a_warning_naming_the_file(tmp_path):
    source = JUDGMENT_DOCS / "01-reversal-rate.yaml"
    path = _write(tmp_path, _with_items([_embedded(source, OWNER)]))

    with pytest.warns(EmbeddedJudgmentSLOWarning) as caught:
        manifest = load_manifest(path)

    (warning,) = caught.list
    assert str(warning.message).startswith(f"{path}: spec.judgment_slo[0] is an embedded")
    # Attributed to the code that loaded the manifest, not a library line.
    assert warning.filename == __file__
    (slo,) = manifest.get_judgment_slos()
    assert slo.name == yaml.safe_load(source.read_text())["metadata"]["name"]


def test_the_embedded_form_warning_shows_under_default_filters(tmp_path):
    """Python hides a DeprecationWarning outside __main__ by default; the
    warning exists to reach the people loading manifests, so it must not be
    one. Run in a fresh interpreter, whose filters are the defaults."""
    import json
    import subprocess
    import sys

    path = _write(tmp_path, _with_items([_embedded(JUDGMENT_DOCS / "01-reversal-rate.yaml", OWNER)]))
    script = (
        "import json, sys, warnings\n"
        "from nthlayer_common.manifest import load_manifest\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    load_manifest(sys.argv[2])\n"
        "print(json.dumps([w.category.__name__ for w in caught]))\n"
    )
    # A module (not -c): -c code runs as __main__, which the defaults show.
    (tmp_path / "probe.py").write_text(script)
    done = subprocess.run(
        [sys.executable, "-c", "import runpy, sys; runpy.run_path(sys.argv[1], run_name='probe')",
         str(tmp_path / "probe.py"), str(path)],
        capture_output=True, text=True, check=False,
    )

    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == ["EmbeddedJudgmentSLOWarning"]
    # Shown by default because it is a FutureWarning; a UserWarning would be
    # too, but would not say the form is going away.
    assert issubclass(EmbeddedJudgmentSLOWarning, FutureWarning)


def test_an_embedded_document_may_omit_its_service(tmp_path):
    document = _with_items([_embedded(JUDGMENT_DOCS / "01-reversal-rate.yaml", None)])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", EmbeddedJudgmentSLOWarning)
        manifest = load_manifest(_write(tmp_path, document))

    assert [s.judgment_type for s in manifest.get_judgment_slos()] == ["reversal_rate"]


def test_an_embedded_document_naming_another_service_is_refused(tmp_path):
    source = JUDGMENT_DOCS / "01-reversal-rate.yaml"
    assert yaml.safe_load(source.read_text())["spec"]["service"] != OWNER
    document = _with_items([_embedded(source, yaml.safe_load(source.read_text())["spec"]["service"])])

    with (
        warnings.catch_warnings(),
        pytest.raises(ManifestLoadError, match="belongs to the manifest's service"),
    ):
        warnings.simplefilter("ignore", EmbeddedJudgmentSLOWarning)
        load_manifest(_write(tmp_path, document))


def test_the_inline_form_raises_no_embedded_form_warning(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error", EmbeddedJudgmentSLOWarning)
        load_manifest(_write(tmp_path, _ai_gate()))


def test_an_inline_item_without_judgment_type_names_the_inline_field(tmp_path):
    """An inline item carries judgment_type at its top level; pointing at
    spec.judgment_type would steer the author to the deprecated wrapper."""
    item = _inline("reversal_rate")
    del item["judgment_type"]

    with pytest.raises(ManifestLoadError, match=r"spec\.judgment_slo\[0\] missing judgment_type$"):
        load_manifest(_write(tmp_path, _with_items([item])))


# --- templates -----------------------------------------------------------------


def test_a_template_item_without_service_belongs_to_the_extending_manifest(tmp_path):
    """CORE §5.1 compares after template expansion; Rob's ruling makes
    service optional on a template's items, which is how one template
    serves many services."""
    template = yaml.safe_load((SPEC_V2 / "examples" / "judgment-slo-template.yaml").read_text())
    template_name = template["metadata"]["name"]
    _write(tmp_path / "templates", template, f"{template_name}.yaml")
    manifest_doc = _ai_gate()
    del manifest_doc["spec"]["judgment_slo"]
    manifest_doc["spec"]["template"] = {"extends": f"template:default/{template_name}"}

    manifest = load_manifest(_write(tmp_path, manifest_doc))

    judgment_types = [s.judgment_type for s in manifest.get_judgment_slos()]
    assert judgment_types, "the template example declares judgment SLOs"
    assert [s.name for s in manifest.get_judgment_slos()] == [
        f"{OWNER}-{t}" for t in judgment_types
    ]


# --- refusals a $ref target can trigger (R5 provenance, opensrm-a742) ---------


def test_a_ref_naming_a_directory_is_refused(tmp_path):
    (tmp_path / "services" / "judgment-slos").mkdir(parents=True)

    with pytest.raises(ManifestLoadError, match="not found"):
        load_manifest(_ref_manifest(tmp_path, OWNER, "./judgment-slos"))


@pytest.mark.parametrize(
    ("content", "refusal"),
    [
        ("- judgment_type: reversal_rate\n", "is not a YAML object"),  # a list
        ("judgment_type: [unclosed\n", "Invalid YAML"),
    ],
)
def test_a_ref_to_a_document_that_is_not_a_yaml_mapping_is_refused(tmp_path, content, refusal):
    (tmp_path / "services").mkdir()
    (tmp_path / "services" / "doc.yaml").write_text(content)

    with pytest.raises(ManifestLoadError, match=refusal):
        load_manifest(_ref_manifest(tmp_path, OWNER, "./doc.yaml"))


def test_a_refd_document_with_a_pre_3c_placement_gets_the_fix_it_error(tmp_path):
    """Decision 3c moved audit_backlog_maximum_age out of audit_sampling's
    target (CORE §5.5; schema.json still declares the position in order to
    refuse it). The spec's 03 document with that bound added, reached by
    $ref, is refused with the same fix-it as an inline item."""
    source = JUDGMENT_DOCS / "03-audit-sampling.yaml"
    document = yaml.safe_load(source.read_text())
    document["spec"]["target"]["audit_backlog_maximum_age"] = "24h"
    _write(tmp_path / "services", document, source.name)

    with pytest.raises(ManifestLoadError, match="audit_backlog_maximum_age left audit_sampling"):
        load_manifest(_ref_manifest(tmp_path, document["spec"]["service"], f"./{source.name}"))


def test_parse_opensrm_v2_file_takes_the_same_ref_root():
    from nthlayer_common.manifest.parser.v2 import OpenSRMV2ParseError, parse_opensrm_v2_file

    with pytest.raises(OpenSRMV2ParseError, match="outside manifest directory"):
        parse_opensrm_v2_file(AI_GATE)
    manifest = parse_opensrm_v2_file(AI_GATE, ref_root=SPEC_V2 / "examples")
    assert [s.judgment_type for s in manifest.get_judgment_slos()] == [
        "reversal_rate", "high_confidence_failure", "audit_sampling",
    ]


# --- mixed forms and name collisions (R5 edge-cases / correctness MINORs) -----


@pytest.mark.parametrize("key", ["metadata", "kind", "apiVersion", "spec"])
def test_an_inline_item_with_a_document_key_is_refused_naming_both_forms(tmp_path, key):
    item = _inline("reversal_rate")
    item[key] = {"name": "x"} if key in ("metadata", "spec") else "JudgmentSLO"

    with pytest.raises(ManifestLoadError, match=f"has judgment_type.*and {key}"):
        load_manifest(_write(tmp_path, _with_items([item])))


def test_a_document_named_like_an_inline_item_is_refused(tmp_path):
    """The ruling's names are unique among inline items; a $ref'd document's
    metadata.name is the author's and could match one."""
    source = JUDGMENT_DOCS / "03-audit-sampling.yaml"
    document = yaml.safe_load(source.read_text())
    document["spec"]["service"] = OWNER
    document["metadata"]["name"] = f"{OWNER}-reversal_rate"
    _write(tmp_path, document, source.name)

    items = [_inline("reversal_rate"), {"$ref": f"./{source.name}"}]
    with pytest.raises(ManifestLoadError, match=rf"named '{OWNER}-reversal_rate', as is spec.judgment_slo\[0\]") as caught:
        load_manifest(_write(tmp_path, _with_items(items)))
    # The colliding item may be the deprecated embedded form, not a standalone
    # file: the fix names the field to change (opensrm-9qks).
    assert "Change the JudgmentSLO document's metadata.name" in str(caught.value)


def test_a_symlinked_manifest_takes_its_own_directory_as_ref_root(tmp_path):
    """$refs resolve beside the link (path.parent), so the root check reads
    the same directory."""
    real = _climbing_layout(tmp_path)  # services/service.yaml, ../judgment-slos/...
    link_dir = tmp_path / "linked"
    link_dir.mkdir()
    (link_dir / "service.yaml").symlink_to(real)
    _copy_doc(JUDGMENT_DOCS / "03-audit-sampling.yaml", tmp_path / "judgment-slos")

    manifest = load_manifest(link_dir / "service.yaml", ref_root=tmp_path)
    assert [s.judgment_type for s in manifest.get_judgment_slos()] == ["audit_sampling"]
    with pytest.raises(ManifestLoadError, match="outside manifest directory"):
        load_manifest(link_dir / "service.yaml", ref_root=link_dir)
