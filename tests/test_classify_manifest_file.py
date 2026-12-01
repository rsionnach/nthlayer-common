"""classify_manifest_file(): manifest, not a manifest, or could not tell (opensrm-chd5).

is_manifest_file() used to wrap its read and parse in ``except Exception:
return False``, so a manifest named ``db.yaml`` whose YAML did not parse was
"not a manifest", exactly like a Kubernetes object, and every directory scan
built on it skipped the file without a word. Rob's ruling (2026-12-01):

- a three-state answer, so a scan can report the files it could not tell about;
- only the read (OSError) and the parse are guarded, and the file is decoded
  as UTF-8. The parse guard catches anything the decode or parse raises
  (ruling during the gate), since PyYAML raises more than YAMLError for bad
  content. Each type measured is pinned below: ValueError for an invalid date
  or ``!!int x`` (it includes UnicodeDecodeError), KeyError for ``!!bool x``,
  AttributeError for ``!!timestamp x``, IndexError for ``!!int ''`` and
  RecursionError for deep nesting;
- a file that does not parse is UNREADABLE only when its raw text contains
  "opensrm" or "srm/", otherwise NOT_MANIFEST; a file that cannot be read at
  all is UNREADABLE.

Fixture provenance. The format headers come from the specs, not from the
code under test: ``opensrm.nthlayer.io/v2`` is spec/v2/schema.json's
``apiVersion`` const and ``opensrm/v1`` is spec/v1/schema.json's;
``srm/v1`` has no schema in the spec repo and is the format NthLayer itself
defines (parser/v1.py). The valid manifest is spec/v2/examples/minimal.yaml,
the smallest manifest that schema accepts. ``a: [1, 2`` in a plain
``db.yaml`` is the shape measured in opensrm-ohs1. Every "does not parse"
fixture is checked to fail in PyYAML first, so a case cannot pass by
parsing.
"""

from __future__ import annotations

import builtins
import json
from pathlib import Path

import pytest
import yaml
from conftest import opensrm_spec_dir

from nthlayer_common.manifest import (
    ManifestFileKind,
    classify_manifest_file,
    is_manifest_file,
)
from nthlayer_common.manifest.parser import loader

SPEC = opensrm_spec_dir() / "spec"
MINIMAL_V2 = (SPEC / "v2" / "examples" / "minimal.yaml").read_text(encoding="utf-8")


def _api_version_consts(schema_path: Path) -> set[str]:
    """Every ``apiVersion`` const anywhere in a JSON schema."""
    found: set[str] = set()

    def walk(node):
        if isinstance(node, dict):
            api = node.get("apiVersion")
            if isinstance(api, dict) and isinstance(api.get("const"), str):
                found.add(api["const"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(json.loads(schema_path.read_text(encoding="utf-8")))
    return found


V2_API_CONSTS = _api_version_consts(SPEC / "v2" / "schema.json")
V1_API_CONSTS = _api_version_consts(SPEC / "v1" / "schema.json")
assert {"opensrm.nthlayer.io/v2"} == V2_API_CONSTS
assert {"opensrm/v1"} == V1_API_CONSTS
(V2_API,) = V2_API_CONSTS
(V1_API,) = V1_API_CONSTS
assert f"apiVersion: {V2_API}" in MINIMAL_V2

# A header for each format, then a body that does not parse.
API_VERSIONS = [V2_API, V1_API, "srm/v1"]

# Broken in a way PyYAML reports as yaml.YAMLError.
SYNTAX_ERROR = "metadata: [1, 2\n"
# Broken in ways PyYAML reports with something other than yaml.YAMLError.
NON_YAML_ERRORS = {
    "ValueError-date": "created: 2023-13-45\n",
    "ValueError-int": "count: !!int x\n",
    "KeyError-bool": "enabled: !!bool x\n",
    "AttributeError-timestamp": "created: !!timestamp x\n",
    "IndexError-int": "count: !!int ''\n",
    "RecursionError-depth": "deep: " + "[" * 5000 + "\n",
}

# Another tool's YAML that does not parse, carrying no marker.
FOREIGN_BROKEN = {
    "ohs1": "a: [1, 2\n",
    "helm": "{{- if .Values.x }}\nkey: {{ .Values.y }}\n{{- end }}\n",
}

assert API_VERSIONS
NON_YAML_ERROR_NAMES = sorted(NON_YAML_ERRORS)
assert NON_YAML_ERROR_NAMES
FOREIGN_BROKEN_NAMES = sorted(FOREIGN_BROKEN)
assert FOREIGN_BROKEN_NAMES


def _write(tmp_path: Path, name: str, content: str | bytes) -> Path:
    path = tmp_path / name
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path


def _assert_does_not_parse(content: str | bytes) -> None:
    with pytest.raises(Exception):  # noqa: B017 - any parse failure is the point
        text = content.decode("utf-8") if isinstance(content, bytes) else content
        yaml.safe_load(text)


def _assert_raises_named(name: str, content: str) -> None:
    """The fixture fails in PyYAML with exactly the type its name says."""
    expected = getattr(builtins, name.split("-")[0])
    with pytest.raises(expected) as raised:
        yaml.safe_load(content)
    assert not isinstance(raised.value, yaml.YAMLError)


# ---------------------------------------------------------------------------
# Does not parse, with a marker: UNREADABLE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("api_version", API_VERSIONS)
def test_syntax_error_under_a_manifest_header_is_unreadable(tmp_path, api_version):
    content = f"apiVersion: {api_version}\nkind: ServiceManifest\n{SYNTAX_ERROR}"
    _assert_does_not_parse(content)
    path = _write(tmp_path, "db.yaml", content)
    assert classify_manifest_file(path) is ManifestFileKind.UNREADABLE
    assert is_manifest_file(path) is False


def test_spec_manifest_with_a_syntax_error_is_unreadable(tmp_path):
    content = MINIMAL_V2 + "\nbroken: [1, 2\n"
    _assert_does_not_parse(content)
    path = _write(tmp_path, "db.yaml", content)
    assert classify_manifest_file(path) is ManifestFileKind.UNREADABLE


@pytest.mark.parametrize("name", NON_YAML_ERROR_NAMES)
def test_non_yaml_error_under_a_manifest_header_is_unreadable(tmp_path, name):
    content = MINIMAL_V2 + "\n" + NON_YAML_ERRORS[name]
    _assert_raises_named(name, content)
    path = _write(tmp_path, "db.yaml", content)
    assert classify_manifest_file(path) is ManifestFileKind.UNREADABLE


@pytest.mark.parametrize("name", NON_YAML_ERROR_NAMES)
def test_non_yaml_error_without_a_marker_is_not_a_manifest(tmp_path, name):
    content = NON_YAML_ERRORS[name]
    _assert_raises_named(name, content)
    path = _write(tmp_path, "values.yaml", content)
    assert classify_manifest_file(path) is ManifestFileKind.NOT_MANIFEST
    assert is_manifest_file(path) is False


def test_non_utf8_manifest_is_unreadable(tmp_path):
    content = MINIMAL_V2.encode("utf-8") + b"# caf\xe9\n"
    _assert_does_not_parse(content)
    path = _write(tmp_path, "db.yaml", content)
    assert classify_manifest_file(path) is ManifestFileKind.UNREADABLE


# ---------------------------------------------------------------------------
# Does not parse, no marker: NOT_MANIFEST
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", FOREIGN_BROKEN_NAMES)
def test_broken_yaml_without_a_marker_is_not_a_manifest(tmp_path, name):
    content = FOREIGN_BROKEN[name]
    _assert_does_not_parse(content)
    path = _write(tmp_path, "values.yaml", content)
    assert classify_manifest_file(path) is ManifestFileKind.NOT_MANIFEST


def test_non_utf8_without_a_marker_is_not_a_manifest(tmp_path):
    content = b"greeting: caf\xe9\n"
    _assert_does_not_parse(content)
    path = _write(tmp_path, "values.yaml", content)
    assert classify_manifest_file(path) is ManifestFileKind.NOT_MANIFEST


# ---------------------------------------------------------------------------
# Cannot be read: UNREADABLE
# ---------------------------------------------------------------------------


def test_dangling_symlink_is_unreadable(tmp_path):
    path = tmp_path / "db.yaml"
    path.symlink_to(tmp_path / "gone.yaml")
    assert classify_manifest_file(path) is ManifestFileKind.UNREADABLE
    assert is_manifest_file(path) is False


def test_directory_with_a_yaml_name_is_unreadable(tmp_path):
    path = tmp_path / "db.yaml"
    path.mkdir()
    assert classify_manifest_file(path) is ManifestFileKind.UNREADABLE


def test_permission_error_is_unreadable(tmp_path, monkeypatch):
    # Raised rather than set with chmod, which a root test runner ignores.
    path = _write(tmp_path, "db.yaml", MINIMAL_V2)

    def refuse(self):
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(Path, "read_bytes", refuse)
    assert classify_manifest_file(path) is ManifestFileKind.UNREADABLE


# ---------------------------------------------------------------------------
# Parses: decided by content, as before
# ---------------------------------------------------------------------------


def test_spec_minimal_manifest_under_a_plain_name_is_a_manifest(tmp_path):
    path = _write(tmp_path, "db.yaml", MINIMAL_V2)
    assert classify_manifest_file(path) is ManifestFileKind.MANIFEST
    assert is_manifest_file(path) is True


def test_kubernetes_object_is_not_a_manifest(tmp_path):
    path = _write(
        tmp_path,
        "deploy.yaml",
        "apiVersion: apps/v1\nkind: Deployment\nmetadata:\n  name: web\n",
    )
    assert classify_manifest_file(path) is ManifestFileKind.NOT_MANIFEST


@pytest.mark.parametrize("content", ["", "- a\n- b\n", "just a string\n"])
def test_empty_or_non_mapping_yaml_is_not_a_manifest(tmp_path, content):
    path = _write(tmp_path, "x.yaml", content)
    assert classify_manifest_file(path) is ManifestFileKind.NOT_MANIFEST


# ---------------------------------------------------------------------------
# By name and by suffix: no read
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["db.reliability.yaml", "service.yaml", "service.yml"])
def test_manifest_by_name_is_a_manifest_even_when_broken(tmp_path, name):
    # load_manifest then reports the real error for it.
    path = _write(tmp_path, name, "a: [1, 2\n")
    assert classify_manifest_file(path) is ManifestFileKind.MANIFEST


def test_other_suffix_is_not_a_manifest(tmp_path):
    path = _write(tmp_path, "db.json", MINIMAL_V2)
    assert classify_manifest_file(path) is ManifestFileKind.NOT_MANIFEST


# ---------------------------------------------------------------------------
# A bug in a format predicate is not hidden as "not a manifest"
# ---------------------------------------------------------------------------


def test_format_predicate_error_propagates(tmp_path, monkeypatch):
    def broken(data):
        raise RuntimeError("predicate bug")

    monkeypatch.setattr(loader, "is_opensrm_v2_format", broken)
    path = _write(tmp_path, "db.yaml", MINIMAL_V2)
    with pytest.raises(RuntimeError, match="predicate bug"):
        classify_manifest_file(path)
    with pytest.raises(RuntimeError, match="predicate bug"):
        is_manifest_file(path)


# ---------------------------------------------------------------------------
# Public API (hard rule 3: manifest/__init__.py's __all__ is the contract)
# ---------------------------------------------------------------------------


def test_new_names_are_in_manifest_all():
    from nthlayer_common import manifest

    assert {"classify_manifest_file", "ManifestFileKind"} <= set(manifest.__all__)
