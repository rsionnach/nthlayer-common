"""The one ``$ref`` rule for v2 manifests (opensrm-a742).

``spec.slo`` (OpenSLO documents) and ``spec.judgment_slo`` (JudgmentSLO
documents) both accept ``{$ref: <path>}``, and both resolve it here, so the
format has one rule for one keyword (Rob, 2026-12-15):

- A ``$ref`` is a relative path, resolved from the manifest's directory.
- It may use ``../``, but the file it names must lie inside the load root.
- The root defaults to the manifest's own directory; a caller may pass a
  wider one (``load_manifest(..., ref_root=...)``), as the spec-example
  conformance test does with ``examples/``.
- Absolute paths and URIs are refused: neither is portable between the
  machine that wrote the manifest and the one loading it.

The spec does not yet state a path rule (opensrm-g0qq).
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any
from urllib.parse import urlsplit

import yaml

from nthlayer_common.manifest.parser._shapes import shape


def _is_uri(ref: str) -> bool:
    # A one-letter "scheme" is a Windows drive ("C:/x"), refused below as an
    # absolute path rather than here.
    return len(urlsplit(ref).scheme) > 1


def _is_absolute(ref: str) -> bool:
    return PurePosixPath(ref).is_absolute() or PureWindowsPath(ref).is_absolute()


def refuse_ref_siblings(item: dict[Any, Any], where: str, error: type[Exception]) -> None:
    """Refuse a ``$ref`` item that carries any other key (CORE §4.1, §5.1).

    Everything about the referenced SLO is in its document, so a key beside
    ``$ref`` is refused rather than ignored or merged. Both the ``slo`` and
    the ``judgment_slo`` loaders call this before opening the reference.
    """
    others = sorted(str(k) for k in item if k != "$ref")
    if others:
        raise error(f"{where}: a $ref item has no other keys, found {', '.join(others)}")


def load_ref(
    ref: Any,
    base_dir: Path | None,
    root: Path | None,
    error: type[Exception],
) -> dict[str, Any]:
    """Load the YAML mapping a ``$ref`` names, under the rule above.

    *root* None means *base_dir*. Raises *error* for every refusal, naming
    the ref.
    """
    if not isinstance(ref, str):
        raise error(f"$ref must be a string, not {shape(ref)}")
    if not ref:
        raise error("$ref must not be empty")
    try:
        is_uri = _is_uri(ref)
    except ValueError as exc:  # urlsplit: "//[x" is a malformed IPv6 host
        raise error(f"$ref '{ref}' is not a valid path: {exc}") from exc
    if is_uri:
        raise error(
            f"$ref '{ref}' is a URI; a $ref must be a relative file path"
        )
    if _is_absolute(ref):
        raise error(
            f"$ref '{ref}' is an absolute path; a $ref must be relative to "
            f"the manifest's directory"
        )
    if base_dir is None:
        raise error(f"Cannot resolve $ref '{ref}' — no base directory")

    load_root = base_dir if root is None else root
    try:
        resolved = (base_dir / ref).resolve()
    except ValueError as exc:  # an embedded NUL byte
        raise error(f"$ref '{ref}' is not a valid path: {exc}") from exc
    if not resolved.is_relative_to(load_root.resolve()):
        where = (
            "manifest directory"
            if root is None or root.resolve() == base_dir.resolve()
            else f"the load root {load_root}"
        )
        raise error(f"$ref '{ref}' resolves outside {where}")
    if not resolved.is_file():
        raise error(f"$ref '{ref}' not found at {resolved}")

    try:
        with open(resolved) as f:
            document = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise error(f"Invalid YAML in $ref '{ref}': {e}") from e

    if not isinstance(document, dict):
        raise error(f"$ref '{ref}' is not a YAML object")
    return document
