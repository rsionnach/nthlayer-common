"""
OpenSRM v2 format parser (apiVersion: opensrm.nthlayer.io/v2).

Parses ServiceManifest files per OPENSRM-CORE-v2 spec. Translates OpenSLO
v1 SLO documents and JudgmentSLO documents into a unified SLODefinition list.
Template inheritance resolved at parse time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import structlog
import yaml

from nthlayer_common.manifest.models import (
    DEFAULT_TRACE_EMITTER,
    V2_JUDGMENT_SLO_TYPES,
    V2_JUDGMENT_THRESHOLD_TYPES,
    VALID_METRIC_TYPES,
    VALID_TRACE_EMITTERS,
    APIRef,
    BreachAction,
    BreachSemantics,
    ContractPromise,
    DecisionValue,
    Dependency,
    DependencySLO,
    FailureCost,
    FallbackDeclaration,
    Instrumentation,
    JudgmentMeasurement,
    JudgmentThreshold,
    Outcomes,
    OutcomeSignal,
    Ownership,
    ProbeConfig,
    ReliabilityContract,
    ReliabilityManifest,
    RequiredEvent,
    RequiredLog,
    RequiredMetric,
    RequiredTrace,
    RevenueAttribution,
    SamplingConfig,
    SLODefinition,
    SourceFormat,
    StatisticalRequirements,
    StratifiedSample,
    ThresholdMeasurement,
    VolumeEstimate,
    resolve_service_type,
    valid_service_types_phrase,
)
from nthlayer_common.manifest.openslo.parser import (
    OpenSLOParseError,
    parse_openslo_slos,
)
from nthlayer_common.manifest.parser._refs import load_ref, refuse_ref_siblings
from nthlayer_common.manifest.parser._shapes import (
    require_entries,
    require_float,
    require_iterable,
    require_mapping,
    shape,
)
from nthlayer_common.manifest.target_validation import (
    JUDGMENT_TARGET_FIELDS,
    judgment_promise,
    judgment_target_percent,
)
from nthlayer_common.manifest.thresholds import (
    SEGMENTS_DEFAULT_WINDOW,
    SEGMENTS_METRIC_HINT,
    SEGMENTS_METRICS,
    THRESHOLD_REQUIRED_FIELDS,
    THRESHOLD_TYPE_FIELDS,
    check_outcome_signal,
    check_type_fields,
    normalise_bins,
    parse_bounds,
)

logger = structlog.get_logger()

# The tier a v2 manifest gets when metadata.labels.tier is absent (opensrm-ely6).
DEFAULT_V2_TIER = "standard"


class OpenSRMV2ParseError(Exception):
    """Error parsing OpenSRM v2 manifest."""


class DependencyTypeDeprecationWarning(UserWarning):
    """A v2 dependency declares ``type``, which v2 does not have.

    AUTHORING 7.5: "``type: database`` is carried by the entity ref kind
    (``resource:`` rather than ``component:``)", and the v2 schema's
    ``Dependency`` has no ``type`` property.

    No longer emitted: since opensrm-fyo4.3 the parser refuses the key with
    :class:`OpenSRMV2ParseError`, as it refuses ``criticality``. The class
    stays importable so a consumer that filters or catches it keeps working;
    it goes at the next major release.

    ``dependency`` is the dependency's name and ``declared_type`` the value
    written, so a caller can act on the warning without reading its text.
    """

    def __init__(self, dependency: str, declared_type: object) -> None:
        self.dependency = dependency
        self.declared_type = declared_type
        super().__init__(
            f"Dependency {dependency!r}: v2 has no 'type' key (AUTHORING 7.5); "
            f"the entity ref kind says what it is (resource: for a database, "
            f"cache or queue, component: for a service). 'type: "
            f"{declared_type}' is still read for now and will be refused in a "
            f"later release."
        )


def _found(value: Any) -> str:
    """What a refused value was, for an error message: a string quoted, so
    '' reads as '', anything else by its shape."""
    return repr(value) if isinstance(value, str) else shape(value)


def _mapping(value: Any, what: str) -> dict[str, Any]:
    """*value* if it is a mapping, else OpenSRMV2ParseError naming *what*.

    These positions are read with ``.get``; anything else used to end in a
    bare AttributeError or TypeError (opensrm-wo62.4.28).
    """
    return require_mapping(value, what, OpenSRMV2ParseError)


def _iterable(value: Any, what: str) -> Any:
    """*value* if a loop can walk it, else OpenSRMV2ParseError (see
    ``_shapes.require_iterable`` for what that admits, and why)."""
    return require_iterable(value, what, OpenSRMV2ParseError)


def _entries(value: Any, what: str) -> list[dict[str, Any]]:
    """*value* as a list of mappings, else OpenSRMV2ParseError."""
    return require_entries(value, what, OpenSRMV2ParseError)


def _rate(value: Any, what: str) -> float:
    """*value* as a float (see ``_shapes.require_float`` for what that
    admits, and why), else OpenSRMV2ParseError naming *what*."""
    return require_float(value, what, OpenSRMV2ParseError)


_SHOWN_LIMIT = 80


def _shown(value: Any) -> str:
    """*value* for an error message: its repr, cut to a line's length.

    A manifest can put anything where a number goes, and the message must
    survive it: a string of megabytes is cut, and an integer of thousands
    of digits (YAML's hex and binary integers have no length limit) has no
    repr at all, since Python refuses to print one.
    """
    try:
        text = repr(value)
    except ValueError:
        return "an integer too large to print"
    if len(text) > _SHOWN_LIMIT:
        return text[: _SHOWN_LIMIT - 3] + "..."
    return text


def _ratio(value: Any, what: str) -> Any:
    """*value* if it is schema.json's ``Ratio``, else OpenSRMV2ParseError.

    A Ratio is a number from 0 to 1, both included: not a string that
    spells one, not a boolean, not NaN, and not a percentage. *value* is
    returned as written. ``None`` is returned too: a key with no value has
    always read as undeclared, as an absent key does.

    The parser used to store whatever was written (opensrm-f0co). A string
    then crashed the comparison in ``validate_contracts()`` or passed it by
    accident, and a v1-style ``99.95`` was reported as 9995.0%.
    """
    if value is None:
        return None
    # NaN fails both comparisons, so it is refused with everything else
    # outside the range; an integer too large for a float compares as one.
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value <= 1:
        raise OpenSRMV2ParseError(
            f"{what} must be a ratio from 0 to 1 (0.999 for 99.9%), got {_shown(value)}"
        )
    return value


def is_opensrm_v2_format(data: dict[str, Any]) -> bool:
    """Check if data is in opensrm.nthlayer.io/v2 format."""
    return (
        data.get("apiVersion") == "opensrm.nthlayer.io/v2"
        and data.get("kind") == "ServiceManifest"
    )


def parse_opensrm_v2(
    data: dict[str, Any],
    source_file: str | None = None,
    base_dir: Path | None = None,
    ref_root: Path | None = None,
) -> ReliabilityManifest:
    """Parse opensrm.nthlayer.io/v2 format data into a ReliabilityManifest.

    Args:
        data: Parsed YAML data
        source_file: Original file path for provenance
        base_dir: Directory for resolving $ref paths (spec.slo and
            spec.judgment_slo)
        ref_root: Directory every $ref must resolve inside; None means
            base_dir (parser/_refs.py has the rule)
    """
    if not is_opensrm_v2_format(data):
        raise OpenSRMV2ParseError(
            "Invalid format. Expected apiVersion: opensrm.nthlayer.io/v2 "
            "and kind: ServiceManifest"
        )

    metadata = _mapping(data.get("metadata", {}), "metadata")
    spec = _mapping(data.get("spec", {}), "spec")

    # Required metadata
    name = metadata.get("name")
    if not name:
        raise OpenSRMV2ParseError("metadata.name is required")

    namespace = metadata.get("namespace", "default")

    # metadata.annotations is a StringMap (schema.json): read once here, as a
    # mapping, for the ownership pointers below and the manifest's own copy.
    annotations = _mapping(metadata.get("annotations", {}), "metadata.annotations")

    # Owner → team extraction
    owner = spec.get("owner", {})
    ownership = _parse_v2_owner(owner, annotations)
    if not ownership:
        raise OpenSRMV2ParseError("spec.owner is required in v2 manifests")

    team = ownership.team

    # Tier from labels
    labels = _mapping(metadata.get("labels", {}), "metadata.labels")
    # The v2 schema does not require labels.tier, so an absent label loads as
    # the middle tier rather than refusing a schema-valid manifest
    # (opensrm-ely6, Rob 2026-12-21). A label that is present but not a tier
    # is still refused, by ReliabilityManifest's tier check.
    tier = labels.get("tier", DEFAULT_V2_TIER)
    if tier is None or tier == "":
        raise OpenSRMV2ParseError(
            "metadata.labels.tier is empty. Set it to critical, high, standard or "
            "low, or leave it out for standard."
        )
    # labels is the schema's StringMap, so 0, false or 1 is a type error, not
    # an empty or unknown tier.
    if not isinstance(tier, str):
        raise OpenSRMV2ParseError(
            f"metadata.labels.tier must be a string, got {type(tier).__name__}."
        )

    # Service identity
    service = spec.get("service", {})
    # spec.service is type-bearing now, so a scalar here is reachable — via a
    # hand-written `service: api` or an overrides replace. `.get` on a str
    # raised AttributeError, which escapes even the loader's
    # (OpenSRMV2ParseError, ValueError).
    if not isinstance(service, dict):
        raise OpenSRMV2ParseError(
            f"spec.service must be a mapping, got {type(service).__name__}."
        )
    # The schema's ServiceIdentity requires name; a template is merged in
    # before this function runs, so a name it supplies is already here.
    # metadata.name is no fallback: a manifest that loaded through it failed
    # schema validation everywhere else (opensrm-xktw.1).
    service_name = service.get("name")
    if not isinstance(service_name, str) or not service_name:
        raise OpenSRMV2ParseError(
            "spec.service.name is required: a non-empty string, not "
            f"{_found(service_name)}. metadata.name is not used in its place."
        )
    description = service.get("description")

    # spec.service.type is a required first-class field (opensrm-6w9d).
    # It is READ, never inferred: the previous heuristic derived ai-gate
    # from the presence of judgment_slo, which inverts the spec's rule that
    # only an ai-gate may declare judgment SLOs — silently promoting a
    # misconfigured worker into ai-gate-only codepaths instead of letting
    # it be rejected. metadata.labels.type is no longer consulted.
    service_type = service.get("type")
    if not service_type:
        raise OpenSRMV2ParseError(
            "spec.service.type is required. Set it to one of: "
            f"{valid_service_types_phrase()}."
        )
    # Validate here as well as in ReliabilityManifest: an ABSENT type raised
    # the domain error above, while an INVALID one fell through to the
    # model's ValueError — so two spellings of the same authoring mistake
    # arrived as different exception types, and the ValueError escaped every
    # caller that catches only OpenSRMV2ParseError.
    authored_type = service_type  # as written; `service_type` stays raw from here
    resolved_type = resolve_service_type(service_type)
    if resolved_type is None:
        raise OpenSRMV2ParseError(
            f"Invalid type '{service_type}' in spec.service.type. "
            f"Must be one of: {valid_service_types_phrase()}."
        )
    service_type = resolved_type

    # schema.json's ServiceManifest.allOf forbids judgment_slo whenever
    # spec.service.type is present and is not 'ai-gate' — restoring v1 §11's
    # type-specific MUST, which v1's shipped schema never enforced.
    #
    # Enforced here as well as in the schema because deleting the old
    # ai-gate-from-judgment_slo inference only stops the RECLASSIFICATION;
    # without this the same manifest is merely mis-accepted as a worker
    # instead, and get_judgment_slos() still hands judgment SLOs to callers
    # for a service the spec says cannot have them.
    #
    # Presence, not truthiness: the schema's `judgment_slo: false` rejects
    # any value, so `judgment_slo: []` is invalid too.
    #
    # judgment_threshold shares the rule (schema.json ServiceManifest.allOf, opensrm-l33e).
    for judgment_key in ("judgment_slo", "judgment_threshold"):
        if judgment_key in spec and resolved_type != "ai-gate":
            raise OpenSRMV2ParseError(
                f"spec.{judgment_key} is only permitted on an 'ai-gate' service, "
                f"but spec.service.type is '{resolved_type}'. Judgment SLOs and "
                f"thresholds measure decision quality and are only meaningful on "
                f"a decision-making service. Remove the {judgment_key} block, or "
                f"declare the service as an ai-gate if it does make decisions."
            )

    # Parse classical SLOs (OpenSLO v1 documents)
    slos: list[SLODefinition] = []
    slo_block = spec.get("slo", [])
    if slo_block:
        try:
            slos.extend(parse_openslo_slos(slo_block, base_dir=base_dir, ref_root=ref_root))
        except OpenSLOParseError as e:
            raise OpenSRMV2ParseError(f"Error parsing OpenSLO documents: {e}") from e

    # Parse judgment SLOs (§5)
    judgment_slos = spec.get("judgment_slo", [])
    # `.get(key, default)` returns the VALUE when the key is present, so a
    # `judgment_slo:` line with a null or scalar value bypasses the default
    # and reaches the loop below. The schema types this as an array; without
    # the check, iterating None raised a bare TypeError that escaped every
    # caller's `except OpenSRMV2ParseError`.
    if not isinstance(judgment_slos, list):
        raise OpenSRMV2ParseError(
            f"spec.judgment_slo must be a list, got "
            f"{type(judgment_slos).__name__}."
        )
    slos.extend(
        _parse_judgment_items(judgment_slos, service_name, base_dir, ref_root, source_file)
    )

    # Parse judgment thresholds (§5.5) - bounds on error magnitudes, decision
    # 3c. Same list/element guards as judgment_slo above, for the same reason.
    thresholds_block = spec.get("judgment_threshold", [])
    if not isinstance(thresholds_block, list):
        raise OpenSRMV2ParseError(
            f"spec.judgment_threshold must be a list, got "
            f"{type(thresholds_block).__name__}."
        )
    # A manifest that extends a template has already had each entry parsed
    # against its own source by resolve_v2_template, so an error there names
    # the template or override; here every entry is located in the merged list.
    judgment_thresholds = _parse_threshold_entries("spec.judgment_threshold", thresholds_block)

    # Parse contracts (§6)
    contracts = _parse_contracts(spec.get("contracts", []))

    # Parse dependencies (§7)
    dependencies = _parse_dependencies(spec.get("dependencies", []))

    # Parse instrumentation (§8)
    instrumentation = _parse_instrumentation(spec.get("instrumentation"))

    # Parse outcomes (Missing Capabilities § 1) — business value mapping
    outcomes = _parse_outcomes(spec.get("outcomes"))

    # v2 has no spec.observability: AUTHORING 7.1 maps v1's block to
    # spec.instrumentation (metrics) or to nothing (dashboards, alerts,
    # tracing). Refused rather than read, as ely6 and fyo4.3 refuse the
    # other v1 keys v2 dropped (opensrm-xktw.1).
    if "observability" in spec:
        raise OpenSRMV2ParseError(
            "spec.observability is not a v2 field (AUTHORING 7.1). Declare "
            "required metrics and traces under spec.instrumentation, and put "
            "dashboard or alert links in metadata.annotations."
        )

    # Template ref (§9) — resolved before this function is called.
    # Store the original ref for provenance.
    template_ref = None
    template_block = spec.get("template", {})
    if template_block:
        template_ref = _mapping(template_block, "spec.template").get("extends")

    return ReliabilityManifest(
        name=service_name,
        team=team,
        tier=tier,
        type=resolved_type,
        authored_type=authored_type,
        namespace=namespace,
        description=description,
        labels=labels,
        annotations=annotations,
        slos=slos,
        judgment_thresholds=judgment_thresholds,
        dependencies=dependencies,
        ownership=ownership,
        observability=None,
        contracts=contracts,
        instrumentation=instrumentation,
        outcomes=outcomes,
        template_ref=template_ref,
        source_format=SourceFormat.OPENSRM_V2,
        source_file=source_file,
        raw_data=data,
    )


def parse_opensrm_v2_file(
    file_path: str | Path,
    ref_root: str | Path | None = None,
) -> ReliabilityManifest:
    """Parse an opensrm.nthlayer.io/v2 manifest file.

    Templates and $refs (OpenSLO and JudgmentSLO) are resolved relative to
    the file's directory; a $ref must resolve inside *ref_root*, which
    defaults to that directory (parser/_refs.py).
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Manifest file not found: {file_path}")

    try:
        with open(path) as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise OpenSRMV2ParseError(f"Invalid YAML in {file_path}: {e}") from e

    if not isinstance(data, dict):
        raise OpenSRMV2ParseError(f"Expected YAML object in {file_path}")

    # Resolve template before parsing
    data = resolve_v2_template(data, path.parent)

    return parse_opensrm_v2(
        data,
        source_file=str(path),
        base_dir=path.parent,
        ref_root=None if ref_root is None else Path(ref_root),
    )


# =============================================================================
# Owner Parsing
# =============================================================================


# The annotations v2 keeps the v1 ownership pointers in, since spec.owner has
# no field for them (AUTHORING.md §7.2, examples/migration/api-full-v2.yaml;
# the keys v1's converter writes, manifest/opensrm_v1.py). opensrm-tko8.2.
RUNBOOK_ANNOTATION = "opensrm.nthlayer.io/runbook"
DOCUMENTATION_ANNOTATION = "opensrm.nthlayer.io/documentation"


def _pointer_annotation(annotations: dict[str, Any], key: str) -> str | None:
    """The URL annotation *key* holds, or None when it is absent or empty.

    schema.json's StringMap makes every annotation value a string, so any
    other value is refused rather than coerced. The empty string is a valid
    value that points at nothing, so it reads as no pointer.
    """
    if key not in annotations:
        return None
    value = annotations[key]
    if not isinstance(value, str):
        raise OpenSRMV2ParseError(
            f"metadata.annotations['{key}'] must be a string, not {shape(value)}"
        )
    return value or None


def _parse_v2_owner(
    owner_data: dict[str, Any], annotations: dict[str, Any]
) -> Ownership | None:
    """Parse v2 spec.owner into Ownership.

    Backstage entity refs (group:namespace/name) are parsed to extract
    the team name. Ref resolution failure is a parse error. ``runbook`` and
    ``documentation`` come from *annotations* (the manifest's
    metadata.annotations), where v2 keeps them.
    """
    if not owner_data:
        return None
    owner_data = _mapping(owner_data, "spec.owner")

    group_ref = owner_data.get("group")
    if not group_ref:
        raise OpenSRMV2ParseError("spec.owner.group is required")

    # Extract team name from Backstage entity ref
    team = _resolve_backstage_ref(group_ref, "group")

    escalation_ref = owner_data.get("escalation")
    technical_contact_ref = owner_data.get("technical_contact")

    # Derive escalation name from ref if present
    escalation = None
    if escalation_ref:
        escalation = _resolve_backstage_ref(escalation_ref, "group")

    return Ownership(
        team=team,
        group_ref=group_ref,
        escalation=escalation,
        escalation_ref=escalation_ref,
        technical_contact_ref=technical_contact_ref,
        runbook=_pointer_annotation(annotations, RUNBOOK_ANNOTATION),
        documentation=_pointer_annotation(annotations, DOCUMENTATION_ANNOTATION),
    )


def _resolve_backstage_ref(ref: str, expected_kind: str | tuple[str, ...]) -> str:
    """Extract the name from a Backstage entity reference.

    Format: "kind:namespace/name" or "kind:name" (default namespace).
    *expected_kind* is one kind or a tuple of accepted kinds.
    Raises OpenSRMV2ParseError on invalid format.
    """
    kinds = (expected_kind,) if isinstance(expected_kind, str) else expected_kind
    formats = " or ".join(f"'{k}:namespace/name'" for k in kinds)
    if not isinstance(ref, str):
        raise OpenSRMV2ParseError(
            f"Invalid Backstage entity reference: {ref!r}. Expected a string of "
            f"the format {formats}, not {shape(ref)}"
        )
    if ":" not in ref:
        raise OpenSRMV2ParseError(
            f"Invalid Backstage entity reference: '{ref}'. Expected format: {formats}"
        )

    kind, rest = ref.split(":", 1)
    if kind not in kinds:
        raise OpenSRMV2ParseError(
            f"Expected {' or '.join(kinds)} reference, got '{kind}' in '{ref}'"
        )

    if "/" in rest:
        _namespace, name = rest.rsplit("/", 1)
    else:
        name = rest

    name = name.strip()
    if not name:
        raise OpenSRMV2ParseError(f"Empty name in Backstage reference: '{ref}'")

    return name


# =============================================================================
# Judgment SLO Parsing
# =============================================================================


# Fields a departing type carries besides target (schema JudgmentThresholdSpec),
# derived from the thresholds table so there is one source.
_THRESHOLD_OWN_FIELDS: dict[str, tuple[str, ...]] = {
    t: fields for t, fields in THRESHOLD_REQUIRED_FIELDS.items() if fields
}

# A pre-3c segments item names no rate, and the fix-it cannot guess one
# (CORE §5.5.1, opensrm-7zpz). The placeholder is not a metric, so a
# suggestion pasted unedited fails on `metric` rather than loading.
_METRIC_PLACEHOLDER = f"<choose one: {' | '.join(SEGMENTS_METRICS)}>"


def _render_threshold_block(entry: dict[str, Any]) -> str:
    """Render a judgment_threshold block, indented as a message example.

    yaml.safe_dump raises RepresenterError for values the dict API admits but
    YAML does not (a Decimal); fall back to repr so only OpenSRMV2ParseError
    ever leaves the caller.
    """
    try:
        text = yaml.safe_dump(
            {"judgment_threshold": [entry]}, default_flow_style=False, sort_keys=False
        )
    except yaml.YAMLError:
        text = f"judgment_threshold:\n- {entry!r}\n"
    return "".join(f"  {line}\n" for line in text.splitlines())


def _reject_pre_3c_placement(index: int, js_data: dict[str, Any]) -> None:
    """Fail a judgment_slo item that uses a placement decision 3c removed.

    Reads both item shapes - the schema's inline item, and a JudgmentSLO
    document ($ref'd or embedded; opensrm-a742, opensrm-wb6v) - so a manifest
    written for nthlayer-common 3.x gets the fix-it error whichever shape it
    used, instead of a KeyError or an unrelated 'missing metadata.name'.

    Raises only OpenSRMV2ParseError; any other odd shape (a non-string
    judgment_type, a scalar target or spec) falls through to
    the judgment SLO builders, which report it.
    """
    body = js_data.get("spec") if isinstance(js_data.get("spec"), dict) else js_data
    judgment_type = body.get("judgment_type")
    if not isinstance(judgment_type, str):
        return
    target = body.get("target") if isinstance(body.get("target"), dict) else {}
    where = f"spec.judgment_slo[{index}]"

    if judgment_type in V2_JUDGMENT_THRESHOLD_TYPES:
        # A loadable judgment_threshold entry. Only the type's required fields
        # carry over, each object filtered to the keys the closed entry defines
        # (CORE §5.5), so the suggestion never carries a key the threshold would
        # reject (measurement.method, a stray measurement on segments); `target`
        # becomes `bounds`.
        entry: dict[str, Any] = {"type": judgment_type}
        for field in _THRESHOLD_OWN_FIELDS.get(judgment_type, ()):
            if field == "metric":
                entry[field] = _METRIC_PLACEHOLDER
                continue
            if field not in body:
                continue
            value = body[field]
            allowed = THRESHOLD_TYPE_FIELDS[judgment_type].get(field)
            if allowed is not None and isinstance(value, dict):
                value = {k: v for k, v in value.items() if k in allowed}
            entry[field] = value
        entry["bounds"] = target
        fix_it_notes = ""
        if judgment_type == "segments":
            fix_it_notes = (
                "\n\nA segments threshold must name the rate it compares: "
                "replace the `metric` placeholder with "
                + SEGMENTS_METRIC_HINT
                + "."
            )
        measurement = entry.get("measurement")
        if judgment_type == "calibration" and not (
            isinstance(measurement, dict) and "bins" in measurement and "window" in measurement
        ):
            fix_it_notes += (
                "\n\nA calibration threshold requires `measurement` with `bins` "
                "and `window`; add one."
            )
        if "breach_actions" in body or "service" in body:
            fix_it_notes += (
                "\n\n`breach_actions` and `service` do not carry over: "
                "thresholds do not declare them."
            )
        raise OpenSRMV2ParseError(
            f"{where}: '{judgment_type}' is not a judgment SLO in OpenSRM v2 "
            f"(OPENSRM-CORE-v2 §5.5) - it bounds an error magnitude and has "
            f"no error budget. Move it to spec.judgment_threshold, renaming "
            f"'target' to 'bounds':\n\n"
            + _render_threshold_block(entry)
            + fix_it_notes
        )
    if judgment_type == "audit_sampling" and "audit_backlog_maximum_age" in target:
        suggested = {
            "type": "audit_backlog",
            "bounds": {"maximum_age": target["audit_backlog_maximum_age"]},
        }
        raise OpenSRMV2ParseError(
            f"{where}: audit_backlog_maximum_age left audit_sampling's target in "
            f"OpenSRM v2 (OPENSRM-CORE-v2 §5.5). Only the backlog bound moves; "
            f"audit_completion_rate stays in the audit_sampling target. "
            f"Declare the backlog as:\n\n" + _render_threshold_block(suggested)
        )


_JUDGMENT_DOCUMENT_KEYS = frozenset({"apiVersion", "kind", "metadata", "spec"})
_JUDGMENT_API_VERSION = "opensrm.nthlayer.io/v2"


def _parse_judgment_items(
    items: list[Any],
    service_name: str,
    base_dir: Path | None,
    ref_root: Path | None,
    source_file: str | None = None,
) -> list[SLODefinition]:
    """Parse spec.judgment_slo (CORE §5.1, opensrm-a742).

    An item is one of:

    - an inline JudgmentSLOSpec (the schema's form): named
      ``{service}-{judgment_type}``, its ``service`` optional;
    - ``{$ref: path}`` to a standalone ``kind: JudgmentSLO`` document, which
      must declare ``spec.service`` and keeps its ``metadata.name``.

    An embedded ``kind: JudgmentSLO`` document (an item with apiVersion,
    kind, metadata or spec), the only form this parser read before a742, is
    refused with the fix: the schema refuses it (CORE §5.1), and
    nthlayer-common 5.22 to 5.25 loaded it with a warning first (opensrm-wb6v).

    Every accepted form belongs to the manifest's service: a ``service`` that is set
    must equal *service_name* exactly. The schema cannot compare the two, so
    this is the check §5.1 asks implementations for. A manifest declares
    each judgment type once (Rob, 2026-12-15), which keeps the inline names
    unique among themselves; a document's metadata.name could still match
    one, so names are checked for repeats as well.
    """
    slos: list[SLODefinition] = []
    first_index_by_type: dict[str, int] = {}
    first_index_by_name: dict[str, int] = {}
    for index, item in enumerate(items):
        where = f"spec.judgment_slo[{index}]"
        # Guard the ELEMENTS too, not just the list. `judgment_slo: [null]`
        # used to reach a `.get` and leak AttributeError, escaping the
        # loader's (OpenSRMV2ParseError, ValueError).
        if not isinstance(item, dict):
            raise OpenSRMV2ParseError(
                f"{where} must be a mapping, got {type(item).__name__}."
            )
        document_keys = sorted(str(k) for k in item.keys() & _JUDGMENT_DOCUMENT_KEYS)
        if "$ref" in item:
            slo = _parse_judgment_ref(index, where, item, service_name, base_dir, ref_root)
        elif document_keys and "judgment_type" in item:
            # Neither form: an inline spec carries judgment_type at the top,
            # a document carries it under spec.
            raise OpenSRMV2ParseError(
                f"{where} has judgment_type, as an inline item does, and "
                f"{', '.join(document_keys)}, as a JudgmentSLO document does. "
                f"List the spec inline without {', '.join(document_keys)}, or "
                f"$ref a standalone document (CORE §5.1)."
            )
        elif document_keys:
            _reject_pre_3c_placement(index, item)
            in_file = f"{source_file}: " if source_file else ""
            raise OpenSRMV2ParseError(
                f"{in_file}{where} is an embedded `kind: JudgmentSLO` document, which "
                f"OpenSRM v2 does not allow (CORE §5.1): list the judgment SLO "
                f"inline (the document's spec: block, as the item itself) or "
                f"move the document to its own file and $ref it. Inline, its "
                f"name becomes '{service_name}-<judgment_type>'."
            )
        else:
            _reject_pre_3c_placement(index, item)
            slo = _judgment_slo_from_inline(item, service_name, where)

        # A type narrowing, not a check: every builder sets judgment_type
        # from _judgment_type, which returns a validated str.
        judgment_type = cast(str, slo.judgment_type)
        if judgment_type in first_index_by_type:
            raise OpenSRMV2ParseError(
                f"{where} repeats judgment_type '{judgment_type}' "
                f"(first at spec.judgment_slo[{first_index_by_type[judgment_type]}]). "
                f"A manifest declares each judgment type once."
            )
        first_index_by_type[judgment_type] = index
        # Only a string name can match an inline one; a document's other
        # names (which loaded before a742) may be unhashable.
        if isinstance(slo.name, str):
            if slo.name in first_index_by_name:
                raise OpenSRMV2ParseError(
                    f"{where} is named '{slo.name}', as is "
                    f"spec.judgment_slo[{first_index_by_name[slo.name]}]. Change "
                    f"the JudgmentSLO document's metadata.name (an inline item "
                    f"is named '{service_name}-<judgment_type>')."
                )
            first_index_by_name[slo.name] = index
        slos.append(slo)
    return slos


def _parse_judgment_ref(
    index: int,
    where: str,
    item: dict[str, Any],
    service_name: str,
    base_dir: Path | None,
    ref_root: Path | None,
) -> SLODefinition:
    """A ``{$ref: path}`` item: load the standalone JudgmentSLO document."""
    refuse_ref_siblings(item, where, OpenSRMV2ParseError)
    ref = item["$ref"]
    document = load_ref(ref, base_dir, ref_root, OpenSRMV2ParseError)
    ref_where = f"{where} ($ref '{ref}')"
    if (
        document.get("apiVersion") != _JUDGMENT_API_VERSION
        or document.get("kind") != "JudgmentSLO"
    ):
        raise OpenSRMV2ParseError(
            f"{ref_where} must name a document with apiVersion "
            f"{_JUDGMENT_API_VERSION} and kind JudgmentSLO, found "
            f"apiVersion {document.get('apiVersion')!r}, kind {document.get('kind')!r}"
        )
    _reject_pre_3c_placement(index, document)
    slo = _judgment_slo_from_document(document, service_name, ref_where)
    slo.source_ref = ref
    return slo


def _check_judgment_owner(
    js_spec: dict[str, Any],
    service_name: str,
    label: str,
    *,
    required: bool,
) -> None:
    """CORE §5.1: a judgment SLO in a manifest belongs to its service.

    Exact string equality, no case or whitespace folding; an empty string is
    not an omitted one.
    """
    if "service" not in js_spec:
        if required:
            raise OpenSRMV2ParseError(
                f"Judgment SLO {label} must declare spec.service: a standalone "
                f"JudgmentSLO document names the service it belongs to "
                f"(CORE §5.1)"
            )
        return
    owner = js_spec["service"]
    if not isinstance(owner, str) or not owner:
        found = "an empty string" if isinstance(owner, str) else shape(owner)
        raise OpenSRMV2ParseError(
            f"Judgment SLO {label}: service must be a non-empty string, not {found}"
        )
    if owner != service_name:
        raise OpenSRMV2ParseError(
            # repr, not quotes: spec.service.name: 123 (an int) must not read
            # as the item's "123".
            f"Judgment SLO {label} names service {owner!r}, but this manifest "
            f"is service {service_name!r}. A judgment SLO listed in a manifest "
            f"belongs to the manifest's service (CORE §5.1)"
        )


def _judgment_slo_from_inline(
    js_spec: dict[str, Any], service_name: str, where: str
) -> SLODefinition:
    """An inline JudgmentSLOSpec item, named ``{service}-{judgment_type}``."""
    judgment_type = _judgment_type(js_spec, where, field="judgment_type")
    _check_judgment_owner(js_spec, service_name, where, required=False)
    name = f"{service_name}-{judgment_type}"
    return _build_judgment_slo(
        name, judgment_type, js_spec, label=f"{where} '{name}'", description=None
    )


def _judgment_slo_from_document(
    data: dict[str, Any],
    service_name: str,
    where: str,
) -> SLODefinition:
    """A $ref'd ``kind: JudgmentSLO`` document, which must declare
    spec.service (CORE §5.1)."""
    js_spec = data.get("spec", {})
    js_metadata = data.get("metadata", {})
    # Mapping guards: a scalar spec/metadata/target otherwise leaked
    # AttributeError on `.get`, escaping every caller's except clause.
    if not isinstance(js_metadata, dict):
        raise OpenSRMV2ParseError(f"Judgment SLO {where}: metadata must be a mapping")

    name = js_metadata.get("name")
    if not name:
        raise OpenSRMV2ParseError(f"Judgment SLO {where} missing metadata.name")
    # From here on, the label names both where the item is and what it is
    # called, so a $ref'd document's errors keep its path (opensrm-9qks).
    label = f"{where} '{name}'"
    if not isinstance(js_spec, dict):
        raise OpenSRMV2ParseError(f"Judgment SLO {label} spec must be a mapping")

    judgment_type = _judgment_type(js_spec, label, field="spec.judgment_type")
    _check_judgment_owner(js_spec, service_name, label, required=True)
    return _build_judgment_slo(
        name, judgment_type, js_spec, label=label,
        description=js_metadata.get("displayName"),
    )


def _judgment_type(js_spec: dict[str, Any], label: str, *, field: str) -> str:
    """The validated judgment_type. *field* is where the author wrote it: an
    inline item at its top level, a document under spec."""
    judgment_type = js_spec.get("judgment_type")
    if not judgment_type:
        raise OpenSRMV2ParseError(f"Judgment SLO {label} missing {field}")
    if not isinstance(judgment_type, str) or judgment_type not in V2_JUDGMENT_SLO_TYPES:
        raise OpenSRMV2ParseError(
            f"Unknown judgment_type '{judgment_type}' in {label}. "
            f"Valid types: {', '.join(sorted(V2_JUDGMENT_SLO_TYPES))}"
        )
    return judgment_type


def _build_judgment_slo(
    name: str,
    judgment_type: str,
    js_spec: dict[str, Any],
    *,
    label: str,
    description: str | None,
) -> SLODefinition:
    """The SLODefinition for one judgment SLO, whichever form declared it.

    Handles the five standard types from §5.2. *label* is the item's
    location and name, for errors.
    """
    # Extract target value from type-specific target block
    target_data = js_spec.get("target", {})
    if not isinstance(target_data, dict):
        raise OpenSRMV2ParseError(f"Judgment SLO {label} target must be a mapping")
    target = _extract_judgment_target(judgment_type, target_data, label)

    # Measurement config
    measurement = _parse_judgment_measurement(judgment_type, js_spec, label)

    # Breach actions
    breach_actions = _parse_breach_actions(js_spec.get("breach_actions", []))

    # Statistical requirements
    stats = _parse_statistical_requirements(js_spec)

    # Window from measurement or default
    window = measurement.window if measurement.window else "30d"

    return SLODefinition(
        name=name,
        target=target,
        slo_type="availability",  # judgment SLOs track a rate; slo_type describes indicator shape
        window=window,
        judgment_type=judgment_type,
        measurement=measurement,
        breach_actions=breach_actions,
        statistical_requirements=stats,
        description=description,
    )


def _extract_judgment_target(
    judgment_type: str,
    target_data: dict[str, Any],
    label: str,
) -> float:
    """Extract the target value from a judgment SLO's target block.

    Each judgment type has a different target field name in the spec.
    """
    field_name = JUDGMENT_TARGET_FIELDS.get(judgment_type)
    if not field_name:
        raise OpenSRMV2ParseError(
            f"No target field mapping for judgment_type '{judgment_type}'"
        )

    value = target_data.get(field_name)
    if value is None:
        raise OpenSRMV2ParseError(
            f"Judgment SLO {label} missing target.{field_name}"
        )

    # No float() here — judgment_target_percent validates the type itself and
    # raises ValueError, whereas float() raised TypeError for None / dict /
    # list, a type this parser does not declare. Re-raised as this parser's own
    # error so a malformed target is indistinguishable in KIND from a missing
    # one, which is raised above [opensrm-ocvu].
    try:
        return judgment_target_percent(field_name, value)
    except ValueError as exc:
        raise OpenSRMV2ParseError(f"Judgment SLO {label}: {exc}") from exc


def _parse_judgment_measurement(
    judgment_type: str,
    spec: dict[str, Any],
    label: str,
) -> JudgmentMeasurement:
    """Parse measurement config from judgment SLO spec. *label* is the
    item's location and name, for errors."""
    m_data = _mapping(spec.get("measurement", {}), "Judgment SLO measurement")

    measurement = JudgmentMeasurement(
        source=m_data.get("source"),
        confidence_threshold=m_data.get("confidence_threshold"),
        bins=m_data.get("bins"),
        method=m_data.get("method"),
        window=m_data.get("window"),
        frequency=m_data.get("frequency"),
    )

    # Sampling config (audit_sampling type)
    sampling_data = spec.get("sampling")
    if sampling_data:
        sampling_data = _mapping(sampling_data, "Judgment SLO sampling")
        stratified = []
        for i, s in enumerate(
            _entries(sampling_data.get("stratified", []), "Judgment SLO sampling.stratified")
        ):
            stratified.append(StratifiedSample(
                segment=s.get("segment", ""),
                rate=_rate(s.get("rate", 0), f"Judgment SLO sampling.stratified[{i}].rate"),
            ))
        measurement.sampling = SamplingConfig(
            overall_rate=_rate(
                sampling_data.get("overall_rate", 0), "Judgment SLO sampling.overall_rate"
            ),
            stratified=stratified,
        )

    # outcome_signal (opensrm-ecna): the outcomes branch of schema.json's
    # JudgmentSLOSpec requires it. Other types do not define it, and the
    # schema leaves their objects open, so a stray one there is ignored.
    if judgment_type == "outcomes":
        if "outcome_signal" not in spec:
            raise OpenSRMV2ParseError(
                f"Judgment SLO {label}: outcomes requires outcome_signal "
                f"{{source, window}} (schema.json JudgmentSLOSpec)"
            )
        signal = spec["outcome_signal"]
        try:
            check_outcome_signal(signal)
        except ValueError as exc:
            raise OpenSRMV2ParseError(f"Judgment SLO {label}: {exc}") from exc
        measurement.outcome_signal = OutcomeSignal(
            source=signal["source"], window=signal["window"]
        )

    # No probe/segment_* parsing: only the stability and segments thresholds
    # use those keys, and they are parsed by _threshold_measurement.
    return measurement


def _parse_threshold_entries(prefix: str, entries: list[Any]) -> list[JudgmentThreshold]:
    """Parse a list of threshold entries, locating each as ``<prefix>[i]``."""
    parsed: list[JudgmentThreshold] = []
    for index, th_data in enumerate(entries):
        where = f"{prefix}[{index}]"
        if not isinstance(th_data, dict):
            raise OpenSRMV2ParseError(
                f"{where} must be a mapping, got {type(th_data).__name__}."
            )
        parsed.append(_parse_judgment_threshold(where, th_data))
    return parsed


def threshold_from_v2_entry(
    entry: Any, where: str = "judgment_threshold entry"
) -> JudgmentThreshold:
    """Parse one flat ``spec.judgment_threshold`` entry into a JudgmentThreshold.

    Public inverse of ``threshold_to_v2_entry`` (opensrm-908x), for consumers
    that receive entries outside a manifest - e.g. nthlayer-core's /manifests
    ``judgment_thresholds`` items. It applies exactly the rules the manifest
    parser applies to the same entry, so a consumer never re-implements them.
    Pass *where* as a path to the entry in the caller's own document, e.g.
    ``/manifests[3].judgment_thresholds[1]``; errors read ``<where>: <reason>``
    (or ``<where> must be a mapping, ...``). Never mutates *entry*.

    Only per-entry rules apply. Manifest-level ones - the ai-gate service
    requirement, template concatenation - cannot be checked on a lone entry;
    an entry served by core already passed them.

    Entries are closed (CORE §5.5), so a key, bound or type added by a newer
    nthlayer-common is an error here: upgrade nthlayer-common no later than
    the producer (e.g. nthlayer-core), or catch the error per entry.

    Raises OpenSRMV2ParseError, which is not a ValueError: a consumer using
    both this and threshold_to_v2_entry (ValueError) catches both.
    """
    if not isinstance(entry, dict):
        raise OpenSRMV2ParseError(
            f"{where} must be a mapping, got {type(entry).__name__}."
        )
    return _parse_judgment_threshold(where, entry)


def _parse_judgment_threshold(where: str, data: dict[str, Any]) -> JudgmentThreshold:
    """Parse one flat threshold entry (§5.5, opensrm-l33e); *where* locates it
    in the document that declares it, for errors."""
    threshold_type = data.get("type")
    # The schema's `type` is an enum of strings. Checked first: a list or
    # mapping here would otherwise raise TypeError (unhashable) at the set
    # membership tests below, escaping the loader's error handling.
    if not isinstance(threshold_type, str):
        raise OpenSRMV2ParseError(
            f"{where}: 'type' must be one of "
            f"{', '.join(sorted(V2_JUDGMENT_THRESHOLD_TYPES))}, got {threshold_type!r}."
        )
    if threshold_type in V2_JUDGMENT_SLO_TYPES:
        raise OpenSRMV2ParseError(
            f"{where}: '{threshold_type}' is a judgment SLO, not a threshold. "
            f"Declare it under spec.judgment_slo."
        )
    if threshold_type not in V2_JUDGMENT_THRESHOLD_TYPES:
        raise OpenSRMV2ParseError(
            f"{where}: 'type' must be one of "
            f"{', '.join(sorted(V2_JUDGMENT_THRESHOLD_TYPES))}, got {threshold_type!r}."
        )
    try:
        check_type_fields(threshold_type, data)
        bounds = parse_bounds(threshold_type, data.get("bounds"))
    except ValueError as exc:
        raise OpenSRMV2ParseError(f"{where} ({threshold_type}): {exc}") from exc
    return JudgmentThreshold(
        type=threshold_type,
        bounds=bounds,
        measurement=_threshold_measurement(threshold_type, data),
    )


def _threshold_measurement(threshold_type: str, data: dict[str, Any]) -> ThresholdMeasurement:
    """Build a threshold's measurement from an entry check_type_fields accepted.

    Entries are closed (CORE §5.5, opensrm-7zpz), so by now *data* holds only
    the keys its type defines, each validated. This does not reuse
    ``_parse_judgment_measurement`` (the judgment_slo path), whose fields are
    a different set.
    """
    if threshold_type == "calibration":
        m_data = data["measurement"]
        # check_type_fields accepted bins (integral float allowed) but never
        # rewrites it; the model carries an int.
        return ThresholdMeasurement(
            bins=normalise_bins(m_data["bins"]),
            window=m_data["window"],
        )
    if threshold_type == "stability":
        probe = data["probe"]
        return ThresholdMeasurement(
            probe=ProbeConfig(
                frozen_input_set=probe["frozen_input_set"],
                frequency=probe["frequency"],
            ),
        )
    if threshold_type == "segments":
        m_data = data.get("measurement", {})
        signal = data.get("outcome_signal")
        confidence = m_data.get("confidence_threshold")
        return ThresholdMeasurement(
            metric=data["metric"],
            window=m_data.get("window", SEGMENTS_DEFAULT_WINDOW),
            source=m_data.get("source"),
            confidence_threshold=None if confidence is None else float(confidence),
            outcome_signal=(
                None if signal is None
                else OutcomeSignal(source=signal["source"], window=signal["window"])
            ),
            segment_dimension=data["segment_dimension"],
            segment_values=list(data["segment_values"]),
        )
    # audit_backlog, feedback_latency: bounds only.
    return ThresholdMeasurement()


def _parse_breach_actions(actions_data: list[dict[str, Any]]) -> list[BreachAction]:
    """Parse breach actions from v2 spec §5.4."""
    actions = []

    for action in _iterable(actions_data, "breach_actions"):
        if not isinstance(action, dict):
            continue

        if "notify" in action:
            actions.append(BreachAction(
                action_type="notify",
                target=action["notify"],
            ))
        elif "create_case" in action:
            case_params = action["create_case"]
            if isinstance(case_params, dict):
                actions.append(BreachAction(
                    action_type="create_case",
                    parameters=case_params,
                ))
        elif "reduce_autonomy" in action:
            ra_params = action["reduce_autonomy"]
            if isinstance(ra_params, dict):
                actions.append(BreachAction(
                    action_type="reduce_autonomy",
                    target=ra_params.get("agent"),
                    parameters=ra_params,
                ))
        elif "action_request" in action:
            ar_params = action["action_request"]
            if isinstance(ar_params, dict):
                actions.append(BreachAction(
                    action_type="action_request",
                    target=ar_params.get("action_id"),
                    parameters=ar_params,
                ))

    return actions


def _parse_statistical_requirements(spec: dict[str, Any]) -> StatisticalRequirements:
    """Parse or default statistical requirements."""
    m_data = spec.get("measurement", {})

    return StatisticalRequirements(
        confidence_interval_pct=95.0,
        method=m_data.get("method"),
        minimum_sample_size=m_data.get("minimum_sample_size"),
    )


# =============================================================================
# Contract Parsing
# =============================================================================


def _parse_contracts(contracts_data: list[dict[str, Any]]) -> list[ReliabilityContract]:
    """Parse v2 reliability contracts from §6."""
    contracts = []

    for c_data in _iterable(contracts_data, "spec.contracts"):
        if not isinstance(c_data, dict):
            continue

        name = c_data.get("name")
        if not name:
            raise OpenSRMV2ParseError("Contract missing 'name' field")

        # Promise
        promise_data = _mapping(c_data.get("promise", {}), f"Contract {name!r}: promise")
        judgment_promises = []
        for jtype, threshold in _mapping(
            promise_data.get("judgment", {}), f"Contract {name!r}: promise.judgment"
        ).items():
            # Threshold and direction decided together, in one place shared with
            # the v1 path — see judgment_promise() [opensrm-ocvu]. Re-raised as
            # this parser's own error type; a `judgment: {reversal_rate:}` typo
            # otherwise escaped as a bare TypeError.
            try:
                judgment_promises.append(judgment_promise(jtype, threshold))
            except ValueError as exc:
                raise OpenSRMV2ParseError(
                    f"Contract '{name}' promise: {exc}"
                ) from exc

        promise = ContractPromise(
            availability=_ratio(
                promise_data.get("availability"), f"Contract {name!r}: promise.availability"
            ),
            latency_p99=promise_data.get("latency_p99"),
            throughput=promise_data.get("throughput"),
            judgment=judgment_promises,
        )

        # API ref
        api_ref = None
        api_ref_data = c_data.get("api_ref")
        if api_ref_data:
            api_ref_data = _mapping(api_ref_data, f"Contract {name!r}: api_ref")
            api_ref = APIRef(
                openapi=api_ref_data.get("openapi"),
                asyncapi=api_ref_data.get("asyncapi"),
                operation_id=api_ref_data.get("operation_id"),
            )

        # Breach semantics
        breach_semantics = None
        bs_data = c_data.get("breach_semantics")
        if bs_data:
            bs_data = _mapping(bs_data, f"Contract {name!r}: breach_semantics")
            comp = bs_data.get("compensation")
            comp_desc = comp.get("description") if isinstance(comp, dict) else comp
            sla = bs_data.get("sla_credits", {})
            breach_semantics = BreachSemantics(
                consumer_notification=bs_data.get("consumer_notification"),
                compensation=comp_desc,
                sla_credits_enabled=sla.get("enabled", False) if isinstance(sla, dict) else False,
                sla_credits_ref=sla.get("calculation_ref") if isinstance(sla, dict) else None,
            )

        contracts.append(ReliabilityContract(
            name=name,
            promise=promise,
            api_ref=api_ref,
            conditions=c_data.get("conditions", []),
            breach_semantics=breach_semantics,
            contract_owner=c_data.get("contract_owner"),
        ))

    return contracts


# =============================================================================
# Dependency Parsing
# =============================================================================


def _parse_dependencies(deps_data: list[dict[str, Any]]) -> list[Dependency]:
    """Parse v2 dependencies from §7."""
    dependencies = []

    for dep_data in _iterable(deps_data, "spec.dependencies"):
        if not isinstance(dep_data, dict):
            continue

        service_ref = dep_data.get("service")
        if not service_ref:
            raise OpenSRMV2ParseError("Dependency missing 'service' field")

        # A dependency is a component (a service) or a resource (a database,
        # cache or queue) — the spec's migration reference uses both
        # (opensrm-pnmv).
        name = _resolve_backstage_ref(service_ref, ("component", "resource"))

        # Map expected guarantees into DependencySLO
        slo = None
        if any(k in dep_data for k in ("expected_availability", "expected_latency_p99")):
            slo = DependencySLO(
                availability=_ratio(
                    dep_data.get("expected_availability"),
                    f"Dependency {service_ref!r}: expected_availability",
                ),
                latency_p99=dep_data.get("expected_latency_p99"),
            )

        # v2 has no dependency `type` (AUTHORING 7.5: the entity ref kind
        # carries it, resource: for a database, cache or queue, component:
        # for a service). Deprecated with a warning in 6.5.0 (opensrm-fyo4.1);
        # refused now that generate no longer writes it (opensrm-fyo4.3).
        if "type" in dep_data:
            raise OpenSRMV2ParseError(
                f"Dependency {name!r}: v2 has no 'type' key (AUTHORING 7.5). "
                f"The entity ref kind says what it is: resource: for a database, "
                f"cache or queue, component: for a service. Remove its 'type' key."
            )

        # v2 has no criticality key (AUTHORING.md 4.7: "There is no
        # `critical:` flag in v2"; `fallback` says what happens when the
        # dependency fails). Reading it anyway made a key the schema does not
        # define the only way to mark a v2 dependency critical, and a typo in
        # it only logged a warning. Refused outright (opensrm-ely6, Rob
        # 2026-12-21).
        if "criticality" in dep_data:
            raise OpenSRMV2ParseError(
                f"Dependency {name!r}: v2 has no 'criticality' key. Declare what "
                f"happens when it fails with 'fallback' (type, description) instead."
            )

        # Fallback declaration
        fallback = None
        fallback_data = dep_data.get("fallback")
        if fallback_data:
            fallback_data = _mapping(fallback_data, f"Dependency {name!r}: fallback")
            fallback = FallbackDeclaration(
                kind=fallback_data.get("type", "none"),
                description=fallback_data.get("description"),
            )

        dependencies.append(Dependency(
            name=name,
            type="api",
            critical=False,
            criticality=None,
            slo=slo,
            service_ref=service_ref,
            contract_ref=dep_data.get("contract_ref"),
            fallback=fallback,
        ))

    return dependencies


# =============================================================================
# Instrumentation Parsing
# =============================================================================


def _parse_instrumentation(instr_data: dict[str, Any] | None) -> Instrumentation | None:
    """Parse v2 instrumentation requirements from §8."""
    if not instr_data:
        return None
    instr_data = _mapping(instr_data, "spec.instrumentation")

    # Each item is a mapping with name and type, as the schema requires;
    # type is not defaulted, so a misspelt key cannot load as a counter
    # (opensrm-xktw.1).
    required_metrics = []
    for index, m in enumerate(_iterable(
        instr_data.get("required_metrics", []), "spec.instrumentation.required_metrics"
    )):
        where = f"spec.instrumentation.required_metrics[{index}]"
        m = _mapping(m, where)
        metric_name = m.get("name")
        if not isinstance(metric_name, str) or not metric_name:
            raise OpenSRMV2ParseError(
                f"{where}.name is required: a non-empty string, not {_found(metric_name)}."
            )
        metric_type = m.get("type")
        if metric_type not in VALID_METRIC_TYPES:
            raise OpenSRMV2ParseError(
                f"{where}.type is required: one of {', '.join(VALID_METRIC_TYPES)}, "
                f"not {_found(metric_type)}."
            )
        required_metrics.append(RequiredMetric(
            name=metric_name,
            metric_type=metric_type,
            labels=m.get("labels", []),
        ))

    required_traces = []
    for t in _iterable(
        instr_data.get("required_traces", []), "spec.instrumentation.required_traces"
    ):
        if isinstance(t, dict):
            emitted_by = t.get("emitted_by", DEFAULT_TRACE_EMITTER)
            # isinstance first: a YAML list or mapping is unhashable.
            if not isinstance(emitted_by, str) or emitted_by not in VALID_TRACE_EMITTERS:
                raise OpenSRMV2ParseError(
                    f"Invalid emitted_by {emitted_by!r} in spec.instrumentation.required_traces "
                    f"(span {t.get('span_name', '')!r}). Must be one of: "
                    f"{', '.join(sorted(VALID_TRACE_EMITTERS))}."
                )
            required_traces.append(RequiredTrace(
                span_name=t.get("span_name", ""),
                required_attributes=t.get("required_attributes", []),
                emitted_by=emitted_by,
            ))

    required_logs = []
    for lg in _iterable(instr_data.get("required_logs", []), "spec.instrumentation.required_logs"):
        if isinstance(lg, dict):
            required_logs.append(RequiredLog(
                format=lg.get("format", "structured"),
                required_fields=lg.get("required_fields", []),
            ))

    required_events = []
    for e in _iterable(
        instr_data.get("required_events", []), "spec.instrumentation.required_events"
    ):
        if isinstance(e, dict):
            required_events.append(RequiredEvent(
                event_type=e.get("type", ""),
                schema_ref=e.get("schema_ref"),
            ))

    return Instrumentation(
        required_metrics=required_metrics,
        required_traces=required_traces,
        required_logs=required_logs,
        required_events=required_events,
    )


# =============================================================================
# Outcomes Parsing (Missing Capabilities § 1)
# =============================================================================


def _parse_outcomes(outcomes_data: dict[str, Any] | None) -> Outcomes | None:
    # Distinguish absent ("outcomes:" key not present) from empty
    # ("outcomes: {}", which is malformed since decision_value is
    # required) — the latter must surface as a parse error.
    if outcomes_data is None:
        return None
    if not isinstance(outcomes_data, dict):
        raise OpenSRMV2ParseError(
            "spec.outcomes must be a mapping if declared"
        )

    dv_data = outcomes_data.get("decision_value")
    if not dv_data:
        raise OpenSRMV2ParseError(
            "spec.outcomes.decision_value is required when spec.outcomes is declared"
        )
    dv_data = _mapping(dv_data, "spec.outcomes.decision_value")

    try:
        decision_value = DecisionValue(
            correct=dv_data["correct"],
            currency=dv_data["currency"],
            false_positive=_parse_failure_cost(dv_data.get("false_positive")),
            false_negative=_parse_failure_cost(dv_data.get("false_negative")),
        )
    except KeyError as e:
        raise OpenSRMV2ParseError(
            f"spec.outcomes.decision_value missing required field: {e.args[0]}"
        ) from e
    except ValueError as e:
        raise OpenSRMV2ParseError(f"spec.outcomes.decision_value: {e}") from e

    revenue_data = outcomes_data.get("revenue")
    revenue: RevenueAttribution | None = None
    if revenue_data is not None:
        revenue_data = _mapping(revenue_data, "spec.outcomes.revenue")
        try:
            revenue = RevenueAttribution(
                attribution=revenue_data.get("attribution"),
                signal=revenue_data.get("signal"),
            )
        except ValueError as e:
            raise OpenSRMV2ParseError(f"spec.outcomes.revenue: {e}") from e

    volume_data = outcomes_data.get("volume")
    volume: VolumeEstimate | None = None
    if volume_data is not None:
        volume_data = _mapping(volume_data, "spec.outcomes.volume")
        # Explicit None handling — `null` in YAML lands as Python None
        # and must not slip past the dataclass numeric guard as a TypeError.
        peak = volume_data.get("peak_multiplier")
        if peak is None:
            peak = 1.0
        try:
            volume = VolumeEstimate(
                estimated_daily_decisions=volume_data.get("estimated_daily_decisions"),
                peak_multiplier=peak,
            )
        except ValueError as e:
            raise OpenSRMV2ParseError(f"spec.outcomes.volume: {e}") from e

    try:
        return Outcomes(
            decision_value=decision_value, revenue=revenue, volume=volume,
        )
    except ValueError as e:
        raise OpenSRMV2ParseError(f"spec.outcomes: {e}") from e


def _parse_failure_cost(data: dict[str, Any] | None) -> FailureCost | None:
    if data is None:
        return None
    if not isinstance(data, dict):
        raise OpenSRMV2ParseError(
            "failure cost must be a mapping (keys: cost, category)"
        )
    try:
        return FailureCost(
            cost=data["cost"],
            category=data.get("category"),
        )
    except KeyError as e:
        raise OpenSRMV2ParseError(
            f"failure cost missing required field: {e.args[0]}"
        ) from e
    except ValueError as e:
        raise OpenSRMV2ParseError(f"failure cost: {e}") from e


# =============================================================================
# Template Resolution
# =============================================================================


def resolve_v2_template(
    manifest_data: dict[str, Any],
    base_dir: Path,
) -> dict[str, Any]:
    """Resolve v2 template inheritance (§9).

    Templates are resolved at parse time. Missing template reference is
    a parse error. Templates may not extend other templates (one level).
    """
    spec = _mapping(manifest_data.get("spec", {}), "spec")
    template_block = spec.get("template", {})

    if not template_block:
        return manifest_data

    extends = _mapping(template_block, "spec.template").get("extends")
    if not extends:
        return manifest_data
    if not isinstance(extends, str):
        raise OpenSRMV2ParseError(
            f"spec.template.extends must be a string such as "
            f"'template:namespace/name', not {shape(extends)}"
        )

    # Resolve Backstage-style template ref: "template:namespace/name"
    if ":" in extends:
        _kind, rest = extends.split(":", 1)
        if "/" in rest:
            _namespace, template_name = rest.rsplit("/", 1)
        else:
            template_name = rest
    else:
        template_name = extends

    # Find template file
    # Search: templates/ directory, then .nthlayer/templates/
    template_file = None
    for search_dir in [base_dir / "templates", base_dir / ".nthlayer" / "templates", base_dir]:
        for ext in (".yaml", ".yml"):
            candidate = search_dir / f"{template_name}{ext}"
            if candidate.exists():
                template_file = candidate
                break
        if template_file:
            break

    if template_file is None:
        raise OpenSRMV2ParseError(
            f"Template '{extends}' not found. Searched for '{template_name}.yaml' "
            f"in {base_dir}/templates/ and {base_dir}/.nthlayer/templates/"
        )

    try:
        with open(template_file) as f:
            template_data = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise OpenSRMV2ParseError(
            f"Invalid YAML in template '{template_file}': {e}"
        ) from e

    if not isinstance(template_data, dict):
        raise OpenSRMV2ParseError(
            f"Template '{template_file}' is not a valid YAML object"
        )

    # Validate: template kind must be ServiceManifestTemplate
    if template_data.get("kind") != "ServiceManifestTemplate":
        raise OpenSRMV2ParseError(
            f"Template '{template_name}' has kind '{template_data.get('kind')}', "
            f"expected 'ServiceManifestTemplate'"
        )

    # No-chaining: templates cannot extend other templates
    template_spec = _mapping(
        template_data.get("spec", {}), f"Template '{template_name}': spec"
    )
    if template_spec.get("template"):
        raise OpenSRMV2ParseError(
            f"Template '{template_name}' itself extends another template. "
            f"Template chaining is not allowed (one level of inheritance only)."
        )

    # `type` is not inheritable. schema.json's TemplateServiceIdentity sets
    # `"type": false` so that "a template's type can never contradict the
    # type of a manifest extending it" (opensrm-6w9d).
    #
    # This must be enforced BEFORE the merge, not after: _merge_template_spec
    # deep-merges the template's service dict under the manifest's, so a
    # template-supplied type becomes indistinguishable from a declared one.
    # Left unchecked, a template typed ai-gate plus an extending manifest
    # with no type parsed cleanly and manufactured an ai-gate identity —
    # unlocking is_ai_gate() and the judgment codepaths from a document pair
    # validate.sh rejects on both sides.
    template_service = template_spec.get("service")
    if isinstance(template_service, dict) and "type" in template_service:
        raise OpenSRMV2ParseError(
            f"Template '{template_name}' declares spec.service.type "
            f"('{template_service['type']}'). A template must not declare a "
            f"service type — it is not inheritable, so that a template can "
            f"never contradict the type of a manifest extending it. Declare "
            f"the type on each extending manifest instead."
        )

    # Apply overrides
    overrides = template_block.get("overrides", {})
    if not isinstance(overrides, dict):
        raise OpenSRMV2ParseError(
            f"spec.template.overrides must be a mapping, got "
            f"{type(overrides).__name__}."
        )

    # Same rule via the overrides door: an override may replace `service`
    # wholesale, which would otherwise reintroduce a template-side type.
    #
    # Deliberately broader than _merge_template_spec, which only acts on
    # `append`/`replace` directives: a bare dict carrying a type is inert
    # today, but rejecting it keeps the rule about what an override may SAY
    # rather than about what the merger happens to act on — so a future
    # directive cannot quietly reopen this door.
    override_service = overrides.get("service")
    if isinstance(override_service, dict):
        override_value = override_service.get("replace", override_service)
        if isinstance(override_value, dict) and "type" in override_value:
            raise OpenSRMV2ParseError(
                f"Template override in manifest extending '{template_name}' "
                f"sets spec.service.type ('{override_value['type']}') via "
                f"spec.template.overrides. The service type is not "
                f"inheritable and must be declared on the manifest itself."
            )

    merged_spec = _merge_template_spec(template_spec, spec, overrides)
    _check_threshold_sources(extends, template_spec, spec, overrides)

    result = dict(manifest_data)
    result["spec"] = merged_spec

    return result


_THRESHOLD_KEY = "judgment_threshold"


def _merge_template_spec(
    template_spec: dict[str, Any],
    manifest_spec: dict[str, Any],
    overrides: dict[str, Any],
) -> dict[str, Any]:
    """Merge template spec with manifest spec using override directives.

    Override directives:
      - append: add items to a list
      - replace: replace a section entirely
      - (default): manifest values override template values

    ``judgment_threshold`` is the exception (CORE §5.5): the resolved list is
    the template's entries followed by the manifest's, and an override may
    only append. A manifest cannot remove a threshold its template declares.
    """
    result = dict(template_spec)

    # Apply manifest's own spec values (override template)
    for key, value in manifest_spec.items():
        if key == "template":
            continue  # Skip template block itself

        if key == _THRESHOLD_KEY and key in result:
            result[key] = _concatenate_thresholds(result[key], value)
        elif key in result and isinstance(result[key], list) and isinstance(value, list):
            # Lists: manifest replaces template by default
            result[key] = value
        elif key in result and isinstance(result[key], dict) and isinstance(value, dict):
            # Dicts: deep merge
            merged = dict(result[key])
            merged.update(value)
            result[key] = merged
        else:
            result[key] = value

    # Apply explicit overrides
    for key, directive in overrides.items():
        if key == _THRESHOLD_KEY:
            _check_threshold_override(directive)
        if not isinstance(directive, dict):
            continue

        if "append" in directive:
            existing = result.get(key, [])
            if isinstance(existing, list):
                append_items = directive["append"]
                if isinstance(append_items, list):
                    result[key] = existing + append_items

        if "replace" in directive:
            result[key] = directive["replace"]

    return result


def _check_threshold_sources(
    extends: str,
    template_spec: dict[str, Any],
    manifest_spec: dict[str, Any],
    overrides: dict[str, Any],
) -> None:
    """Parse each source's threshold entries before they are concatenated.

    The merged list puts template entries first, so an error located by its
    merged index named the wrong entry, in the wrong document: a template's
    entry 0 was reported as the manifest's spec.judgment_threshold[0]. Each
    entry is located in the document that declares it instead. Runs after
    _merge_template_spec, whose guards have already rejected non-list blocks.
    """
    directive = overrides.get(_THRESHOLD_KEY)
    sources = (
        (f"template '{extends}' judgment_threshold", template_spec.get(_THRESHOLD_KEY)),
        ("spec.judgment_threshold", manifest_spec.get(_THRESHOLD_KEY)),
        (
            "spec.template.overrides.judgment_threshold.append",
            directive.get("append") if isinstance(directive, dict) else None,
        ),
    )
    for prefix, entries in sources:
        if isinstance(entries, list):
            _parse_threshold_entries(prefix, entries)


def _concatenate_thresholds(template_value: Any, manifest_value: Any) -> list[Any]:
    """Template entries followed by manifest entries (CORE §5.5).

    Both sides must be lists. Any other list key lets a manifest value replace
    the template's, so a manifest-side ``null`` here would silently discard
    every template threshold before the parser's own list guard could see it.
    """
    for side, value in (("template", template_value), ("manifest", manifest_value)):
        if not isinstance(value, list):
            raise OpenSRMV2ParseError(
                f"spec.judgment_threshold must be a list, got "
                f"{type(value).__name__} in the {side}."
            )
    return template_value + manifest_value


def _check_threshold_override(directive: Any) -> None:
    """``overrides.judgment_threshold`` may only append (CORE §5.5).

    Every other key ignores a directive it cannot act on; here an ignored
    directive would drop thresholds the author declared, so each shape the
    merger would not apply is an error instead.
    """
    if not isinstance(directive, dict):
        hint = (
            " Write `judgment_threshold: {append: [...]}`; the list form shown "
            "in CORE §9 is not yet supported."
            if isinstance(directive, list)
            else ""
        )
        raise OpenSRMV2ParseError(
            f"spec.template.overrides.judgment_threshold must be a mapping "
            f"with an 'append' list, got {type(directive).__name__}.{hint}"
        )
    if "replace" in directive:
        raise OpenSRMV2ParseError(
            "spec.template.overrides.judgment_threshold must not 'replace': "
            "an override MUST NOT remove or replace a template's thresholds "
            "(OPENSRM-CORE-v2 §5.5). Use 'append' to add entries."
        )
    unknown = sorted(set(directive) - {"append"}, key=repr)
    if unknown:
        raise OpenSRMV2ParseError(
            f"spec.template.overrides.judgment_threshold supports only "
            f"'append', got {', '.join(map(repr, unknown))}."
        )
    if not isinstance(directive.get("append"), list):
        raise OpenSRMV2ParseError(
            f"spec.template.overrides.judgment_threshold 'append' must be a "
            f"list, got {type(directive.get('append')).__name__}."
        )
