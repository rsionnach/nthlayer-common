"""
v1 compatibility defaults for producing v2-compatible models from srm/v1 manifests.

When a v1 manifest is parsed, judgment SLOs get sensible default values for
v2-only fields so consumers never see None where a reasonable default exists.

All assumptions are documented here. If a default is wrong for a specific
service, the operator should migrate to a v2 manifest and declare the correct
values explicitly.

Defaults:
  - Statistical requirements: 95% confidence intervals for all judgment types.
    Method inferred from judgment_type (currently hypothesis_test for every
    judgment SLO type).
  - JudgmentMeasurement: source and method inferred from judgment_type.
  - Contract conversion: v1's flat Contract(availability, latency, judgment)
    becomes a single-element contracts list with name derived from service name.

Migration (opensrm-b22.2):
  - ``convert_v1_to_v2`` produces a v2 manifest dict from a v1 manifest dict;
    output round-trips through ``parse_opensrm_v2``.
"""

from __future__ import annotations

import warnings
from typing import Any

from nthlayer_common.manifest.models import (
    V2_JUDGMENT_SLO_TYPES,
    V2_JUDGMENT_THRESHOLD_TYPES,
    ContractPromise,
    JudgmentMeasurement,
    ReliabilityContract,
    StatisticalRequirements,
    resolve_service_type,
    valid_service_types_phrase,
)
from nthlayer_common.manifest.target_validation import (
    JUDGMENT_TARGET_FIELDS,
    TargetConventionWarning,
    judgment_promise,
    judgment_target_ratio,
    require_number,
)
from nthlayer_common.manifest.thresholds import srm_v1_threshold, threshold_to_v2_entry

# =============================================================================
# Statistical Requirements Defaults
# =============================================================================

# Method per judgment type — maps judgment_type to the statistical method
# that v2 spec §5.3 prescribes.
_JUDGMENT_METHOD: dict[str, str] = {
    "reversal_rate": "hypothesis_test",
    "high_confidence_failure": "hypothesis_test",
    "audit_sampling": "hypothesis_test",
    "outcomes": "hypothesis_test",
    "escalation": "hypothesis_test",
}


def default_statistical_requirements(judgment_type: str) -> StatisticalRequirements:
    """Return default StatisticalRequirements for a judgment_type.

    Assumptions:
      - 95% confidence intervals (standard for SRE metrics)
      - Method is hypothesis_test for every judgment SLO type (appropriate
        for rate comparisons). Calibration is a threshold, not an SLO; its
        defaults live in thresholds.srm_v1_threshold.
      - No minimum_sample_size default — sample size requirements vary
        too much by use case to pick a safe default
    """
    return StatisticalRequirements(
        confidence_interval_pct=95.0,
        method=_JUDGMENT_METHOD.get(judgment_type),
        minimum_sample_size=None,
    )


# =============================================================================
# Measurement Defaults
# =============================================================================

# Default measurement source per judgment type.
_JUDGMENT_SOURCE: dict[str, str] = {
    "reversal_rate": "lineage",
    "high_confidence_failure": "lineage",
    "outcomes": "downstream_signal",
}


def default_measurement(judgment_type: str, window: str) -> JudgmentMeasurement:
    """Return default JudgmentMeasurement for a judgment_type.

    Assumptions:
      - reversal_rate/high_confidence_failure: source is lineage
        (verdict chain tracks reversals naturally)
      - outcomes: source is downstream_signal (outcomes are resolved
        by downstream feedback)
      - audit_sampling, escalation: no source default (these require
        service-specific configuration)
      - Calibration is a threshold, not an SLO; its srm/v1 defaults (10 bins)
        live in thresholds.srm_v1_threshold.
      - window: carried from the SLO definition's window field
    """
    source = _JUDGMENT_SOURCE.get(judgment_type)

    measurement = JudgmentMeasurement(
        source=source,
        window=window,
    )

    # High-confidence failure gets default threshold
    if judgment_type == "high_confidence_failure":
        measurement.confidence_threshold = 0.9

    return measurement


# =============================================================================
# Contract Conversion
# =============================================================================


def convert_v1_contract(
    service_name: str,
    availability: float | None,
    latency: dict[str, str] | None,
    judgment: dict[str, float] | None,
) -> ReliabilityContract:
    """Convert a v1 flat contract to a v2 ReliabilityContract.

    Assumptions:
      - Contract name derived from service: "{service_name}-api"
      - No api_ref, conditions, or breach_semantics (v1 didn't express these)

    Judgment thresholds go through judgment_promise(), shared with parser/v2.py
    [opensrm-ocvu], so v1 and v2 cannot hold different conventions for one
    shared model. v1 declares them exactly as v2 does — a raw ratio naming a
    maximum acceptable rate — while v1 judgment SLO targets are already 0-100.
    """
    promise = ContractPromise(
        availability=availability,
        latency_p99=latency.get("p99") if latency else None,
    )

    if judgment:
        for jtype, threshold in judgment.items():
            promise.judgment.append(judgment_promise(jtype, threshold))

    return ReliabilityContract(
        name=f"{service_name}-api",
        promise=promise,
    )


# =============================================================================
# v1 → v2 Manifest Migration (opensrm-b22.2)
# =============================================================================


def convert_v1_to_v2(v1_data: dict[str, Any]) -> dict[str, Any]:
    """Convert a v1 ``srm/v1`` manifest dict to an ``opensrm.nthlayer.io/v2`` dict.

    The output is shape-compatible with ``parse_opensrm_v2`` and round-trips
    through that parser without further edits.

    Mapping summary:

    - ``apiVersion`` ``srm/v1`` → ``opensrm.nthlayer.io/v2``
    - ``kind`` ``ServiceReliabilityManifest`` → ``ServiceManifest``
    - ``metadata.team`` → ``spec.owner.group: "group:default/{team}"``
    - ``metadata.tier`` → ``metadata.labels.tier``
    - ``spec.type`` → ``spec.service.type`` (required in v2; normalised
      through :data:`SERVICE_TYPE_ALIASES`, and an absent value raises)
    - ``spec.slos.<name>`` (dict-of-dicts):

      - judgment SLO names (one of :data:`V2_JUDGMENT_SLO_TYPES`) →
        ``spec.judgment_slo`` entries with the type-specific target field.
      - threshold names (:data:`V2_JUDGMENT_THRESHOLD_TYPES`) →
        ``spec.judgment_threshold`` entries via ``thresholds.srm_v1_threshold``.
      - all other SLOs → ``spec.slo`` OpenSLO list using a thresholdMetric
        carrying the v1 ``indicator.query``. v1 percentage targets
        (e.g. ``99.9``) are normalised to OpenSLO ratio (``0.999``).

    - ``spec.dependencies[*].name`` → ``service: "component:default/{name}"``.
      The v1 ``critical: true`` flag has no v2 equivalent (v2 refuses a
      ``criticality`` key, opensrm-ely6), so it is dropped with a
      ``UserWarning`` naming the dependencies: declare their ``fallback``.

    Raises:
        ValueError: if the input is not v1 (no ``apiVersion: srm/v1``).
    """
    api_version = v1_data.get("apiVersion")
    if api_version != "srm/v1":
        raise ValueError(
            f"convert_v1_to_v2 expects apiVersion='srm/v1', got {api_version!r}"
        )

    metadata = v1_data.get("metadata", {}) or {}
    spec = v1_data.get("spec", {}) or {}

    name = metadata.get("name")
    team = metadata.get("team")
    tier = metadata.get("tier")
    service_type = spec.get("type")

    if not name:
        raise ValueError("v1 manifest missing metadata.name")

    # spec.type was optional in v1; spec.service.type is REQUIRED in v2
    # (opensrm-6w9d), so a v1 manifest without one cannot produce a valid v2
    # document. Fail loudly rather than defaulting: a guessed 'api' would be
    # indistinguishable downstream from one the author actually declared.
    # Invariant: everything below this point may assume service_type is a
    # non-empty str. The alias lookup hashes it and the validator matches it,
    # so anything else must be rejected HERE, as a ValueError — that is the
    # only exception type nthlayer-generate's migrate_manifest catches around
    # this call, and a TypeError would crash the CLI instead of reporting a
    # bad manifest.
    if not service_type or not isinstance(service_type, str):
        raise ValueError(
            f"v1 manifest '{name}' has no usable spec.type (got "
            f"{service_type!r}), which is required as spec.service.type "
            f"in v2. Declare it as a string before upconverting."
        )

    # Resolve and validate together. This output is checked by schema.json,
    # which knows no aliases, so a raw v1 'background-job' would emit a
    # document the spec rejects — and any value that is neither an alias nor
    # already valid ('Frontend', 'ml') was previously written verbatim.
    # Raising here rather than leaving it to the caller surfaces the problem
    # at its cause: nthlayer-generate's migrate_manifest catches ValueError
    # around this call, whereas ReliabilityManifest's own validation would
    # not fire until much later.
    resolved_type = resolve_service_type(service_type)
    if resolved_type is None:
        raise ValueError(
            f"v1 manifest '{name}' declares spec.type '{service_type}', which "
            f"is not a valid v2 service type. Must be one of: "
            f"{valid_service_types_phrase()}."
        )
    service_type = resolved_type

    # Build v2 metadata + labels
    labels: dict[str, str] = {}
    if tier is not None:
        labels["tier"] = tier

    v2_metadata: dict[str, Any] = {"name": name}
    if labels:
        v2_metadata["labels"] = labels

    # Owner: team → group ref
    v2_spec: dict[str, Any] = {
        "service": {"name": name, "type": service_type},
    }
    if team:
        v2_spec["owner"] = {"group": f"group:default/{team}"}

    # SLOs: split into classical (OpenSLO) + judgment lists
    classical_slos, judgment_slos, judgment_thresholds = _convert_v1_slos(
        name, spec.get("slos") or {}
    )
    if classical_slos:
        v2_spec["slo"] = classical_slos
    if (judgment_slos or judgment_thresholds) and service_type != "ai-gate":
        # v2 permits judgment_slo only on an ai-gate (ServiceManifest.allOf).
        # v1's shipped schema never enforced its own §11 equivalent, so v1
        # manifests pairing a non-ai-gate type with a judgment SLO really do
        # exist — they are precisely what migration runs into. Emitting the
        # document anyway produced output that failed its own round-trip
        # inside migrate_manifest_command, and handed direct callers an
        # invalid manifest with no error at all.
        # Names come from the entries actually routed, not from
        # intersecting the judgment type sets with the raw slos keys: a
        # non-dict judgment SLO entry is skipped by _convert_v1_slos, so the
        # intersection would name SLOs that were never routed. (Thresholds are
        # normalised, not skipped.)
        slo_names = ", ".join(
            sorted(
                [js["judgment_type"] for js in judgment_slos]
                + [th["type"] for th in judgment_thresholds]
            )
        )
        raise ValueError(
            f"v1 manifest '{name}' declares spec.type '{service_type}' but "
            f"defines judgment SLOs or thresholds ({slo_names}). v2 permits "
            f"them only on an 'ai-gate' service. Either declare the service "
            f"as an ai-gate, or remove them before upconverting."
        )
    if judgment_slos:
        v2_spec["judgment_slo"] = judgment_slos
    if judgment_thresholds:
        v2_spec["judgment_threshold"] = judgment_thresholds

    # Dependencies: name → component ref
    v1_deps = spec.get("dependencies") or []
    if v1_deps:
        v2_spec["dependencies"] = [_convert_v1_dependency(d) for d in v1_deps]
        dropped = [d.get("name") for d in v1_deps if d.get("name") and d.get("critical")]
        if dropped:
            # Warned here, not in _convert_v1_dependency: a comprehension is
            # its own frame on 3.11 and inlined on 3.12, so a stacklevel set
            # inside it would name a different line on each.
            warnings.warn(
                f"v1 dependencies {dropped} are marked critical: true, which has "
                f"no v2 equivalent and is dropped. Declare each one's 'fallback' "
                f"(what happens when it fails) in the v2 manifest.",
                UserWarning,
                stacklevel=2,
            )

    return {
        "apiVersion": "opensrm.nthlayer.io/v2",
        "kind": "ServiceManifest",
        "metadata": v2_metadata,
        "spec": v2_spec,
    }


def _convert_v1_slos(
    service_name: str, v1_slos: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split v1's flat slos dict into v2's (classical, judgment SLO, judgment threshold) lists."""
    classical: list[dict[str, Any]] = []
    judgment: list[dict[str, Any]] = []
    thresholds: list[dict[str, Any]] = []

    for slo_name, slo_def in v1_slos.items():
        if slo_name in V2_JUDGMENT_THRESHOLD_TYPES:
            # srm/v1 lets `name: value` stand for `name: {target: value}`
            # (parser/v1.py::_parse_slos); normalise so conversion never drops
            # a threshold the direct parse keeps.
            if not isinstance(slo_def, dict):
                slo_def = {"target": slo_def}
            thresholds.append(threshold_to_v2_entry(srm_v1_threshold(slo_name, slo_def)))
            continue
        if not isinstance(slo_def, dict):
            continue

        if slo_name in V2_JUDGMENT_SLO_TYPES:
            judgment.append(_v1_slo_to_judgment(service_name, slo_name, slo_def))
        else:
            classical.append(_v1_slo_to_openslo(service_name, slo_name, slo_def))

    return classical, judgment, thresholds


def _v1_slo_to_openslo(
    service_name: str, slo_name: str, v1_slo: dict[str, Any]
) -> dict[str, Any]:
    """Convert a classical v1 SLO to an OpenSLO v1 SLO document.

    v1 stores the SLI as a single PromQL query in ``indicator.query``;
    the v2 OpenSLO ``thresholdMetric`` shape carries that single query.
    Targets in v1 are 0-100 percentage; OpenSLO uses 0.0-1.0 ratio so
    targets >1.0 are divided by 100.0.
    """
    target = v1_slo.get("target")
    target_ratio: float | None = None
    if target is not None:
        target_ratio = target / 100.0 if target > 1.0 else target

    indicator = v1_slo.get("indicator") or {}
    query = indicator.get("query")

    indicator_spec: dict[str, Any] = {"metadata": {"name": slo_name}}
    if query is not None:
        indicator_spec["spec"] = {
            "thresholdMetric": {
                "metricSource": {
                    "type": "Prometheus",
                    "spec": {"query": query},
                }
            }
        }

    objectives: list[dict[str, Any]] = []
    if target_ratio is not None:
        objectives.append({"target": target_ratio})

    slo_spec: dict[str, Any] = {"indicator": indicator_spec}
    if objectives:
        slo_spec["objectives"] = objectives

    window = v1_slo.get("window")
    if window:
        slo_spec["timeWindow"] = [{"duration": window, "isRolling": True}]

    return {
        "apiVersion": "openslo/v1",
        "kind": "SLO",
        # metadata.name is the SLO's identifier; downstream parsers use it
        # as SLODefinition.name. Keep the bare slo_name (no service prefix)
        # so SLO identity is preserved across migration.
        "metadata": {"name": slo_name},
        "spec": slo_spec,
    }


def _v1_slo_to_judgment(
    service_name: str, slo_name: str, v1_slo: dict[str, Any]
) -> dict[str, Any]:
    """Convert a v1 SLO whose name matches a judgment type into a v2 judgment_slo entry."""
    target_field = JUDGMENT_TARGET_FIELDS[slo_name]
    target = v1_slo.get("target")
    # CONVERTED OUTBOUND — the document this emits is read back by the v2
    # parser, which converts inbound, so the two must be inverses. See
    # judgment_target_ratio() for what went wrong without it [opensrm-ocvu].
    # RAISE rather than emit `target: {}`. The v2 parser requires the field, so
    # a v1 SLO with no target produced a document that could not be re-parsed —
    # "missing target.maximum_reversal_rate" — surfacing at load time, far from
    # the manifest that caused it. The round trip this module now advertises has
    # to fail at migration time instead [opensrm-ocvu].
    if target is None:
        raise ValueError(
            f"v1 SLO '{slo_name}' on service '{service_name}' has no target, so "
            f"it cannot be migrated to a v2 judgment_slo, which requires "
            f"target.{target_field}."
        )
    percent = require_number(target_field, target, what="v1 target")
    # A v1 target in (0, 1) is almost certainly a RATIO written where hard rule 1
    # wants a percentage, and complementing it yields a plausible wrong answer
    # rather than an error: `target: 0.985` becomes maximum_reversal_rate
    # 0.99015, which is a LEGAL Ratio, and re-parses to 0.985 — a 0.985% SLI
    # floor, wrong by ~100x and flagged by nothing [opensrm-ocvu].
    #
    # WARN rather than raise, reusing this repo's existing heuristic and its
    # stated policy: the same (0, 1) bounds target_validation documents, and
    # "loud enough to catch contributor mistakes; it never rejects". 0.985% is
    # a legal floor, just an implausible one, so rejecting it would be this
    # module deciding something the convention deliberately leaves open.
    # Only rate fields reach here (thresholds are routed away before this
    # point), so every target in this function is converted.
    if 0.0 < percent < 1.0:
        warnings.warn(
            f"v1 SLO '{slo_name}' on service '{service_name}' has "
            f"target={percent}, which looks like a ratio (0.0-1.0). v1 targets "
            f"are 0-100 percentages, so this migrates to a "
            f"{percent}% SLI floor — likely 100x lower than intended.",
            TargetConventionWarning,
            # 4, MEASURED not guessed. The chain is _v1_slo_to_judgment ->
            # _convert_v1_slos -> convert_v1_to_v2 -> caller, so 2 named this
            # function, 3 named convert_v1_to_v2's own loop line, and only 4
            # reaches the caller. warn_target_convention_mismatches uses 3
            # because its chain is one frame shallower — copying its value
            # would have pointed inside this module.
            stacklevel=4,
        )
    target_block: dict[str, Any] = {
        target_field: judgment_target_ratio(target_field, percent)
    }

    spec_block: dict[str, Any] = {
        "judgment_type": slo_name,
        "target": target_block,
    }
    window = v1_slo.get("window")
    if window:
        spec_block["measurement"] = {"window": window}

    # The schema's inline JudgmentSLOItem (CORE §5.1), with no `service`: it
    # belongs to the manifest's. The v2 parser names it
    # `{service}-{judgment_type}`, so a migrated judgment SLO is renamed from
    # the bare type once, at migration (Rob, 2026-12-15, opensrm-a742). This
    # used to emit the embedded `metadata`/`spec` document to keep the bare
    # name, a form the schema refuses and the parser now deprecates.
    return spec_block


def _convert_v1_dependency(v1_dep: dict[str, Any]) -> dict[str, Any]:
    """Convert a v1 dependency entry to a v2 component-ref dependency."""
    dep_name = v1_dep.get("name")
    if not dep_name:
        return {}
    out: dict[str, Any] = {
        "service": f"component:default/{dep_name}",
    }
    return out
