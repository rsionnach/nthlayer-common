# nthlayer-common

Shared utilities for the NthLayer ecosystem: unified LLM interface,
provider infrastructure, identity resolution, error hierarchy, tier
definitions, decision records, verdicts, manifests, governance bridge.
Pure library; no console scripts.

## Stack

Python ≥3.11, `uv`-managed. PEP 561 — ships `py.typed`.

## Build / test / lint commands

→ See `AGENTS.md`. (Canonical home for build/test/lint/typecheck;
`pyproject.toml` is the lock for dependencies and tool config.)

## Hard rules

These are load-bearing — wrong-side mistakes cause silent breakage.

1. **SLO target convention is 0-100 percentage.**
   `SLODefinition.target` uses 0-100 percentage across every
   NthLayer-internal consumer (classical *and* judgment SLOs).
   - Examples: `availability target=99.9` for 99.9% availability;
     `reversal_rate target=98.5` (SLI is `1 - reversal_rate * 100`).
   - The OpenSLO surface (`slo_models.SLO`) uses 0.0-1.0 ratio.
     Conversion happens **at both boundaries**:
     - OUTBOUND — `nthlayer-generate.slos.pipeline._build_slo_from_manifest`
       divides by 100.0; `v1_compat._v1_slo_to_openslo` likewise for
       classical SLOs, and `_v1_slo_to_judgment` via
       `judgment_target_ratio()` for judgment ones.
     - INBOUND — `manifest/target_validation.py` owns the whole target
       convention, and all four parsers/converters use it (opensrm-ocvu).
       It lives there rather than in any one parser so v1 and v2 cannot
       hold different conventions for one shared model. All
       package-internal but cross-module, so deliberately not
       re-exported (hard rule 3):
       - judgment polarity — `JUDGMENT_TARGET_FIELDS` (type → target
         field), `TARGET_FIELD_IS_CEILING` (complement / scale),
         `converts_to_sli_floor()` (membership, i.e. "is this
         converted at all"), `judgment_target_percent()` [inbound],
         `judgment_target_ratio()` [outbound],
         `judgment_promise_direction()`, `judgment_promise()` [factory].
       - thresholds — `manifest/thresholds.py` (bound tables, the
         closure table `THRESHOLD_TYPE_FIELDS` and `SEGMENTS_METRICS`
         (opensrm-7zpz), `FORBIDDEN_THRESHOLD_KEYS`, `srm_v1_threshold()`,
         `threshold_to_v2_entry()`, `check_type_fields()`, `check_outcome_signal()`,
         `parse_bounds()`, `is_duration()`, `normalise_bins()`,
         `duration_seconds()`, `duration_milliseconds()`), also package-internal and not
         re-exported, except `duration_seconds()` and
         `threshold_to_v2_entry()`, which are public and re-exported from
         `manifest/__init__.py` (the latter so consumers serialise a
         threshold through the one validated emitter, opensrm-7zpz).
         `threshold_from_v2_entry()` (opensrm-908x; public, re-exported;
         defined in `parser/v2.py` because it wraps
         `_parse_judgment_threshold`) is its inverse.
       - threshold evaluation (the exception to the list's "not
         re-exported") — `manifest/evaluation.py` (E1-E4 evaluator,
         outcome model, and the `Status`/`MissingReason`/`ResultReason`
         types), `manifest/threshold_series.py` (metric
         contract), `manifest/judgment_series.py` (the §4.5 decisions,
         reversals, outcomes and decision-confidence names, opensrm-l3rp, and the
         judgment ratio contract `JUDGMENT_RATIOS` with its PromQL
         builders and `guarded_ratio`, opensrm-wo62.3; `outcomes` is
         incorrect over correct-or-incorrect outcomes, opensrm-90xp) and
         `manifest/slo_series.py` (classical-SLO
         recording-rule contract, opensrm-h0at) are public, re-exported
         from `manifest/__init__.py`, and sit beside
         `manifest/thresholds.py`.
       - domain guards, used on the CLASSICAL writers too, not just
         judgment — `require_number()` (numeric or a string spelling
         one; raises ValueError where a bare `float()` raised an
         undeclared TypeError) and `check_finite()` (no target is ever
         legitimately NaN or infinite, in any space — a NaN target made
         `validate_contracts()` report a breach as clean).
       - OpenSLO `targetPercent` is accepted as well as `target`
         (`openslo/parser.py::_objective_target_percent`); `target` is a
         ratio and multiplied by 100, `targetPercent` is already 0-100
         and taken as-is. Exactly one of the two, per OpenSLO.
       - v2 contract and dependency availabilities are RATIOS, checked at
         parse time (opensrm-f0co): `contracts[].promise.availability` and
         `dependencies[].expected_availability` must be the schema's
         `Ratio`, a number from 0 to 1 (`parser/v2.py::_ratio`). Unlike
         `require_number`, a string that spells a number is refused, as
         the schema's `type: number` says. srm/v1's fields of the same
         meaning are not checked yet (opensrm-ev8r).
       - An OpenSLO latency SLO's bound is the
         `opensrm.nthlayer.io/latency-threshold` annotation
         (`openslo/parser.py::LATENCY_THRESHOLD_ANNOTATION`, CORE §4.2.1,
         opensrm-8jpp): a Duration > 0, read into
         `SLODefinition.threshold_ms`. It also forces `slo_type` to
         `latency`. `displayName` is never read for a unit or bound, so
         `unit` stays None for OpenSLO. The opensrm/v1 converter writes
         the annotation from the highest declared percentile.
       - OpenSLO `ratioMetric` is {good, total}, {bad, total} or raw with
         a `rawType`, enforced by the parser (opensrm-zo0o; spec vendored
         at `tests/fixtures/openslo/ratio-metric-v1.md`). `bad` fills
         `SLODefinition.bad_query`; the legacy `indicators[].success_ratio`
         fills `good_query` / `total_query`.
     - Only the three MAXIMA complement (`reversal_rate`,
       `high_confidence_failure`, `escalation`). `outcomes` and
       `audit_sampling` are already floors — scale only. Error magnitudes
       are not SLO targets. They are `JudgmentThreshold` bounds
       (`manifest/thresholds.py`, decision 3c, opensrm-l33e), stored as
       declared and never converted, and they are not in
       `SLODefinition.target` at all.
   - opensrm/v1 targets are 0-1 ratios and `convert_opensrm_v1_to_v2`
     writes them as ratios — it never multiplies by 100; the v2
     parser converts to percent on load.
   - Load-time validator in `manifest/target_validation.py` flags
     targets in `(0, 1)` as likely ratio author errors via
     `TargetConventionWarning(UserWarning)`. Tests in
     `tests/test_target_validation.py` pin the boundaries.
   - Decision record (opensrm-5fff):
     `nthlayer/docs/superpowers/specs/2026-05-06-slo-target-convention-decision.md`.

2. **Lint floor is frozen.** Ruff
   `select=["E4","E7","E9","F","I","UP","SIM","B"]`.
   `E501` and the full `W` family are separate hygiene calls, not
   part of the floor. No `per-file-ignores` — keep tests' imports
   above `pytestmark` / `pytest.importorskip` blocks. See `AGENTS.md`
   for full lint discipline.

3. **Public API is the top of each `__init__.py`.** Changing or
   removing a re-export breaks downstream consumers (observe, measure,
   correlate, respond, learn workers, plus core and bench). Add to
   the re-export list when a new symbol is meant to be public; never
   silently rename.

4. **`verdicts` and `records` are distinct subsystems.** Verdicts =
   *what did the AI decide* (mutable, queryable). Records =
   content-addressed append-only audit trail. They share concepts but
   not types — do not collapse them.

5. **`assessment` is not a `verdict_type`.** Removed in
   opensrm-saun.1.2. Topology drift, contract divergence, and
   correlation snapshots are observations → use `ASSESSMENT_KINDS`
   (`cloudevents.py`), not `VALID_VERDICT_TYPES`.

6. **Tests must use the structured-data primitives the spec
   prescribes.** Don't assert on raw stdout/stderr strings; assert
   on exit codes, enum values, dataclass fields, store-returned
   records. Captured-text assertions break under any formatting
   change and miss real regressions.

## Where to find detail

- Module layout, public API, subsystem cross-reference: `docs/architecture.md`.
- LLM provider routing, retry behaviour, env vars, CI canned-LLM stub:
  `docs/llm-interface.md`.
- Ecosystem-wide specs (envelope, telemetry, decision records,
  manifest formats): `nthlayer/docs/specs/`.
- Project memory / Rob's preferences across sessions:
  `~/.claude/projects/-Users-robfox-Documents-GitHub-nthlayer-ecosystem/memory/MEMORY.md`.
- Beads (issue tracking): `cd opensrm && bd ready --json`.

## Where this fits in the ecosystem

- Consumed by every other ecosystem member except `opensrm` (spec
  repo, no Python).
- Distributed as `nthlayer-common` on PyPI under Apache 2.0.
- Released via `release-please-action@v4` + trusted-publishing; a
  Docker-based smoke gate (`tests/smoke/test_imports.py`) runs against
  the freshly-built wheel before publish blocks the release.
