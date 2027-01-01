# nthlayer-common architecture

Internal reference for the package's module layout and public API
surface. Reflects the post-consolidation state (opensrm-hty.7,
2026-04-26) where observe/measure/correlate/respond/learn were merged
into nthlayer-workers. The verdicts subpackage moved here from
nthlayer-learn to break a circular dependency.

This file is the canonical home for the "what lives where" reference
that previously lived in CLAUDE.md AUTO-MANAGED blocks. Source code
(particularly each `__init__.py`) remains authoritative for the public
surface — this file is a fast cross-reference, not a contract.

## Top-level layout

```
src/nthlayer_common/
    __init__.py          # Re-exports across the public surface
    config.py            # Unified Config dataclass + Config.load()
    llm.py               # Raw-text LLM wrapper (httpx-based)
    llm_structured.py    # Structured LLM outputs via Instructor
    llm_stub.py          # CI stub (NTHLAYER_LLM_STUB=canned) — see llm-interface.md
    _api_keys.py         # Package-internal: redacts an API key mis-set as the model (opensrm-7um7)
    errors.py            # Error hierarchy + @main_with_error_handling + @retry
    tiers.py             # Tier, TIER_CONFIGS, normalize_tier, get_slo_targets
    slo_models.py        # SLO, ErrorBudget, SLOStatus, TimeWindow
    dependency_models.py # DependencyGraph, DependencyType, BlastRadiusResult
    domain_models.py     # Run, Finding, Team, Service
    gate_models.py       # GateResult, GatePolicy, DeploymentGateCheck
    slack.py             # SlackNotifier (webhook, fail-open)
    slack_web.py         # SlackWebClient (Web API, fail-open)
    prompts.py           # load_prompt, render_user_prompt, validate_response
    parsing.py           # clamp, strip_markdown_fences
    explanation.py       # BudgetExplanation + format_explanation()
    api_client.py        # CoreAPIClient — async client for nthlayer-core
    cloudevents.py       # CloudEvents v1.0 envelope helpers (frozen v1.5+)
    changes.py           # Deploy and config change records (opensrm-l6qh.1)
    metrics.py           # Self-observability Prometheus metrics
    telemetry.py         # NthLayer events as OTel log records (A1 §4.0)
    outcomes.py          # FinancialImpact + compute/estimate helpers (opensrm-jmy.1)
    py.typed             # PEP 561 marker
    clients/             # HTTP clients (BaseHTTPClient + service-specific)
    providers/           # PrometheusProvider, GrafanaProvider, etc.
    identity/            # ServiceIdentity, IdentityResolver, OwnershipResolver
    records/             # Decision Records — content-addressed audit trail
    verdicts/            # Atomic AI judgment model (moved from nthlayer-learn)
    overrides/           # Human override ingestion (nthlayer.reversal, opensrm-jmy.4)
    governance_bridge/   # External governance webhook protocol (opensrm-jmy.5)
    manifest/            # Unified OpenSRM manifest parsing (v1, v2, OpenSLO, legacy)
                         #   + opensrm_v1.py: opensrm/v1 -> v2 converter (public,
                         #     re-exported); load_manifest rejects opensrm/v1
                         #   + scan.py: walking a directory that holds
                         #     manifests alongside other YAML
                         #   + evaluation.py: pure threshold evaluation (E1-E4);
                         #     public, re-exported (with the Status,
                         #     MissingReason, ResultReason types; reasons:
                         #     no_data_source, no_data, insufficient_window,
                         #     lower_bound, beyond_top_bucket)
                         #   + judgment_series.py: A1 §4.5 decisions,
                         #     reversals, outcomes and decision-confidence series
                         #     names (public, re-exported; opensrm-l3rp),
                         #     and JUDGMENT_RATIOS + judgment_ratio_terms/
                         #     guarded_ratio/judgment_ratio_query: the ratio generate
                         #     records and workers queries (opensrm-wo62.3;
                         #     outcomes added by opensrm-90xp)
                         #   + slo_series.py: classical-SLO recording-rule
                         #     contract, SloSeries + ERROR_BUDGET_REMAINING
                         #     (public, re-exported; opensrm-h0at)
                         #   + threshold_series.py: threshold metric contract
                         #     (public, re-exported)
                         #   + thresholds.py: judgment-threshold bound tables,
                         #     FORBIDDEN_THRESHOLD_KEYS, srm_v1_threshold,
                         #     threshold_to_v2_entry, check_type_fields,
                         #     parse_bounds, is_duration, normalise_bins,
                         #     duration_seconds (package-internal except
                         #     duration_seconds and threshold_to_v2_entry,
                         #     which are re-exported)
```

## Subsystem references

The detailed cross-reference for each subsystem (records, verdicts,
overrides, governance_bridge, manifest, LLM stub, cloudevents) is
captured here so an agent does not need to read source first to know
what exists. **Source remains authoritative** — these notes can drift.

### Config (`nthlayer_common.config`)

- `Config.load(path?) -> Config` — resolution order: explicit path →
  `NTHLAYER_CONFIG` env → `./nthlayer.yaml` → empty defaults.
- `Config.from_dict(data)` (tests, `source="dict"`).
- `Config.get(dotpath, default=None)` — nested access.
- Convenience properties: `store_path`, `deployment_id`, `default_model`,
  `prometheus_url`.
- Env overrides: `NTHLAYER_CONFIG`, `NTHLAYER_STORE_PATH`,
  `NTHLAYER_MODEL`, `NTHLAYER_DEPLOYMENT_ID`, `NTHLAYER_PROMETHEUS_URL`.
- Spec: NTHLAYER-COMMON-v1 §10.

### Errors (`nthlayer_common.errors`)

- Hierarchy: `NthLayerError` → `ConfigurationError`, `ProviderError`,
  `ValidationError`, `BlockedError`, `PolicyAuditError`, `WarningResult`.
- **Tier-boundary errors** classify by retryability (not CLI exit code):
  `TransientError` (502/503/504/429, connection errors, timeouts →
  PROVIDER_ERROR exit), `PermanentError` (400/401/403/404/409/422 →
  VALIDATION_ERROR exit), `DegradedError` (continue with degraded output
  → WARNING exit).
- `classify_http_error(status, message?, detail?) ->
  TransientError | PermanentError` — unknown 5xx → transient,
  unknown 4xx → permanent.
- `@retry(*, on=TransientError, max_attempts=3, initial_backoff=1.0,
  max_backoff=30.0, backoff_factor=2.0)` — async-only; raises TypeError
  at decoration if applied to a sync function.
- `ExitCode`: SUCCESS=0, WARNING=1, BLOCKED=2, CONFIG_ERROR=10,
  PROVIDER_ERROR=11, VALIDATION_ERROR=12, UNKNOWN_ERROR=127.
- `@main_with_error_handling(*, show_traceback=False, log_errors=True)`:
  CLI decorator; KeyboardInterrupt → exit 130.
- `format_error_message(error) -> str`.

### Tiers (`nthlayer_common.tiers`)

- `Tier`: CRITICAL / STANDARD / LOW (+ tier-1/2/3 aliases).
- `TIER_CONFIGS`, `normalize_tier()`, `get_tier_config()`,
  `get_slo_targets()`.

### Verdicts (`nthlayer_common.verdicts`)

Atomic AI judgment model — migrated from nthlayer-learn to break a
circular dependency. **Distinct from `records`**: verdicts are *what
did the AI decide*; records are the immutable content-addressed audit
trail.

- Models (dataclasses): `Verdict`, `Producer`, `Subject`, `Judgment`,
  `Outcome`, `Lineage`, `Metadata`, `Override`, `GroundTruth`,
  `Relation`, `RelationRule`, `AccuracyReport`. v1.5 transitional fields on Verdict:
  `verdict_type`, `pipeline_latency_ms`, `chain_depth`, `parent_ids`,
  `service`.
- Decision id and relations (opensrm-duy9, from the opensrm-7t3q
  ruling): `Verdict.decision_id` is the optional `nthlayer.decision.id`
  (A1 §4.1) of a verdict that is a decision. `Verdict.relations` is a
  list of `Relation(kind, id, target_kind)`. `RELATION_RULES` is the
  one table, kind → (allowed target kinds, retains target);
  `VALID_RELATION_KINDS`, `VALID_RELATION_TARGET_KINDS`, the kind /
  target check in `Relation` and `RELATION_KINDS_RETAINING_TARGET` are
  derived from it. A pair outside the table is a ValueError at
  construction and in `from_dict`, so a stored verdict with one does not
  load. `decision_id` and `relations` are checked again by `to_dict`
  (opensrm-he37): Verdict is mutable, so a value set after construction
  is refused when the verdict is written, by `SQLiteVerdictStore.put`
  among others, rather than stored to fail every later read. `parent_ids` is
  verdict-to-verdict chain lineage only; assessment ids go in
  `relations`. That rule is documented, not checked (id shape cannot
  tell the two apart).
- Constants: `VALID_SUBJECT_TYPES`, `VALID_ACTIONS`,
  `VALID_OUTCOME_STATUSES`, `VALID_VERDICT_TYPES`, `TTL_DEFAULT=90d`,
  and the relation constants `RELATION_RULES`, `VALID_RELATION_KINDS`,
  `VALID_RELATION_TARGET_KINDS`, `RELATION_KINDS_RETAINING_TARGET`.
  Note: `assessment` is **not** a verdict_type (removed in
  opensrm-saun.1.2) — topology_drift/contract_divergence/
  correlation_snapshot are observations → ASSESSMENT_KINDS.
- Outcome statuses (`VALID_OUTCOME_STATUSES`, opensrm-qexh): a verdict
  starts `pending` and `resolve()` moves it to one of five. Who writes
  each in the shipped ecosystem:
  - `confirmed`: core's `POST /verdicts/{id}/outcome` (its default
    `outcome_status`).
  - `overridden`: core's override route (Bench, the override adapter).
  - `expired`: the learn worker and `SQLiteVerdictStore`'s TTL sweep,
    for a verdict whose outcome never came.
  - `partial` and `superseded`: **no shipped writer.** They are a
    contract for an external decision-maker, kept on purpose: core
    accepts both on `POST /verdicts/{id}/outcome`, learn scores
    `partial` 0.5, and the stores count it in `partial_rate`.
    `supersede(old, new)` resolves `old` as `superseded` and links the
    two; nothing in the runtime path calls it yet.
- Operations: `create`, `link`, `resolve`, `supersede`. Thread-safe ID
  format: `vrd-{date}-{uuid8}-{seq:05d}`.
- Store: `VerdictStore(ABC)` with `MemoryStore` and
  `SQLiteVerdictStore` (WAL mode, thread-local connections).
  `update_outcome(verdict_id, outcome, *, expected_status=None)` —
  unconditional last-writer-wins by default; supplying
  `expected_status` turns it into compare-and-swap and raises
  `OutcomeStatusMismatch(ValueError)` on miss (opensrm-jmy.11).
- Serialisation: `to_dict` / `to_json` / `from_dict` / `from_json` —
  wire boundary renames `timestamp`→`created_at`,
  `verdict_type`→`type`; `from_dict` accepts both wire-canonical and
  legacy internal names.

### Records (`nthlayer_common.records`)

Content-addressed append-only audit trail. Six tables: assessments,
verdicts, evaluations, incidents, prompts, responses.

- Models: `Assessment`, `Verdict`, `Evaluation`, `Incident`;
  `Summaries(technical, plain, executive)` with `truncated()`;
  `ZERO_HASH` genesis sentinel.
- Hashing: `canonical_json(record)` (sorted keys UTF-8, excludes
  `hash`/`previous_hash`) → `compute_hash(canonical)` → SHA-256 hex.
  `verify_hash(record) -> bool`.
- Verdict bridge:
  `build_decision_verdict(...) -> Verdict` (pure factory; truncates
  technical/plain summaries to 280 chars, executive to 140 chars);
  `write_decision_verdict(store, ..., max_retries=1) -> None` (atomic
  writer; retries once on `ChainForkError`; fail-open).
- Store: `DecisionRecordStore` Protocol; `SQLiteDecisionRecordStore`
  WAL mode + thread-local conns + 5s busy timeout.
  - Record tables use INSERT + IntegrityError: same hash → idempotent
    return; different hash claiming same chain position →
    `ChainForkError("Chain fork detected")`.
  - Incidents and prompts/responses use INSERT OR IGNORE.
- Verification: `verify_chain(...)` and `verify_incident(...)` return
  structured results checking hash integrity, chain linkage, genesis
  zero-hash, timestamp contiguity, and (for incidents) that all
  referenced hashes resolve.

### Overrides (`nthlayer_common.overrides`)

Human override ingestion: the override event schema (emitted on OTel as
OpenSRM Addendum A1's `nthlayer.reversal`, formerly `gen_ai.override`),
privacy controls, and verdict binding (opensrm-jmy.4, spec §4).

- `OverrideEvent` — required: `decision_id`, `service`,
  `corrected_action`, `reviewer`. Optional: `original_action`,
  `reason`, `confidence_at_decision` ([0.0, 1.0]), `source_system`,
  `timestamp` (tz-aware, default utcnow). `is_high_confidence_failure`
  property (confidence > 0.85). `to_otel_attributes()` (A1 `nthlayer.reversal.*`)
  and `to_dict()` (HTTP wire names) are deliberately distinct.
- `OverridePrivacyConfig(pre_redacted=False, plaintext_reviewer=False,
  exclude_reason=False)`. `plaintext_reviewer` is a DEPRECATED alias
  for `pre_redacted` (both trigger identical `trust_wire = ...`
  predicate).
- `hash_reviewer(reviewer) -> str` (stable SHA-256 hex; GDPR
  pseudonymisation baseline, not anonymisation).
- `map_webhook_to_override(payload, mapping, *, defaults=None)` —
  dotted-path adapter for arbitrary webhook shapes. Required-field
  guard uses `is None` (not falsy) so JSON null surfaces distinctly
  from `""`.
- `apply_override_to_verdict(store, event, *, privacy=None) ->
  Verdict | None` — first-writer-wins via store-level CAS; returns
  None on unmatched ID, terminal status, audit-trail conflict, or CAS
  miss; structured warnings on every None path.
- `build_override(event, privacy) -> Override` — the Override an event
  records (reviewer hashed unless `pre_redacted`, reason dropped under
  `exclude_reason`), and `OPEN_FOR_OVERRIDE` — the outcome statuses a
  fresh override may replace (`{"pending"}`). An identical replay onto an
  `overridden` verdict is idempotent and a different one conflicts; that rule
  is not in the set, and each consumer applies it before the gate. Public for nthlayer-core's
  `/override`, which writes an override child rather than calling
  `apply_override_to_verdict` [opensrm-dnwp]. The old private names
  `_build_override` / `_OPEN_FOR_OVERRIDE` stay as aliases for released
  cores (<= 4.4.2), until common 6.0.0.

### Governance bridge (`nthlayer_common.governance_bridge`)

Webhook protocol for external governance platforms (opensrm-jmy.5,
spec §5). Foundation only: signal schemas + outbound emitter. Worker
integration and the inbound adapter sidecar are tracked in follow-ups
(jmy.13/14/15/16).

- Outbound: `AutonomyChangeSignal`, `PolicyRecommendationSignal`,
  `IncidentOpenedSignal`.
- Inbound (delivered via the bridge adapter sidecar, not yet
  implemented): `PolicyUpdatedSignal`, `AutonomyRestoreRequest`.
- All signals carry `version="v1"` and an immutable `signal_type`
  (init=False — prevents one signal kind being forged as another on
  the wire). `to_payload()` returns the wire dict per spec §5
  (`signal_type` → `"type"` on the wire; None optionals dropped).
  Tz-aware timestamps enforced.
- `GovernanceBridgeEmitter(webhook_url, *, auth_token=None,
  max_attempts=3, initial_backoff=1.0, max_backoff=30.0,
  backoff_factor=2.0, timeout=10.0, client=None)` — async, async
  context manager. `emit(signal) -> EmitResult` never raises
  (fail-open per spec §5 principle 6). Retries 408/429/5xx + connection
  errors with exponential backoff; non-retryable 4xx → permanent
  failure (still fail-open). Bearer auth attached when `auth_token`
  supplied; injectable client for tests.
- Idempotency: receivers dedup on `(type, service, timestamp)` per
  spec principle 3; `signal.to_payload()` is pure and stable across
  retries.

### Manifest (`nthlayer_common.manifest`)

Unified OpenSRM manifest parsing — v1 (srm/v1), v2
(opensrm.nthlayer.io/v2), OpenSLO subpackage, legacy NthLayer formats.
The published `opensrm/v1` schema is migrate-only: `load_manifest` rejects it.
Implements C-X.2 (manifest format migration).

- `manifest/opensrm_v1.py` — `convert_opensrm_v1_to_v2(data, *,
  service_type=None) -> MigrationResult(manifest, unmapped)` converts an
  `opensrm/v1` document to v2 (AUTHORING §7). `unmapped` lists, in document
  order, every `UnmappedField(path, reason, kind)`: kind `"dropped"` (no v2
  home, not in the output) or `"assumed"` (converted with a value v1 does not
  declare — today only judgment calibration's `measurement.bins: 10`).
  `MigrationResult.lossy` is True only when something was dropped; assumed
  entries are informational, so they alone must not force `--allow-lossy`.
  Unconvertible input raises `OpenSRMV1MigrationError(ValueError)`.
  `OPENSRM_V1_REJECTION` is the loader's message template. `load_manifest`
  raises `ManifestLoadError` naming `nthlayer-generate migrate-manifest` for
  any `opensrm/v1` document, whatever `format=` says (opensrm-pnmv).

**Scanning a mixed directory** (`manifest/scan.py`). `load_manifest`
raises for any YAML it cannot parse as a manifest, including files that
never claimed to be one. Callers walking a specs directory need to
separate "a manifest that was aiming to load and failed" from "foreign
YAML sharing the directory" — count the first, and the operator learns
their view is partial; count the second, and a coverage caveat fires on
every mixed-directory run until nobody reads it.

- `scan_manifest_files(dir) -> ManifestScan(files, suffix_collisions)` —
  the full answer. `files` is every `.yaml`/`.yml` entry directly under
  `dir` that is not a directory, sorted, suffix matched
  case-insensitively, **one per stem**; `suffix_collisions` is a list of
  `SuffixCollision(stem, kept, dropped)` for the rest. Both suffixes
  always, and `.YAML` too: an unlisted file is a silent subset reached by
  file extension. Dangling symlinks are listed deliberately, so a stale
  overlay link is counted as a failure rather than vanishing.
- `iter_manifest_files(dir) -> list[Path]` — the same files, with each
  collision raised as a `ManifestCollisionWarning` instead of returned
  (opensrm-xvwt). A warning, not a log: this is a library, and
  nthlayer-common never calls `structlog.configure`, so a structlog event
  went to STDOUT and would interleave with a consumer CLI's machine-readable
  output. A
  directory holding both `svc.yaml` and `svc.yml` previously yielded both,
  so measure double-counted verdicts per window and observe inflated SLO
  counts, silently, because both files are valid manifests. `.yaml` wins,
  then the exactly-lowercase spelling over a case variant, then the name.
  Signature unchanged because three nthlayer-workers call sites depend on
  it; a caller that should SURFACE a set-aside file to an operator wants
  `scan_manifest_files`. Grouping is by STEM, so a collision may be two
  DIFFERENT services rather than a duplicate — which is why nothing drops
  without a notice. Stems are NFC-normalised, since APFS preserves rather
  than enforces normalisation, so `café.yaml` (NFC) and `café.yml` (NFD)
  would otherwise be two services — note the reported `SuffixCollision.stem`
  is therefore NFC, matching neither filename byte-for-byte when one is NFD.
- `foreign_yaml_reason(path) -> str | None` — `None` when the file was
  aiming to be a manifest (so the caller counts it), a short reason when
  it plainly was not (so the caller can log rather than drop it silently).
  Recovers intent only while evidence of intent survives; see its
  docstring for the stated limit.
- `MANIFEST_SUFFIXES` — the two suffixes, for callers doing their own walk.

Used by `nthlayer_workers` observe, learn and measure. **Look here before writing
a fourth directory walk** — three existed before this was shared
(opensrm-oh27, opensrm-3470).

- `load_manifest(path, environment?, format="auto",
  suppress_deprecation_warning?) -> ReliabilityManifest` —
  auto-detects format from `apiVersion`. v1 resolves templates
  (missing → warning). v2 resolves templates (missing → parse error).
  Legacy emits `LegacyFormatWarning`; a legacy databases or upstream
  entry's `slo.availability` must be null or a percentage, a finite
  number from 0 to 100, kept as declared (`DependencySLO.availability` is
  a percentage for legacy and srm/v1 and a ratio for v2; readers convert
  by source format) [opensrm-ntkj]. All parse failures wrapped in
  `ManifestLoadError`. A v2 dependency that declares `type` is refused
  (`OpenSRMV2ParseError`, naming the dependency): v2 has no such key, and
  the entity ref kind carries it (AUTHORING 7.5; `resource:` for a
  database, cache or queue). 6.5.0 warned with
  `DependencyTypeDeprecationWarning(UserWarning)` (opensrm-fyo4.1); the
  class is no longer emitted but stays importable until the next major
  (opensrm-fyo4.3). `convert_opensrm_v1_to_v2` writes only the ref kind.
  The v2 parser also refuses three shapes the schema or AUTHORING rule
  out (opensrm-xktw.1; decision `v2-parser-schema-divergences.md`):
  `spec.observability` (AUTHORING 7.1 maps it to `spec.instrumentation` or
  to nothing; `ReliabilityManifest.observability` is None for v2), a
  `spec.service.name` that is missing or not a non-empty string (no
  fallback to `metadata.name`), and a `required_metrics` item that is not
  a mapping or lacks `name` or a `type` from counter, gauge, histogram and
  summary (no default to counter).
- `is_manifest_file(path) -> bool` — content-based (apiVersion, kind,
  or service+name+team+tier+type). True only for
  `ManifestFileKind.MANIFEST`.
- `classify_manifest_file(path) -> ManifestFileKind` — `MANIFEST`,
  `NOT_MANIFEST` or `UNREADABLE` (opensrm-chd5). `UNREADABLE`: the file
  could not be read, or it is not UTF-8 or does not parse while its raw
  text contains `opensrm` or `srm/`. Without a marker, a file that does
  not parse is `NOT_MANIFEST`. A directory scan should report its
  `UNREADABLE` files as one "could not tell: N files" line (generate's
  scans move to it in opensrm-3435). Only the read and the parse are
  guarded (anything the decode or `yaml.safe_load` raises): an error in
  the format predicates now propagates from `is_manifest_file` too, where
  it used to read as False.
- `ReliabilityManifest` dataclass; required: `name`, `team`, `tier`,
  `type`. Optional: `slos`, `dependencies`, `ownership`,
  `observability`, `deployment`, `contracts`, `instrumentation`,
  `alerting` (raw dict for nthlayer-generate), `outcomes` (opensrm-jmy.1).
- Select SLOs by kind with `ReliabilityManifest.get_classical_slos(kind)`
  [opensrm-5r2q], never by comparing `slo_type`: a judgment SLO carries
  `slo_type="availability"` (its indicator is a rate), so a bare comparison
  picks it up as an availability SLO. The helper leaves judgment SLOs out
  (`get_judgment_slos()` selects those) and matches `kind` without regard to
  case or whitespace. `tests/test_classical_slos_by_kind.py` also refuses any
  read of `.slo_type` in this package's source outside the helper and the
  target-convention warning's label.
- SLO target convention: **0-100 percentage canonical** across all
  NthLayer-internal consumers, for classical *and* judgment SLOs. The
  OpenSLO surface (`slo_models.SLO`) uses 0.0-1.0 ratio; conversion
  happens at **both** boundaries — outbound in nthlayer-generate and
  `v1_compat`, inbound in both manifest parsers.
  `target_validation.py` owns that convention: the load-time validator
  flagging targets in (0, 1) as likely ratio author errors via
  `TargetConventionWarning(UserWarning)` — filterable via
  `warnings.filterwarnings(action, category=TargetConventionWarning)` —
  **and** the judgment target polarity maps and converters
  (`JUDGMENT_TARGET_FIELDS`, `TARGET_FIELD_IS_CEILING`,
  `converts_to_sli_floor`, `judgment_target_percent`,
  `judgment_target_ratio`, `judgment_promise_direction`,
  `judgment_promise`) **and** the domain guards `require_number` and
  `check_finite`, which apply to the CLASSICAL writers as well as the
  judgment ones. Those live there rather than in any one parser so v1
  and v2 cannot disagree about one shared model; they are
  package-internal but cross-module, so they are not re-exported.
  OpenSLO `targetPercent` is accepted alongside `target` —
  `target` is a ratio and scaled by 100, `targetPercent` is already
  0-100 — exactly one of the two per OpenSLO. A `ratioMetric` must be
  {good, total}, {bad, total} or raw with a `rawType`, per OpenSLO
  (vendored at `tests/fixtures/openslo/ratio-metric-v1.md`); `bad` fills
  `SLODefinition.bad_query`, and the legacy `indicators[].success_ratio`
  fills `good_query` / `total_query` (opensrm-zo0o, `upgrading-5.12.md`).
  Only the three maxima complement; `outcomes` and
  `audit_sampling` scale only; error magnitudes are left unconverted
  pending decision 3c. See
  `nthlayer/docs/superpowers/specs/2026-05-06-slo-target-convention-decision.md`
  (opensrm-5fff) and
  `nthlayer/docs/superpowers/decisions/slo-target-units-and-judgment-semantics.md`
  (opensrm-ocvu).
- v2 specifics: Backstage entity refs (`kind:namespace/name`)
  resolved at parse time (failure → parse error). Service type is
  READ from the required `spec.service.type` field, never inferred;
  `metadata.labels.type` is not consulted (opensrm-ih0v). Valid values
  are the spec's six plus an `^x-[a-z][a-z0-9-]*$` extension branch.
  Consumers should call `resolve_service_type` (resolves aliases, then
  validates — that order matters, since an alias is not itself a valid
  type); `is_valid_service_type` and `valid_service_types_phrase` are the
  underlying predicate and the shared error wording. Only an `ai-gate` may declare
  `judgment_slo`, matching schema.json's `ServiceManifest.allOf`.
  `$ref`s (`spec.slo` and `spec.judgment_slo`, one rule in
  `parser/_refs.py`, opensrm-a742): a relative path from the manifest's
  directory, which may use `../` but must resolve inside the load root
  (default: the manifest's directory; `load_manifest(..., ref_root=)` widens
  it). Absolute paths and URIs are refused.
- `spec.judgment_slo` items (CORE §5.1, opensrm-a742): an inline
  JudgmentSLOSpec, named `{service}-{judgment_type}`; or a `$ref` to a
  standalone `kind: JudgmentSLO` document, which must declare
  `spec.service` and keeps its `metadata.name`. Either way the judgment SLO
  belongs to the manifest's service: a `service` that is set must equal
  `spec.service.name` exactly, else the load is refused. A manifest
  declares each judgment type once. The embedded `kind: JudgmentSLO`
  document (the pre-a742 form: an item with `apiVersion`, `kind`,
  `metadata` or `spec`) is refused since 6.0.0 with an error naming the
  file and both replacements (opensrm-wb6v); 5.22.0 to 5.25.x loaded it
  with an `EmbeddedJudgmentSLOWarning`, which 6.0.0 removes.
  `convert_v1_to_v2` emits the inline form, so a migrated judgment SLO is
  now named `{service}-{judgment_type}` where it was the bare judgment type
  before 5.22.0. Consumers keyed on the name (generate's goldens and
  dashboards) see the rename.
- Judgment thresholds (decision 3c, opensrm-l33e): segments, stability,
  calibration, audit_backlog and feedback_latency are error magnitudes, not
  SLOs. They parse to `JudgmentThreshold` (`models.py`; its own
  `ThresholdMeasurement` holds the measurement/probe/segment fields, not the
  judgment-SLO `JudgmentMeasurement`) and land in
  `ReliabilityManifest.judgment_thresholds`, never in `slos`. Bounds are stored
  as declared, never converted. Vocabulary sets: `V2_JUDGMENT_SLO_TYPES` and
  `V2_JUDGMENT_THRESHOLD_TYPES`. Entries are closed (CORE §5.5, opensrm-7zpz):
  `thresholds.check_type_fields` rejects any key a type does not define, from
  the one `THRESHOLD_TYPE_FIELDS` table (pinned against schema.json). A
  `segments` entry names its `metric` (`reversal_rate`,
  `high_confidence_failure`, `outcomes`, `escalation`) and that metric's
  parameter, carried on `ThresholdMeasurement` (`source`,
  `confidence_threshold`, `outcome_signal` as an `OutcomeSignal`), with the
  population `window` defaulting to `30d`. The srm/v1 lift accepts only
  `target`, `window`, `unit`, `description` and `labels` (opensrm-1rnr). See
  `docs/upgrading-4.0.md` and `docs/upgrading-5.0.md`.
- `ReliabilityManifest.authored_type` — the service type as written, before alias
  resolution (opensrm-z3ab invariant; set by every parser). Use `authored_type` for `${type}`
  substitution into user PromQL; use `type` for comparisons.
- OpenSLO SLO types are inferred, with `custom` as the fallback [opensrm-47tt]. OpenSLO has no SLO type; `SLODefinition.slo_type` is NthLayer's own. The conventions come first and are unchanged: a ratio is `availability`, a quantile or duration query is `latency`, and a name that says what it measures is taken at its word. An SLO that matches none of them and has an indicator with a query loads as `custom`, with nothing assumed about what the query returns: no ratio queries, no `threshold_ms`, no percentile. A custom SLO on a `thresholdMetric` must also declare the objective's `op` (`lte`, `gte`, `lt`, `gt`) and a finite numeric `value`; SLOs typed by a convention are not checked for them. `op` and `value` are validated, not stored. The query must come from the metric the indicator declares: a direct `indicator.spec.query` beside a raw `ratioMetric`, or beside a `thresholdMetric` that gave no query, does not make the SLO custom. An SLO with no query to carry is still refused, and the message says OpenSLO requires `indicator` or `indicatorRef`.
- Legacy-format manifests parse judgment SLOs like srm/v1 [opensrm-wo62.1]: SLO resources named for a v2 judgment type get `judgment_type`, measurement and statistical requirements via `parser._shared.judgment_slo_fields`; resources named `calibration` / `feedback_latency` are lifted into `JudgmentThreshold`s through srm/v1's lift (`objective` → `target`; `spec.indicator` is dropped with a `LegacyFormatWarning`; any other key the lift cannot carry, a missing objective, or both `objective` and `target` raise `ManifestLoadError`).
- Legacy-format SLOs carry a latency `threshold_ms` [opensrm-wo62.4.7, opensrm-wo62.4.24]: the first declared of `indicator.threshold_ms`, the plural `indicators[].threshold_ms`, `threshold_ms`, `latency_threshold`. The list's entries must declare the same number (else `ManifestLoadError` naming the SLO); entries that declare none are ignored. An environment overlay that declares a threshold in any of the four places removes the base's from all four before the merge. The list's other keys (`percentile`, `latency_query`, a custom entry's `threshold` and `metric`) are not read.
- Legacy-format SLO targets are guarded like the other four writers of `SLODefinition.target` [opensrm-1lhl]: `objective`, else `target`, where null is undeclared (an SLO declaring neither is dropped, opensrm-wo62.4.17) and any other value, 0 included, is the target. It must be a number or a string spelling one, never a boolean, never NaN or infinite, else `ManifestLoadError` naming the SLO. Range is not checked.
- v1→v2 compat helpers in `v1_compat.py`:
  `default_statistical_requirements`, `default_measurement`,
  `convert_v1_contract`, `convert_v1_to_v2(v1_data: dict) -> dict`.

### CloudEvents (`nthlayer_common.cloudevents`)

CloudEvents v1.0 envelope helpers. Envelope format frozen from v1.5
onwards (spec NTHLAYER-TELEMETRY-ENVELOPE-v1 §3). `NTHLAYER_DEPLOYMENT_ID`
env sets default deployment ID (default `"default"`).

- `wrap_verdict(verdict, *, component="unknown", deployment_id=None)
  -> dict` — requires `id`; subject from `service` as
  `"component:default/{service}"`. Type from `_VERDICT_TYPES`
  (delegates to `VALID_VERDICT_TYPES`); unknown →
  `io.nthlayer.verdict.unknown.v1`.
- `wrap_assessment(...)` — same shape; kind from `ASSESSMENT_KINDS`
  (13 values: slo_status, judgment_slo_evaluation,
  judgment_threshold_evaluation, burn_rate,
  drift_signal, portfolio_status, deploy_gate, dependency_graph,
  correlation_snapshot, topology_drift, contract_divergence,
  retrospective, calibration_signal). Unknown →
  `io.nthlayer.assessment.unknown.v1`.
- `wrap_change(change, *, component="unknown", deployment_id=None)` —
  deploy and config changes [opensrm-l6qh.1]; type
  `io.nthlayer.change.<change_type>.v1` from `changes.CHANGE_TYPES`,
  unknown → `io.nthlayer.change.unknown.v1`. `time` is the change's
  `occurred_at`; requires `id` and `occurred_at` (no "now" fallback).
  Subject is `component:default/<bare name>`: a `component:<namespace>/`
  ref-form `service` is normalized first, not double-prefixed.
- `parse_cloudevent(envelope)` — extracts `data`; validates
  specversion/type/source/id and `specversion=="1.0"`; raises on
  missing attrs or wrong specversion. Empty dict if no `data` key.
- `validate_cloudevent(envelope) -> list[str]` — non-raising batch
  validator; returns issue list (empty = valid).

### Deploy and config changes (`nthlayer_common.changes`)

The record any tool posts to core's `/changes` [opensrm-l6qh.1; spec
`nthlayer/docs/superpowers/specs/2026-12-09-change-ingestion-design.md`].
Not OpenSRM §10 change events, which are changes to manifests.

- `ChangeEvent` (frozen): `id`, `service`, `change_type`, `occurred_at`
  (aware, UTC), `environment="production"`, `summary`, `source`,
  `details`, `received_at` (set by core only).
- `CHANGE_TYPES` (`deploy`, `config`, `flag`, `infra`, `other`),
  `SUMMARY_MAX_CHARS = 500`, `DETAILS_MAX_BYTES = 16384` (compact JSON).
- `parse_change(record)` validates in a fixed order (required fields,
  type, timestamp, environment, summary, source, details) and raises `ChangeValidationError`
  (a `ValueError`) whose `field` names the first failure. A naive
  timestamp is invalid; an offset is normalized to UTC. A sender's
  `received_at` is ignored.
- `change_to_dict(change)` writes UTC `+00:00` strings, omits unset
  optional fields, and writes `received_at` when set.
- `validate_service_ref(name)` raises `ServiceRefError` (a `ValueError`) for a
  `component:` ref that is not exactly `component:<namespace>/<name>` with a
  lowercase kind and both parts non-blank (`component:checkout`, an empty or
  blank part, a further `/`, `Component:...`, a leading space). Bare names
  are not checked. spec/v2/AUTHORING.md §6.5 has one ref form, and a short one
  is refused rather than guessed at [opensrm-pmmz]. `parse_change` and
  `wrap_change` apply it: ingest refuses, so core's POST /changes answers
  422 on `service`.
- `normalize_service_ref(name)` strips a leading `component:<namespace>/`;
  other names are unchanged. It never raises: read paths (core's change
  query, workers' correlation) use it on stored rows and manifest names, and
  a short ref stored before the refusal matches no service rather than
  failing the read [opensrm-pmmz, Rob's ruling 2026-12-12].

### Metrics + Telemetry

- `metrics.py` — Prometheus metrics (spec NTHLAYER-COMMON-v1 §7.3).
  Worker: `cycle_duration_seconds` (Histogram, [component],
  buckets=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0)),
  `verdicts_written_total` ([component, type]),
  `assessments_written_total` ([component, kind]),
  `heartbeats_emitted_total` ([component]),
  `llm_calls_total` ([component, model, outcome]),
  `errors_total` ([component, error_type]).
  Core: `api_requests_total` ([method, route, status] — route is the
  URL template e.g. `/verdicts/{id}`, never raw path),
  `store_size_bytes`, `wal_size_bytes`, `stuck_action_requests`
  ([service]). Helpers: `render_metrics() -> bytes`,
  `metrics_content_type() -> str`.
- `telemetry.py` — every NthLayer event as an OTel **log record**
  (A1 §4.0; opensrm-quqo). Carriage: `event_name` = the event name, no
  body, fields as attributes, severity INFO, Timestamp = the event's own
  time (A1 T1), else now.
  - `emit_event(name, attributes, *, timestamp=None) -> None` — drops
    `None` attributes; never raises.
  - `init_telemetry(service_name, *, endpoint=None, exporter=None) -> TelemetryStatus`
    — installs a LoggerProvider with an OTLP gRPC log exporter, once per
    process, flushed at exit. Endpoint: argument, else
    `OTEL_EXPORTER_OTLP_LOGS_ENDPOINT`, else `OTEL_EXPORTER_OTLP_ENDPOINT`;
    none means a no-op. `service.name` from `OTEL_SERVICE_NAME`, else the
    argument. `TelemetryStatus`: `INSTALLED`, `NO_ENDPOINT`,
    `SDK_MISSING` (endpoint set, `otel` extra absent; warns),
    `EXTERNAL_PROVIDER` (another provider holds the global slot; events go
    to it, assumed to export) or `DISABLED` (`OTEL_SDK_DISABLED=true` on
    a call made before any provider is installed: nothing is installed,
    whatever the endpoint, and a later call with the variable cleared can
    install; a provider installed before the variable was set keeps
    exporting and stays `INSTALLED`); `.exporting` is True for `INSTALLED` and
    `EXTERNAL_PROVIDER`, i.e. events are handed to an exporting provider
    (whether a collector is reachable is not known here).
  - `capture_events()` — context manager for tests: yields an
    `EventCapture` whose `.events` / `.named(name)` give `CapturedEvent`
    (`name`, `attributes`, `timestamp` ns, `severity_number`). Needs the SDK
    (`otel` or `dev` extra). Consumers assert on emissions with this, never
    by patching telemetry internals.
  - `emit_llm_event(*, model, provider, caller, input_tokens?,
    output_tokens?, cached_tokens?, reasoning_tokens?, verdict_id?,
    duration_ms?, success=True, error?) -> None` — `nthlayer.llm.call`
    with `gen_ai.*` attributes (spec §3.4, §7).
  - `is_otel_available() -> bool` — always True (the API is a hard dep).

### Outcomes (`nthlayer_common.outcomes`)

Financial-impact primitives for retrospective analysis (opensrm-jmy.1
spec §1).

- `FinancialImpact(estimated, currency, decisions_affected,
  failure_mode, volume_source)` dataclass.
- `compute_financial_impact(outcomes, *, decisions_affected,
  failure_mode, volume_source) -> FinancialImpact | None` — multiplies
  per-failure cost by impacted decision count. Returns None when
  outcomes lacks cost for the requested failure_mode.
- `estimate_decisions_in_window(outcomes, *, window) -> int | None` —
  spec-fallback decision count prorated from
  `estimated_daily_decisions` (floor to 1 when 0 < raw < 1 and daily
  > 0; None when no volume estimate or non-positive window).
- `VolumeSource = Literal["metric", "spec_estimate"]`.
- `FailureMode = Literal["false_positive", "false_negative"]`.
- Depends on `nthlayer_common.manifest.models.Outcomes`.

### Identity (`nthlayer_common.identity`)

- `ServiceIdentity`, `IdentityMatch`.
- `normalize_service_name`, `DEFAULT_RULES`.
- `IdentityResolver` (7-strategy resolution).
- `OwnershipResolver`, `OwnershipSignal`, `OwnershipAttribution`.
- Providers: Backstage, Kubernetes, PagerDuty.

### HTTP clients (`nthlayer_common.clients`)

- `BaseHTTPClient(base_url, *, timeout=30.0, max_retries=3,
  backoff_factor=2.0, circuit_failure_threshold=5,
  circuit_recovery_timeout=60)` — async httpx base with tenacity retry
  + circuit breaker. Retryable: 408, 429, 500, 502, 503, 504. Override
  `_headers()` and `_auth_tuple()` to customise.
  `is_retryable_status(code)` exported.
- `CortexClient`, `PagerDutyClient`, `SlackAPIClient`.
- `MimirRulerProvider(ruler_url, *, tenant_id, api_key, username,
  password, timeout=30.0, user_agent, max_retries=3,
  backoff_factor=2.0, rules_api_path=MIMIR_RULES_API_PATH)` — canonical
  in `clients.mimir`. Every call goes under `rules_api_path`: Mimir's
  `/prometheus/config/v1/rules` by default, `CORTEX_RULES_API_PATH`
  (`/api/v1/rules`) for Cortex (opensrm-nn35).
  `push_rules(namespace, rules_yaml)` parses the rules file and POSTs
  each group on its own (the ruler takes one group per request); a file
  with no groups, an unnamed group or a repeated name raises
  `MimirRulerError` before any request, as does the ruler refusing every
  group. Returns `RulerPushResult(success, namespace, status_code,
  message, groups_pushed, failed_groups)`, `success=False` naming the
  refused groups when only some were refused. Also `delete_rules()`,
  `list_rules()` (the ruler's YAML listing, by namespace),
  `health_check()`.

### CoreAPIClient (`nthlayer_common.api_client`)

Async httpx client for nthlayer-core API. Returns
`APIResult(ok, status_code, data, error, detail)`; never raises on API
or transport errors. The one raise is caller input: `get_verdicts(order=)`
outside `asc`/`desc` is a ValueError, before any request.

- `CoreAPIClient(base_url="http://localhost:8000", max_retries=3,
  initial_backoff=1.0, max_backoff=30.0, timeout=30.0, token=None)`.
- Authentication (opensrm-rbwy, decision D3): `token`, or
  `NTHLAYER_CORE_TOKEN` (`CORE_TOKEN_ENV`) when it is None, is sent as
  `Authorization: Bearer <token>`; unset or empty sends no header (an open
  core on loopback). A token that is empty or not visible ASCII
  (0x21-0x7e) is a ValueError at construction, and `token` is fixed once
  the client is built. 401 is `error="unauthorized"` (`UNAUTHORIZED`,
  `result.unauthorized`) with `detail={"token_sent": bool}`; 403 is
  `error="forbidden"` (`FORBIDDEN`, `result.forbidden`) with core's detail
  (`required_roles`) when it is a mapping, else None. Neither is retried,
  and either is typed whatever the body (a proxy's HTML page included).
  `whoami()` is GET /whoami: `data` is a `Whoami(principal, roles, auth)`
  (`roles` a frozenset; `auth` is `token`, `open` or `insecure-no-auth`,
  and `authenticated` is `auth == "token"`; `can_write` is true when
  `roles` holds one of `WHOAMI_WRITE_ROLES`, core's writer and operator,
  opensrm-ljut). It reads tolerantly (opensrm-w084): extra keys are ignored and a role it does not know is
  kept, so test for the role you need; an unknown `auth` is refused. A
  2xx body without the three keys, or with a wrong type or an unknown
  `auth`, is `error="invalid_whoami"` (`INVALID_WHOAMI`); a
  core without the route answers 404, passed through.
- 502, 503, 504, 429, timeouts and transport errors are retried up to
  `max_retries` times with exponential backoff, writes included. The first
  resend after a broken connection (core closes one after an unhandled 500)
  does not wait (opensrm-82m0o). Other 4xx, and a `base_url` without a
  scheme, are returned at once. No answer after the last retry →
  `status_code=0, error="connection_failed"`.
- A failed request never closes the shared connections, so calls may run
  concurrently on one client (opensrm-xyfo). `close()` ends the calls in
  flight, connecting or waiting to resend included: they return
  `connection_failed`, and core is sent nothing more for them.
- Endpoints: health; verdicts (submit, get, get_verdicts(*, service,
  verdict_type, created_after, created_before, limit=100, order=None)
  — `order` is `"asc"`/`"desc"` (opensrm-6imd); when given, core must echo
  it in the `X-Verdict-Order` response header (`VERDICT_ORDER_HEADER`), and
  a 2xx without that exact echo (a core older than the parameter, which
  ignores it and serves newest first) is returned
  `ok=False, error="order_not_applied", detail={"requested", "applied"}`
  with `data=None`; omitted, no `order` param is sent and no echo is needed,
  get_ancestors(id, max_hops?), get_descendants(id),
  resolve_outcome(id, outcome), `apply_override(verdict_id, payload)`
  — POST /verdicts/{id}/override (opensrm-jmy.18): 200=applied/idempotent,
  404=verdict_not_found, 409=conflict, 422=override_not_open (outcome not
  open; no detail; core 4.6.0+; older cores send validation_error with no
  detail) or validation_error/invalid_json (body refused: schema failure
  or malformed JSON; with detail),
  0=connection_failed); assessments (submit,
  get_assessments(*, service, kind, limit=100),
  get_assessment(assessment_id), an id that is not one path segment refused
  unsent as `invalid_assessment_id`); cases (create, get,
  get_cases(*, state, priority, service, limit=100),
  acquire_lease(case_id, holder, expires_at), release_lease(case_id),
  resolve_case(case_id, resolution_id)); change-freezes
  (create_change_freeze, get_active_freezes,
  lift_change_freeze(name, lifted_by)); deploy and config changes
  (`submit_change(change)` — POST /changes, 201 stored, 200 identical
  re-send, 409 change_conflict, 422 change_invalid;
  `get_changes(*, services, occurred_after, occurred_before,
  environment=None, limit=100, offset=0)` — GET /changes, `service`
  repeated per entry, data `{changes, truncated, next_offset}`;
  empty `services` refused unsent as `no_services`)
  [opensrm-l6qh.1]; heartbeats
  (heartbeat(component, instance_id, state?),
  get_heartbeats(threshold=30)); manifests (get_manifests,
  get_manifest(service)); component-state
  (put_component_state, get_component_state); monitoring
  (get_stuck_action_requests(threshold=60)); the change feed
  (`get_events(*, after=0, kinds=None, wait=0, limit=100, records=False)` —
  GET /events, data `{events: [{seq, kind, id, op, at}], next, last_seq}`
  (no `last_seq` from a core before 5.6.4);
  with `records` each row has its `record` (or None), and a core before 5.7.0
  does not send them and is refused as `records_not_included`
  [opensrm-bu2pg]; `kinds` repeated per entry from `EVENT_KINDS`, empty `kinds` refused unsent as `no_kinds`, a
  long-poll's request timeout is its wait plus a margin;
  `iter_events(*, after=0, kinds=None, follow=False, wait=30, limit=100,
  records=False)`
  — an async iterator over rows in `seq` order, to the feed's end or, with
  `follow`, forever (which needs `wait >= 1`: ValueError otherwise),
  asking for pages of at most `EVENTS_MAX_LIMIT` (1000, core's silent cap)
  so a full page never reads as the end; it raises `CoreAPIError`
  (carrying the `APIResult`) on a failed call, a page that breaks the
  contract (`invalid_events_page`) or a cursor above core's `last_seq`
  (`cursor_ahead`: most likely its store was replaced),
  the one method that raises) [opensrm-4m8e]; named leases, not the case
  lease (`acquire_named_lease(name, holder, ttl_seconds)` — POST, takes or
  renews, data `status` `granted`|`renewed`, 409 `lease_held`;
  `get_named_lease(name)`, 404 when no one holds it;
  `release_named_lease(name, holder)`; the name is one URL-quoted path
  segment, and a name that is empty, `.` or `..`, or holds a `/` or a lone
  surrogate is refused unsent as `invalid_lease_name`: core decodes `%2F`
  before routing, the dot segments normalise away, and a lone surrogate has
  no UTF-8 form) [opensrm-4m8e].

### Data models

- SLO: `SLO`, `ErrorBudget`, `SLOStatus`, `TimeWindow`
  (`slo_models.py`).
- Dependency: `DependencyGraph`, `DependencyType`, `BlastRadiusResult`
  (`dependency_models.py`).
- Domain: `Run`, `Finding`, `Team`, `Service` (`domain_models.py`).
- Gate: `GateResult`, `GatePolicy`, `DeploymentGateCheck`
  (`gate_models.py`).

### Slack

- `SlackNotifier` (`slack.py`) — Block Kit webhook, fail-open.
- `SlackWebClient` (`slack_web.py`) — Web API:
  `post_message`, `update_message`, `verify_signature`. Lazy httpx
  client, fail-open.
- Both log a failed send as its status code or the exception's type, never the
  exception's text, and httpx's own request line is dropped for a webhook
  send: the webhook URL and the bot token are secrets (opensrm-owg0r).

### Prompts / explanation

- `prompts.py`: `load_prompt(path)`, `render_user_prompt(template,
  **kwargs)`, `validate_response(data, schema)`.
- `explanation.py`:
  `BudgetExplanation(service, slo_name, headline, body, causes,
  recommended_actions, severity)` dataclass;
  `format_explanation(explanation, fmt)` → str (fmt:
  "table" / "json" / "markdown"). Produced by nthlayer observe,
  consumed by nthlayer respond.

## Test suite (758 tests at last full count)

See `tests/` — one file per source module. Notable:

- `tests/test_providers.py` — `TestGetSliValueNoneVsZero` (5 async
  tests, opensrm-e1gk): empty → None, zero → 0.0, short-tuple → None,
  non-numeric → None, real → float. `TestPrometheusProvider` covers
  `_parse_step_to_seconds` (5m / 1h / 30s / 1d / unknown) and numeric
  string fallback.
- `tests/test_cloudevents.py` — `TestWrapRealVerdict` (opensrm-saun.1.2)
  locks the end-to-end contract: `verdict_create` → `to_dict` →
  `wrap_verdict` must produce the correct CE type, never `.unknown.v1`.
- `tests/test_v1_to_v2_migration.py` — 14 tests across 3 classes;
  `TestDemoSpecsRoundTrip` (4) covers every demo spec under
  `nthlayer/demo/specs/`.
- `tests/test_llm_stub.py` — 26 tests for the canned-LLM stub. See
  `llm-interface.md` for the stub's role detection and structured
  factory registry.
- `tests/smoke/test_imports.py` — walks every module via `pkgutil`
  and asserts every `__all__` symbol resolves via `getattr`. Runs in
  the release-please publish gate.

## See also

- `llm-interface.md` — provider routing, env vars, retry behaviour,
  LLM stub canned shapes.
- `nthlayer/docs/superpowers/specs/2026-05-06-slo-target-convention-decision.md`
  — SLO target convention decision record (opensrm-5fff).
- Ecosystem-wide spec docs: `nthlayer/docs/specs/`.
