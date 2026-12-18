"""Verdict data models."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any, NamedTuple

VALID_SUBJECT_TYPES = frozenset({
    "agent_output", "correlation", "triage", "investigation",
    "remediation", "review", "classification", "recommendation",
    "moderation", "communication", "evaluation", "retrospective",
    "custom",
})

VALID_ACTIONS = frozenset({
    "approve", "reject", "flag", "escalate", "defer", "custom",
})

VALID_OUTCOME_STATUSES = frozenset({
    "confirmed", "overridden", "partial", "superseded", "expired",
})

# Canonical source for verdict types — judgment-bearing decisions only.
# Observations (correlation_snapshot, topology_drift, contract_divergence)
# are assessments; see nthlayer_common.cloudevents.ASSESSMENT_KINDS.
# nthlayer_common.cloudevents imports this set as the basis for CloudEvents
# type-attribute validation, keeping wire format and typed-column in lockstep.
# See docs/superpowers/decisions/verdict-assessment-taxonomy-boundary.md
VALID_VERDICT_TYPES = frozenset({
    # Auth flow (RBAC §10)
    "action_request",
    "approval",
    "capability",
    "denial",
    "execution",
    "operator_note",
    # Measure outputs (NTHLAYER-MEASURE-v1 §9)
    "autonomy_change",
    "quality_breach",
    # Core (outcome resolution — immutable, creates new verdict)
    "outcome_resolution",
    # Respond agent roles (P3-E.1+; opensrm-saun.1.2)
    "triage",
    "investigation",
    "communication",
    "remediation",
})

TTL_DEFAULT = 90 * 24 * 60 * 60  # 90 days in seconds

class RelationRule(NamedTuple):
    """One row of the relation table: what a kind may point at, and whether
    a relation of that kind keeps its target alive under retention."""

    target_kinds: frozenset[str]
    retains_target: bool


# The relation table of the opensrm-7t3q ruling (decision 3 in
# nthlayer/docs/superpowers/decisions/verdict-wire-shape.md), one row per
# kind. Everything else about relation kinds is derived from it: the closed
# sets of kinds and target kinds, the kind / target_kind check in Relation,
# and the retention set (RELATION_KINDS_RETAINING_TARGET, which core is to
# read under opensrm-gz58; it does not yet). Change the record first, then
# this table.
RELATION_RULES: Mapping[str, RelationRule] = MappingProxyType({
    "outcome_of": RelationRule(frozenset({"verdict"}), retains_target=True),
    "reverses": RelationRule(frozenset({"verdict"}), retains_target=True),
    "annotates": RelationRule(frozenset({"verdict"}), retains_target=True),
    "cause": RelationRule(frozenset({"verdict"}), retains_target=True),
    "evidence": RelationRule(
        frozenset({"verdict", "assessment"}), retains_target=False
    ),
    "trigger": RelationRule(
        frozenset({"verdict", "assessment"}), retains_target=False
    ),
})

VALID_RELATION_KINDS = frozenset(RELATION_RULES)

# What a relation may point at: every target kind some row allows.
VALID_RELATION_TARGET_KINDS = frozenset().union(
    *(rule.target_kinds for rule in RELATION_RULES.values())
)

# Kinds whose target must outlive the verdict naming it.
RELATION_KINDS_RETAINING_TARGET = frozenset(
    kind for kind, rule in RELATION_RULES.items() if rule.retains_target
)


@dataclass
class Producer:
    system: str
    instance: str | None = None
    model: str | None = None
    prompt_version: str | None = None


@dataclass
class Subject:
    type: str
    ref: str
    summary: str
    agent: str | None = None
    service: str | None = None
    environment: str | None = None
    content_hash: str | None = None

    def __post_init__(self) -> None:
        if self.type not in VALID_SUBJECT_TYPES:
            raise ValueError(
                f"Invalid subject type '{self.type}'. "
                f"Must be one of: {sorted(VALID_SUBJECT_TYPES)}"
            )


@dataclass
class Judgment:
    action: str
    confidence: float
    score: float | None = None
    dimensions: dict[str, float] | None = None
    reasoning: str | None = None
    tags: list[str] | None = None

    def __post_init__(self) -> None:
        if self.action not in VALID_ACTIONS:
            raise ValueError(
                f"Invalid action '{self.action}'. "
                f"Must be one of: {sorted(VALID_ACTIONS)}"
            )
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(
                f"Confidence must be between 0.0 and 1.0, got {self.confidence}"
            )
        if self.score is not None and not (0.0 <= self.score <= 1.0):
            raise ValueError(
                f"Score must be between 0.0 and 1.0, got {self.score}"
            )
        if self.dimensions:
            for dim_name, dim_value in self.dimensions.items():
                if not (0.0 <= dim_value <= 1.0):
                    raise ValueError(
                        f"Dimension '{dim_name}' must be between 0.0 and 1.0, "
                        f"got {dim_value}"
                    )


@dataclass
class Override:
    by: str | None = None
    at: datetime | None = None
    action: str | None = None
    reasoning: str | None = None
    # Optional override audit fields (spec §4; emitted on OTel as
    # nthlayer.reversal.*, OpenSRM Addendum A1 §4.2).
    # Carried on the verdict so reversal/HCF metrics can be recomputed and
    # incident retrospectives have provenance for every override.
    original_action: str | None = None
    confidence_at_decision: float | None = None
    source_system: str | None = None


@dataclass
class GroundTruth:
    signal: str | None = None
    value: str | None = None
    detected_at: datetime | None = None


@dataclass
class Outcome:
    status: str = "pending"
    resolution: str | None = None
    override: Override | None = None
    ground_truth: GroundTruth | None = None
    closed_at: datetime | None = None


@dataclass
class Lineage:
    parent: str | None = None
    children: list[str] = field(default_factory=list)
    context: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Relation:
    """A typed pointer from a verdict to another verdict or an assessment.

    ``kind`` says why the verdict points there and ``target_kind`` what ``id``
    names. The pair must be a row of ``RELATION_RULES``: an ``outcome_of``
    naming an assessment is refused, here and so in ``from_dict``.
    """

    kind: str
    id: str
    target_kind: str

    def __post_init__(self) -> None:
        rule = RELATION_RULES.get(self.kind) if isinstance(self.kind, str) else None
        if rule is None:
            raise ValueError(
                f"Invalid relation kind {self.kind!r}. "
                f"Must be one of: {sorted(VALID_RELATION_KINDS)}"
            )
        if (
            not isinstance(self.target_kind, str)
            or self.target_kind not in VALID_RELATION_TARGET_KINDS
        ):
            raise ValueError(
                f"Invalid relation target_kind {self.target_kind!r}. "
                f"Must be one of: {sorted(VALID_RELATION_TARGET_KINDS)}"
            )
        if self.target_kind not in rule.target_kinds:
            raise ValueError(
                f"A '{self.kind}' relation cannot point at "
                f"{_with_article(self.target_kind)}. "
                f"It must point at one of: {sorted(rule.target_kinds)}"
            )
        if not isinstance(self.id, str) or not self.id:
            raise ValueError(
                f"A relation's id must be a non-empty string, got {self.id!r}"
            )


def _with_article(noun: str) -> str:
    return f"an {noun}" if noun[0] in "aeiou" else f"a {noun}"


@dataclass
class Metadata:
    cost_tokens: int | None = None
    cost_currency: float | None = None
    latency_ms: int | None = None
    ttl: int = TTL_DEFAULT
    custom: dict[str, Any] = field(default_factory=dict)


@dataclass
class Verdict:
    id: str
    version: int
    timestamp: datetime
    producer: Producer
    subject: Subject
    judgment: Judgment
    outcome: Outcome = field(default_factory=Outcome)
    lineage: Lineage = field(default_factory=Lineage)
    metadata: Metadata = field(default_factory=Metadata)
    # v1.5 transitional fields (NTHLAYER-SERVE-MODE-v2.1 §6)
    verdict_type: str | None = None  # from VALID_VERDICT_TYPES; None for backward compat
    pipeline_latency_ms: int | None = None  # cumulative latency from first verdict in chain
    chain_depth: int = 0  # number of ancestors
    # Verdict-to-verdict chain lineage ONLY (opensrm-7t3q): the verdicts this
    # one follows in its chain. Every other pointer, and every assessment id,
    # belongs in `relations`. Documented, not checked: an id's shape cannot
    # tell a verdict from an assessment, because measure's `vrd-auto-*` ids
    # and core's `out-<id>` ids are verdicts that do not match the generator's
    # `vrd-<date>-<hex>-<seq>` pattern.
    parent_ids: list[str] = field(default_factory=list)  # string IDs in v1.5, CIDs in v2
    service: str | None = None  # affected service (denormalized for query convenience)
    # nthlayer.decision.id (OpenSRM Addendum A1 §4.1), on a verdict that is a
    # decision. Not the verdict id: see decision-source-of-truth.md.
    decision_id: str | None = None
    relations: list[Relation] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._check_timestamp()
        self._check_decision_fields()

    def _check_timestamp(self) -> None:
        """Refuse a naive timestamp: at construction, and again by ``to_dict``
        and ``MemoryStore.put``.

        Private to the verdicts package, not to this class: ``serialise.to_dict``
        and ``store.MemoryStore.put`` call it, so renaming it breaks both checks.

        Stores compare it with an aware ``datetime.now(UTC)`` in ``expire()``,
        and a naive value raises TypeError there (opensrm-z3uh). Refused at
        write, not read, as the decision fields are (opensrm-he37): ``from_dict``
        reads a naive value already stored as UTC, so old rows stay readable.
        Any aware offset is accepted; it compares correctly with UTC. Naive is
        Python's definition, ``utcoffset() is None``: a tzinfo that returns no
        offset is naive too. An offset that cannot be expressed in UTC (one at
        the datetime limits) is refused, as from_dict could not read it back.
        """
        if not isinstance(self.timestamp, datetime):
            return
        if self.timestamp.utcoffset() is None:
            raise ValueError(
                f"timestamp must be timezone-aware (got naive {self.timestamp.isoformat()}; "
                "use datetime.now(UTC) or set tzinfo)"
            )
        try:
            self.timestamp.astimezone(UTC)
        except OverflowError as e:
            raise ValueError(
                f"timestamp {self.timestamp.isoformat()} cannot be expressed in UTC ({e})"
            ) from e

    def _check_decision_fields(self) -> None:
        """Refuse a decision_id that is not a non-empty string, or relations
        that is not a list of Relation.

        Run at construction and again by ``to_dict``: a Verdict is mutable,
        so a value set after construction (a dict appended to ``relations``,
        say) is refused when the verdict is written, rather than stored where
        ``from_dict`` may refuse it on every later read (opensrm-he37).

        Private to the verdicts package, not to this class:
        ``serialise.to_dict`` calls it, so renaming it breaks the write check.
        """
        if self.decision_id is not None and (
            not isinstance(self.decision_id, str) or not self.decision_id
        ):
            raise ValueError(
                "decision_id must be a non-empty string when present, "
                f"got {self.decision_id!r}"
            )
        if not isinstance(self.relations, list):
            raise ValueError(
                f"relations must be a list of Relation, got {self.relations!r}"
            )
        for index, relation in enumerate(self.relations):
            if not isinstance(relation, Relation):
                raise ValueError(
                    f"relations[{index}] must be a Relation, got {relation!r}"
                )


@dataclass
class AccuracyReport:
    producer: str
    total: int
    total_resolved: int
    confirmation_rate: float
    override_rate: float
    partial_rate: float
    pending_rate: float
    mean_confidence_on_confirmed: float
    mean_confidence_on_overridden: float
    dimension: str | None = None
