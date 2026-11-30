"""to_dict re-checks decision_id and relations [opensrm-he37].

Verdict is a mutable dataclass, so construction is not the only time those
two fields get a value. A value set afterwards used to pass to_dict, be
stored, and then make from_dict (and so SQLiteVerdictStore.get / query)
raise on that row for every later reader. Rob's ruling (2026-11-30): to_dict
runs the construction check again, so the writer is refused instead.

Each READER_REFUSES case is a mutation paired with the wire value it would
have written. That wire value is checked against from_dict separately, so
every case there is a row the reader really refuses, not one assumed to be
bad. CONSTRUCTION_REFUSES is refused only because construction refuses it: from_dict
would read it (null reads as unset; a tuple writes as a JSON list; a
well-formed dict is the wire form itself), but the rule is one check at
construction and at write, not two different ones.
"""

import json
from datetime import UTC, datetime

import pytest

from nthlayer_common.verdicts import (
    Judgment,
    Producer,
    Relation,
    SQLiteVerdictStore,
    Subject,
    Verdict,
    from_dict,
    to_dict,
    to_json,
)

EVIDENCE = Relation(kind="evidence", id="asm-1", target_kind="assessment")


def _verdict() -> Verdict:
    return Verdict(
        id="vrd-2026-11-30-0a1b2c3d-00001",
        version=1,
        timestamp=datetime(2026, 11, 30, 9, 0, tzinfo=UTC),
        producer=Producer(system="test"),
        subject=Subject(type="review", ref="ref-1", summary="a review"),
        judgment=Judgment(action="approve", confidence=0.9),
        decision_id="sha256:abc",
        relations=[EVIDENCE],
    )


def _set(field, value):
    def mutate(v):
        setattr(v, field, value)
    return mutate


def _append(value):
    def mutate(v):
        v.relations.append(value)
    return mutate


# (id, mutation, the field it changes, the wire value it would have written)
READER_REFUSES = [
    ("decision_id-empty", _set("decision_id", ""), "decision_id", ""),
    ("decision_id-int", _set("decision_id", 12), "decision_id", 12),
    ("decision_id-list", _set("decision_id", ["sha256:ab"]), "decision_id", ["sha256:ab"]),
    ("relations-str", _set("relations", "evidence"), "relations", "evidence"),
    ("append-None", _append(None), "relations",
     [{"kind": "evidence", "id": "asm-1", "target_kind": "assessment"}, None]),
    ("append-bad-kind", _append({"kind": "follows", "id": "vrd-1", "target_kind": "verdict"}),
     "relations",
     [{"kind": "evidence", "id": "asm-1", "target_kind": "assessment"},
      {"kind": "follows", "id": "vrd-1", "target_kind": "verdict"}]),
    ("append-refused-pair", _append({"kind": "outcome_of", "id": "asm-2", "target_kind": "assessment"}),
     "relations",
     [{"kind": "evidence", "id": "asm-1", "target_kind": "assessment"},
      {"kind": "outcome_of", "id": "asm-2", "target_kind": "assessment"}]),
]

# Refused because construction refuses them; from_dict would read these.
CONSTRUCTION_REFUSES = [
    ("relations-None", _set("relations", None)),
    ("relations-tuple", _set("relations", (EVIDENCE,))),
    ("append-wire-dict", _append({"kind": "cause", "id": "vrd-1", "target_kind": "verdict"})),
]

ALL_REFUSED = [(case_id, mutate) for case_id, mutate, _, _ in READER_REFUSES] + CONSTRUCTION_REFUSES

# Guards: each collection-time parametrize source is asserted non-empty at
# import, so an empty list fails here, named, rather than relying only on
# pyproject's fail_at_collect. Round 0's unguarded_parametrize check
# (nthlayer/scripts/r5_provenance_checks.py) requires them.
assert READER_REFUSES, "empty parametrize source: READER_REFUSES"
assert ALL_REFUSED, "empty parametrize source: ALL_REFUSED"


def test_the_case_lists_are_the_ones_described():
    assert len(READER_REFUSES) == 7
    assert len(CONSTRUCTION_REFUSES) == 3
    assert len({case_id for case_id, _ in ALL_REFUSED}) == 10


@pytest.mark.parametrize(
    ("field", "wire_value"),
    [(f, w) for _, _, f, w in READER_REFUSES],
    ids=[case_id for case_id, _, _, _ in READER_REFUSES],
)
def test_the_reader_refuses_each_wire_value(field, wire_value):
    """Provenance for READER_REFUSES: each value is one from_dict refuses."""
    wire = to_dict(_verdict())
    wire[field] = wire_value
    with pytest.raises(ValueError):
        from_dict(json.loads(json.dumps(wire)))


@pytest.mark.parametrize(
    ("case_id", "mutate"), ALL_REFUSED, ids=[case_id for case_id, _ in ALL_REFUSED]
)
def test_to_dict_refuses_a_value_set_after_construction(case_id, mutate):
    verdict = _verdict()
    mutate(verdict)
    with pytest.raises(ValueError):
        to_dict(verdict)
    with pytest.raises(ValueError):
        to_json(verdict)


@pytest.mark.parametrize(
    ("case_id", "mutate"), ALL_REFUSED, ids=[case_id for case_id, _ in ALL_REFUSED]
)
def test_the_store_refuses_the_write_and_keeps_nothing(case_id, mutate, tmp_path):
    verdict = _verdict()
    mutate(verdict)
    store = SQLiteVerdictStore(tmp_path / "verdicts.db")
    try:
        with pytest.raises(ValueError):
            store.put(verdict)
        assert store.get(verdict.id) is None
    finally:
        store.close()


def test_the_write_refusal_names_the_verdict():
    """At write time the caller may be a store or a batch loop, so the
    refusal carries the verdict id and keeps the construction error."""
    verdict = _verdict()
    verdict.relations.append(None)
    with pytest.raises(ValueError) as refusal:
        to_dict(verdict)
    assert verdict.id in str(refusal.value)
    assert "relations[1]" in str(refusal.value)
    assert isinstance(refusal.value.__cause__, ValueError)


def test_a_valid_value_set_after_construction_is_written_and_read_back(tmp_path):
    """Control: the check refuses bad values, not mutation."""
    verdict = _verdict()
    verdict.decision_id = "sha256:def"
    verdict.relations.append(Relation(kind="cause", id="vrd-0", target_kind="verdict"))
    store = SQLiteVerdictStore(tmp_path / "verdicts.db")
    try:
        store.put(verdict)
        loaded = store.get(verdict.id)
    finally:
        store.close()
    assert loaded is not None
    assert loaded.decision_id == "sha256:def"
    assert loaded.relations == [EVIDENCE, Relation(kind="cause", id="vrd-0", target_kind="verdict")]
