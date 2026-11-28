"""Verdict.decision_id and Verdict.relations [opensrm-duy9].

The rules under test are the opensrm-7t3q ruling, recorded in the front door
at docs/superpowers/decisions/verdict-wire-shape.md (decision 3). Its relation
table is transcribed below as RECORD_ROWS, row for row, and every fixture in
this file is derived from that transcription, never from
``models.RELATION_RULES``: a fixture read from the table under test would
agree with it, wrong rows included.

    | kind       | from -> to                                             | keeps the target alive |
    | outcome_of | outcome child -> the decision it resolves              | yes |
    | reverses   | reversal child -> the decision it reverses             | yes |
    | annotates  | note -> the verdict it annotates                       | yes |
    | cause      | verdict -> a verdict that caused it                    | yes |
    | evidence   | verdict -> the assessment or verdict it was judged on  | no  |
    | trigger    | verdict -> the assessment or verdict that started its run | no |

A decision is a verdict, so the first two rows point at a verdict.
"""

import dataclasses
import json
from datetime import UTC, datetime

import pytest

from nthlayer_common.verdicts import (
    RELATION_KINDS_RETAINING_TARGET,
    RELATION_RULES,
    VALID_RELATION_KINDS,
    VALID_RELATION_TARGET_KINDS,
    Judgment,
    Producer,
    Relation,
    SQLiteVerdictStore,
    Subject,
    Verdict,
    create,
    from_dict,
    from_json,
    to_dict,
    to_json,
)

# (kind, what it may point at, keeps the target alive): the record's six rows.
RECORD_ROWS = [
    ("outcome_of", {"verdict"}, True),
    ("reverses", {"verdict"}, True),
    ("annotates", {"verdict"}, True),
    ("cause", {"verdict"}, True),
    ("evidence", {"verdict", "assessment"}, False),
    ("trigger", {"verdict", "assessment"}, False),
]
RECORD_TARGET_KINDS = {"verdict", "assessment"}

ALLOWED_PAIRS = [
    ("outcome_of", "verdict"),
    ("reverses", "verdict"),
    ("annotates", "verdict"),
    ("cause", "verdict"),
    ("evidence", "verdict"),
    ("evidence", "assessment"),
    ("trigger", "verdict"),
    ("trigger", "assessment"),
]
REFUSED_PAIRS = [
    ("outcome_of", "assessment"),
    ("reverses", "assessment"),
    ("annotates", "assessment"),
    ("cause", "assessment"),
]


def test_the_pair_lists_are_the_record_rows_spelled_out():
    """ALLOWED_PAIRS and REFUSED_PAIRS are written out so a parametrised
    list can never be empty; this keeps them equal to RECORD_ROWS."""
    allowed = {(kind, target) for kind, targets, _ in RECORD_ROWS for target in targets}
    every = {(kind, target) for kind, _, _ in RECORD_ROWS for target in RECORD_TARGET_KINDS}
    assert set(ALLOWED_PAIRS) == allowed
    assert set(REFUSED_PAIRS) == every - allowed
    assert len(ALLOWED_PAIRS) == 8
    assert len(REFUSED_PAIRS) == 4


def _verdict(**fields) -> Verdict:
    return Verdict(
        id="vrd-2026-11-28-0a1b2c3d-00001",
        version=1,
        timestamp=datetime(2026, 11, 28, 9, 0, tzinfo=UTC),
        producer=Producer(system="test"),
        subject=Subject(type="review", ref="ref-1", summary="a review"),
        judgment=Judgment(action="approve", confidence=0.9),
        **fields,
    )


class TestTheRelationTable:
    def test_the_table_is_the_records_six_rows(self):
        assert len(RELATION_RULES) == 6
        assert {
            kind: (set(rule.target_kinds), rule.retains_target)
            for kind, rule in RELATION_RULES.items()
        } == {kind: (targets, retains) for kind, targets, retains in RECORD_ROWS}

    def test_the_closed_sets_are_the_records(self):
        assert {kind for kind, _, _ in RECORD_ROWS} == VALID_RELATION_KINDS
        assert VALID_RELATION_TARGET_KINDS == RECORD_TARGET_KINDS

    def test_the_retaining_kinds_are_the_rows_marked_yes(self):
        assert {
            "outcome_of", "reverses", "annotates", "cause",
        } == RELATION_KINDS_RETAINING_TARGET
        assert {
            kind for kind, _, retains in RECORD_ROWS if retains
        } == RELATION_KINDS_RETAINING_TARGET

    def test_the_table_cannot_be_edited_in_place(self):
        with pytest.raises(TypeError):
            RELATION_RULES["follows"] = RELATION_RULES["cause"]  # type: ignore[index]
        with pytest.raises(TypeError):
            del RELATION_RULES["cause"]  # type: ignore[attr-defined]
        with pytest.raises(AttributeError):
            RELATION_RULES["cause"].target_kinds.add("assessment")  # type: ignore[attr-defined]


class TestRelation:
    @pytest.mark.parametrize(("kind", "target_kind"), ALLOWED_PAIRS)
    def test_a_pair_in_the_table_is_accepted(self, kind, target_kind):
        relation = Relation(kind=kind, id="x-1", target_kind=target_kind)
        assert (relation.kind, relation.id, relation.target_kind) == (
            kind, "x-1", target_kind,
        )

    @pytest.mark.parametrize(("kind", "target_kind"), REFUSED_PAIRS)
    def test_a_pair_outside_the_table_is_refused(self, kind, target_kind):
        with pytest.raises(ValueError) as refusal:
            Relation(kind=kind, id="asm-1", target_kind=target_kind)
        assert kind in str(refusal.value)
        assert target_kind in str(refusal.value)

    @pytest.mark.parametrize(
        "kind",
        ["follows", "", "Evidence", "evidence ", None, 1, True, ("evidence",), ["evidence"], {}],
    )
    def test_a_kind_outside_the_closed_set_is_refused(self, kind):
        with pytest.raises(ValueError):
            Relation(kind=kind, id="vrd-1", target_kind="verdict")

    @pytest.mark.parametrize(
        "target_kind",
        ["decision", "", "Verdict", "verdict ", None, 0, ["verdict"], {"verdict"}],
    )
    def test_a_target_kind_outside_the_closed_set_is_refused(self, target_kind):
        with pytest.raises(ValueError):
            Relation(kind="evidence", id="vrd-1", target_kind=target_kind)

    @pytest.mark.parametrize("target_id", ["", None, 7, 1.5, True, ["vrd-1"], b"vrd-1"])
    def test_an_id_that_is_not_a_non_empty_string_is_refused(self, target_id):
        with pytest.raises(ValueError):
            Relation(kind="evidence", id=target_id, target_kind="assessment")

    def test_a_relation_is_a_value(self):
        one = Relation(kind="cause", id="vrd-1", target_kind="verdict")
        assert one == Relation(kind="cause", id="vrd-1", target_kind="verdict")
        assert len({one, Relation(kind="cause", id="vrd-1", target_kind="verdict")}) == 1
        with pytest.raises(dataclasses.FrozenInstanceError):
            one.target_kind = "assessment"  # type: ignore[misc]


class TestVerdictFields:
    def test_both_fields_are_optional(self):
        verdict = _verdict()
        assert verdict.decision_id is None
        assert verdict.relations == []

    def test_each_verdict_has_its_own_relations_list(self):
        first, second = _verdict(), _verdict()
        first.relations.append(Relation(kind="cause", id="vrd-1", target_kind="verdict"))
        assert second.relations == []

    def test_create_still_builds_a_verdict_without_them(self):
        verdict = create(
            subject={"type": "review", "ref": "r", "summary": "s"},
            judgment={"action": "approve", "confidence": 0.5},
            producer={"system": "test"},
        )
        assert verdict.decision_id is None
        assert verdict.relations == []

    @pytest.mark.parametrize("decision_id", ["", 0, 12, False, ["sha256:ab"], b"sha256:ab"])
    def test_a_decision_id_that_is_not_a_non_empty_string_is_refused(self, decision_id):
        with pytest.raises(ValueError):
            _verdict(decision_id=decision_id)

    @pytest.mark.parametrize(
        "relations",
        [
            None,
            (),
            "evidence",
            {"kind": "evidence", "id": "asm-1", "target_kind": "assessment"},
            [{"kind": "evidence", "id": "asm-1", "target_kind": "assessment"}],
            [Relation(kind="cause", id="vrd-1", target_kind="verdict"), None],
        ],
    )
    def test_relations_must_be_a_list_of_relation(self, relations):
        with pytest.raises(ValueError):
            _verdict(relations=relations)

    def test_relations_do_not_change_parent_ids(self):
        verdict = _verdict(
            parent_ids=["vrd-parent"],
            relations=[Relation(kind="evidence", id="asm-1", target_kind="assessment")],
        )
        assert verdict.parent_ids == ["vrd-parent"]
        assert to_dict(verdict)["parent_ids"] == ["vrd-parent"]


FULL_RELATIONS = [
    Relation(kind="outcome_of", id="vrd-decision", target_kind="verdict"),
    Relation(kind="evidence", id="asm-snapshot", target_kind="assessment"),
    Relation(kind="trigger", id="vrd-breach", target_kind="verdict"),
]
FULL_RELATIONS_WIRE = [
    {"kind": "outcome_of", "id": "vrd-decision", "target_kind": "verdict"},
    {"kind": "evidence", "id": "asm-snapshot", "target_kind": "assessment"},
    {"kind": "trigger", "id": "vrd-breach", "target_kind": "verdict"},
]


class TestWireShape:
    def test_to_dict_emits_both_keys_when_unset(self):
        wire = to_dict(_verdict())
        assert wire["decision_id"] is None
        assert wire["relations"] == []

    def test_to_dict_emits_relations_as_kind_id_target_kind(self):
        wire = to_dict(_verdict(decision_id="sha256:abc", relations=list(FULL_RELATIONS)))
        assert wire["decision_id"] == "sha256:abc"
        assert wire["relations"] == FULL_RELATIONS_WIRE

    def test_the_wire_form_is_json(self):
        wire = to_dict(_verdict(decision_id="sha256:abc", relations=list(FULL_RELATIONS)))
        assert json.loads(json.dumps(wire))["relations"] == FULL_RELATIONS_WIRE

    def test_round_trip_keeps_both_fields(self):
        verdict = _verdict(decision_id="sha256:abc", relations=list(FULL_RELATIONS))
        assert from_dict(to_dict(verdict)) == verdict
        assert from_json(to_json(verdict)) == verdict

    def test_round_trip_keeps_order_and_repeats(self):
        relations = [
            Relation(kind="evidence", id="asm-2", target_kind="assessment"),
            Relation(kind="evidence", id="asm-1", target_kind="assessment"),
            Relation(kind="evidence", id="asm-2", target_kind="assessment"),
        ]
        assert from_dict(to_dict(_verdict(relations=relations))).relations == relations

    def test_a_dict_written_before_the_fields_existed_still_loads(self):
        wire = to_dict(_verdict(parent_ids=["vrd-parent"]))
        del wire["decision_id"]
        del wire["relations"]
        verdict = from_dict(wire)
        assert verdict.decision_id is None
        assert verdict.relations == []
        assert verdict.parent_ids == ["vrd-parent"]

    def test_null_reads_as_unset(self):
        wire = to_dict(_verdict())
        wire["decision_id"] = None
        wire["relations"] = None
        verdict = from_dict(wire)
        assert verdict.decision_id is None
        assert verdict.relations == []

    def test_from_dict_builds_relation_objects(self):
        wire = to_dict(_verdict())
        wire["relations"] = [dict(entry) for entry in FULL_RELATIONS_WIRE]
        assert from_dict(wire).relations == FULL_RELATIONS

    def test_the_legacy_store_round_trips_both_fields(self, tmp_path):
        verdict = _verdict(decision_id="sha256:abc", relations=list(FULL_RELATIONS))
        store = SQLiteVerdictStore(tmp_path / "verdicts.db")
        try:
            store.put(verdict)
            loaded = store.get(verdict.id)
        finally:
            store.close()
        assert loaded is not None
        assert loaded.decision_id == "sha256:abc"
        assert loaded.relations == FULL_RELATIONS


class TestFromDictRefusals:
    @pytest.mark.parametrize(
        "relations",
        [
            {"kind": "evidence", "id": "asm-1", "target_kind": "assessment"},
            "evidence",
            0,
            False,
            ("evidence",),
        ],
    )
    def test_relations_that_is_not_a_list_is_refused(self, relations):
        wire = to_dict(_verdict())
        wire["relations"] = relations
        with pytest.raises(ValueError):
            from_dict(wire)

    @pytest.mark.parametrize(
        "entry",
        [
            None,
            "evidence",
            7,
            ["evidence", "asm-1", "assessment"],
            {},
            {"kind": "evidence", "id": "asm-1"},
            {"kind": "evidence", "target_kind": "assessment"},
            {"id": "asm-1", "target_kind": "assessment"},
            {"kind": "evidence", "id": "", "target_kind": "assessment"},
            {"kind": "evidence", "id": None, "target_kind": "assessment"},
            {"kind": "follows", "id": "vrd-1", "target_kind": "verdict"},
            {"kind": "evidence", "id": "vrd-1", "target_kind": "decision"},
            {"kind": ["evidence"], "id": "vrd-1", "target_kind": "verdict"},
        ],
    )
    def test_a_bad_entry_is_refused_and_named_by_its_index(self, entry):
        wire = to_dict(_verdict())
        wire["relations"] = [dict(FULL_RELATIONS_WIRE[0]), entry]
        with pytest.raises(ValueError) as refusal:
            from_dict(wire)
        assert "relations[1]" in str(refusal.value)

    @pytest.mark.parametrize(("kind", "target_kind"), REFUSED_PAIRS)
    def test_a_stored_pair_outside_the_table_does_not_load(self, kind, target_kind):
        """By design: such a verdict is non-canonical (core counts them,
        opensrm-5gpu)."""
        wire = to_dict(_verdict())
        wire["relations"] = [{"kind": kind, "id": "asm-1", "target_kind": target_kind}]
        with pytest.raises(ValueError) as refusal:
            from_dict(wire)
        assert "relations[0]" in str(refusal.value)

    @pytest.mark.parametrize("decision_id", ["", 0, 12, False, ["sha256:ab"], {"id": "x"}])
    def test_a_decision_id_that_is_not_a_non_empty_string_is_refused(self, decision_id):
        wire = to_dict(_verdict())
        wire["decision_id"] = decision_id
        with pytest.raises(ValueError):
            from_dict(wire)

    def test_an_unknown_key_in_an_entry_is_ignored(self):
        """As from_dict does for every other block: unknown keys are dropped."""
        wire = to_dict(_verdict())
        wire["relations"] = [
            {"kind": "cause", "id": "vrd-1", "target_kind": "verdict", "note": "x"},
        ]
        assert from_dict(wire).relations == [
            Relation(kind="cause", id="vrd-1", target_kind="verdict"),
        ]
