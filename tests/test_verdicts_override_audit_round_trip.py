"""Override's audit fields survive to_dict / from_dict and the store
[opensrm-c76k].

``original_action``, ``confidence_at_decision`` and ``source_system`` are
the override fields of spec §4, emitted on OTel as ``nthlayer.reversal.*``
(OpenSRM Addendum A1 §4.2). ``overrides.ingestion._build_override`` writes
them onto the verdict, and ``to_dict`` serialises them; ``from_dict`` used
to drop them, so every stored verdict lost them on the way back.
"""

from datetime import UTC, datetime

from nthlayer_common.verdicts import (
    Judgment,
    Outcome,
    Override,
    Producer,
    SQLiteVerdictStore,
    Subject,
    Verdict,
    from_dict,
    from_json,
    to_dict,
    to_json,
)

AT = datetime(2026, 11, 29, 9, 0, tzinfo=UTC)


def _verdict(override: Override | None) -> Verdict:
    return Verdict(
        id="vrd-2026-11-29-0a1b2c3d-00001",
        version=1,
        timestamp=AT,
        producer=Producer(system="test"),
        subject=Subject(type="review", ref="ref-1", summary="a review"),
        judgment=Judgment(action="approve", confidence=0.92),
        outcome=Outcome(status="overridden", override=override, closed_at=AT),
    )


FULL = Override(
    by="sha256:reviewer",
    at=AT,
    action="reject",
    reasoning="wrong customer",
    original_action="approve",
    confidence_at_decision=0.92,
    source_system="zendesk",
)


def test_to_dict_writes_the_three_fields():
    override = to_dict(_verdict(FULL))["outcome"]["override"]

    assert (
        override["original_action"],
        override["confidence_at_decision"],
        override["source_system"],
    ) == ("approve", 0.92, "zendesk")


def test_from_dict_reads_them_back():
    loaded = from_dict(to_dict(_verdict(FULL))).outcome.override

    assert loaded == FULL


def test_json_round_trip_keeps_them():
    assert from_json(to_json(_verdict(FULL))) == _verdict(FULL)


def test_the_sqlite_store_keeps_them(tmp_path):
    store = SQLiteVerdictStore(tmp_path / "verdicts.db")
    try:
        store.put(_verdict(FULL))
        loaded = store.get("vrd-2026-11-29-0a1b2c3d-00001")
    finally:
        store.close()

    assert loaded is not None
    assert loaded.outcome.override == FULL


def test_each_field_is_read_on_its_own():
    """One set at a time, so a field read under another's key is caught."""
    for name, value in (
        ("original_action", "approve"),
        ("confidence_at_decision", 0.0),
        ("source_system", "jira"),
    ):
        override = Override(by="r", at=AT, action="reject", **{name: value})

        loaded = from_dict(to_dict(_verdict(override))).outcome.override

        assert loaded == override, name


def test_a_stored_override_written_before_the_fields_still_loads():
    wire = to_dict(_verdict(Override(by="r", at=AT, action="reject")))
    for name in ("original_action", "confidence_at_decision", "source_system"):
        del wire["outcome"]["override"][name]

    loaded = from_dict(wire).outcome.override

    assert (loaded.by, loaded.action) == ("r", "reject")
    assert (
        loaded.original_action,
        loaded.confidence_at_decision,
        loaded.source_system,
    ) == (None, None, None)


def test_an_identical_override_replayed_through_the_sqlite_store_is_idempotent(tmp_path):
    """apply_override_to_verdict compares the stored override with the
    incoming one. While from_dict dropped the three fields, a stored
    override never equalled a replay that carried them, so an identical
    replay through SQLiteVerdictStore was refused and logged as
    override_conflicts_with_existing (measured on main before this fix).
    The docstring promises an identical replay is a no-op."""
    from nthlayer_common.overrides.ingestion import apply_override_to_verdict
    from nthlayer_common.overrides.models import OverrideEvent
    from nthlayer_common.verdicts import create

    store = SQLiteVerdictStore(tmp_path / "verdicts.db")
    try:
        verdict = create(
            subject={"type": "review", "ref": "r", "summary": "s"},
            judgment={"action": "approve", "confidence": 0.9},
            producer={"system": "test"},
        )
        store.put(verdict)
        event = OverrideEvent(
            decision_id=verdict.id,
            service="svc",
            corrected_action="reject",
            reviewer="human:rob",
            original_action="approve",
            confidence_at_decision=0.9,
            source_system="jira",
            timestamp=AT,
        )

        first = apply_override_to_verdict(store, event)
        replay = apply_override_to_verdict(store, event)
    finally:
        store.close()

    assert first is not None
    assert replay is not None
    assert replay.outcome.override == first.outcome.override
    assert replay.outcome.override.source_system == "jira"
