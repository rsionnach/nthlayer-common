"""Verdict timestamps are refused naive at write, read as UTC [opensrm-z3uh].

Both stores' expire() compare ``verdict.timestamp + ttl`` with an aware
``datetime.now(UTC)``, and a naive timestamp raises TypeError there. Rob's
ruling (2026-12-18): refuse a naive timestamp at construction and again in
to_dict (Verdict is mutable, opensrm-he37's pattern); from_dict reads a naive
value already stored as UTC, so a row written before the refusal stays
readable, and normalises an aware offset to UTC.

The wire values are RFC 3339 / ISO 8601 date-times, which is what to_dict
writes (``datetime.isoformat()``): with an offset (``+00:00``, ``+01:00``)
and without one, the naive form a pre-z3uh writer could store.
"""

import json
import sqlite3
from datetime import UTC, datetime, timedelta, timezone, tzinfo

import pytest

from nthlayer_common.verdicts import (
    Judgment,
    MemoryStore,
    Producer,
    SQLiteVerdictStore,
    Subject,
    Verdict,
    from_dict,
    to_dict,
)

VERDICT_ID = "vrd-2026-12-18-0a1b2c3d-00001"


def _verdict(timestamp: datetime) -> Verdict:
    return Verdict(
        id=VERDICT_ID,
        version=1,
        timestamp=timestamp,
        producer=Producer(system="test"),
        subject=Subject(type="review", ref="ref-1", summary="a review"),
        judgment=Judgment(action="approve", confidence=0.9),
    )


def _wire(created_at: str) -> dict:
    data = to_dict(_verdict(datetime(2026, 12, 18, 9, 0, tzinfo=UTC)))
    data["created_at"] = created_at
    # One minute, so a verdict thirty days old is past its TTL in expire().
    data["metadata"]["ttl"] = 60
    return data


def test_construction_refuses_a_naive_timestamp():
    with pytest.raises(ValueError, match="timezone-aware"):
        _verdict(datetime(2026, 12, 18, 9, 0))


class _NoOffset(tzinfo):
    """A tzinfo that gives no offset: Python counts the datetime as naive."""

    def utcoffset(self, dt):
        return None

    def dst(self, dt):
        return None

    def tzname(self, dt):
        return None


def test_construction_refuses_a_tzinfo_with_no_offset():
    with pytest.raises(ValueError, match="timezone-aware"):
        _verdict(datetime(2026, 12, 18, 9, 0, tzinfo=_NoOffset()))


@pytest.mark.parametrize(
    "timestamp",
    [
        datetime.min.replace(tzinfo=timezone(timedelta(hours=1))),
        datetime.max.replace(tzinfo=timezone(timedelta(hours=-1))),
    ],
)
def test_construction_refuses_an_offset_with_no_utc_equivalent(timestamp):
    with pytest.raises(ValueError, match="cannot be expressed in UTC"):
        _verdict(timestamp)


@pytest.mark.parametrize(
    "created_at", ["0001-01-01T00:00:00+01:00", "9999-12-31T23:59:59-01:00"]
)
def test_from_dict_refuses_an_offset_with_no_utc_equivalent(created_at):
    with pytest.raises(ValueError, match="'created_at'.*cannot be expressed in UTC"):
        from_dict(_wire(created_at))


def test_memory_store_put_refuses_a_timestamp_made_naive_after_construction():
    verdict = _verdict(datetime(2026, 12, 18, 9, 0, tzinfo=UTC))
    verdict.timestamp = datetime(2026, 12, 18, 9, 0)
    store = MemoryStore()
    with pytest.raises(ValueError, match=f"verdict '{VERDICT_ID}'.*timezone-aware"):
        store.put(verdict)
    assert store.get(VERDICT_ID) is None


def test_to_dict_refuses_a_timestamp_made_naive_after_construction():
    verdict = _verdict(datetime(2026, 12, 18, 9, 0, tzinfo=UTC))
    verdict.timestamp = datetime(2026, 12, 18, 9, 0)
    with pytest.raises(ValueError, match=f"verdict '{VERDICT_ID}'.*timezone-aware"):
        to_dict(verdict)


def test_construction_accepts_any_aware_offset():
    dublin_summer = timezone(timedelta(hours=1))
    verdict = _verdict(datetime(2026, 12, 18, 10, 0, tzinfo=dublin_summer))
    assert to_dict(verdict)["created_at"] == "2026-12-18T10:00:00+01:00"


@pytest.mark.parametrize(
    ("created_at", "instant"),
    [
        # A naive row stored before the refusal is read as UTC.
        ("2026-12-18T09:00:00", datetime(2026, 12, 18, 9, 0, tzinfo=UTC)),
        # An aware offset is the same instant, expressed in UTC.
        ("2026-12-18T10:00:00+01:00", datetime(2026, 12, 18, 9, 0, tzinfo=UTC)),
        ("2026-12-18T09:00:00+00:00", datetime(2026, 12, 18, 9, 0, tzinfo=UTC)),
    ],
)
def test_from_dict_reads_the_timestamp_as_utc(created_at, instant):
    timestamp = from_dict(_wire(created_at)).timestamp
    assert timestamp == instant
    assert timestamp.utcoffset() == timedelta(0)


def test_from_dict_reads_a_naive_legacy_timestamp_key_as_utc():
    data = _wire("ignored")
    del data["created_at"]
    data["timestamp"] = "2026-12-18T09:00:00"
    assert from_dict(data).timestamp == datetime(2026, 12, 18, 9, 0, tzinfo=UTC)


def test_sqlite_expire_handles_a_naive_row_stored_before_the_refusal(tmp_path):
    """The bead's failure: expire() over a stored naive row raised TypeError."""
    db = tmp_path / "verdicts.db"
    store = SQLiteVerdictStore(db)
    long_ago = datetime.now(UTC) - timedelta(days=30)
    store.put(from_dict(_wire(long_ago.isoformat())))
    # Rewrite the stored row as a pre-z3uh writer could have left it.
    naive = json.dumps(_wire(long_ago.replace(tzinfo=None).isoformat()))
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE verdicts SET data = ? WHERE id = ?", (naive, VERDICT_ID))

    assert store.expire() == 1
    assert store.get(VERDICT_ID).outcome.status == "expired"


def test_memory_expire_with_a_verdict_read_from_a_naive_row():
    store = MemoryStore()
    long_ago = datetime.now(UTC) - timedelta(days=30)
    store.put(from_dict(_wire(long_ago.replace(tzinfo=None).isoformat())))

    assert store.expire() == 1
    assert store.get(VERDICT_ID).outcome.status == "expired"
