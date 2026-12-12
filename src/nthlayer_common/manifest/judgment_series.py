"""The judgment series names (opensrm-l3rp).

The raw series judgment SLOs and dashboards are built from, as
OPENSRM-TELEMETRY-ADDENDUM-v2 §4.5 names them (N1: a series OpenSRM defines
uses the ``nthlayer_`` prefix, never ``gen_ai_``). nthlayer-generate's
recording rules and nthlayer-workers' measure queries both take the names
from here, so the two cannot drift; the calibration and feedback-latency
names are THRESHOLD_SERIES's (threshold_series.py). Pinned to the addendum's
table in tests/test_judgment_series.py.

Every series carries N3's ``service`` label; N3 also derives labels from
low-cardinality §4 attributes (``decision_type``, ``reversal_type``), which
are not pinned here.

JUDGMENT_RATIOS and the builders below are the shared judgment ratio
contract (opensrm-wo62.3): for each judgment SLO kind that has rules, the
series it counts and the PromQL that divides them. generate records the
terms from ``judgment_ratio_terms`` and divides the recorded series with
``guarded_ratio``; workers queries ``judgment_ratio_query``, which is the
same two pieces composed. So the two read the same quantity the same way.
high_confidence_failure is not here: it still reads pre-A1 series, which
differ between the two repos, until opensrm-9v3o moves it to §4.5.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from nthlayer_common.manifest.thresholds import duration_seconds

# Decisions: a counter of nthlayer.decision events.
DECISIONS_SERIES = "nthlayer_decisions_total"
# Reversals: a counter of nthlayer.reversal events, its own series (not
# ``reversed="true"`` on decisions). So reversals over decisions in a window
# is not bounded by 1: a reversal of a decision made before the window
# still counts.
REVERSALS_SERIES = "nthlayer_reversals_total"
# Decision confidence: a gauge of nthlayer.decision.confidence.
DECISION_CONFIDENCE_SERIES = "nthlayer_decision_confidence"


@dataclass(frozen=True)
class JudgmentRatio:
    """One judgment SLO kind's ratio: ``numerator`` events over
    ``denominator`` events in the SLO's window, both counters, selected by
    ``label`` (N3's ``service``) equal to the manifest's metadata.name. The
    builders select on this field."""

    numerator: str
    denominator: str
    label: str = "service"


# The judgment SLO kinds that have rules, keyed by spec.judgment_type (a v2
# SLO's name is free-form). Read-only.
JUDGMENT_RATIOS = MappingProxyType(
    {"reversal_rate": JudgmentRatio(REVERSALS_SERIES, DECISIONS_SERIES)}
)


def window_increase(series: str, service: str, window: str, *, label: str = "service") -> str:
    """``sum(increase(series{label="service"}[window]))``: events in the window.

    ``service`` is escaped as a PromQL string (backslash and double quote),
    so a name cannot close the selector. ``window`` must be a nonzero
    schema.json Duration (``30d``, ``1h``).

    Both come from a parsed manifest, and the parsers check neither: an
    srm/v1 manifest loads with ``window: 1h30m`` or ``name: 123``. So this
    raises ValueError for a ``service`` that is not a non-empty printable
    string (``service=""`` would match every series WITHOUT the label,
    counting other services' events; a control character cannot sit in a
    PromQL string) and for a ``window`` that is not a positive Duration,
    rather than build a query Prometheus rejects or misreads. Callers must
    handle it, by reporting that SLO as not evaluable.
    """
    if not isinstance(service, str) or not service or not service.isprintable():
        raise ValueError(f"service must be a non-empty printable string: {service!r}")
    if duration_seconds(window) <= 0:
        raise ValueError(f"window must be longer than zero: {window!r}")
    value = service.replace("\\", "\\\\").replace('"', '\\"')
    return f'sum(increase({series}{{{label}="{value}"}}[{window}]))'


def judgment_ratio_terms(kind: str, service: str, window: str) -> tuple[str, str]:
    """``(numerator, denominator)`` for ``kind``, each one window's count.

    The numerator is zero, not absent, where only the denominator has a
    series: a counter has no series until its first event, so a service
    with decisions and no reversal yet reads 0, not no data. KeyError for a
    kind not in JUDGMENT_RATIOS; ValueError as for ``window_increase``.
    """
    ratio = JUDGMENT_RATIOS[kind]
    denominator = window_increase(ratio.denominator, service, window, label=ratio.label)
    numerator = window_increase(ratio.numerator, service, window, label=ratio.label)
    return f"({numerator} or (0 * {denominator}))", denominator


def guarded_ratio(numerator: str, denominator: str) -> str:
    """``numerator / (denominator > 0)``: the judgment ratio's division.

    ``> 0`` drops a zero denominator, so a window with no decisions gives no
    sample (no data) rather than 0/0 = NaN; a missing denominator gives no
    sample too. Takes any two expressions: the raw terms, or the series a
    recording rule wrote them to.
    """
    return f"{numerator} / ({denominator} > 0)"


def judgment_ratio_query(kind: str, service: str, window: str) -> str:
    """``kind``'s ratio as one query: ``guarded_ratio`` of its terms."""
    return guarded_ratio(*judgment_ratio_terms(kind, service, window))
