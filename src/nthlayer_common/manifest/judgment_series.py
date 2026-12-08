"""The judgment series names (opensrm-l3rp).

The raw series judgment SLOs and dashboards are built from, as
OPENSRM-TELEMETRY-ADDENDUM-v2 §4.5 names them (N1: a series OpenSRM defines
uses the ``nthlayer_`` prefix, never ``gen_ai_``). nthlayer-generate's
recording rules and nthlayer-workers' measure queries both take the names
from here, so the two cannot drift; the calibration and feedback-latency
names are THRESHOLD_SERIES's (threshold_series.py). Pinned to the addendum's
table in tests/test_judgment_series.py.

Names only. Every series carries N3's ``service`` label; N3 also derives
labels from low-cardinality §4 attributes (``decision_type``,
``reversal_type``), which are not pinned here.
"""

from __future__ import annotations

# Decisions: a counter of nthlayer.decision events.
DECISIONS_SERIES = "nthlayer_decisions_total"
# Reversals: a counter of nthlayer.reversal events, its own series (not
# ``reversed="true"`` on decisions), so reversals over decisions in a window
# is not bounded by 1.
REVERSALS_SERIES = "nthlayer_reversals_total"
# Decision confidence: a gauge of nthlayer.decision.confidence.
DECISION_CONFIDENCE_SERIES = "nthlayer_decision_confidence"
