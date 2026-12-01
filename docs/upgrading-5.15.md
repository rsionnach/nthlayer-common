# Upgrading to nthlayer-common 5.15

5.15 is a minor release with no Python API changes. But the metric names in
`THRESHOLD_SERIES` change, so a consumer that bumps its floor queries
different Prometheus series, and **operators must export the new names**
(opensrm-wo62.3.1).

## What changed

`THRESHOLD_SERIES` now uses the names OPENSRM-TELEMETRY-ADDENDUM-v2 §4.5
gives these quantities. Its rule N1 says a series OpenSRM defines uses the
`nthlayer_` prefix and never `gen_ai_`, which upstream GenAI conventions own.

| Threshold bound | 5.14 | 5.15 |
|---|---|---|
| `calibration.maximum_expected_calibration_error` | `gen_ai_calibration_ece` | `nthlayer_calibration_ece` |
| `calibration.maximum_brier_score` | `gen_ai_calibration_brier` | `nthlayer_calibration_brier` |
| `feedback_latency.maximum_p50` / `maximum_p90` | `gen_ai_feedback_latency_seconds` | `nthlayer_feedback_latency_seconds` |

Kinds, labels and quantiles are unchanged, as §4.5 requires.

## Who sees it

Anything that builds queries or rules from `THRESHOLD_SERIES`:

- nthlayer-workers' threshold sampler (`measure/thresholds/sampler.py`):
  opensrm-7pv8.
- nthlayer-generate's judgment recording rules: the rest of opensrm-wo62.3.1,
  released as generate 5.0.0.

Each consumer's own release says what its operators must change. There is no
fallback to the `gen_ai_*` names: an exporter still writing them is read as
no data.
