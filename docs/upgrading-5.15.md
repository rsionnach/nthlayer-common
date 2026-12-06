# Upgrading to nthlayer-common 5.15

5.15 is a minor release with no Python API changes. But the metric names in
`THRESHOLD_SERIES` change, so every consumer that resolves 5.15 queries
different Prometheus series, whether or not it raised its floor, and
**operators must export the new names** (opensrm-wo62.3.1).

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

Anything that builds queries or rules from `THRESHOLD_SERIES` and resolves
nthlayer-common 5.15 or later. A consumer's floor does not decide this: an
install picks the newest common its range admits, so a range such as
`>=5.12.2,<6.0.0` resolves 5.15 and reads the new names without any change
to the consumer (opensrm-yy51).

- nthlayer-workers' threshold sampler (`measure/thresholds/sampler.py`).
  Released workers 4.4.0 admits `>=5.12.2,<6.0.0`, so a fresh install already
  reads the `nthlayer_*` names. Raising its floor to 5.15.0 (opensrm-7pv8)
  only stops an older common from being resolved; it does not change which
  names a current install reads.
- nthlayer-generate's judgment recording rules: the rest of opensrm-wo62.3.1,
  released as generate 5.0.0, whose floor is 5.15.0.

An install that keeps an older common, such as a locked environment, reads
the `gen_ai_*` names until its lock moves to 5.15. Each consumer's own release
says what its operators must change. There is no fallback to the `gen_ai_*`
names: an exporter still writing them is read as no data.
