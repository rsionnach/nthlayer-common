# OpenSLO v1 SLO indicator and thresholdMetric — vendored excerpt

Source: https://github.com/OpenSLO/OpenSLO/blob/e0259752f252276485cfa2708dac2db00c2f3464/website/docs/specification.md
(lines 209-213, 245-248, 341-346 and 388-392, verbatim). Vendored for
opensrm-47tt so the thresholdMetric and no-indicator fixtures in
tests/test_openslo_custom_type.py trace to the spec, not to the
implementation. Apache-2.0, (c) the OpenSLO authors.

```text
- **indicator** optional, represents the Service Level Indicator (SLI),
  described in [SLI](#sli) section.
  One of `indicator` or `indicatorRef` must be given. If declaring composite SLO must be moved into `objectives[]`.
- **indicatorRef** optional, this is the name of Service Level Indicator (SLI).
  One of `indicator` or `indicatorRef` must be given. If declaring composite SLO must be moved into `objectives[]`.
```

```yaml
objectives:
  - displayName: string # optional
    op: lte | gte | lt | gt # conditional operator used to compare the SLI against the value. Only needed when using a thresholdMetric
    value: numeric # required, value used to compare threshold metrics. Only needed when using a thresholdMetric
```

```yaml
  thresholdMetric: # either thresholdMetric or ratioMetric must be provided
    metricSource:
      metricSourceRef: string # optional, this field can be used to refer to DataSource object
      type: string # optional, this field describes predefined metric source type e.g. Prometheus, Datadog, etc.
      spec:
        # arbitrary chosen fields for every data source type to make it comfortable to use
```

```text
Either `ratioMetric` or `thresholdMetric` must be used.

- **thresholdMetric** _Metric_, represents the query used for
  gathering data from metric sources. Raw data is used to compare objectives
  (threshold) values.
```
