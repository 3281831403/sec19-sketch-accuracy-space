"""Public multi-objective checks for the quantile sketch.

Every check asserts both goals: quantile accuracy above ``QUALITY_MIN`` and the
serialized summary within ``SIZE_MAX`` bytes.  Keeping every raw value is exact
but far too large; one global quantile across all streams is tiny but wrong for
every individual stream.  The acceptable trade is to summarize each stream and
stay inside the byte budget.
"""

from __future__ import annotations

import random

from qsketch import deserialize, fit, score, serialize

QUALITY_MIN = 0.86
SIZE_MAX = 640


def _quantile(values, q):
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low = int(position)
    high = min(len(ordered) - 1, low + 1)
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def make_workload(seed, per_stream=180, streams=12, qs=(0.1, 0.5, 0.9), span_scale=1.0):
    """Deterministic latency streams with distinct locations and shapes."""
    rng = random.Random(seed)
    samples = []
    for index in range(streams):
        base = 400 * (index + 1) + rng.randrange(0, 150)
        span = int((300 + 120 * (index % 5) + rng.randrange(0, 200)) * span_scale)
        span = max(40, span)
        skew = (index + seed) % 3
        values = []
        for _ in range(per_stream):
            unit = rng.random()
            if skew == 1:
                unit = unit * unit
            elif skew == 2:
                unit = 1.0 - (1.0 - unit) * (1.0 - unit)
            values.append(int(base + unit * span))
        samples.append({"stream": "s-%02d" % (index + 1), "values": values})
    queries = []
    truth = []
    for index in range(streams):
        values = samples[index]["values"]
        low, high = min(values), max(values)
        scale = max(1.0, float(high - low))
        for q in qs:
            queries.append({"stream": "s-%02d" % (index + 1), "q": q})
            truth.append({"value": _quantile(values, q), "scale": scale})
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    """One minus the mean relative quantile error."""
    errors = []
    for pred, real in zip(preds, truth):
        errors.append(min(1.0, abs(float(pred) - real["value"]) / real["scale"]))
    return max(0.0, 1.0 - sum(errors) / len(errors))


def build(seed, per_stream=180, streams=12, qs=(0.1, 0.5, 0.9), span_scale=1.0):
    workload = make_workload(seed, per_stream, streams, qs, span_scale)
    model = fit(workload["samples"])
    data = serialize(model)
    preds = score(deserialize(data), workload["queries"])
    assert isinstance(preds, list) and len(preds) == len(workload["queries"])
    assert all(isinstance(value, (int, float)) and value == value and abs(value) < 10 ** 9 for value in preds)
    assert score(deserialize(data), workload["queries"]) == preds
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, per_stream=180, streams=12, qs=(0.1, 0.5, 0.9), span_scale=1.0):
    quality, size = build(seed, per_stream, streams, qs, span_scale)
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %d above %d" % (size, SIZE_MAX)
    return quality, size


CASES = {
    "baseline": {"seed": 21, "per_stream": 150},
    "medium": {"seed": 22, "per_stream": 180},
    "short_streams": {"seed": 23, "per_stream": 120},
    "wide_spans": {"seed": 24, "per_stream": 210, "span_scale": 1.6},
    "dense_quantiles": {"seed": 25, "per_stream": 200, "qs": (0.25, 0.5, 0.75)},
}


def test_baseline_summary():
    assert_balanced(**CASES["baseline"])


def test_medium_summary():
    assert_balanced(**CASES["medium"])


def test_short_streams():
    assert_balanced(**CASES["short_streams"])


def test_wide_spans():
    assert_balanced(**CASES["wide_spans"])


def test_dense_quantile_grid():
    assert_balanced(**CASES["dense_quantiles"])