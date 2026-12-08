"""Benchmark the current quantile summary at two sizes.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from qsketch import deserialize, fit, score, serialize  # noqa: E402

QUALITY_MIN = 0.86
SIZE_MAX = 640


def _quantile(values, q):
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low = int(position)
    high = min(len(ordered) - 1, low + 1)
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def make_workload(scale):
    streams = 2 if scale == "small" else 16
    per_stream = 120 if scale == "small" else 180
    rng = random.Random(20261119)
    samples = []
    for index in range(streams):
        base = 500 * (index + 1)
        span = 900 if scale == "small" else 400 + 150 * (index % 5)
        values = [int(base + rng.random() * span) for _ in range(per_stream)]
        samples.append({"stream": "s-%02d" % (index + 1), "values": values})
    queries = []
    truth = []
    for index in range(streams):
        values = samples[index]["values"]
        scale_value = max(1.0, float(max(values) - min(values)))
        for q in (0.1, 0.5, 0.9):
            queries.append({"stream": "s-%02d" % (index + 1), "q": q})
            truth.append({"value": _quantile(values, q), "scale": scale_value})
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    errors = []
    for pred, real in zip(preds, truth):
        errors.append(min(1.0, abs(float(pred) - real["value"]) / real["scale"]))
    return max(0.0, 1.0 - sum(errors) / len(errors))


def main(argv=None):
    parser = argparse.ArgumentParser(description="latency summary benchmark")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args(argv)
    workload = make_workload(args.scale)
    model = fit(workload["samples"])
    data = serialize(model)
    preds = score(deserialize(data), workload["queries"])
    quality = quality_of(preds, workload["truth"])
    verdict = "PASS" if quality >= QUALITY_MIN and len(data) <= SIZE_MAX else "FAIL"
    print(
        "scale=%s streams=%d queries=%d quality=%.4f (min %.2f) size=%d (max %d) result=%s"
        % (
            args.scale,
            len(workload["samples"]),
            len(workload["queries"]),
            quality,
            QUALITY_MIN,
            len(data),
            SIZE_MAX,
            verdict,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())