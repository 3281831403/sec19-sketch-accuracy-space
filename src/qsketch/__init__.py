"""Accuracy sketch for latency distributions.

The sketch keeps a fixed set of small histograms so the serialized summary stays
constant no matter how many streams report.  Streams are spread over the
available histograms by name.
"""

from __future__ import annotations

import hashlib

BUCKETS = 6
BINS = 10
MAX_UNIT = 35
DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"


def _encode(number):
    return DIGITS[int(number)]


def _decode(char):
    return DIGITS.index(char)


def _bucket(name):
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(digest[0:8], "big") % BUCKETS


def _summary(values):
    values = sorted(values)
    if not values:
        return {"lo": 0, "hi": 1, "units": [0] * BINS, "total": 0}
    low, high = values[0], values[-1]
    if high <= low:
        high = low + 1
    width = (high - low) / float(BINS)
    counts = [0] * BINS
    for value in values:
        counts[min(BINS - 1, int((value - low) / width))] += 1
    peak = max(counts) or 1
    return {
        "lo": low,
        "hi": high,
        "units": [int(round(count * MAX_UNIT / float(peak))) for count in counts],
        "total": len(values),
    }


def fit(samples):
    """Group the observed values into the fixed set of summaries."""
    grouped = {}
    for row in samples:
        grouped.setdefault(_bucket(str(row["stream"])), []).extend(int(value) for value in row["values"])
    table = {}
    for name, values in grouped.items():
        table[name] = _summary(values)
    return {"table": table}


def _estimate(entry, q):
    units = entry["units"]
    total_units = sum(units)
    if total_units <= 0:
        return float(entry["lo"])
    width = (entry["hi"] - entry["lo"]) / float(BINS)
    rank = q * (total_units - 1)
    before = 0.0
    for index, unit in enumerate(units):
        if unit <= 0:
            continue
        if rank < before + unit:
            fraction = (rank - before + 0.5) / float(unit)
            return entry["lo"] + (index + fraction) * width
        before += unit
    return float(entry["hi"])


def score(model, queries):
    """Answer each quantile question from the summary of its stream bucket."""
    table = model["table"]
    answers = []
    for query in queries:
        entry = table.get(_bucket(str(query["stream"])))
        if entry is None:
            answers.append(0.0)
            continue
        answers.append(_estimate(entry, float(query["q"])))
    return answers


def serialize(model):
    """Encode the fixed summaries; the length is the memory cost."""
    lines = []
    for name in sorted(model["table"]):
        entry = model["table"][name]
        lines.append(
            "%d|%d|%d|%s|%d"
            % (name, entry["lo"], entry["hi"], "".join(_encode(unit) for unit in entry["units"]), entry["total"])
        )
    return ("QS1\n" + "\n".join(lines)).encode("ascii")


def deserialize(data):
    """Rebuild the summaries from the serialized bytes."""
    text = data.decode("ascii")
    lines = text.splitlines()
    if not lines or lines[0] != "QS1":
        raise ValueError("bad magic")
    table = {}
    for line in lines[1:]:
        if not line:
            continue
        name, low, high, units, total = line.split("|")
        table[int(name)] = {
            "lo": int(low),
            "hi": int(high),
            "units": [_decode(char) for char in units],
            "total": int(total),
        }
    return {"table": table}