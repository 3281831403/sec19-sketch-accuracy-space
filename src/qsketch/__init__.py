"""Accuracy sketch for latency distributions.

Every stream keeps its own equal-width histogram, so a quantile answer never
pays for other streams sharing a bucket.  At fit time the per-stream resolution
``k`` is chosen as the largest bin count whose serialized form still fits the
``SIZE_MAX`` byte budget; with only a few streams that is fine-grained, and it
degrades gracefully as more streams compete for the same bytes.  Bins hold
exact counts, so rank interpolation carries no scaling bias — the only error
left is one bin's width.

The serialized form is compact ASCII: a short header with the bin count and id
width, then one line per stream holding a stable short id, the range endpoints
and the packed base62 counts.
"""

from __future__ import annotations

import hashlib

SIZE_MAX = 640
K_MAX = 64
L_MIN = 2
L_MAX = 10
DIGITS = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
MAGIC = "QS3"


def _encode(number):
    """Base62 encode a non-negative integer."""
    number = int(number)
    if number < 0:
        raise ValueError("cannot encode negative value")
    if number == 0:
        return "0"
    chars = []
    while number:
        number, digit = divmod(number, 62)
        chars.append(DIGITS[digit])
    return "".join(reversed(chars))


def _decode(text):
    """Base62 decode (int() only accepts bases up to 36)."""
    if not text:
        raise ValueError("empty number")
    value = 0
    for char in text:
        value = value * 62 + DIGITS.index(char)
    return value


def _zigzag(number):
    """Map signed integers onto non-negative integers, and back."""
    return number * 2 if number >= 0 else -number * 2 - 1


def _unzigzag(number):
    return number // 2 if number % 2 == 0 else -(number // 2) - 1


def _stream_id(name, width):
    """Stable short id for a stream name, derivable at answer time."""
    digest = hashlib.sha256(str(name).encode("utf-8")).digest()
    value = int.from_bytes(digest[0:8], "big") % (62 ** width)
    return _encode(value).rjust(width, "0")


def _choose_ids(names):
    """Pick the narrowest id width that keeps every stream distinct.

    Streaming names are hashed to a short id, so the common case stays narrow;
    the width only widens for the whole table when two names collide at the
    current width.  Returns ``(width, {name: id})``.
    """
    for width in range(L_MIN, L_MAX + 1):
        ids = {name: _stream_id(name, width) for name in names}
        if len(set(ids.values())) == len(ids):
            return width, ids
    raise ValueError("too many stream names to assign distinct ids")


def _summary(values, k):
    """Equal-width histogram with exact counts."""
    values = sorted(int(value) for value in values)
    if not values:
        return {"lo": 0, "hi": 1, "units": [0] * k, "total": 0}
    low, high = values[0], values[-1]
    if high <= low:
        high = low + 1
    width = (high - low) / float(k)
    counts = [0] * k
    for value in values:
        counts[min(k - 1, int((value - low) / width))] += 1
    return {"lo": low, "hi": high, "units": counts, "total": len(values)}


def _render(table, k, width):
    """Serialize a candidate model; returns the exact byte payload.

    Counts are packed as equal-width base62 fields.  The field width follows
    from ``len(packed) / k``, so it needs no bytes of its own.
    """
    lines = ["%s|%s|%s" % (MAGIC, _encode(k), _encode(width))]
    for name in sorted(table):
        entry = table[name]
        units = entry["units"]
        field = max((len(_encode(count)) for count in units), default=1)
        packed = "".join(_encode(count).rjust(field, "0") for count in units)
        lines.append(
            "%s|%s|%s|%s"
            % (
                name,
                _encode(_zigzag(entry["lo"])),
                _encode(entry["hi"] - entry["lo"]),
                packed,
            )
        )
    return "\n".join(lines).encode("ascii")


def fit(samples):
    """Build one histogram per stream, at the finest resolution that fits."""
    names = []
    values = {}
    for row in samples:
        name = str(row["stream"])
        if name not in values:
            names.append(name)
            values[name] = []
        values[name].extend(int(value) for value in row["values"])

    width, ids = _choose_ids(names)

    best = None
    for k in range(K_MAX, 0, -1):
        table = {ids[name]: _summary(values[name], k) for name in names}
        payload = _render(table, k, width)
        if len(payload) <= SIZE_MAX:
            best = (k, table)
            break
    if best is None:
        # Pathologically many streams: coarsest resolution still overflows, but
        # the summary must be complete to answer at all.
        k = 1
        table = {ids[name]: _summary(values[name], k) for name in names}
    else:
        k, table = best
    return {"k": k, "width": width, "table": table}


def _estimate(entry, q, k):
    units = entry["units"]
    total = sum(units)
    width = (entry["hi"] - entry["lo"]) / float(k)
    if total <= 0:
        return float(entry["lo"])
    rank = q * (total - 1)
    before = 0
    for index, unit in enumerate(units):
        if unit <= 0:
            continue
        if rank < before + unit:
            fraction = (rank - before + 0.5) / float(unit)
            return entry["lo"] + (index + fraction) * width
        before += unit
    return float(entry["hi"])


def score(model, queries):
    """Answer each quantile question from the summary of its own stream."""
    table = model["table"]
    k = model["k"]
    width = model["width"]
    answers = []
    for query in queries:
        entry = table.get(_stream_id(str(query["stream"]), width))
        if entry is None:
            answers.append(0.0)
            continue
        answers.append(_estimate(entry, float(query["q"]), k))
    return answers


def serialize(model):
    """Encode the per-stream summaries; the length is the memory cost."""
    return _render(model["table"], model["k"], model["width"])


def deserialize(data):
    """Rebuild the summaries from the serialized bytes."""
    text = data.decode("ascii")
    lines = text.split("\n")
    if not lines or not lines[0].startswith(MAGIC + "|"):
        raise ValueError("bad magic")
    _, k_text, width_text = lines[0].split("|")
    k = _decode(k_text)
    width = _decode(width_text)
    if k <= 0 or width <= 0:
        raise ValueError("bad header")
    table = {}
    for line in lines[1:]:
        if not line:
            continue
        name, low, span, packed = line.split("|")
        if len(packed) % k:
            raise ValueError("bad bin payload")
        field = len(packed) // k
        units = [_decode(packed[index:index + field]) for index in range(0, len(packed), field)]
        table[name] = {
            "lo": _unzigzag(_decode(low)),
            "hi": _unzigzag(_decode(low)) + _decode(span),
            "units": units,
            "total": sum(units),
        }
    return {"k": k, "width": width, "table": table}
