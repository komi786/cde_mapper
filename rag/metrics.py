"""Run metrics: how many calls each pipeline step makes and how long they take.

Measurement only; nothing here changes what the pipeline does.

    from rag import metrics
    with metrics.timed("vector.search"):
        ...
    metrics.count("cache.hit")
    metrics.seen("cache.term", entity_text)   # total vs distinct (how much a memo would save)

map_data() resets the metrics at the start of a run and writes a summary at the end
(log + resources/logs/metrics_<timestamp>.json).
"""

import json
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime

_lock = threading.Lock()
_counts = {}
_seconds = {}
_seen = {}
_started = None


def reset():
    global _started
    with _lock:
        _counts.clear()
        _seconds.clear()
        _seen.clear()
        _started = time.perf_counter()


def count(name, n=1):
    with _lock:
        _counts[name] = _counts.get(name, 0) + n


@contextmanager
def timed(name):
    """Count one call of `name` and add its duration (also when it raises)."""
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        with _lock:
            _counts[name] = _counts.get(name, 0) + 1
            _seconds[name] = _seconds.get(name, 0.0) + elapsed


def seen(name, key):
    """Record a key (e.g. a term) to compare total vs distinct occurrences."""
    key = " ".join(str(key).lower().split())
    with _lock:
        bucket = _seen.setdefault(name, {})
        bucket[key] = bucket.get(key, 0) + 1


def summary(rows=None):
    with _lock:
        wall = time.perf_counter() - _started if _started else None
        steps = {}
        for name in sorted(set(_counts) | set(_seconds)):
            n = _counts.get(name, 0)
            s = _seconds.get(name)
            steps[name] = {"calls": n}
            if s is not None:
                steps[name].update(seconds=round(s, 2), avg_seconds=round(s / n, 3) if n else None)
        repeats = {}
        for name, bucket in sorted(_seen.items()):
            total = sum(bucket.values())
            repeats[name] = {"total": total, "distinct": len(bucket),
                             "repeated_share": round(1 - len(bucket) / total, 3) if total else 0.0}
    out = {"wall_seconds": round(wall, 1) if wall is not None else None, "rows": rows, "steps": steps,
           "repeats": repeats}
    if rows and wall:
        out["seconds_per_row"] = round(wall / rows, 2)
        api = steps.get("llm.api_calls", {}).get("calls")
        if api:
            out["llm_api_calls_per_row"] = round(api / rows, 2)
    return out


def write_summary(rows=None, extra=None, directory="resources/logs"):
    """Write the summary as JSON; returns (summary, path or None)."""
    data = summary(rows)
    if extra:
        data.update(extra)
    path = None
    try:
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except OSError:
        path = None
    return data, path
