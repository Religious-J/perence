"""Validate worker traces and compare per-request latency in H20 benchmark directories."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import matrix


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text())


def schedule(trace, count, n, m):
    fragments = finished = tokens = emitted = longest = run = peak = 0
    holds = Counter()
    us = Counter()
    calls = Counter()
    total_batch = 0
    for event in trace:
        segments = event["segments"]
        length = sum(y - x for x, y in segments)
        check(
            event["packed"] == len(segments)
            and event.get("prefill", event.get("mixed_rows")) == length,
            "wrong row count",
        )
        kind = "pre" if "prefill" in event else "mixed" if length else "decode"
        us[kind] += event["elapsed_us"]
        calls[kind] += 1
        total_batch += event.get("batch", 0)
        tokens += length
        fragments += len(segments)
        emitted += event["emitted"]
        for start, end in segments:
            check(0 <= start < end <= n, "not an uncached contiguous prompt")
            if start:
                check(holds[start] > 0, "resume without a matching split")
                holds[start] -= 1
        completed = sum(y == n for _, y in segments)
        for _, end in segments:
            if end < n:
                holds[end] += 1
        peak = max(peak, sum(holds.values()))
        finished += completed
        run = run + 1 if length and not completed else 0
        longest = max(longest, run)
    check(
        not any(holds.values())
        and finished == count
        and tokens == n * count
        and emitted == m * count,
        "trace lost an input fragment or output token",
    )
    steps = len(trace)
    return dict(
        incomplete_peak=peak,
        longest_incomplete_run=longest,
        fragments=fragments,
        steps=steps,
        batch_mean=total_batch / max(1, steps - calls["pre"]),
        **{k + "_s": us[k] / 1e6 for k in ("pre", "mixed", "decode")},
        **{k + "_steps": calls[k] for k in ("pre", "mixed", "decode")},
    )


def window(rows, c):
    values = [r["ttft_ms"] for r in rows]
    return {
        "first_ttft50": median(values[:c]),
        "first_ttft_max": max(values[:c]),
        "remaining_ttft50": median(values[c:]) if len(values) > c else None,
    }


def raw(root, rep, c):
    return load(root / f"r{rep}_c{c}" / "rows.json")["rows"]


def read(root, rep, c):
    d = root / f"r{rep}_c{c}"
    cfg = load(root / "config.json")
    saved = load(d / "summary.json")
    values = load(d / "rows.json")
    rows = values["rows"]
    count = dict(matrix.parse(cfg["cases"]))[c]
    n, m = cfg["input_len"], cfg["output_len"]
    data = matrix.summary(rows, c, count, values["seconds"], n, m)
    check(all(math.isclose(saved[k], v) for k, v in data.items()), "summary mismatched")
    check({r["worker"] for r in rows} == set(range(c)), "wrong worker IDs")
    result = dict(
        experiment=root.name,
        round=rep,
        format="row" if cfg["row"] else "official",
        depth=cfg["depth"],
        kv=cfg["kv"],
        timings=cfg["timings"],
        requests=count,
        input_len=n,
        output_len=m,
        **data,
        **window(rows, c),
    )
    if cfg["timings"]:
        result.update(schedule(load(d / "trace.json"), count, n, m))
    return result


def match(before, after, rep, c, subset=None):
    a, b = [raw(d, rep, c) for d in (before, after)]
    n = subset if subset is not None else len(a)
    check(
        0 < n <= len(a) and (subset is not None or len(a) == len(b)) and n <= len(b), "bad lengths"
    )
    a, b = a[:n], b[:n]
    for x, y in zip(a, b):
        check(
            all(x[k] == y[k] for k in ["index", "n", "m", "prompt", "reason"]), "mismatched inputs"
        )
    return {
        "n": n,
        "same": sum(x["output_sha"] == y["output_sha"] for x, y in zip(a, b)),
        "same_spec": sum(x["spec"] == y["spec"] for x, y in zip(a, b)),
        "first_wins": sum(x["ttft_ms"] > y["ttft_ms"] for x, y in zip(a, b)),
        "total_wins": sum(x["e2e_ms"] > y["e2e_ms"] for x, y in zip(a, b)),
    }


def grid(root):
    cfg = load(root / "config.json")
    for rep in range(1, cfg["rounds"] + 1):
        for c, n in matrix.parse(cfg["cases"]):
            yield read(root, rep, c)


def summarize(data):
    groups = defaultdict(list)
    for r in data:
        groups[(r["experiment"], r["c"])].append(r)
    out = []
    for group in groups.values():
        row = dict(group[0])
        for k, v in row.items():
            if type(v) in (int, float) and k != "round":
                row[k] = median(s[k] for s in group)
        row.pop("round")
        row["rounds"] = len(group)
        out.append(row)
    return out


def write(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("runs", nargs="+", type=Path)
    args.add_argument("--csv", type=Path)
    args.add_argument("--raw", action="store_true")
    parsed = args.parse_args()
    data = [x for d in parsed.runs for x in grid(d)]
    if not parsed.raw:
        data = summarize(data)
    cols = [
        "experiment",
        "c",
        "tps",
        "decode50",
        "ttft50",
        "ttft95",
        "tpot95",
        "end95",
        "gap95",
        "first_ttft50",
        "remaining_ttft50",
    ]
    if data[0]["timings"]:
        cols += ["incomplete_peak", "fragments", "pre_s", "mixed_s", "decode_s"]
    print(*cols)
    for row in data:
        print(*(round(row[k], 2) if type(row.get(k)) == float else row.get(k) for k in cols))
    if parsed.csv:
        write(parsed.csv, data)
