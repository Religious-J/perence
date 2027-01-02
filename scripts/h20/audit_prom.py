"""Validate before/after Prometheus scrapes against HTTP rows and optional worker traces."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

ACTIVE = (
    "requests_in_flight",
    "admission_used",
    "waiting_requests",
    "running_requests",
    "kv_reserved_tokens",
    "preparing_requests",
    "waiting_preparation_requests",
    "waiting_vision_requests",
    "oldest_waiting_seconds",
    "oldest_prefill_seconds",
    "http_body_reserved_bytes",
    "image_buffer_reserved_bytes",
)
OPERATIONS = {"chat", "prewarm", "realtime", "delete"}
OUTCOMES = {
    "success",
    "error",
    "invalid",
    "unavailable",
    "cancelled",
    "queue_timeout",
    "inference_timeout",
    "overloaded",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def parse(text):
    from prometheus_client.parser import text_string_to_metric_families

    result = {}
    buckets = defaultdict(list)
    server_info = False
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            name, labels, n = sample.name, sample.labels, sample.value
            check(name.startswith("perence_"), "unexpected namespace")
            name = name[len("perence_") :]
            check(n >= 0 and math.isfinite(n), name)
            if name == "requests_total":
                check(
                    set(labels) == {"operation", "outcome"}
                    and labels["operation"] in OPERATIONS
                    and labels["outcome"] in OUTCOMES,
                    "unknown request labels",
                )
            elif name in {"slo_threshold_seconds", "slo_misses_total"}:
                check(
                    set(labels) == {"objective"}
                    and labels["objective"] in {"ttft", "tpot", "gap", "duration"},
                    "unknown SLO objective",
                )
            elif name == "slo_requests_total":
                check(
                    set(labels) == {"result"} and labels["result"] in {"met", "missed", "empty"},
                    "unknown SLO result",
                )
            elif name == "server_info":
                fields = {
                    "weights": {"int8", "official_fp8", "row_fp8"},
                    "kv": {"bf16", "fp8_e4m3"},
                    "scheduler": {"legacy", "h20"},
                    "draft": {"auto", *(str(i) for i in range(8))},
                    "loader": {"direct", "image"},
                }
                check(
                    not server_info
                    and n == 1
                    and labels.keys() == fields.keys()
                    and all(labels[k] in values for k, values in fields.items()),
                    "unexpected runtime configuration",
                )
                server_info = True
            elif name.endswith("_bucket"):
                check(set(labels) == {"le"}, "wrong histogram labels")
                buckets[name[:-7]].append((float(labels["le"]), n))
            else:
                check(not labels, "unexpected labels")
            key = (name, tuple(sorted(labels.items())))
            check(key not in result, "duplicate time series")
            result[key] = n
    for name, points in buckets.items():
        bound, total = -1, 0
        for upper, n in sorted(points):
            check(upper > bound and n >= total, "bucket inversion")
            bound, total = upper, n
        check(bound == math.inf and total == get(result, name + "_count"), "bucket count mismatch")
        get(result, name + "_sum")
    check(result, "empty scrape")
    return result


def get(samples, name, **labels):
    key = (name, tuple(sorted(labels.items())))
    check(key in samples, f"missing {key}")
    return samples[key]


def recovery_state(samples):
    """Worker gauges can lag HTTP completion until commit and reap have finished."""
    capacity = get(samples, "kv_capacity_tokens")
    free = get(samples, "kv_free_tokens")
    cached = get(samples, "prefix_slots") > 0
    check(0 <= free <= capacity and capacity > 0, "invalid KV accounting")
    busy = [key for key in ACTIVE if get(samples, key) != 0]
    return not busy and (cached or free == capacity), free == capacity


def expected_steps(trace):
    result = {
        "prefill_step_seconds_count": 0,
        "mixed_step_seconds_count": 0,
        "decode_step_seconds_count": 0,
        "decode_sequences_total": 0,
        "prefill_tokens_total": 0,
        "prefill_wait_seconds_count": 0,
        "prefill_resume_wait_seconds_count": 0,
    }
    lexical = any("ple_us" in t for t in trace)
    if lexical:
        for part in ("prefill", "mixed", "decode"):
            result[part + "_ple_seconds_count"] = 0
    for t in trace:
        p = t.get("prefill", t.get("mixed_rows", 0))
        key = "prefill" if "prefill" in t else "mixed" if p else "decode"
        result[key + "_step_seconds_count"] += 1
        if lexical:
            # The matrix turns off prefix reuse. Every step gathers PLE.
            us = t.get("ple_us")
            check(type(us) is int and 0 <= us <= t["elapsed_us"], "invalid PLE time")
            result[key + "_ple_seconds_count"] += 1
        result["prefill_tokens_total"] += p
        for start, _ in t["segments"]:
            key = "prefill_wait" if not start else "prefill_resume_wait"
            result[key + "_seconds_count"] += 1
        result["decode_sequences_total"] += t.get("batch", 0)
    return result


def readouts(trace):
    """The matrix sends only greedy text with no stop before the token limit."""
    rows = samples = 0
    for event in trace:
        check(not event.get("stochastic"), "expected greedy text")
        if "prefill" in event:
            emit = event["emitted"] > 0
        else:
            rows += event["batch"] + event["drafted"]
            samples += 1
            emit = event["mixed_output"]
        # If any prompt finishes, every segment participates in the final
        # readout. An intermediate row is discarded after this point.
        if emit:
            rows += event["packed"]
    return {
        "greedy_rows_total": rows,
        "ranked_rows_total": 0,
        "full_logit_rows_total": 0,
        "decode_sampling_seconds_count": samples,
    }


def additional(samples, count, total):
    """Allow comparison against older builds with only part of this telemetry."""
    extra = {
        "emitted_tokens_total": total,
        "prompt_preparation_seconds_count": count,
        "preparation_wait_seconds_count": count,
        "prepared_images_total": 0,
        "prepared_image_tokens_total": 0,
        "encoded_images_total": 0,
        "vision_encode_seconds_count": 0,
    }
    return {k: n for k, n in extra.items() if (k, ()) in samples}


def dispatch_available(before, expected, legacy):
    keys = ("prefill_wait_seconds_count", "prefill_resume_wait_seconds_count")
    if all((name, ()) in before for name in keys):
        return True
    check(legacy and all((name, ()) not in before for name in keys), "missing dispatch histograms")
    for name in keys:
        expected.pop(name, None)
    return False


def audit(folder, legacy=False):
    before, after = [parse((folder / (k + ".prom")).read_text()) for k in ("before", "after")]
    check(before.keys() == after.keys(), "series changed")

    def delta(k, **labels):
        return get(after, k, **labels) - get(before, k, **labels)

    rows = json.loads((folder / "rows.json").read_text())["rows"]
    n = len(rows)
    total = sum(r["m"] for r in rows)
    expect = {
        "prompt_tokens_total": sum(r["n"] for r in rows),
        "cached_tokens_total": 0,
        "generation_tokens_total": total,
        "queue_duration_seconds_count": n,
        "prefill_wait_seconds_count": n,
        "time_to_first_token_seconds_count": n,
        "inter_token_seconds_count": total - n,
        "request_duration_seconds_count": n,
        "time_per_output_token_seconds_count": sum(r["m"] > 1 for r in rows),
        "stalled_responses_total": 0,
    }
    for name in ["accepted", "checked", "rejected"]:
        expect[name + "_tokens_total"] = sum(
            (r["spec"] or {}).get(name + "_prediction_tokens", 0) for r in rows
        )
    expect["draft_tokens_total"] = expect["accepted_tokens_total"] + expect.pop(
        "rejected_tokens_total"
    )
    expect.update(additional(before, n, total))
    filename = folder / "trace.json"
    if filename.exists():
        trace = json.loads(filename.read_text())
        steps = expected_steps(trace)
        if ("greedy_rows_total", ()) in before:
            expect.update(readouts(trace))
        check(steps["prefill_wait_seconds_count"] == n, "missing first prefill")
        expect.update(steps)
    dispatch = dispatch_available(before, expect, legacy)
    for k, v in expect.items():
        check(delta(k) == v, f"{folder.name} {k} {delta(k)} expected {v}")
    for op in OPERATIONS:
        for status in OUTCOMES:
            target = n if (op, status) == ("chat", "success") else 0
            check(
                delta("requests_total", operation=op, outcome=status) == target,
                f"unexpected {op}/{status}",
            )
    for end in (before, after):
        check(get(end, "ready") == 1, "unready")
        check(get(end, "requests_in_flight") == 0, "active HTTP")
        check(
            0
            <= get(end, "kv_reserved_tokens")
            <= get(end, "kv_free_tokens")
            <= get(end, "kv_capacity_tokens"),
            "KV bounds",
        )
    return {
        "folder": str(folder),
        "requests": n,
        "series": len(after),
        "tokens": total,
        "queued_ms": 1000 * delta("queue_duration_seconds_sum") / n,
        "dispatch_ms": 1000 * delta("prefill_wait_seconds_sum") / n if dispatch else None,
        "resumes": delta("prefill_resume_wait_seconds_count") if dispatch else None,
        "resume_ms_per_request": 1000 * delta("prefill_resume_wait_seconds_sum") / n
        if dispatch
        else None,
        "first_ms": 1000 * delta("time_to_first_token_seconds_sum") / n,
        "prefill_ms": 1000 * delta("prefill_step_seconds_sum"),
        "mixed_ms": 1000 * delta("mixed_step_seconds_sum"),
        "decode_ms": 1000 * delta("decode_step_seconds_sum"),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("roots", type=Path, nargs="+")
    cli.add_argument(
        "--legacy", action="store_true", help="Allow scrapes predating dispatch timing"
    )
    args = cli.parse_args()
    for root in args.roots:
        dirs = sorted(root.glob("r*_c*"))
        check(dirs, f"No run folders in {root}")
        for d in dirs:
            print(json.dumps(audit(d, args.legacy)))
