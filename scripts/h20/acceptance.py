"""Validate a completed soak or arrival run and evaluate explicit release budgets."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import arrival
import soak

import audit_prom as ap
import service_checks as sc
from audit_prom import check


def read(path):
    return json.loads(path.read_text())


def check_binary(config, binary):
    if binary is not None:
        check(
            hashlib.sha256(binary.read_bytes()).hexdigest() == config["binary"], "binary mismatch"
        )


def check_drift(resources, anon, gpu, fds):
    for key, budget, scale in (("anon_kib", anon, 1024), ("gpu_mib", gpu, 1), ("fds", fds, 1)):
        if budget is not None:
            check(math.isfinite(budget) and budget >= 0, f"invalid {key} growth budget")
            change = resources.get(key, {}).get("tail_delta")
            check(change is not None, f"no {key} tail delta, collect at least eight waves")
            check(change <= budget * scale, f"{key} grew by {change}, allowed {budget * scale}")


def check_monitoring(sample, slo, fail_on_alert, separate_admin=None):
    check(
        sample and sample["up"] == sample["worker"] == 1,
        "required live Prometheus observation missing",
    )
    # Earlier reports predate the optional operations dashboard.
    ops = sample.get("ops_dashboard", False)
    check(type(ops) is bool, "invalid operations dashboard flag")
    if separate_admin is not None and "ops_dashboard" in sample:
        check(ops == separate_admin, "operations dashboard does not match listener")
    check(
        sample["healthy_rules"] == len(soak.rule_names(slo))
        and sample["dashboard_queries"] == len(soak.dashboard_queries(slo, ops)),
        "rule or dashboard coverage changed",
    )
    if fail_on_alert:
        check(not sample["alerts"], f"alerts present at the last observation: {sample['alerts']}")


def check_soak(report, events, samples):
    check(
        report["exit"] == 0
        and report["recovered"]
        and len(events) == report["waves"] == report["invalid"] > 0,
        "incomplete soak",
    )
    prompts = 0
    for i, event in enumerate(events):
        plan = soak.plan(report["concurrency"], i)
        ok = [job for job in plan if not job.cancel]
        prompts += sum(job.length for job in ok)
        check(
            event["wave"] == i
            and event["success"] == len(ok)
            and event["cancelled"] == len(plan) - len(ok),
            "unexpected wave counts",
        )
        check(
            len(ok) <= event["tokens"] <= sum(job.limit for job in ok)
            and event["emitted"] >= event["tokens"] + event["cancelled"],
            "unexpected wave tokens",
        )
        check(
            math.isfinite(event["seconds"])
            and event["seconds"] > 0
            and math.isclose(event["successful_tps"], event["tokens"] / event["seconds"]),
            "inconsistent wave speed",
        )
    check(
        math.isfinite(report["seconds"]) and sum(e["seconds"] for e in events) <= report["seconds"],
        "invalid soak time",
    )
    for key in ("success", "cancelled", "tokens", "emitted"):
        check(report[key] == sum(e[key] for e in events), f"{key} mismatch")
    check(report["resources"] == soak.drift(events), "resource summary mismatch")
    check(
        sc.idle(samples)
        and ap.get(samples, "kv_headroom_tokens") == ap.get(samples, "kv_capacity_tokens"),
        "residual reservations",
    )
    for key in ap.OUTCOMES:
        check(sc.outcome(samples, key) == report.get(key, 0), f"unexpected {key} count")
    for key, value in {
        "generation_tokens_total": report["tokens"],
        "emitted_tokens_total": report["emitted"],
        "prompt_tokens_total": prompts,
        "cached_tokens_total": 0,
        "stalled_responses_total": 0,
        "blocked_kv_requests": 0,
        "blocked_vision_requests": 0,
    }.items():
        check(ap.get(samples, key) == value, f"{key} mismatch")
    if "slo" in report or samples.get(("slo_enabled", ()), 0):
        check(
            soak.audit_slo(samples, report["success"], report["tokens"]) == report.get("slo"),
            "inconsistent SLO counts",
        )


def check_ratio(value, minimum):
    if minimum is not None:
        check(0 <= minimum <= 1, "attainment must be in [0,1]")
        check(
            value is not None and value >= minimum,
            f"attainment {value} below {minimum} or missing SLO data",
        )


def arrivals(path, minimum):
    result = read(path / "result.json")
    summaries = read(path / "summary.json")
    rates = result["rates"]
    check(
        result["exit"] == 0
        and rates
        and len(set(rates)) == len(rates)
        and [s["rate"] for s in summaries] == rates,
        "arrival run did not finish all rates",
    )
    for i, s in enumerate(summaries):
        arrival.offsets(result["count"], s["rate"], s["burst"], s["client_limit"])
        check(0 < s["peak_clients"] <= s["client_limit"] <= 64, "invalid client count")
        rows = read(path / str(i) / "rows.json")
        stats = arrival.summary(
            rows, result["count"], s["seconds"], s["slo_ttft_ms"], s["slo_tpot_ms"]
        )
        check(all(s[k] == v for k, v in stats.items()), "arrival data does not match the summary")
    worst = min(s["slo_fraction"] for s in summaries)
    check_ratio(worst, minimum)
    return {
        "rates": rates,
        "offered": sum(s["offered"] for s in summaries),
        "worst_attainment": worst,
    }


def validate(args):
    config = read(args.path / "config.json")
    check(config["scenario"] == args.scenario, "wrong run type")
    check_binary(config, args.binary)
    if args.scenario == "arrival":
        return arrivals(args.path, args.min_attainment)

    r = read(args.path / "result.json")
    events = [json.loads(line) for line in (args.path / "waves.jsonl").read_text().splitlines()]
    check_soak(r, events, ap.parse((args.path / "after.prom").read_text()))
    check(
        0 <= args.min_seconds <= r["seconds"], "duration below minimum or invalid duration budget"
    )
    check_drift(
        r["resources"], args.max_anon_growth_mib, args.max_gpu_growth_mib, args.max_fd_growth
    )
    if args.require_prometheus or args.fail_on_alert:
        check_monitoring(
            r.get("prometheus"), "slo" in r, args.fail_on_alert, config.get("separate_admin")
        )
    ratio = r["slo"]["met"] / r["success"] if "slo" in r else None
    check_ratio(ratio, args.min_attainment)
    return {
        "waves": r["waves"],
        "seconds": r["seconds"],
        "success": r["success"],
        "attainment": ratio,
        "tail_delta": {k: v["tail_delta"] for k, v in r["resources"].items()},
        "alerts": r.get("prometheus", {}).get("alerts"),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="scenario", required=True)
    hold = sub.add_parser("soak")
    offered = sub.add_parser("arrival")
    for cmd in (hold, offered):
        cmd.add_argument("path", type=Path, help="Scenario folder containing config.json")
        cmd.add_argument("--binary", type=Path, help="Verify the recorded executable digest")
    hold.add_argument(
        "--min-attainment", type=float, help="Joint SLO fraction among successful generations"
    )
    offered.add_argument(
        "--min-attainment",
        type=float,
        help="Minimum client SLO fraction among all arrivals at each rate",
    )
    hold.add_argument("--max-anon-growth-mib", type=float)
    hold.add_argument("--max-gpu-growth-mib", type=float)
    hold.add_argument("--max-fd-growth", type=int)
    hold.add_argument("--min-seconds", type=float, default=0)
    hold.add_argument("--require-prometheus", action="store_true")
    hold.add_argument(
        "--fail-on-alert",
        action="store_true",
        help="Reject alerts at the final Prometheus observation",
    )
    try:
        print(json.dumps(validate(cli.parse_args()), allow_nan=False))
    except (ValueError, TypeError, KeyError, OSError) as error:
        cli.exit(1, f"validation failed: {error}\n")
