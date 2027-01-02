"""Repeat SSE generation and cancellation, audit recovery and observe a real Prometheus.

Run on an idle Linux GPU. Only the local child server is addressed. The
optional Prometheus process uses loopback and a temporary, disposable TSDB.
"""

import asyncio
import json
import math
import os
import re
import shutil
import socket
import statistics
import subprocess
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import NamedTuple

import aiohttp

import audit_prom as ap
import matrix
import service_checks as sc

DEPLOY = Path(__file__).resolve().parents[2] / "deploy/h20"
LENGTHS = (256, 512, 768, 1024, 1024, 1024, 1536, 2048)
OUTPUT = (32, 64, 96, 128, 192)
COUNTERS = (
    "prompt_tokens_total",
    "generation_tokens_total",
    "emitted_tokens_total",
    "cached_tokens_total",
    "stalled_responses_total",
)


class Attempt(NamedTuple):
    index: int
    length: int
    limit: int
    cancel: bool


def plan(concurrency, wave):
    ap.check(1 <= concurrency <= 64, "expected 1..64 clients")
    result = []
    for j in range(2 * concurrency):
        i = (wave * 7 + j) % 128
        result.append(
            Attempt(i, LENGTHS[i % len(LENGTHS)], OUTPUT[(wave + j) % len(OUTPUT)], j % 16 == 7)
        )
    return result


def audit_wave(rows, delta):
    ok = [r for r in rows if not r["cancelled"]]
    wanted = dict.fromkeys(ap.OUTCOMES, 0)
    wanted.update(
        success=len(ok),
        cancelled=len(rows) - len(ok),
        invalid=1,
        cached_tokens_total=0,
        prompt_tokens_total=sum(r["n"] for r in ok),
        generation_tokens_total=sum(r["m"] for r in ok),
        stalled_responses_total=0,
    )
    for k, v in wanted.items():
        ap.check(delta[k] == v, f"{k} delta {delta[k]} expected {v}")
    tokens = wanted["generation_tokens_total"]
    ap.check(delta["emitted_tokens_total"] >= tokens + wanted["cancelled"], "missing live tokens")
    return {"success": len(ok), "tokens": tokens, "cancelled": wanted["cancelled"]}


def drift(points):
    """Window medians after the initial high-water mark. Report, never hide, growth."""
    result = {}
    components = ("anon_kib", "file_kib", "shared_kib", "swap_kib")
    optional = [k for k in components if all(k in p for p in points)]
    for key in ("rss_kib", "fds", "gpu_mib", *optional):
        series = [p[key] for p in points]
        width = len(series) // 4
        delta = None
        if width >= 2:
            delta = statistics.median(series[-width:]) - statistics.median(
                series[width : 2 * width]
            )
        result[key] = {
            "first": series[0],
            "last": series[-1],
            "high": max(series),
            "tail_delta": delta,
        }
    return result


OBJECTIVES = ("ttft", "tpot", "gap", "duration")


def slo_args(limits):
    if limits is None:
        return []
    ap.check(
        len(limits) == len(OBJECTIVES) and all(x >= 0 for x in limits) and any(limits),
        "supply four nonnegative SLO thresholds in ms, at least one positive",
    )
    return [
        part
        for name, value in zip(OBJECTIVES, limits, strict=True)
        for part in (f"--slo-{name}-ms", str(value))
    ]


def audit_slo(samples, success, tokens):
    ap.check(ap.get(samples, "slo_enabled") == 1, "expected SLO metrics")
    met, missed, empty = (
        ap.get(samples, "slo_requests_total", result=key) for key in ("met", "missed", "empty")
    )
    ap.check(empty == 0 and met + missed == success, "successful generation count")
    errors = {name: ap.get(samples, "slo_misses_total", objective=name) for name in OBJECTIVES}
    ap.check(max(errors.values()) <= missed <= sum(errors.values()), "inconsistent SLO breakdown")
    good = ap.get(samples, "slo_output_tokens_total")
    ap.check(
        met <= good <= tokens - missed
        and bool(met) == bool(good)
        and (missed > 0 or good == tokens),
        "invalid SLO output count",
    )
    return {"met": met, "missed": missed, "tokens": good, "misses": errors}


def scrape_config(template, port, slo=False):
    if slo:
        key = "  - perence.rules.yml"
        ap.check(template.count(key) == 1, "unexpected rules template")
        template = template.replace(key, key + "\n  - slo.rules.yml")
    target = "127.0.0.1:8000"
    ap.check(0 < port < 65536 and template.count(target) == 1, "invalid local target")
    return (
        template.replace(target, f"127.0.0.1:{port}")
        .replace("scrape_interval: 15s", "scrape_interval: 2s")
        .replace("scrape_timeout: 5s", "scrape_timeout: 1s")
    )


def rule_names(slo=False):
    # The shipped file has one literal record/alert name per line.
    lines = (DEPLOY / "perence.rules.yml").read_text().splitlines()
    if slo:
        lines.extend((DEPLOY / "slo.rules.yml").read_text().splitlines())
    return {
        line.split(maxsplit=2)[-1]
        for line in lines
        if line.lstrip().startswith(("- alert: ", "- record: "))
    }


def dashboard_queries(slo=False, ops=False):
    board = json.loads((DEPLOY / "grafana.json").read_text())
    if slo:
        board["panels"].extend(json.loads((DEPLOY / "grafana-slo.json").read_text())["panels"])
    if ops:
        board["panels"].extend(json.loads((DEPLOY / "grafana-ops.json").read_text())["panels"])
    expressions = (
        target["expr"].replace("${instance:regex}", ".*")
        for panel in board["panels"]
        for target in panel.get("targets", [])
    )
    return list(dict.fromkeys(expressions))


# An unlimited quota, v1-only kernel or unavailable controller has no
# corresponding series. Only explicitly known, absent metrics are optional.
OPTIONAL = {
    "cgroup_memory_usage_bytes",
    "cgroup_memory_cache_bytes",
    "cgroup_memory_anonymous_bytes",
    "cgroup_memory_limit_bytes",
    "cgroup_memory_limit_hits_total",
    "cgroup_oom_kills_total",
    "cgroup_cpu_quota_cores",
    "cgroup_cpu_periods_total",
    "cgroup_cpu_throttled_periods_total",
    "cgroup_cpu_throttled_seconds_total",
    "process_anonymous_memory_bytes",
    "process_file_memory_bytes",
    "process_major_faults_total",
    "process_minor_faults_total",
    "process_read_bytes_total",
    "process_write_bytes_total",
    "process_peak_resident_memory_bytes",
    "process_locked_memory_bytes",
    "process_shared_memory_bytes",
    "process_swap_bytes",
    "process_max_fds",
}


def unavailable(expr, samples):
    names = set(re.findall(r"\bperence_([a-zA-Z0-9_]+)\b", expr))
    return names <= OPTIONAL and any((k, ()) not in samples for k in names)


def check_process(sample):
    ap.check(
        all(math.isfinite(v) for v in sample.values())
        and sample["errors"] == 0
        and 0 <= sample["age"] <= 30
        and min(sample["fds"], sample["rss"], sample["threads"]) > 0,
        "missing, stale or invalid process telemetry",
    )


def verify_group(rules, up, worker, slo=False):
    ap.check(up == worker == 1, "Prometheus could not observe a live worker")
    ap.check(
        rules
        and len(rules) == len(rule_names(slo))
        and {r.get("name") for r in rules} == rule_names(slo)
        and all(r.get("health") == "ok" for r in rules),
        "missing or unhealthy Prometheus rules",
    )


def proc_memory(status):
    fields = {
        "VmRSS:": "rss_kib",
        "RssAnon:": "anon_kib",
        "RssFile:": "file_kib",
        "RssShmem:": "shared_kib",
        "VmSwap:": "swap_kib",
    }
    stats = {}
    for line in status.splitlines():
        parts = line.split()
        if parts and parts[0] in fields:
            ap.check(
                len(parts) == 3 and parts[2] == "kB" and parts[1].isdigit(), "invalid RSS component"
            )
            stats[fields[parts[0]]] = int(parts[1])
    ap.check("rss_kib" in stats, "no RSS field")
    return stats


def resources(pid, gpu):
    proc = Path("/proc") / str(pid)
    memory = proc_memory((proc / "status").read_text())
    result = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(gpu),
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    )
    usage = [
        int(mem) for row in result.splitlines() for p, mem in [row.split(",")] if int(p) == pid
    ]
    ap.check(len(usage) == 1, "could not identify server GPU memory")
    return {**memory, "fds": len(list((proc / "fd").iterdir())), "gpu_mib": usage[0]}


@asynccontextmanager
async def observe(p, binary, slo=False):
    if not binary:
        yield None
        return
    with (
        tempfile.TemporaryDirectory(prefix="perence-scrape-") as d,
        (p.dest / "prometheus.log").open("x") as log,
    ):
        cfg = Path(d) / "prometheus.yml"
        cfg.write_text(scrape_config((DEPLOY / cfg.name).read_text(), p.admin_port, slo))
        shutil.copy(DEPLOY / "perence.rules.yml", d)
        if slo:
            shutil.copy(DEPLOY / "slo.rules.yml", d)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        proc = await asyncio.create_subprocess_exec(
            str(binary.resolve()),
            "--config.file=" + str(cfg),
            "--storage.tsdb.path=" + str(Path(d) / "tsdb"),
            f"--web.listen-address=127.0.0.1:{port}",
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            yield f"http://127.0.0.1:{port}"
        finally:
            if proc.returncode is None:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), 15)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
                    raise


async def observed(url, samples, slo=False, ops=False):
    async with aiohttp.ClientSession(
        url, trust_env=False, timeout=aiohttp.ClientTimeout(total=5)
    ) as session:

        async def api(path, **kwargs):
            async with session.get("/api/v1/" + path, params=kwargs) as response:
                response.raise_for_status()
                body = await response.json()
                ap.check(body["status"] == "success", "Prometheus API query")
                return body["data"]

        async def query(expr):
            series = (await api("query", query=expr))["result"]
            ap.check(len(series) == 1, "missing or ambiguous PromQL result")
            return float(series[0]["value"][1])

        rules = [rule for group in (await api("rules"))["groups"] for rule in group["rules"]]
        up = await query('up{job="perence-h20"}')
        worker = await query('perence_worker_live{job="perence-h20"}')
        verify_group(rules, up, worker, slo)
        tps = await query("instance:perence_emitted_tokens:rate5m")
        ap.check(tps > 0, "no recorded token rate")
        sample = {
            "age": await query("perence_process_sample_age_seconds"),
            "errors": await query("perence_process_sample_errors_total"),
            "rss": await query("perence_process_resident_memory_bytes"),
            "threads": await query("perence_process_threads"),
            "fds": await query("perence_process_open_fds"),
        }
        check_process(sample)
        queries = dashboard_queries(slo, ops)
        missing = []
        for expr in queries:
            # Empty histograms may have NaN values but must still have series.
            result = await api("query", query=expr)
            if not result["result"]:
                ap.check(unavailable(expr, samples), f"empty dashboard query: {expr}")
                missing.append(expr)
        alerts = sorted(a["labels"]["alertname"] for a in (await api("alerts"))["alerts"])
        return {
            "healthy_rules": len(rules),
            "dashboard_queries": len(queries),
            "ops_dashboard": ops,
            "empty_optional_queries": missing,
            "process": sample,
            "up": up,
            "worker": worker,
            "emitted_per_s": tps,
            "alerts": alerts,
        }


async def generate(p, job):
    if job.cancel:
        async with p.s.post(
            sc.CHAT, json=sc.body(p.text[job.index], 512), headers={"Cache-Control": "no-store"}
        ) as response:
            ap.check(response.status == 200, "failed to start cancellable request")
            async for line in response.content:
                if line.startswith(b"data:") and b'"content":' in line:
                    return {"cancelled": True}
            raise ValueError("cancellable stream did not start")
    row = await matrix.request(p.s, p.text[job.index], job.limit)
    ap.check(
        row["n"] == job.length
        and 0 < row["m"] <= job.limit
        and (row["reason"] == "stop" or row["m"] == job.limit),
        "incomplete request",
    )
    return {
        "cancelled": False,
        "n": row["n"],
        "m": row["m"],
        "e2e_ms": row["e2e_ms"],
        "ttft_ms": row["ttft_ms"],
    }


async def wave(p, concurrency, index, gpu):
    before = await p.metrics()
    begin = time.monotonic()
    requests = iter(plan(concurrency, index))
    results = []

    async def client():
        for job in requests:
            results.append(await generate(p, job))

    await asyncio.gather(*(client() for _ in range(concurrency)))
    seconds = time.monotonic() - begin
    async with p.s.post(
        sc.CHAT, json={"model": matrix.MODEL, "messages": [], "max_tokens": -1}
    ) as resp:
        ap.check(resp.status == 400 and "error" in await resp.json(), "invalid payload accepted")
    await p.status("/livez", 200)
    await p.status("/readyz", 200)
    after = await sc.wait_for(p.metrics, sc.idle)
    for key in ("blocked_kv_requests", "blocked_vision_requests"):
        ap.check(ap.get(after, key) == 0, f"{key} did not clear")
    ap.check(ap.get(after, "kv_headroom_tokens") == ap.get(after, "kv_capacity_tokens"), "KV leak")
    delta = {s: sc.outcome(after, s) - sc.outcome(before, s) for s in ap.OUTCOMES}
    delta.update({k: ap.get(after, k) - ap.get(before, k) for k in COUNTERS})
    stats = audit_wave(results, delta)
    memory = await asyncio.to_thread(resources, p.proc.pid, gpu)
    return dict(
        stats,
        **memory,
        wave=index,
        seconds=seconds,
        successful_tps=stats["tokens"] / seconds,
        emitted=delta["emitted_tokens_total"],
        max_ttft_ms=max(r.get("ttft_ms", 0) for r in results),
        max_e2e_ms=max(r.get("e2e_ms", 0) for r in results),
    )


async def run(a):
    from tokenizers import Tokenizer

    plan(a.concurrency, 0)
    ap.check(
        a.seconds > 0 and (not a.prometheus or a.seconds >= 45), "allow 45s for rule evaluation"
    )
    tok = Tokenizer.from_file(str(a.tokenizer or a.model / "tokenizer-compat/tokenizer.json"))
    texts = [matrix.prompt(tok, LENGTHS[i % len(LENGTHS)], i + 4000) for i in range(128)]
    os.environ.pop("RETURN_SGL_DRAFT", None)
    points = []
    extra = slo_args(a.slo_ms)
    async with sc.launch(a, "soak", extra, texts) as p:
        with (p.dest / "waves.jsonl").open("x") as log:
            async with observe(p, a.prometheus, bool(extra)) as url:
                start = time.monotonic()
                while time.monotonic() - start < a.seconds:
                    item = await wave(p, a.concurrency, len(points), a.gpu)
                    points.append(item)
                    print(json.dumps(item), file=log, flush=True)
                    if len(points) % 10 == 1:
                        print(json.dumps(item), flush=True)
                report = dict(
                    seconds=time.monotonic() - start,
                    waves=len(points),
                    concurrency=a.concurrency,
                    invalid=len(points),
                    resources=drift(points),
                    recovered=True,
                    **{
                        k: sum(r[k] for r in points)
                        for k in ("success", "tokens", "cancelled", "emitted")
                    },
                )
                if extra:
                    report["slo"] = audit_slo(
                        await p.metrics(), report["success"], report["tokens"]
                    )
                if url:
                    report["prometheus"] = await observed(
                        url, await p.metrics(), bool(extra), ops=a.separate_admin
                    )
                await matrix.snapshot(p.admin, p.dest / "after.prom")
        p.proc.terminate()
        await p.exit()
        report["exit"] = p.proc.returncode
        (p.dest / "result.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    cli = sc.arguments()
    cli.description = __doc__
    cli.add_argument(
        "--separate-admin",
        action="store_true",
        help="Scrape a dedicated loopback management listener",
    )
    cli.add_argument(
        "--slo-ms",
        type=int,
        nargs=4,
        metavar=("TTFT", "TPOT", "GAP", "DURATION"),
        help="Enable joint service objectives in milliseconds. A zero disables one threshold.",
    )
    cli.add_argument("--seconds", type=int, default=1800)
    cli.add_argument("--concurrency", type=int, default=64)
    cli.add_argument("--prometheus", type=Path, help="Optional path to Prometheus server binary")
    asyncio.run(run(cli.parse_args()))
