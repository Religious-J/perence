"""Open-loop 1024 → 128 SSE bursts on a dedicated H20, launching only our own local server.

Schedule arrivals independently of responses. Never backfill a missed arrival. Report
the client-side concurrency ceiling, 429 and queue expiry separately. Goodput includes
start lag and the final drain, and depends on explicit illustrative latency budgets.
"""

import asyncio
import json
import math
import os
import time
from collections import Counter

import audit_prom as ap
import matrix
import service_checks as sc
from audit_prom import check

STATUS = ("success", "overloaded", "queue_timeout", "client_drop")
MEASURES = ("ttft_ms", "tpot_ms", "gap_ms", "e2e_ms")


def offsets(count, rate, burst, limit):
    check(
        1 <= count <= 10000 and math.isfinite(rate) and 0.01 <= rate <= 10000,
        "invalid offer count or requests/s",
    )
    check(1 <= burst <= 64 and 1 <= limit <= 64, "client concurrency and burst must be 1..64")
    return [(i // burst) * burst / rate for i in range(count)]


def pressure(exc):
    if len(exc.args) != 1 or not isinstance(exc.args[0], tuple) or len(exc.args[0]) != 2:
        return None
    code, body = exc.args[0]
    try:
        message = json.loads(body)["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return None
    if code == 429 and message == "inference capacity exhausted":
        return "overloaded"
    if code == 503 and message == "request queue deadline exceeded":
        return "queue_timeout"
    return None


async def drive(send, count, rate, burst, limit):
    schedule = offsets(count, rate, burst, limit)
    active = set()
    rows = []
    peak = 0

    async def issued(i, deadline):
        start = time.perf_counter()
        row = {"index": i, "lag_ms": 1000 * max(0.0, start - deadline)}
        try:
            response = await send(i)
        except RuntimeError as exc:
            status = pressure(exc)
            if status is None:
                raise
            row.update(status=status, rejection_ms=1000 * (time.perf_counter() - start))
        else:
            row.update(status="success")
            for k in ("n", "m", "reason", *MEASURES, "prompt", "output_sha"):
                if k in response:
                    row[k] = response[k]
        return row

    async def collect(timeout):
        if active:
            done, _ = await asyncio.wait(
                active, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                rows.append(task.result())
                active.remove(task)
        elif timeout > 0:
            await asyncio.sleep(timeout)

    start = time.perf_counter()
    try:
        for i, offset in enumerate(schedule):
            deadline = start + offset
            if i % burst == 0:
                while (remaining := deadline - time.perf_counter()) > 0:
                    await collect(remaining)
                if active:
                    await collect(0)
            if len(active) < limit:
                active.add(asyncio.create_task(issued(i, deadline)))
                peak = max(peak, len(active))
            else:
                rows.append(
                    {
                        "index": i,
                        "status": "client_drop",
                        "lag_ms": 1000 * max(0.0, time.perf_counter() - deadline),
                    }
                )
        while active:
            await collect(None)
    finally:
        for task in active:
            task.cancel()
        if active:
            await asyncio.gather(*active, return_exceptions=True)
    end = start + count / rate
    if end > time.perf_counter():
        await asyncio.sleep(max(0, end - time.perf_counter()))
    return (
        sorted(rows, key=lambda r: r["index"]),
        max(count / rate, time.perf_counter() - start),
        peak,
    )


def summary(rows, count, elapsed, slo_ttft, slo_tpot):
    check(
        count > 0 and sorted(r["index"] for r in rows) == list(range(count)), "incomplete arrivals"
    )
    check(
        all(math.isfinite(v) and v > 0 for v in (elapsed, slo_ttft, slo_tpot)),
        "invalid SLO or duration",
    )
    hist = Counter(r["status"] for r in rows)
    check(set(hist) <= set(STATUS), "unexpected request status")
    ok = [r for r in rows if r["status"] == "success"]
    for row in ok:
        sc.complete(row, 128)
    met = sum(r["lag_ms"] + r["ttft_ms"] <= slo_ttft and r["tpot_ms"] <= slo_tpot for r in ok)
    report = {k: hist[k] for k in STATUS}
    report.update(
        offered=count,
        launched=count - hist["client_drop"],
        seconds=elapsed,
        success_fraction=len(ok) / count,
        output_tps=len(ok) * 128 / elapsed,
        met=met,
        goodput_rps=met / elapsed,
        slo_fraction=met / count,
    )
    series = {key: [r[key] for r in ok] for key in MEASURES}
    series["lag_ms"] = [r["lag_ms"] for r in rows]
    series["arrival_ttft_ms"] = [r["lag_ms"] + r["ttft_ms"] for r in ok]
    series["rejection_ms"] = [r["rejection_ms"] for r in rows if "rejection_ms" in r]
    for name, values in series.items():
        check(all(math.isfinite(v) and v >= 0 for v in values), "invalid timing")
        values.sort()
        for q in (50, 95, 99):
            report[f"{name}_p{q}"] = (
                values[math.ceil(q * len(values) / 100) - 1] if values else None
            )
    return report


def reconcile(stats, before, after):
    for name in ap.OUTCOMES:
        delta = sc.outcome(after, name) - sc.outcome(before, name)
        check(delta == stats.get(name, 0), f"{name}: got {delta} from server")
    for key, n in (
        ("generation_tokens_total", 128),
        ("prompt_tokens_total", 1024),
        ("cached_tokens_total", 0),
    ):
        check(ap.get(after, key) - ap.get(before, key) == stats["success"] * n, f"{key} mismatch")


def warm_count(capacity, slots, max_in_flight, client_limit):
    # Keep the warmup below the KV admission barrier. A 1024+128
    # request also reserves full pages and space for verification.
    check(capacity >= 1152, "not enough KV capacity for one request")
    return min(8, slots, max_in_flight, client_limit, max(1, capacity // 2048))


def completed(path, rates, count):
    # Mark the run complete only after all rates finish and the server exits cleanly.
    with (path / "result.json").open("x") as stream:
        json.dump({"exit": 0, "rates": rates, "count": count}, stream, allow_nan=False)


async def run(a):
    from tokenizers import Tokenizer

    rates = [float(s) for s in a.rates.split(",")]
    check(len(set(rates)) == len(rates), "duplicate rate")
    for rate in rates:
        offsets(a.count, rate, a.burst, a.client_limit)
    check(
        all(math.isfinite(v) and v > 0 for v in (a.slo_ttft_ms, a.slo_tpot_ms)), "invalid budgets"
    )
    check(
        1 <= a.slots <= 64 and 1 <= a.max_in_flight <= 65536 and 1 <= a.queue_ms <= 30000,
        "invalid server limits",
    )
    os.environ.pop("RETURN_SGL_DRAFT", None)
    a.separate_admin = True
    tok = Tokenizer.from_file(str(a.tokenizer or a.model / "tokenizer-compat/tokenizer.json"))
    texts = [matrix.prompt(tok, 1024, i) for i in range(a.count + 8)]
    warm = warm_count(a.capacity, a.slots, a.max_in_flight, a.client_limit)
    extra = [
        "--slots",
        str(a.slots),
        "--capacity",
        str(a.capacity),
        "--max-in-flight",
        str(a.max_in_flight),
        "--queue-timeout-ms",
        str(a.queue_ms),
    ]
    if a.legacy_scheduler:
        extra.append("--legacy-scheduler")
    reports = []
    async with sc.launch(a, "arrival", extra, texts) as p:

        async def send(i):
            return await matrix.request(p.s, texts[i], 128)

        for row in await asyncio.gather(*(send(-i - 1) for i in range(warm))):
            sc.complete(row, 128)
        for index, rate in enumerate(rates):
            folder = p.dest / str(index)
            folder.mkdir()
            before = await sc.wait_for(p.metrics, sc.idle)
            rows, seconds, peak = await drive(send, a.count, rate, a.burst, a.client_limit)
            (folder / "rows.json").write_text(json.dumps(rows, allow_nan=False))
            result = summary(rows, a.count, seconds, a.slo_ttft_ms, a.slo_tpot_ms)
            result.update(
                rate=rate,
                peak_clients=peak,
                burst=a.burst,
                client_limit=a.client_limit,
                slo_ttft_ms=a.slo_ttft_ms,
                slo_tpot_ms=a.slo_tpot_ms,
            )
            after = await sc.wait_for(p.metrics, sc.idle)
            reconcile(result, before, after)
            reports.append(result)
            (p.dest / "summary.json").write_text(json.dumps(reports, indent=2, allow_nan=False))
            print(json.dumps(result), flush=True)
        p.proc.terminate()
        await p.exit()
        completed(p.dest, rates, a.count)


if __name__ == "__main__":
    cli = sc.arguments()
    cli.description = __doc__
    cli.add_argument("--rates", default="4,8,12,16")
    cli.add_argument("--count", type=int, default=192)
    cli.add_argument("--burst", type=int, default=8)
    cli.add_argument("--client-limit", type=int, default=64)
    cli.add_argument("--slots", type=int, default=64)
    cli.add_argument("--max-in-flight", type=int, default=64)
    cli.add_argument("--queue-ms", type=int, default=5000)
    cli.add_argument("--capacity", type=int, default=1 << 20)
    cli.add_argument("--legacy-scheduler", action="store_true")
    cli.add_argument("--slo-ttft-ms", type=float, default=2000)
    cli.add_argument("--slo-tpot-ms", type=float, default=50)
    asyncio.run(run(cli.parse_args()))
