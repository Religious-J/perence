"""Validate a single running H20 replica on loopback. GET only unless --generate is set."""

import argparse
import asyncio
import json
import math
import re

from aiohttp import ClientError, ClientSession, ClientTimeout, TraceConfig

import audit_prom as ap
import matrix


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--admin-port", type=int, default=9901)
    parser.add_argument("--weights", required=True, choices=["official_fp8", "row_fp8"])
    parser.add_argument("--kv", required=True, choices=["bf16", "fp8"])
    parser.add_argument("--draft", required=True, choices=["auto", *map(str, range(8))])
    parser.add_argument("--loader", required=True, choices=["image", "direct"])
    parser.add_argument("--scheduler", required=True, choices=["h20", "legacy"])
    parser.add_argument(
        "--expect",
        action="append",
        default=[],
        metavar="GAUGE=VALUE",
        help="Expected number in /metrics, without perence_ prefix. Repeat for more checks.",
    )
    parser.add_argument("--slo-ms", type=int, nargs=4, metavar=("TTFT", "TPOT", "GAP", "DURATION"))
    parser.add_argument(
        "--generate", action="store_true", help="Also submit one uncached 8-token SSE request"
    )
    parser.add_argument(
        "--verify-recovery",
        action="store_true",
        help="With --generate, verify request counters and resource recovery on an isolated replica",
    )
    parser.add_argument("--timeout", type=float, default=15, help="Total budget in seconds")
    return parser.parse_args(argv)


def limits(pairs):
    expected = {}
    for pair in pairs:
        name, sep, raw = pair.partition("=")
        ap.check(
            sep
            and re.fullmatch("[a-z][a-z0-9_]*", name)
            and not name.startswith("perence_")
            and name not in expected,
            "invalid or repeated gauge",
        )
        n = float(raw)
        ap.check(math.isfinite(n) and n >= 0, "invalid gauge value")
        expected[name] = n
    return expected


def verify(a, text):
    return verify_snapshot(a, ap.parse(text))


def verify_snapshot(a, samples):
    keys = {
        "weights": a.weights,
        "kv": "fp8_e4m3" if a.kv == "fp8" else a.kv,
        "loader": a.loader,
        "scheduler": a.scheduler,
        "draft": a.draft,
    }
    labels = next((dict(labels) for (name, labels) in samples if name == "server_info"), {})
    for k, v in keys.items():
        ap.check(labels.get(k) == v, f"{k}: expected {v}, got {labels.get(k)}")
    for k, v in [("ready", 1), ("worker_live", 1), ("draining", 0), *limits(a.expect).items()]:
        ap.check(ap.get(samples, k) == v, f"{k}: expected {v}, got {ap.get(samples, k)}")
    if a.slo_ms is not None:
        ap.check(all(n >= 0 for n in a.slo_ms), "invalid SLO thresholds")
        ap.check(ap.get(samples, "slo_enabled") == int(any(a.slo_ms)), "wrong SLO status")
        if any(a.slo_ms):
            for name, n in zip(("ttft", "tpot", "gap", "duration"), a.slo_ms, strict=True):
                actual = ap.get(samples, "slo_threshold_seconds", objective=name)
                ap.check(math.isclose(actual, n / 1000, rel_tol=1e-12), f"wrong {name} threshold")
    return labels


async def read(session, path, want=200):
    async with session.get(path, allow_redirects=False) as reply:
        ap.check(reply.status == want, f"GET {path} returned {reply.status}, expected {want}")
        return await reply.text() if want == 200 else None


async def reject_redirect(*_):
    raise ValueError("redirect refused")


def recovery_state(samples):
    """Worker gauges can lag HTTP completion until commit and reap have finished."""
    capacity = ap.get(samples, "kv_capacity_tokens")
    free = ap.get(samples, "kv_free_tokens")
    cached = ap.get(samples, "prefix_slots") > 0
    ap.check(0 <= free <= capacity and capacity > 0, "invalid KV accounting")
    busy = [key for key in ap.ACTIVE if ap.get(samples, key) != 0]
    return not busy and (cached or free == capacity), free == capacity


def counters(samples):
    # Do not include request bodies or response text in mismatch diagnostics.
    success = ap.get(samples, "requests_total", operation="chat", outcome="success")
    return {
        "success": success,
        "other": {
            labels: n
            for (name, labels), n in samples.items()
            if name == "requests_total"
            and dict(labels) != {"operation": "chat", "outcome": "success"}
        },
        "prompt": ap.get(samples, "prompt_tokens_total"),
        "generated": ap.get(samples, "generation_tokens_total"),
        "emitted": ap.get(samples, "emitted_tokens_total"),
    }


async def recovery(admin, before, row, labels):
    loop = asyncio.get_running_loop()
    started = loop.time()
    expected = counters(before)
    expected["success"] += 1
    expected["prompt"] += row["n"]
    expected["generated"] += row["m"]
    expected["emitted"] += row["m"]
    stable = 0
    polls = 0
    while True:
        now = ap.parse(await read(admin, "/metrics"))
        polls += 1
        ap.check(ap.get(now, "server_info", **labels) == 1, "runtime changed during preflight")
        ap.check(
            ap.get(now, "uptime_seconds") >= ap.get(before, "uptime_seconds"), "replica restarted"
        )
        for name in ("ready", "worker_live", "draining", "prefix_slots", "kv_capacity_tokens"):
            ap.check(ap.get(now, name) == ap.get(before, name), f"{name} changed during preflight")
        idle, free = recovery_state(now)
        stable = stable + 1 if idle else 0
        if stable == 2:
            ap.check(
                counters(now) == expected,
                "probe counters disagree with SSE, check port pairing and concurrent traffic",
            )
            return {
                "samples": polls,
                "all_kv_free": free,
                "verification_ms": 1000 * (loop.time() - started),
            }
        # Avoid polling a live replica at high frequency. The global probe budget covers this wait.
        await asyncio.sleep(0.05)


async def inspect(a):
    ap.check(not a.verify_recovery or a.generate, "--verify-recovery requires --generate")
    ap.check(
        0 < a.port <= 65535 and 0 < a.admin_port <= 65535 and a.port != a.admin_port,
        "provide separate inference and admin ports",
    )
    trace = TraceConfig()
    trace.on_request_redirect.append(reject_redirect)
    timeout = ClientTimeout(total=a.timeout)
    async with (
        ClientSession(f"http://127.0.0.1:{a.admin_port}", timeout=timeout) as admin,
        ClientSession(
            f"http://127.0.0.1:{a.port}", timeout=timeout, trace_configs=[trace]
        ) as public,
    ):
        for path in ("/livez", "/readyz"):
            await read(admin, path)
        await read(admin, "/v1/models", 404)
        baseline = ap.parse(await read(admin, "/metrics"))
        labels = verify_snapshot(a, baseline)
        if a.verify_recovery:
            ap.check(recovery_state(baseline)[0], "recovery check needs an idle replica")
            counters(baseline)
            ap.get(baseline, "uptime_seconds")
        await read(public, "/metrics", 404)
        models = json.loads(await read(public, "/v1/models"))
        ap.check([m.get("id") for m in models["data"]] == [matrix.MODEL], "unexpected model list")
        result = {"runtime": labels, "checked": limits(a.expect), "slo_ms": a.slo_ms}
        if a.generate:
            try:
                row = await matrix.request(public, "Count from one to twenty in order.", 8)
                ap.check(row["n"] > 0 and 0 < row["m"] <= 8, "unexpected token count")
            except (
                ClientError,
                RuntimeError,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                OverflowError,
            ):
                # A gateway error or a malformed SSE event can contain request material.
                raise ValueError("generation probe failed") from None
            result["generation"] = {k: row[k] for k in ("m", "ttft_ms", "e2e_ms")}
            if a.verify_recovery:
                result["recovery"] = await recovery(admin, baseline, row, labels)
        return result


async def probe(a):
    ap.check(math.isfinite(a.timeout) and a.timeout > 0, "invalid timeout")
    return await asyncio.wait_for(inspect(a), a.timeout)


def main():
    try:
        print(json.dumps(asyncio.run(probe(arguments()))))
    except asyncio.TimeoutError:
        raise SystemExit("preflight timed out") from None
    except ValueError as exc:
        raise SystemExit(f"preflight failed: {exc}") from None
    except (ClientError, OSError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise SystemExit(f"preflight failed: {type(exc).__name__}") from None


if __name__ == "__main__":
    main()
