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
    samples = ap.parse(text)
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


async def inspect(a):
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
        labels = verify(a, await read(admin, "/metrics"))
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
