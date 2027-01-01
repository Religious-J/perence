"""Independent H20 integration probes. Starts and signals its own loopback-only server."""

import argparse
import asyncio
import hashlib
import json
import os
import signal
import socket
import time
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import preflight

import matrix
from audit_prom import check, get, parse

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
CHAT = "/v1/chat/completions"


def command(a, port, extra, admin=None):
    args = SimpleNamespace(**vars(a))
    args.timings = False
    args.extra = list(extra)
    if admin is not None:
        check(admin != port and 0 < admin < 65536, "invalid admin port")
        args.extra.extend(["--admin-listen", f"127.0.0.1:{admin}"])
    return matrix.command(args, port)


def idle(samples):
    return (
        get(samples, "ready") == get(samples, "worker_live") == 1
        and get(samples, "kv_capacity_tokens") == get(samples, "kv_free_tokens")
        and all(get(samples, key) == 0 for key in ACTIVE)
    )


async def wait_for(poll, accept, seconds=10):
    async def until():
        while True:
            item = await poll()
            if accept(item):
                return item
            await asyncio.sleep(0.01)

    return await asyncio.wait_for(until(), seconds)


def complete(row, limit):
    check(
        row["n"] == 1024 and row["m"] == limit and row["reason"] == "length",
        "incomplete generation",
    )


def body(text, limit=128):
    return {
        "model": matrix.MODEL,
        "messages": [{"role": "user", "content": text}],
        "temperature": 0,
        "max_tokens": limit,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }


class Probe:
    def __init__(self, session, proc, port, dest, prompts, probes, probe_port):
        self.admin, self.admin_port = probes, probe_port
        self.s, self.proc, self.port, self.dest, self.text = session, proc, port, dest, prompts

    async def metrics(self):
        async with self.admin.get("/metrics") as resp:
            check(resp.status == 200, "missing metrics")
            return parse(await resp.text())

    async def status(self, path, want):
        async with self.admin.get(path) as resp:
            check(resp.status == want, f"{path} returned {resp.status} expected {want}")
            await resp.read()

    async def post(self, i, code):
        async with self.s.post(
            CHAT, json=body(self.text[i]), headers={"Cache-Control": "no-store"}
        ) as resp:
            check(resp.status == code, f"chat returned {resp.status} expected {code}")
            check("error" in await resp.json(), "missing error envelope")
            if code == 429:
                check(resp.headers.get("Retry-After") == "1", "missing backoff")
            return resp.status

    async def exit(self, expected=0, seconds=15):
        result = await asyncio.wait_for(self.proc.wait(), seconds)
        check(result == expected, f"process returned {result}, expected {expected}")


@asynccontextmanager
async def launch(a, scenario, extra, texts):
    dest = a.output / scenario
    dest.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        admin = None
        if scenario in {"admin", "rollout"} or getattr(a, "separate_admin", False):
            with socket.socket() as control:
                control.bind(("127.0.0.1", 0))
                admin = control.getsockname()[1]
    cmd = command(a, port, extra, admin)
    metadata = {
        "binary": hashlib.sha256(a.binary.read_bytes()).hexdigest(),
        "depth": a.depth,
        "kv": a.kv,
        "row": bool(a.image),
        "scenario": scenario,
        "separate_admin": admin is not None,
        "extra": extra,
    }
    (dest / "config.json").write_text(json.dumps(metadata, indent=2))
    print("starting", scenario, flush=True)
    async with (
        matrix.server_process(cmd, dest / "server.log", a.gpu) as proc,
        aiohttp.ClientSession(
            f"http://127.0.0.1:{port}", trust_env=False, timeout=aiohttp.ClientTimeout(total=60)
        ) as session,
        (
            aiohttp.ClientSession(
                f"http://127.0.0.1:{admin}", trust_env=False, timeout=aiohttp.ClientTimeout(total=5)
            )
            if admin
            else nullcontext(session)
        ) as probes,
    ):
        p = Probe(session, proc, port, dest, texts, probes, admin or port)
        await matrix.prepare(session, proc)
        await wait_for(p.metrics, idle)
        yield p


def outcome(samples, name):
    return get(samples, "requests_total", operation="chat", outcome=name)


async def overload(p):
    initial = await p.metrics()
    work = asyncio.create_task(matrix.request(p.s, p.text[0], 512))
    await wait_for(p.metrics, lambda x: get(x, "running_requests") == 1)
    queued = [asyncio.create_task(p.post(i, 503)) for i in (1, 2)]
    full = await wait_for(p.metrics, lambda x: get(x, "requests_in_flight") == 3, 2)
    await p.post(3, 429)
    await p.status("/readyz", 200)
    await asyncio.gather(*queued)
    complete(await work, 512)
    await wait_for(p.metrics, idle)
    complete(await matrix.request(p.s, p.text[4], 32), 32)
    end = await wait_for(p.metrics, idle)
    expected = {"queue_timeout": 2, "overloaded": 1, "success": 2}
    for key, n in expected.items():
        check(outcome(end, key) - outcome(initial, key) == n, key)
    return dict(expected, observed_in_flight=get(full, "requests_in_flight"), kv_recovered=True)


async def drain(p):
    first = asyncio.create_task(matrix.request(p.s, p.text[0], 512))
    await wait_for(p.metrics, lambda x: get(x, "decoding_requests") == 1)
    second = asyncio.create_task(matrix.request(p.s, p.text[1], 128))
    await wait_for(p.metrics, lambda x: get(x, "waiting_requests") == 1, 2)
    start = time.perf_counter()
    p.proc.send_signal(signal.SIGTERM)
    snapshot = await wait_for(p.metrics, lambda x: get(x, "draining") == 1, 2)
    check(get(snapshot, "ready") == 0, "drain ready")
    await p.status("/readyz", 503)
    await p.status("/livez", 200)
    await p.post(3, 503)
    finished = await asyncio.gather(first, second)
    for row, limit in zip(finished, [512, 128]):
        complete(row, limit)
    await p.exit()
    return {
        "tokens": [r["m"] for r in finished],
        "elapsed_ms": 1000 * (time.perf_counter() - start),
        "exit": 0,
    }


async def cancellations(p):
    initial = await p.metrics()
    t = time.perf_counter()

    async def disconnect(i):
        async with p.s.post(
            CHAT, json=body(p.text[i], 512), headers={"Cache-Control": "no-store"}
        ) as resp:
            check(resp.status == 200, f"SSE status {resp.status}")
            async for line in resp.content:
                if line.startswith(b"data:") and b'"content":' in line:
                    return
            raise ValueError("no content")

    for group in range(4):
        await asyncio.gather(*(disconnect(i) for i in range(group * 4, group * 4 + 4)))
        await wait_for(p.metrics, idle)
    complete(await matrix.request(p.s, p.text[20], 64), 64)
    end = await wait_for(p.metrics, idle)
    n = outcome(end, "cancelled") - outcome(initial, "cancelled")
    check(n == 16, "dropped streams not reclaimed")
    check(outcome(end, "error") == outcome(initial, "error"), "unexpected generation failures")
    return {"cancelled": n, "kv_recovered": True, "seconds": time.perf_counter() - t}


async def watchdog(p):
    work = asyncio.create_task(matrix.request(p.s, p.text[0], 256))
    samples = await wait_for(p.metrics, lambda x: get(x, "worker_live") == 0, 2)
    check(get(samples, "ready") == 0, "stalled worker still ready")
    complete(await work, 256)
    await wait_for(p.metrics, idle)
    await p.status("/readyz", 200)
    await p.status("/livez", 200)
    return {"recovered": True, "observed_busy_ms": get(samples, "worker_busy_seconds") * 1000}


async def interrupt(p):
    async with p.s.ws_connect("/v1/realtime") as ws:
        event = await ws.receive_json()
        check(event["type"] == "session.created", "missing session")
        p.proc.send_signal(signal.SIGINT)
        await p.exit()
    return {"idle_ws": True, "exit": 0}


def realtime_recovered(samples):
    expected = {
        "max_websockets": 1,
        "websocket_connections": 0,
        "websocket_rejections_total": 1,
        "websocket_session_limits_total": 1,
        "websocket_idle_timeouts_total": 1,
        "websocket_write_timeouts_total": 0,
    }
    return all(get(samples, key) == value for key, value in expected.items())


async def sockets(p):
    path = "/v1/realtime"
    async with p.s.ws_connect(path) as ws:
        check((await ws.receive_json())["type"] == "session.created", "missing WS greeting")
        online = await p.metrics()
        check(
            get(online, "websocket_connections") == 1 and idle(online), "WS took a generation lease"
        )
        try:
            async with p.s.ws_connect(path):
                raise ValueError("second socket was not rejected")
        except aiohttp.WSServerHandshakeError as exc:
            check(
                exc.status == 429 and exc.headers.get("Retry-After") == "1",
                "unexpected WS rejection",
            )
        event = {"type": "input_buffer.append", "delta": "a" * 600}
        await ws.send_json(event)
        check((await ws.receive_json())["type"] == "input_buffer.ack", "first append failed")
        await ws.send_json(event)
        check((await ws.receive_json())["error"]["code"] == "session_limit", "missing WS limit")
        check((await ws.receive(timeout=3)).type == aiohttp.WSMsgType.CLOSE, "expected limit close")
    await wait_for(p.metrics, lambda m: get(m, "websocket_connections") == 0)
    async with p.s.ws_connect(path) as ws:
        check((await ws.receive_json())["type"] == "session.created", "failed replacement")
        check((await ws.receive(timeout=3)).type == aiohttp.WSMsgType.CLOSE, "expected idle close")
    await wait_for(p.metrics, realtime_recovered)
    complete(await matrix.request(p.s, p.text[0], 32), 32)
    await wait_for(p.metrics, idle)
    return {"overload": 429, "session_limit": 1, "idle_timeout": 1, "recovered": True}


async def timeout_drain(p):
    _, writer = await asyncio.open_connection("127.0.0.1", p.port)
    try:
        writer.write(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 9876\r\n\r\n{"
        )
        await writer.drain()
        await wait_for(p.metrics, lambda x: get(x, "requests_in_flight") == 1)
        t = time.perf_counter()
        p.proc.terminate()
        await p.exit(1, 8)
        seconds = time.perf_counter() - t
    finally:
        writer.close()
        await writer.wait_closed()
    check("drain deadline exceeded" in (p.dest / "server.log").read_text(), "missing drain error")
    return {"exit": 1, "seconds": seconds}


def visual(count):
    """Generate a small solid-color PNG locally so the probe needs no CDN or user data."""
    import base64
    import struct
    import zlib

    check(count in (1, 2), "unsupported number of probe images")

    def chunk(key, data):
        return struct.pack(">I", len(data)) + key + data + struct.pack(">I", zlib.crc32(key + data))

    raw = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0))
    raw += chunk(b"IDAT", zlib.compress((b"\0" + bytes([34, 119, 211]) * 64) * 64)) + chunk(
        b"IEND", b""
    )
    item = {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + base64.b64encode(raw).decode("ascii")},
    }
    return {
        "model": matrix.MODEL,
        "temperature": 0,
        "max_tokens": 8,
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": [item] * count
                + [{"type": "text", "text": "What is the dominant color?"}],
            }
        ],
        "chat_template_kwargs": {"enable_thinking": False},
    }


async def inputs(p):
    before = await p.metrics()
    check(
        get(before, "max_preparing") == 1
        and get(before, "max_request_bytes") == 8192
        and get(before, "max_source_pixels") == 8191,
        "mismatched input limits",
    )
    async with p.s.post(CHAT, data=b"x" * 8193) as resp:
        check(resp.status == 413 and "error" in await resp.json(), "missing HTTP body rejection")
    async with p.s.post(CHAT, json=visual(2)) as resp:
        check(
            resp.status == 400 and "pixel" in await resp.text(), "missing decoded pixel rejection"
        )

    async def one():
        async with p.s.post(CHAT, json=visual(1)) as resp:
            check(resp.status == 200, "valid image rejected")
            usage = (await resp.json())["usage"]
            check(
                usage["prompt_tokens"] >= 64 and usage["completion_tokens"] > 0,
                "incomplete image output",
            )

    await asyncio.gather(*(one() for _ in range(4)))
    after = await wait_for(p.metrics, idle)
    for key, n in {
        "prepared_images_total": 4,
        "prepared_image_tokens_total": 256,
        "encoded_images_total": 4,
        "vision_encode_seconds_count": 4,
        "prompt_preparation_seconds_count": 5,
        "preparation_wait_seconds_count": 5,
    }.items():
        check(get(after, key) - get(before, key) == n, key)
    for key, n in {"invalid": 2, "success": 4}.items():
        check(outcome(after, key) - outcome(before, key) == n, key)
    return {
        "encoded_images": 4,
        "invalid": 2,
        "kv_recovered": True,
        "vision_seconds": get(after, "vision_encode_seconds_sum")
        - get(before, "vision_encode_seconds_sum"),
    }


def frames_recovered(samples):
    return (
        get(samples, "image_buffer_limit_bytes") == 12288
        and get(samples, "image_buffer_reserved_bytes") == 0
        and get(samples, "image_buffer_rejections_total") == 2
    )


async def frames(p):
    # A text generation holds the only GPU slot. In the meantime one
    # prepared 64x64 RGB image consumes the whole decoded frame budget.
    async def visual_request(n, status):
        async with p.s.post(CHAT, json=visual(n)) as resp:
            check(resp.status == status, "unexpected frame status")
            obj = await resp.json()
            if status == 200:
                check(obj["usage"]["completion_tokens"] > 0, "empty frame output")
            else:
                check("error" in obj, "missing frame rejection")

    await visual_request(2, 400)
    running = asyncio.create_task(matrix.request(p.s, p.text[0], 512))
    await wait_for(p.metrics, lambda x: get(x, "running_requests") == 1)
    queued = asyncio.create_task(visual_request(1, 200))
    await wait_for(p.metrics, lambda x: get(x, "image_buffer_reserved_bytes") == 12288)
    await visual_request(1, 429)
    complete(await running, 512)
    await queued
    await wait_for(p.metrics, lambda x: idle(x) and frames_recovered(x))
    await visual_request(1, 200)
    after = await wait_for(p.metrics, lambda x: idle(x) and frames_recovered(x))
    for key, n in {"success": 3, "invalid": 1, "overloaded": 1}.items():
        check(outcome(after, key) == n, key)
    check(get(after, "encoded_images_total") == 2, "duplicate or lost frame")
    return {"queued_bytes": 12288, "rejected": 2, "encoded": 2, "buffer_recovered": True}


def transport_recovered(samples):
    expected = {
        "max_http_connections": 2,
        "http_connections": 1,
        "http_rejections_total": 1,
        "http_header_timeouts_total": 1,
        "http_write_timeouts_total": 0,
        "requests_in_flight": 0,
    }
    return all(get(samples, key) == value for key, value in expected.items())


async def transport(p):
    # The scraper keeps one connection. A partial header holds the other.
    await wait_for(p.metrics, lambda x: get(x, "http_connections") == 1)
    _, partial = await asyncio.open_connection("127.0.0.1", p.port)
    try:
        partial.write(b"GET /health HTTP/1.1\r\nHost: local\r\n")
        await partial.drain()
        await wait_for(p.metrics, lambda x: get(x, "http_connections") == 2)
        r, excess = await asyncio.open_connection("127.0.0.1", p.port)
        try:
            check(not await asyncio.wait_for(r.read(1), 1), "unexpected overflow response")
        finally:
            excess.close()
            await excess.wait_closed()
        await wait_for(p.metrics, transport_recovered, 5)
    finally:
        partial.close()
        await partial.wait_closed()
    complete(await matrix.request(p.s, p.text[0], 64), 64)
    check(transport_recovered(await wait_for(p.metrics, idle)), "HTTP leases leaked")
    return {"closed_before_parse": 1, "header_timeout": 1, "recovered": True}


def upload_recovered(samples):
    return (
        get(samples, "http_body_reserved_bytes") == 0
        and get(samples, "http_body_limit_bytes") == 8192
        and get(samples, "http_body_rejections_total") == 1
    )


async def uploads(p):
    # A trickling chunked body reserves the per-request maximum, without
    # consuming CPU or inference capacity. Disconnect and immediately retry.
    _, writer = await asyncio.open_connection("127.0.0.1", p.port)
    try:
        writer.write(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            b"Transfer-Encoding: chunked\r\n\r\n1\r\n{\r\n"
        )
        await writer.drain()
        sample = await wait_for(p.metrics, lambda x: get(x, "http_body_reserved_bytes") == 8192)
        check(
            get(sample, "preparing_requests") == 0 and get(sample, "running_requests") == 0,
            "an incomplete body consumed worker resources",
        )
        await p.post(0, 429)
    finally:
        writer.close()
        await writer.wait_closed()
    await wait_for(p.metrics, upload_recovered)
    complete(await matrix.request(p.s, p.text[1], 64), 64)
    check(upload_recovered(await wait_for(p.metrics, idle)), "HTTP upload reservation leaked")
    return {"chunked_bytes": 8192, "overload": 429, "recovered": True}


def admin_saturated(samples):
    expected = {
        "ready": 1,
        "worker_live": 1,
        "http_connections": 1,
        "max_http_connections": 1,
        "http_rejections_total": 1,
        "admin_connections": 1,
        "max_admin_connections": 16,
        "admin_rejections_total": 0,
    }
    return all(get(samples, k) == v for k, v in expected.items())


async def admin(p):
    # The warm model-list connection fills the single public HTTP slot.
    async with p.s.get("/metrics") as resp:
        check(resp.status == 404, "metrics reachable through the inference listener")
        await resp.read()
    r, extra = await asyncio.open_connection("127.0.0.1", p.port)
    try:
        check(not await asyncio.wait_for(r.read(1), 1), "inference overflow response")
    finally:
        extra.close()
        await extra.wait_closed()
    await wait_for(p.metrics, admin_saturated)
    for path in ["/livez", "/readyz"]:
        await p.status(path, 200)
    for path in ["/v1/chat/completions", "/v1/models", "/v1/ws", "/v1/prewarm"]:
        await p.status(path, 404)
    complete(await matrix.request(p.s, p.text[0], 64), 64)
    check(admin_saturated(await wait_for(p.metrics, idle)), "probe affected public budget")
    return {"http_rejections": 1, "separate_metrics": True, "probes_ready": True, "success": 1}


def token_limits_checked(samples):
    expected = {
        "max_seq_len": 1151,
        "max_output_tokens": 129,
        "context_limit_rejections_total": 1,
        "output_limit_rejections_total": 2,
    }
    return all(get(samples, key) == expected_value for key, expected_value in expected.items())


async def tokens(p):
    # There is no KV write for the last sampled token. 1024+128-1 fits.
    for request, key in [
        (body(p.text[0], 129), "context"),
        (body(p.text[1], 130), "max_tokens"),
        (dict(body(p.text[2], 2), max_completion_tokens=130), "max_tokens"),
    ]:
        async with p.s.post(CHAT, json=request) as resp:
            check(resp.status == 400 and key in await resp.text(), "token budget not enforced")
    state = await wait_for(p.metrics, idle)
    check(token_limits_checked(state) and outcome(state, "invalid") == 3, "token rejections")
    check(get(state, "prefill_tokens_total") == 0, "invalid requests reached prefill")
    complete(await matrix.request(p.s, p.text[3], 128), 128)
    state = await wait_for(p.metrics, idle)
    check(token_limits_checked(state) and outcome(state, "success") == 1, "token budget recovery")
    return {"context_rejections": 1, "output_rejections": 2, "generated": 128, "kv_recovered": True}


def check_expiry(text):
    frames = [line[5:].strip() for line in text.splitlines() if line.startswith("data:")]
    check(
        len(frames) >= 2 and frames[-1] == "[DONE]" and frames.count("[DONE]") == 1,
        "bad stream ending",
    )
    events = list(map(json.loads, frames[:-1]))
    check(
        events[-1].get("error", {}).get("message") == "inference deadline exceeded",
        "missing inference timeout",
    )
    check(
        all("error" not in e and not e.get("usage") for e in events[:-1]),
        "duplicate error or successful usage",
    )


async def deadline(p):
    expected = "inference deadline exceeded"
    initial = await p.metrics()
    check(get(initial, "inference_timeout_seconds") == 0.35, "wrong inference budget")
    # The initial graph build can take longer than the budget. The failed
    # request must leave the slot and KV available to its successor.
    params = body(p.text[0], 1024)
    async with p.s.post(
        CHAT, json={k: v for k, v in params.items() if k not in ("stream", "stream_options")}
    ) as response:
        check(
            response.status == 504 and (await response.json())["error"]["message"] == expected,
            "unexpected HTTP deadline",
        )
    await wait_for(p.metrics, idle)
    async with p.s.post(CHAT, json=params) as response:
        check(response.status == 200, "SSE not started")
        check_expiry(await response.text())
    await wait_for(p.metrics, idle)
    async with p.s.ws_connect("/v1/realtime") as ws:
        check((await ws.receive_json())["type"] == "session.created", "missing WS greeting")
        await ws.send_json({"type": "conversation.item.create", "item": params["messages"][0]})
        check((await ws.receive_json())["type"] == "conversation.item.created", "missing message")
        await ws.send_json(
            {
                "type": "response.create",
                "response": {
                    "temperature": 0,
                    "max_tokens": 1024,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            }
        )
        check((await ws.receive_json())["type"] == "response.created", "WS did not start")

        async def wait_deadline():
            while True:
                ev = await ws.receive_json()
                check(ev["type"] != "response.done", "unexpected WS success")
                if ev["type"] == "error":
                    check(ev["error"]["message"] == expected, "unexpected WS failure")
                    return

        await asyncio.wait_for(wait_deadline(), 10)
        await ws.send_json({"type": "session.update", "session": {"temperature": 0}})
        check((await ws.receive_json())["type"] == "session.updated", "WS session lost")
    await wait_for(p.metrics, idle)
    complete(await matrix.request(p.s, p.text[1], 8), 8)
    after = await wait_for(p.metrics, idle)
    check(
        outcome(after, "inference_timeout") - outcome(initial, "inference_timeout") == 2,
        "timeout count",
    )
    check(
        get(after, "requests_total", operation="realtime", outcome="inference_timeout") == 1,
        "WS timeout count",
    )
    check(
        outcome(after, "success") - outcome(initial, "success") == 1
        and outcome(after, "queue_timeout") == 0,
        "recovery",
    )
    return {"status": 504, "sse": "error+DONE", "ws": "error+reused", "recovered": True}


def check_kv_progress(result):
    check(result["success"] == 23 and result["cancelled"] == 1, "KV pressure recovery failed")
    check(result["pauses"] > 0, "KV reservation was not protected")
    check(result["passed"] < 21, "all later requests completed first")


async def kv_pressure(p):
    """An older 4096-token reservation competes with later 1280-token reservations."""
    initial = await p.metrics()
    requests = []
    ends = []

    async def small(i, n):
        sc = await matrix.request(p.s, p.text[i], n)
        complete(sc, n)
        if i >= 3:
            ends.append(time.perf_counter())

    async def big():
        async with p.s.post(
            CHAT, json=body(p.text[2], 3072), headers={"Cache-Control": "no-store"}
        ) as resp:
            check(resp.status == 200, f"full KV request got {resp.status}")
            async for line in resp.content:
                if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                    continue
                event = json.loads(line[5:])
                if any(
                    (choice.get("delta") or {}).get("content")
                    for choice in event.get("choices", [])
                ):
                    return time.perf_counter()
            raise ValueError("no first token for the full KV request")

    try:
        requests.extend(asyncio.create_task(small(i, 384)) for i in (0, 1))
        await wait_for(p.metrics, lambda x: get(x, "running_requests") == 2)
        start = time.perf_counter()
        large = asyncio.create_task(big())
        requests.append(large)
        await wait_for(p.metrics, lambda x: get(x, "blocked_kv_requests") > 0)
        requests.extend(asyncio.create_task(small(i, 128)) for i in range(3, 24))
        await asyncio.gather(*requests)
    finally:
        for task in requests:
            task.cancel()
        await asyncio.gather(*requests, return_exceptions=True)
    final = await wait_for(p.metrics, idle)
    pauses = ("kv_admission_pauses_total", ())
    result = {
        "ttft_ms": 1000 * (large.result() - start),
        "passed": sum(t < large.result() for t in ends),
        "success": outcome(final, "success") - outcome(initial, "success"),
        "cancelled": outcome(final, "cancelled") - outcome(initial, "cancelled"),
        "pauses": final.get(pauses, 0) - initial.get(pauses, 0),
        "seconds": time.perf_counter() - start,
    }
    print("KV pressure", result, flush=True)
    check_kv_progress(result)
    return result


def check_slo(result, tight):
    expected = {"success": 3, "invalid": 1, "empty": 0, "gap": 0, "tpot": 0}
    if tight:
        expected.update(met=0, missed=3, tokens=0, ttft=3, duration=3)
    else:
        expected.update(met=3, missed=0, tokens=161, ttft=0, duration=0)
    check(result == expected, f"unexpected joint latency counters: {result}")


async def slo(p):
    state = await p.metrics()
    check(get(state, "slo_enabled") == 1, "latency objectives disabled")
    tight = p.dest.name == "slo_tight"
    objectives = ("ttft", "tpot", "gap", "duration")
    for key in objectives:
        expected = 0.001 if tight and key in ("ttft", "duration") else 60.0
        check(
            get(state, "slo_threshold_seconds", objective=key) == expected, f"bad threshold {key}"
        )
    # Force a validation failure to verify that it does not count as a miss.
    async with p.s.post(CHAT, json=body(p.text[4], 0)) as response:
        check(response.status == 400, "invalid generation accepted")
        await response.read()
    for i, n in enumerate((1, 32, 128)):
        complete(await matrix.request(p.s, p.text[i], n), n)
    state = await wait_for(p.metrics, idle)
    result = {k: outcome(state, k) for k in ("success", "invalid")}
    result.update(
        {k: get(state, "slo_requests_total", result=k) for k in ("met", "missed", "empty")}
    )
    result.update({k: get(state, "slo_misses_total", objective=k) for k in objectives})
    result["tokens"] = get(state, "slo_output_tokens_total")
    check_slo(result, tight)
    return result


def slo_limits(latency):
    return [
        "--slots",
        "2",
        "--slo-ttft-ms",
        latency,
        "--slo-duration-ms",
        latency,
        "--slo-gap-ms",
        "60000",
        "--slo-tpot-ms",
        "60000",
    ]


# Mirror the deployment example, with ephemeral loopback ports from launch().
ROLLOUT = [
    "--slots",
    "64",
    "--capacity",
    "1048576",
    "--max-seq-len",
    "16384",
    "--max-output-tokens",
    "12288",
    "--max-in-flight",
    "64",
    "--max-preparing",
    "8",
    "--max-http-connections",
    "256",
    "--max-request-bytes",
    "16777216",
    "--max-buffered-bytes",
    "268435456",
    "--max-source-pixels",
    "33554432",
    "--max-image-buffer-bytes",
    "2147483648",
    "--max-websockets",
    "0",
    "--header-timeout-ms",
    "10000",
    "--write-timeout-ms",
    "30000",
    "--queue-timeout-ms",
    "30000",
    "--inference-timeout-ms",
    "120000",
    "--worker-timeout-ms",
    "120000",
    "--drain-timeout-ms",
    "160000",
    "--slo-ttft-ms",
    "2000",
    "--slo-tpot-ms",
    "50",
    "--slo-gap-ms",
    "500",
    "--slo-duration-ms",
    "10000",
]


def rollout_config(meta, port, admin):
    row = meta["row"]
    expectations = [
        "prefix_slots=0",
        "max_slots=64",
        "max_seq_len=16384",
        "max_output_tokens=12288",
        "max_in_flight=64",
        "max_preparing=8",
        "max_http_connections=256",
        "max_request_bytes=16777216",
        "http_body_limit_bytes=268435456",
        "max_source_pixels=33554432",
        "image_buffer_limit_bytes=2147483648",
        "max_websockets=0",
        "queue_timeout_seconds=30",
        "inference_timeout_seconds=120",
        "worker_timeout_seconds=120",
        "drain_timeout_seconds=160",
    ]
    return preflight.arguments(
        [
            "--port",
            str(port),
            "--admin-port",
            str(admin),
            "--weights",
            "row_fp8" if row else "official_fp8",
            "--kv",
            meta["kv"],
            "--loader",
            "image" if row else "direct",
            "--scheduler",
            "h20",
            "--draft",
            str(meta["depth"]),
            "--slo-ms",
            "2000",
            "50",
            "500",
            "10000",
            "--generate",
            *(arg for item in expectations for arg in ("--expect", item)),
        ]
    )


async def rollout(p):
    info = json.loads((p.dest / "config.json").read_text())
    probe = rollout_config(info, p.port, p.admin_port)
    result = await preflight.probe(probe)
    samples = await wait_for(p.metrics, idle)
    check(outcome(samples, "success") == 1, "unexpected request count")
    completed = sum(get(samples, "slo_requests_total", result=k) for k in ("met", "missed"))
    check(completed == 1, "no SLO observation for the canary request")
    return {"success": 1, "limits": len(result["checked"]), "tokens": result["generation"]["m"]}


SCENARIOS = {
    "rollout": (rollout, ROLLOUT),
    "slo": (slo, slo_limits("60000")),
    "slo_tight": (slo, slo_limits("1")),
    "kv_pressure": (kv_pressure, ["--slots", "6", "--capacity", "4096", "--max-in-flight", "32"]),
    "frames": (frames, ["--slots", "1", "--max-image-buffer-bytes", "12288"]),
    "deadline": (deadline, ["--slots", "1", "--inference-timeout-ms", "350"]),
    "tokens": (tokens, ["--slots", "2", "--max-seq-len", "1151", "--max-output-tokens", "129"]),
    "admin": (admin, ["--slots", "2", "--max-http-connections", "1"]),
    "uploads": (
        uploads,
        ["--slots", "2", "--max-request-bytes", "8192", "--max-buffered-bytes", "8192"],
    ),
    "transport": (
        transport,
        [
            "--slots",
            "2",
            "--max-http-connections",
            "2",
            "--header-timeout-ms",
            "1250",
            "--write-timeout-ms",
            "3000",
        ],
    ),
    "inputs": (
        inputs,
        [
            "--slots",
            "4",
            "--max-preparing",
            "1",
            "--max-request-bytes",
            "8192",
            "--max-source-pixels",
            "8191",
        ],
    ),
    "sockets": (
        sockets,
        [
            "--slots",
            "2",
            "--max-websockets",
            "1",
            "--ws-idle-timeout-ms",
            "600",
            "--ws-session-bytes",
            "1024",
        ],
    ),
    "overload": (overload, ["--slots", "1", "--max-in-flight", "3", "--queue-timeout-ms", "250"]),
    "drain": (drain, ["--slots", "1", "--drain-timeout-ms", "10000"]),
    "cancellations": (cancellations, ["--slots", "4"]),
    "watchdog": (watchdog, ["--slots", "1", "--worker-timeout-ms", "1"]),
    "interrupt": (interrupt, ["--slots", "2"]),
    "timeout": (timeout_drain, ["--slots", "1", "--drain-timeout-ms", "120"]),
}


def arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("binary", "model", "draft", "image", "output", "tokenizer"):
        cli.add_argument("--" + field, type=Path, required=field in ("binary", "model", "output"))
    cli.add_argument("--gpu", type=int, default=0)
    cli.add_argument("--depth", type=int, default=3, choices=[0, 3])
    cli.add_argument("--kv", choices=["bf16", "fp8"], default="bf16")
    return cli


async def run(a):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(a.tokenizer or a.model / "tokenizer-compat/tokenizer.json"))
    os.environ.pop("RETURN_SGL_DRAFT", None)
    texts = [matrix.prompt(tok, 1024, i) for i in range(24)]
    for name in a.scenarios:
        fn, extra = SCENARIOS[name]
        async with launch(a, name, extra, texts) as p:
            result = await fn(p)
            if p.proc.returncode is None:
                p.proc.terminate()
                await p.exit()
            (p.dest / "result.json").write_text(json.dumps(result, indent=2))
            print(name, result, flush=True)


if __name__ == "__main__":
    cli = arguments()
    cli.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS), default=list(SCENARIOS))
    asyncio.run(run(cli.parse_args()))
