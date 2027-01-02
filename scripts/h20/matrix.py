"""Perence on H20, streaming HTTP benchmark. Run with Python 3.10+, aiohttp and tokenizers."""

import argparse
import asyncio
import hashlib
import itertools
import json
import math
import os
import random
import socket
import statistics
import subprocess
import time
from contextlib import asynccontextmanager
from pathlib import Path

TOPICS = [
    "用中文撰写详细的故障复盘，给出优先级、调查步骤和回滚条件，至少800字。",
    "Write a 600-word incident analysis with a test plan to distinguish likely causes.",
    "请用中文写一份值班手册，包括验证假设的具体操作、预期结果和风险，至少800字。",
    "Implement a Python analyzer for the following service logs, with tests and a detailed explanation.",
    "结合下方数据写一份详细的容量规划和扩容方案，给出具体推导，不少于800字。",
    "Propose an experiment to identify the source of tail latency. Include at least 600 words.",
]
MODEL = "Qwen4-35B-A3B-FP8"


def prompt(tok, n, idx, code=None):
    def count(text):
        template = (
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think></think>"
        )
        return len(tok.encode(template, add_special_tokens=False).ids)

    r = random.Random(555_111 + n * 10000 + idx)
    topic = TOPICS[idx % len(TOPICS)]
    header = f"{topic}\nRun {r.randrange(100000, 999999)}\n"
    logs = "".join(
        f"{i:04} {r.choice(['cache', 'router', 'Queue', 'GPU', 'API'])}: "
        f"batch={r.randrange(1, 65)} latency={r.randrange(20, 600)}ms "
        f"load={r.randrange(5, 100)}% throughput={r.randrange(20, 500)}req/s\n"
        for i in range(n // 20 + 4)
    )
    if code is not None:
        header = "Find the incident ID in these logs. Return only its six digits.\n"
        i = logs.index("\n", r.randrange(80, 1100))
        logs = logs[:i] + f"\nIncident ID: {code}" + logs[i:]
    tokens = tok.encode(logs, add_special_tokens=False).ids
    guess = n - count(header)
    for j in range(guess + 3, guess - 9, -1):
        s = header + tok.decode(tokens[:j]).rstrip()
        diff = n - count(s)
        if 0 <= diff < 5 and count(s + " ." * diff) == n:
            return s + " ." * diff
    raise ValueError((n, idx))


def details(event):
    usage = (event.get("usage") or {}).get("completion_tokens_details") or {}
    if "checked_prediction_tokens" in usage:
        return usage
    return (event.get("sglext") or {}).get("spec_tokens_details")


async def request(session, text, limit):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": text}],
        "temperature": 0,
        "max_tokens": limit,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    spec = None
    if os.environ.get("RETURN_SGL_DRAFT") == "1":
        body["return_spec_tokens_details"] = True
    t0 = time.perf_counter()
    pieces, usage, times, done, reason = [], None, [], False, None
    async with session.post(
        "/v1/chat/completions", json=body, headers={"Cache-Control": "no-store"}
    ) as response:
        if response.status != 200:
            raise RuntimeError((response.status, await response.text()))
        async for line in response.content:
            if not line.startswith(b"data:"):
                continue
            ts = time.perf_counter()
            if line[5:].strip() == b"[DONE]":
                done = True
                break
            item = json.loads(line[5:])
            if item.get("error"):
                raise RuntimeError(item)
            usage = item.get("usage") or usage
            spec = details(item) or spec
            for choice in item.get("choices", []):
                delta = choice.get("delta") or {}
                if delta.get("reasoning_content") or delta.get("reasoning"):
                    raise ValueError("Unexpected reasoning")
                if delta.get("content"):
                    pieces.append(delta["content"])
                    times.append(ts)
                reason = choice.get("finish_reason") or reason
    end = time.perf_counter()
    if not (done and usage and pieces and reason in ("length", "stop")):
        raise ValueError((done, usage, reason))
    if (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0):
        raise ValueError("Unexpected cached tokens")
    return fold(times, "".join(pieces), usage, reason, t0, end, done, spec, text)


def fold(times, response, usage, reason, start, end, complete, spec, prompt_text):
    if not (
        complete
        and times
        and usage
        and not (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    ):
        raise ValueError("Incomplete or cached stream")
    intervals = [1000 * (b - a) for a, b in itertools.pairwise(times)]
    return {
        "n": usage["prompt_tokens"],
        "m": usage["completion_tokens"],
        "reason": reason,
        "spec": spec,
        "prompt": hashlib.sha256(prompt_text.encode()).hexdigest(),
        "output_sha": hashlib.sha256(response.encode()).hexdigest(),
        "ttft_ms": 1000 * (times[0] - start),
        "e2e_ms": 1000 * (end - start),
        "tpot_ms": 1000 * (times[-1] - times[0]) / max(1, usage["completion_tokens"] - 1),
        "gap_ms": max(intervals, default=0),
        "sse_chunks": len(times),
    }


def parse(cases):
    out = []
    for item in cases.split(","):
        c, n = map(int, item.split(":"))
        if not 1 <= c <= min(64, n) or c in dict(out):
            raise ValueError("Use each concurrency once, between 1 and 64")
        out.append((c, n))
    return out


def command(a, port):
    cmd = [str(a.binary)]
    if a.image is not None:
        cmd += [str(a.image), str(a.model)]
    else:
        cmd += [str(a.model), "--direct-safetensors"]
    cmd += ["--host", "127.0.0.1", "--port", str(port)]
    if a.depth and not a.image:
        if not a.draft:
            raise ValueError("Use --draft with the official checkpoint when depth is positive")
        cmd += ["--draft-model", str(a.draft)]
    cmd += ["--draft", str(a.depth), "--shortlist", "0", "--prefixes", "0", "--kv-dtype", a.kv]
    if a.timings:
        cmd.append("--timings")
    return cmd + a.extra


def summary(rows, c, count, seconds, n, m):
    if (
        len(rows) != count
        or len({r["prompt"] for r in rows}) != count
        or seconds <= 0
        or any(
            r["n"] != n
            or r["m"] != m
            or r["reason"] != "length"
            or not 0 < r["ttft_ms"] < r["e2e_ms"]
            or r["tpot_ms"] <= 0
            for r in rows
        )
    ):
        raise ValueError("Unexpected request count, cached inputs or truncated response")
    result = {
        "c": c,
        "count": count,
        "seconds": seconds,
        "tps": m * count / seconds,
        "decode50": statistics.median(1000 / r["tpot_ms"] for r in rows),
    }
    for key, field in [
        ("ttft", "ttft_ms"),
        ("tpot", "tpot_ms"),
        ("end", "e2e_ms"),
        ("gap", "gap_ms"),
    ]:
        values = sorted(r[field] for r in rows)
        result[key + "50"] = statistics.median(values)
        for p in (95, 99, 100):
            result[key + str(p)] = values[math.ceil(p * count / 100) - 1]
    a, b = [
        sum((r["spec"] or {}).get(k + "_prediction_tokens", 0) for r in rows)
        for k in ("accepted", "rejected")
    ]
    result.update(accepted=a, drafted=a + b)
    return result


def traces(log):
    records = []
    for line in log.splitlines():
        if line.startswith("{") and line.endswith("}"):
            event = json.loads(line)
            if "elapsed_us" in event and ("prefill" in event or "batch" in event):
                records.append(event)
    return records


async def prepare(session, proc):
    import aiohttp

    for _ in range(1000):
        if proc.returncode is not None:
            raise RuntimeError("Service exited. See server.log")
        try:
            async with session.get("/v1/models", timeout=2) as res:
                if res.ok and (await res.json())["data"][0]["id"] == MODEL:
                    return
        except (aiohttp.ClientError, TimeoutError):
            pass
        await asyncio.sleep(0.25)
    raise TimeoutError("readiness")


async def snapshot(session, path, *, settle=False):
    if settle:
        import audit_prom as ap

    async def collect():
        idle = 0
        while True:
            async with session.get("/metrics") as res:
                if res.status == 404 and not settle:
                    return
                if res.status != 200:
                    raise RuntimeError(f"metrics returned {res.status}")
                text = await res.text()
            if settle:
                ready, _ = ap.recovery_state(ap.parse(text))
                idle = idle + 1 if ready else 0
                if idle < 2:
                    await asyncio.sleep(0.01)
                    continue
            path.write_text(text)
            return

    if settle:
        await asyncio.wait_for(collect(), 10)
    else:
        await collect()


async def run_case(a, session, c, count, texts, folder, log):
    folder.mkdir()
    if a.timings:
        await asyncio.sleep(0.1)
    offset = log.stat().st_size
    settle = getattr(a, "settle_metrics", False)
    await snapshot(session, folder / "before.prom", settle=settle)
    tasks = iter(enumerate(texts[:count]))
    rows = [None] * count

    async def client(worker):
        for i, text in tasks:
            begin = time.perf_counter()
            value = await request(session, text, a.output_len)
            rows[i] = dict(value, index=i, worker=worker, start_ms=(begin - start) * 1000)

    start = time.perf_counter()
    await asyncio.gather(*(client(i) for i in range(c)))
    elapsed = time.perf_counter() - start
    await snapshot(session, folder / "after.prom", settle=settle)
    if a.timings:
        await asyncio.sleep(0.1)
        with log.open("rb") as f:
            f.seek(offset)
            samples = traces(f.read().decode())
        if not samples:
            raise RuntimeError("Missing --timings output")
        (folder / "trace.json").write_text(json.dumps(samples))
    (folder / "rows.json").write_text(json.dumps({"seconds": elapsed, "rows": rows}))
    totals = summary(rows, c, count, elapsed, a.input_len, a.output_len)
    (folder / "summary.json").write_text(json.dumps(totals, indent=2))
    print(
        folder,
        *(
            f"{k}={totals[k]:.2f}"
            for k in ["tps", "decode50", "ttft50", "ttft95", "tpot95", "end95", "gap95"]
        ),
        flush=True,
    )


@asynccontextmanager
async def server_process(cmd, log, gpu):
    busy = await asyncio.to_thread(
        subprocess.check_output,
        ["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid", "--format=csv,noheader"],
    )
    if busy.strip():
        raise RuntimeError("GPU already active")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(gpu),
        PERENCE_WARM_PLE="0",
        PERENCE_LOCK_PLE="0",
        PERENCE_MOE_SCHEDULE="down",
        PERENCE_H8_CACHE_DIR="/dev/null/disabled",
    )
    with log.open("x") as stream:
        proc = await asyncio.create_subprocess_exec(
            *cmd, env=env, stdout=stream, stderr=subprocess.STDOUT
        )
        try:
            yield proc
        finally:
            if proc.returncode is None:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), 35)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
                    raise


def configuration(a):
    if a.rounds < 1:
        raise ValueError("rounds must be positive")
    return {
        "binary": hashlib.sha256(a.binary.read_bytes()).hexdigest(),
        "row": a.image is not None,
        "depth": a.depth,
        "kv": a.kv,
        "timings": a.timings,
        "extra": a.extra,
        "rounds": a.rounds,
        "cases": a.cases,
        "input_len": a.input_len,
        "output_len": a.output_len,
        "start": a.start,
        "skip_warm_batch": a.skip_warm_batch,
        "settle_metrics": getattr(a, "settle_metrics", False),
    }


async def run(a):
    import aiohttp
    from tokenizers import Tokenizer

    levels = parse(a.cases)
    tok = Tokenizer.from_file(str(a.tokenizer or a.model / "tokenizer-compat/tokenizer.json"))
    inputs = [prompt(tok, a.input_len, i + a.start) for i in range(max(n for _, n in levels))]
    warm = [prompt(tok, a.input_len, i + 5000) for i in range(max(2, max(c for c, _ in levels)))]
    if set(warm).intersection(inputs):
        raise ValueError("Overlap with warmups")
    os.environ.pop("RETURN_SGL_DRAFT", None)
    a.output.mkdir(parents=True, exist_ok=False)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = command(a, port)
    (a.output / "config.json").write_text(json.dumps(configuration(a)))
    log = a.output / "server.log"
    async with (
        server_process(cmd, log, a.gpu) as proc,
        aiohttp.ClientSession(
            f"http://127.0.0.1:{port}",
            trust_env=False,
            timeout=aiohttp.ClientTimeout(total=180),
        ) as session,
    ):
        await prepare(session, proc)
        for text in warm[:2]:
            await request(session, text, a.output_len)
        print("Started", a.output, flush=True)
        for rep in range(1, a.rounds + 1):
            for c, n in levels if rep % 2 else reversed(levels):
                if not a.skip_warm_batch:
                    await asyncio.gather(*(request(session, text, 24) for text in warm[:c]))
                await run_case(a, session, c, n, inputs, a.output / f"r{rep}_c{c}", log)
    if proc.returncode not in (0, -15):
        raise RuntimeError(f"Unexpected exit {proc.returncode}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("binary", "model", "draft", "image", "output", "tokenizer"):
        cli.add_argument("--" + field, type=Path, required=field in ("binary", "model", "output"))
    cli.add_argument("--gpu", type=int, default=0)
    cli.add_argument("--cases", default="1:10,8:32,16:64,32:96,64:192")
    cli.add_argument("--input-len", type=int, default=1024)
    cli.add_argument("--output-len", type=int, default=128)
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--rounds", type=int, default=1)
    cli.add_argument("--timings", action="store_true")
    cli.add_argument("--skip-warm-batch", action="store_true")
    cli.add_argument(
        "--settle-metrics",
        action="store_true",
        help="Require two idle Prometheus scrapes outside the timed interval (10 s timeout)",
    )
    cli.add_argument("--depth", type=int, default=3)
    cli.add_argument("--kv", choices=["bf16", "fp8"], default="bf16")
    cli.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    asyncio.run(run(cli.parse_args()))
