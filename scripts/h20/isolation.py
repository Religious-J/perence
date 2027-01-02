"""Concurrent six-digit retrieval probe. Does not prove isolation or replace model evaluation."""

import argparse
import asyncio
import hashlib
import json
import random
import re
import socket

import aiohttp

import matrix
import service_checks as checks


def workload(tok, lengths, count, seed):
    if not lengths or any(n < 512 or n > 32768 for n in lengths) or not 1 <= count <= 900000:
        raise ValueError("use lengths between 512 and 32768, and 1..900000 requests")
    items = []
    codes = random.Random(seed).sample(range(100000, 1000000), count)
    for i, value in enumerate(codes):
        code = str(value)
        n = lengths[i % len(lengths)]
        # Tokenization can move the needle beyond the truncation boundary in short prompts.
        for j in range(40):
            idx = seed + i * 40 + j
            try:
                text = matrix.prompt(tok, n, idx, code)
            except ValueError as error:
                if error.args != ((n, idx),):
                    raise
                continue
            if text.count("Incident ID: " + code) == 1:
                break
        else:
            raise ValueError(f"Incident ID missing in request {i}")
        items.append({"code": code, "length": n, "text": text})
    return items


def score(code, pool, n, obj):
    choices = obj["choices"]
    u = obj["usage"]
    if len(choices) != 1 or u["prompt_tokens"] != n or not 1 <= u["completion_tokens"] <= 16:
        raise ValueError("unexpected shape or token counts")
    c = choices[0]
    message = c["message"]
    if (
        message.get("reasoning")
        or message.get("reasoning_content")
        or (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
        or (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    ):
        raise ValueError("unexpected reasoning or prefix reuse")
    text = message.get("content") or ""
    finish = c["finish_reason"]
    if finish not in ("stop", "length"):
        raise ValueError(finish)
    seen = set(re.findall(r"(?<![0-9])[0-9]{6}(?![0-9])", text))
    return {
        "code": code,
        "length": n,
        "finish": finish,
        "correct": text.strip() == code and finish == "stop",
        "foreign": sorted((seen & pool) - {code}),
        "answer": text,
        "output_tokens": u["completion_tokens"],
    }


async def run(a):
    from tokenizers import Tokenizer

    if not 1 <= a.concurrency <= min(64, a.count):
        raise ValueError("bad concurrency")
    tok = Tokenizer.from_file(str(a.tokenizer or a.model / "tokenizer-compat/tokenizer.json"))
    items = workload(tok, a.lengths, a.count, a.seed)
    pool = {r["code"] for r in items}
    tasks = iter(enumerate(items))
    rows = [None] * a.count
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    a.output.mkdir(parents=True, exist_ok=False)
    config = {
        "binary": hashlib.sha256(a.binary.read_bytes()).hexdigest(),
        "kv": a.kv,
        "depth": a.depth,
        "row": bool(a.image),
        "seed": a.seed,
        "lengths": a.lengths,
        "concurrency": a.concurrency,
        "count": a.count,
        "extra": a.extra,
    }
    (a.output / "config.json").write_text(json.dumps(config, indent=2))
    async with (
        matrix.server_process(
            checks.command(a, port, a.extra), a.output / "server.log", a.gpu
        ) as proc,
        aiohttp.ClientSession(
            f"http://127.0.0.1:{port}", trust_env=False, timeout=aiohttp.ClientTimeout(total=180)
        ) as s,
    ):
        await matrix.prepare(s, proc)

        async def worker():
            for index, item in tasks:
                body = checks.body(item["text"], 16)
                del body["stream_options"]
                body["stream"] = False
                async with s.post(
                    checks.CHAT, json=body, headers={"Cache-Control": "no-store"}
                ) as response:
                    response.raise_for_status()
                    record = score(item["code"], pool, item["length"], await response.json())
                    record["prompt_sha"] = hashlib.sha256(item["text"].encode()).hexdigest()
                    rows[index] = record

        await asyncio.gather(*(worker() for _ in range(a.concurrency)))
    if proc.returncode not in (0, -15):
        raise RuntimeError(f"unexpected exit {proc.returncode}")
    result = {
        "count": len(rows),
        "exact": sum(r["correct"] for r in rows),
        "foreign": sum(bool(r["foreign"]) for r in rows),
        "truncated": sum(r["finish"] == "length" for r in rows),
    }
    (a.output / "rows.json").write_text(json.dumps(rows, indent=2))
    (a.output / "summary.json").write_text(json.dumps(result, indent=2))
    print(a.output, result, flush=True)
    if result["foreign"]:
        raise ValueError("Output contains another request's ID, inspect rows.json")


if __name__ == "__main__":
    cli = checks.arguments()
    cli.description = __doc__
    cli.add_argument("--lengths", nargs="+", type=int, default=[1024])
    cli.add_argument("--count", type=int, default=192)
    cli.add_argument("--concurrency", type=int, default=64)
    cli.add_argument("--seed", type=int, default=9427)
    cli.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    asyncio.run(run(cli.parse_args()))
