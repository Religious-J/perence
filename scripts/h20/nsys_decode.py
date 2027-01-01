"""Profile the single-request 40-layer target model on H20.

Attribute start-to-start intervals on the one target stream. Device waits and
submission gaps are charged to the preceding kernel, including inside fused
operations. The sum is the embedding-to-readout window, not end-to-end time.
"""

import argparse
import asyncio
import collections
import csv
import itertools
import json
import math
import os
import socket
import sqlite3
import statistics
import subprocess
import uuid
from pathlib import Path
from typing import NamedTuple

import matrix
import service_checks as sc

FIELDS = (
    "hc",
    "gdn_in",
    "gdn_core",
    "gdn_out",
    "qsa_in",
    "qsa_core",
    "qsa_out",
    "route",
    "moe_gate",
    "moe_down",
    "head",
    "other",
)


class Kernel(NamedTuple):
    start: int
    end: int
    name: str
    stream: int = 0


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(p):
    db = sqlite3.connect(p.absolute().as_uri() + "?mode=ro", uri=True)
    try:
        return [
            Kernel(*row)
            for row in db.execute(
                "select k.start,k.end,x.value,k.streamId "
                "from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds x on x.id=k.shortName "
                "order by k.start,k.end"
            )
        ]
    finally:
        db.close()


def spans(kernels):
    require(bool(kernels), "empty window")
    require(all(k.start <= k.end <= kernels[-1].end for k in kernels), "out of bounds")
    times = [k.start for k in kernels] + [kernels[-1].end]
    require(times == sorted(times), "out of order")
    return [(b - a) / 1000 for a, b in itertools.pairwise(times)]


def target_indices(kernels, counts):
    require(counts and all(c > 0 for c in counts), "missing steps")
    starts = [i for i, k in enumerate(kernels) if k.name in ("embeddings", "decode_embeddings")]
    require(len(starts) == sum(counts) + len(counts), "decode boundary mismatch")
    starts.append(len(kernels))
    at = 0
    rows = []
    for n in counts:
        at += 1
        for _ in range(n):
            a, b = starts[at : at + 2]
            final = [i for i in range(a, b) if kernels[i].name == "max_word"]
            require(final, "missing readout")
            rows.append((a, max(final) + 1))
            at += 1
    return rows


def attribute(k):
    require(len({q.stream for q in k}) == 1, "multiple streams")
    z = spans(k)
    names = [q.name for q in k]
    sums = collections.Counter()
    norm = [i for i, n in enumerate(names) if n == "norm"]
    require(len(norm) == 81, "layer boundary count " + str(len(norm)))

    def boundary(a, b, allowed, last=False):
        found = [i for i in range(a, b) if names[i] in allowed]
        require(found, f"missing {sorted(allowed)} between {a} and {b}")
        return found[-1] if last else found[0]

    def add(group, a, b):
        require(a <= b, (group, a, b))
        sums[group] += sum(z[a:b])

    add("other", 0, norm[0])
    for i, a in enumerate(norm):
        b = norm[i + 1] if i + 1 < len(norm) else len(z)
        h = 1 + boundary(
            a, b, ("up", "hc_up", "verify_up4", "row_up4", "row_up", "mix_up4", "pair_up1")
        )
        add("hc", a, h)
        if i == 80:
            add("head", h, b)
            continue
        if i % 2:
            g = boundary(
                h,
                b,
                (
                    "grouped",
                    "row_warp",
                    "gate_up",
                    "warp_decode_gate_local",
                    "row_gate",
                    "warp_gate",
                    "row_gate_up",
                ),
            )
            d = boundary(
                g + 1,
                b,
                ("grouped", "row_warp", "down", "warp_decode_down_local", "row_down", "warp_down"),
            )
            end = names.index("hc_add", d, b) if i == 1 else b
            add("route", h, g)
            add("moe_gate", g, d)
            add("moe_down", d, end)
            add("other", end, b)
        else:
            sparse = i // 2 % 4 == 3
            prefix = "qsa" if sparse else "gdn"
            starts = (
                {"save_heads", "save_heads4"} if sparse else {"single", "conv_gate", "decode_conv"}
            )
            ends = (
                {"merge", "verify_merge4", "row_merge4"}
                if sparse
                else {"single", "overlap_delta", "step", "decode_state"}
            )
            core = boundary(h, b, starts)
            output = 1 + boundary(core, b, ends, last=True)
            add(prefix + "_in", h, core)
            add(prefix + "_core", core, output)
            add(prefix + "_out", output, b)
    total = (k[-1].end - k[0].start) / 1000
    require(math.isclose(sum(sums.values()), total) and set(sums) == set(FIELDS), "lost time")
    return dict(span=total, nodes=len(k), **sums)


def report(path):
    trace = json.loads((path / "trace.json").read_text())
    rows = trace["rows"]
    ks = load(path / "node.sqlite")
    steps = [s for r in rows for s in r["steps"]]
    require(steps and all(s["drafted"] >= 0 for s in steps), "invalid target steps")
    full = max(s["drafted"] for s in steps)
    require(full in (0, 3) and trace.get("depth", full) == full, "expected depth 0 or 3")
    result = []
    pairs = target_indices(ks, [len(r["steps"]) for r in rows])
    for step, (s, (a, b)) in enumerate(zip(steps, pairs)):
        if s["drafted"] != full:
            continue
        values = attribute(ks[a:b])
        result.append(dict(run=path.name, step=step, emitted=s["emitted"], **values))
    return result


def decode_steps(events):
    prefill = [s for s in events if "prefill" in s]
    steps = [s for s in events if "drafted" in s]
    require(
        len(prefill) == 1 and prefill[0]["prefill"] == 1024 and events[0] is prefill[0],
        "expected one 1024-token prompt",
    )
    require(
        len(events) == 1 + len(steps)
        and all(s["batch"] == 1 and s.get("mixed_rows", 0) == 0 for s in steps),
        "mixed or concurrent decode",
    )
    require(sum(s["emitted"] for s in steps) == 127, "incomplete decode")
    return steps


async def capture(a):
    """Run nsys against a private server, capturing only the two measured requests."""
    import aiohttp
    from tokenizers import Tokenizer

    a.timings = True
    a.extra = []
    a.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    log = a.output / "server.log"
    token = Tokenizer.from_file(str(a.tokenizer or a.model / "tokenizer-compat/tokenizer.json"))
    prompts = [matrix.prompt(token, 1024, i) for i in range(10)]
    warm = [matrix.prompt(token, 1024, i + 5000) for i in range(2)]
    os.environ.pop("RETURN_SGL_DRAFT", None)
    name = "perence-" + uuid.uuid4().hex
    session = "--session=" + name
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = [
        "nsys",
        "launch",
        "--session-new=" + name,
        "--trace=cuda,nvtx",
        "--cuda-graph-trace=node",
        *matrix.command(a, port),
    ]

    async def run(*args):
        await asyncio.to_thread(subprocess.run, ["nsys", *args], check=True, timeout=180)

    async with (
        matrix.server_process(cmd, log, a.gpu) as proc,
        aiohttp.ClientSession(
            f"http://127.0.0.1:{port}", timeout=aiohttp.ClientTimeout(total=180), trust_env=False
        ) as http,
    ):
        started = False
        try:
            await matrix.prepare(http, proc)
            for text in warm + prompts:
                sc.complete(await matrix.request(http, text, 128), 128)
            await run(
                "start",
                session,
                "--sample=none",
                "--cpuctxsw=none",
                "-o",
                str(a.output.resolve() / "node"),
            )
            started = True
            await asyncio.sleep(0.4)
            saved = []
            for text in prompts[:2]:
                offset = log.stat().st_size
                row = await matrix.request(http, text, 128)
                sc.complete(row, 128)
                await asyncio.sleep(0.1)
                with log.open("rb") as f:
                    f.seek(offset)
                    events = matrix.traces(f.read().decode())
                saved.append(dict(row, steps=decode_steps(events)))
            (a.output / "trace.json").write_text(
                json.dumps(
                    {"rows": saved, "depth": a.depth, "row": a.image is not None, "kv": a.kv},
                    allow_nan=False,
                )
            )
            await asyncio.sleep(0.3)
        finally:
            try:
                if started:
                    await run("stop", session)
            finally:
                if proc.returncode is None:
                    await run("shutdown", session, "--kill=sigterm")
    await run(
        "export",
        "-t",
        "sqlite",
        "-o",
        str(a.output / "node.sqlite"),
        str(a.output / "node.nsys-rep"),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("capture", parents=[sc.arguments()], add_help=False)
    read = sub.add_parser("report")
    read.add_argument("paths", type=Path, nargs="+")
    read.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.action == "capture":
        asyncio.run(capture(args))
        args.paths = [args.output]
        args.out = args.output / "steps.csv"
    allrows = []
    print("run steps nodes span_us", *FIELDS)
    for path in args.paths:
        data = report(path)
        print(
            path.name,
            len(data),
            *[round(statistics.median(d[k] for d in data), 2) for k in ("nodes", "span", *FIELDS)],
        )
        allrows += data
    if args.out:
        with args.out.open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(allrows[0]))
            w.writeheader()
            w.writerows(allrows)


if __name__ == "__main__":
    main()
