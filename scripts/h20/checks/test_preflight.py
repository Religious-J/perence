import asyncio
import tempfile
import unittest
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestServer

import preflight as p

SNAPSHOT = """perence_server_info{weights="row_fp8",kv="fp8_e4m3",scheduler="h20",draft="3",loader="image"} 1
perence_draining 0
perence_ready 1
perence_worker_live 1
perence_max_in_flight 64
perence_max_output_tokens 128
perence_slo_enabled 1
perence_slo_threshold_seconds{objective="ttft"} 2
perence_slo_threshold_seconds{objective="tpot"} 0.05
perence_slo_threshold_seconds{objective="gap"} 0.5
perence_slo_threshold_seconds{objective="duration"} 10
"""


def options():
    return p.arguments(
        [
            "--weights",
            "row_fp8",
            "--kv",
            "fp8",
            "--loader",
            "image",
            "--draft",
            "3",
            "--scheduler",
            "h20",
            "--expect",
            "max_in_flight=64",
            "--slo-ms",
            "2000",
            "50",
            "500",
            "10000",
        ]
    )


class Config(unittest.TestCase):
    def test_requires_all_five_runtime_labels_and_every_selected_limit(self):
        for before, wrong in [
            ("row_fp8", "official_fp8"),
            ("fp8_e4m3", "bf16"),
            ("h20", "legacy"),
            ('"3"', '"auto"'),
            ("image", "direct"),
            ("draining 0", "draining 1"),
            ("ready 1", "ready 0"),
            ("worker_live 1", "worker_live 0"),
            ("in_flight 64", "in_flight 65"),
            ("slo_enabled 1", "slo_enabled 0"),
            ('"gap"} 0.5', '"gap"} 0.6'),
            ("max_in_flight", "renamed"),
        ]:
            with self.subTest(before=before), self.assertRaises(ValueError):
                p.verify(options(), SNAPSHOT.replace(before, wrong))
        with self.assertRaises(ValueError):
            p.verify(options(), SNAPSHOT.split("\n", 1)[1])
        self.assertEqual(p.verify(options(), SNAPSHOT)["weights"], "row_fp8")

    def test_disabled_slo_and_independent_extra_limits(self):
        a = options()
        a.slo_ms = [0, 0, 0, 0]
        with self.assertRaises(ValueError):
            p.verify(a, SNAPSHOT)
        off = SNAPSHOT.split("perence_slo_enabled")[0] + "perence_slo_enabled 0\n"
        p.verify(a, off)
        a.slo_ms = None
        p.verify(a, SNAPSHOT)
        for item in [
            "missing",
            "n=NaN",
            "a=-1",
            "name=",
            "n=inf",
            "n=3=x",
            "max_in_flight=64",
            "perence_ready=1",
        ]:
            with self.subTest(item=item), self.assertRaises(ValueError):
                p.limits(["max_in_flight=64", item])


def telemetry(success=0, slots=0, **changes):
    gauges = dict.fromkeys(
        (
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
        ),
        0,
    )
    gauges.update(
        prefix_slots=slots,
        kv_capacity_tokens=4096,
        kv_free_tokens=4096,
        prompt_tokens_total=6 * success,
        generation_tokens_total=8 * success,
        emitted_tokens_total=8 * success,
        uptime_seconds=1 + success,
    )
    gauges.update(changes)
    return (
        SNAPSHOT
        + "".join(f"perence_{k} {value}\n" for k, value in gauges.items())
        + f'perence_requests_total{{operation="chat",outcome="success"}} {success}\n'
        + 'perence_requests_total{operation="chat",outcome="error"} 0\n'
    )


class Replica(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.a = options()
        self.snapshots = []
        self.requests = []
        self.public_metrics = False
        self.redirect = False
        self.profile = SNAPSHOT
        self.bad_model = False
        self.bad_stream = False
        for port, handler in [("port", self.business), ("admin_port", self.admin)]:
            app = web.Application()
            app.router.add_route("*", "/{path:.*}", handler)
            s = TestServer(app, host="127.0.0.1")
            await s.start_server()
            self.addAsyncCleanup(s.close)
            setattr(self.a, port, s.port)

    async def admin(self, request):
        if request.path == "/metrics":
            return web.Response(text=self.snapshots.pop(0) if self.snapshots else self.profile)
        if request.path in ("/livez", "/readyz"):
            return web.Response()
        raise web.HTTPNotFound()

    async def business(self, request):
        if request.path == "/metrics" and self.public_metrics:
            return web.Response(text=SNAPSHOT)
        if request.path == "/v1/models":
            return web.json_response(
                {"data": [{"id": "old" if self.bad_model else "Qwen4-35B-A3B-FP8"}]}
            )
        if request.method == "POST":
            self.requests.append(request.path)
            if self.redirect:
                raise web.HTTPTemporaryRedirect(location="/sensitive")
            if self.bad_stream:
                return web.Response(
                    text='data: {"error":{"message":"private failure"}}\n\ndata: [DONE]\n\n'
                )
            return web.Response(
                text='data: {"choices":[{"delta":{"content":"private"},"finish_reason":"length"}],"usage":{"prompt_tokens":6,"completion_tokens":8}}\n\ndata: [DONE]\n\n'
            )
        raise web.HTTPNotFound()

    async def test_read_only_by_default_and_no_content_or_hash_in_report(self):
        report = await p.probe(self.a)
        self.assertEqual(self.requests, [])
        self.assertNotIn("generation", report)
        self.a.generate = True
        report = await p.probe(self.a)
        self.assertEqual(self.requests, ["/v1/chat/completions"])
        self.assertEqual(report["generation"]["m"], 8)
        for word in ("private", "output_sha", "prompt"):
            self.assertNotIn(word, str(report))

    async def test_no_post_before_completing_all_checks(self):
        self.a.generate = True
        self.public_metrics = True
        with self.assertRaises(ValueError):
            await p.probe(self.a)
        self.public_metrics = False
        self.bad_model = True
        with self.assertRaises(ValueError):
            await p.probe(self.a)
        self.bad_model = False
        self.profile = SNAPSHOT.replace("h20", "legacy")
        with self.assertRaises(ValueError):
            await p.probe(self.a)
        self.assertEqual(self.requests, [])

    async def test_stream_error_is_redacted_and_redirect_is_never_followed(self):
        self.a.generate = True
        self.bad_stream = True
        for redirect in [False, True]:
            self.redirect = redirect
            with self.assertRaises(ValueError) as err:
                await p.probe(self.a)
            self.assertNotIn("private", str(err.exception))
        self.assertEqual(self.requests, ["/v1/chat/completions"] * 2)

    async def test_recovery_needs_opt_in_and_a_quiet_replica(self):
        self.a.verify_recovery = True
        self.profile = telemetry()
        with self.assertRaises(ValueError):
            await p.probe(self.a)
        self.a.generate = True
        for change in (
            {"requests_in_flight": 1},
            {"kv_free_tokens": 3840},
            {"image_buffer_reserved_bytes": 32},
            {"preparing_requests": 1},
        ):
            self.profile = telemetry(**change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                await p.probe(self.a)
        self.profile = SNAPSHOT
        with self.assertRaises(ValueError):
            await p.probe(self.a)
        self.assertEqual(self.requests, [])

    async def test_matrix_saves_only_settled_counters(self):
        busy = telemetry(1, running_requests=1, kv_free_tokens=3840)
        self.snapshots = [busy, telemetry(1), busy, telemetry(1), telemetry(2)]
        async with p.ClientSession(f"http://127.0.0.1:{self.a.admin_port}") as admin:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "after.prom"
                await p.matrix.snapshot(admin, path, settle=True)
                self.assertEqual(path.read_text(), telemetry(2))
                self.assertEqual(self.snapshots, [])
                self.snapshots = [busy, telemetry(1)]
                await p.matrix.snapshot(admin, path)
                self.assertEqual(path.read_text(), busy)
                self.assertEqual(self.snapshots, [telemetry(1)])

    async def test_matrix_requires_a_metrics_endpoint_for_settled_scrapes(self):
        async with p.ClientSession(f"http://127.0.0.1:{self.a.port}") as client:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "after.prom"
                await p.matrix.snapshot(client, path)
                self.assertFalse(path.exists())
                with self.assertRaises(RuntimeError):
                    await p.matrix.snapshot(client, path, settle=True)
                self.assertFalse(path.exists())

    async def test_wait_for_two_settled_snapshots_after_worker_lag(self):
        self.a.generate = self.a.verify_recovery = True
        busy = telemetry(1, running_requests=1, kv_reserved_tokens=256)
        self.snapshots = [telemetry(), busy, telemetry(1), busy, telemetry(1), telemetry(1)]
        report = await p.probe(self.a)
        self.assertEqual(self.snapshots, [])
        self.assertEqual(self.requests, ["/v1/chat/completions"])
        self.assertEqual(report["recovery"]["samples"], 5)
        self.assertTrue(report["recovery"]["all_kv_free"])
        self.assertNotIn("private", str(report))

    async def test_optional_process_samples_can_appear_during_recovery(self):
        self.a.generate = self.a.verify_recovery = True
        self.snapshots = [telemetry()]
        self.profile = telemetry(1) + "perence_process_open_fds 17\n"
        report = await p.probe(self.a)
        self.assertEqual(report["recovery"]["samples"], 2)

    async def test_cached_pages_are_not_active_reservations(self):
        self.a.generate = self.a.verify_recovery = True
        self.snapshots = [telemetry(slots=4), telemetry(1, slots=4, kv_free_tokens=3840)]
        self.profile = self.snapshots[-1]
        report = await p.probe(self.a)
        self.assertFalse(report["recovery"]["all_kv_free"])
        self.assertEqual(report["recovery"]["samples"], 2)

    async def test_wrong_target_or_unrelated_work_fails_recovery(self):
        self.a.generate = self.a.verify_recovery = True
        for text in [
            telemetry(),
            telemetry(2),
            telemetry(1, prompt_tokens_total=7),
            telemetry(1, generation_tokens_total=7),
            telemetry(1, emitted_tokens_total=7),
            telemetry(1, uptime_seconds=0),
            telemetry(1, slots=5),
            telemetry(1).replace("h20", "legacy"),
            telemetry(1).replace('outcome="error"} 0', 'outcome="error"} 1'),
        ]:
            self.snapshots = [telemetry(), text]
            self.profile = text
            with self.subTest(case=text[-50:]), self.assertRaises(ValueError):
                await p.probe(self.a)

    async def test_one_timeout_budget_also_covers_busy_worker(self):
        self.a.generate = self.a.verify_recovery = True
        self.snapshots = [telemetry()]
        self.profile = telemetry(1, kv_reserved_tokens=128)
        self.a.timeout = 0.25
        with self.assertRaises(asyncio.TimeoutError):
            await p.probe(self.a)
        self.assertEqual(len(self.requests), 1)


class Rollout(unittest.TestCase):
    def test_live_scenario_uses_handbook_parameters(self):
        import shlex
        from pathlib import Path

        import service_checks as sc

        self.assertIn("rollout", sc.SCENARIOS)
        doc = (Path(__file__).resolve().parents[3] / "deploy/h20/README.md").read_text()
        flags = shlex.split(doc.split("\nCOMMON=(\n")[1].split("\n)")[0])
        fixed = {"--port", "--host", "--draft", "--shortlist", "--prefixes", "--admin-listen"}
        public = [
            x
            for k, v in zip(flags[::2], flags[1::2], strict=True)
            if k not in fixed
            for x in (k, v)
        ]
        public += shlex.split(doc.split("COMMON+=(")[1].split(")")[0])
        self.assertEqual(sc.SCENARIOS["rollout"][1], public)
        for row in [True, False]:
            for d in [0, 3]:
                kv = "fp8" if row else "bf16"
                expected = sc.rollout_config({"row": row, "kv": kv, "depth": d}, 8011, 9011)
                self.assertEqual((expected.port, expected.admin_port), (8011, 9011))
                self.assertEqual(expected.draft, str(d))
                self.assertEqual(expected.weights, "row_fp8" if row else "official_fp8")
                self.assertEqual(expected.kv, kv)
                self.assertEqual(expected.slo_ms, [2000, 50, 500, 10000])
                self.assertEqual(p.limits(expected.expect)["max_in_flight"], 64)
                self.assertTrue(expected.generate)
                self.assertTrue(expected.verify_recovery)
