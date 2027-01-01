import unittest

import preflight as p
from aiohttp import web
from aiohttp.test_utils import TestServer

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


class Replica(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.a = options()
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
            return web.Response(text=self.profile)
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
