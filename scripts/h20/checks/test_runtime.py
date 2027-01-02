import asyncio
import unittest
from pathlib import Path
from types import SimpleNamespace

import service_checks as sc


class TestService(unittest.IsolatedAsyncioTestCase):
    def test_kv_progress_requires_partial_bypass_and_a_clean_recovery(self):
        self.assertIn("kv_pressure", sc.SCENARIOS)
        v = {"pauses": 12, "success": 23, "cancelled": 1, "passed": 4}
        sc.check_kv_progress(v)
        for bad in [{"pauses": 0}, {"success": 22}, {"cancelled": 0}, {"passed": 21}]:
            with self.assertRaises(ValueError):
                sc.check_kv_progress({**v, **bad})

    def test_inference_deadline_handles_error_inside_sse_instead_of_success(self):
        self.assertIn("deadline", sc.SCENARIOS)
        ok = 'data: {"choices":[{"delta":{"content":"x"}}]}\n\n'
        err = 'data: {"error":{"message":"inference deadline exceeded","type":"server_error"}}\n\n'
        done = "data: [DONE]\n\n"
        sc.check_expiry(ok + err + done)
        for invalid in (
            ok + done,
            ok + err,
            ok + done + err,
            err + err + done,
            ok + err + done + done,
            err.replace("inference", "queue") + done,
        ):
            with self.assertRaises(ValueError):
                sc.check_expiry(invalid)

    def test_args_preserve_weights_and_never_bind_externally(self):
        a = SimpleNamespace(
            binary=Path("bin/live"),
            model=Path("fp8"),
            draft=Path("draft"),
            image=None,
            depth=3,
            kv="bf16",
        )
        cmd = sc.command(a, 12900, ["--slots", "1", "--max-in-flight", "4"])
        for flag, val in (
            ("--port", "12900"),
            ("--host", "127.0.0.1"),
            ("--draft", "3"),
            ("--slots", "1"),
            ("--max-in-flight", "4"),
            ("--prefixes", "0"),
            ("--kv-dtype", "bf16"),
        ):
            self.assertEqual(cmd.count(flag), 1)
            self.assertEqual(cmd[cmd.index(flag) + 1], val)
        self.assertIn("--direct-safetensors", cmd)
        a.image = Path("weights/row.h8")
        cmd = sc.command(a, 12343, [])
        self.assertIn("weights/row.h8", cmd)
        self.assertNotIn("--direct-safetensors", cmd)
        self.assertNotIn("--draft-model", cmd)

    def test_idle_detects_queue_leak_and_pending_prompt(self):
        state = {(k, ()): 0 for k in sc.ACTIVE}
        state.update(
            {
                ("ready", ()): 1,
                ("worker_live", ()): 1,
                ("kv_capacity_tokens", ()): 1000,
                ("kv_free_tokens", ()): 1000,
            }
        )
        self.assertTrue(sc.idle(state))
        for name in ("ready", "worker_live", "kv_free_tokens", *sc.ACTIVE):
            invalid = dict(state)
            invalid[name, ()] += 1 if name in sc.ACTIVE else -1
            self.assertFalse(sc.idle(invalid))

    def test_input_recovery_requires_no_blocked_or_detached_jobs(self):
        active = {
            "preparing_requests",
            "waiting_preparation_requests",
            "waiting_vision_requests",
            "oldest_waiting_seconds",
            "oldest_prefill_seconds",
            "http_body_reserved_bytes",
            "image_buffer_reserved_bytes",
        }
        self.assertTrue(active.issubset(sc.ACTIVE))
        self.assertIn("inputs", sc.SCENARIOS)
        self.assertEqual(sc.SCENARIOS["inputs"][1].count("--max-preparing"), 1)

    def test_queued_pixels_charge_the_worker_until_consumed(self):
        _, opts = sc.SCENARIOS["frames"]
        self.assertEqual(opts[opts.index("--max-image-buffer-bytes") + 1], str(64 * 64 * 3))
        samples = {
            ("image_buffer_limit_bytes", ()): 12288,
            ("image_buffer_reserved_bytes", ()): 12288,
            ("image_buffer_rejections_total", ()): 2,
        }
        self.assertFalse(sc.frames_recovered(samples))
        samples[("image_buffer_reserved_bytes", ())] = 0
        self.assertTrue(sc.frames_recovered(samples))
        samples[("image_buffer_rejections_total", ())] = 1
        self.assertFalse(sc.frames_recovered(samples))

    def test_pixel_limit_probe_has_one_valid_rgb_frame_and_an_oversize_pair(self):
        import base64
        import struct
        import zlib

        for count in (1, 2):
            body = sc.visual(count)
            images = [i for i in body["messages"][0]["content"] if i["type"] == "image_url"]
            self.assertEqual(len(images), count)
            self.assertFalse(body["stream"])
            for i in images:
                url = i["image_url"]["url"]
                self.assertTrue(url.startswith("data:image/png;base64,"))
                raw = base64.b64decode(url.split(",")[1], validate=True)
                self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
                self.assertEqual(struct.unpack(">II", raw[16:24]), (64, 64))
                pos = 8
                while pos < len(raw):
                    n = struct.unpack(">I", raw[pos : pos + 4])[0]
                    checksum = struct.unpack(">I", raw[pos + 8 + n : pos + 12 + n])[0]
                    self.assertEqual(zlib.crc32(raw[pos + 4 : pos + 8 + n]), checksum)
                    pos += n + 12
                self.assertEqual(pos, len(raw))
        with self.assertRaises(ValueError):
            sc.visual(0)

    async def test_waiting_is_bounded_and_checks_predicate(self):
        polls = iter([2, 4, 6])

        async def poll():
            return next(polls)

        self.assertEqual(await sc.wait_for(poll, lambda n: n > 3, 1), 4)

        async def stuck():
            await asyncio.Event().wait()

        with self.assertRaises(TimeoutError):
            await sc.wait_for(stuck, bool, 0.02)

    def test_completed_requires_all_tokens(self):
        row = {"n": 1024, "m": 128, "reason": "length"}
        sc.complete(row, 128)
        for field, value in (("n", 1), ("m", 127), ("reason", "stop")):
            with self.assertRaises(ValueError):
                sc.complete(dict(row, **{field: value}), 128)


class ChildTests(unittest.IsolatedAsyncioTestCase):
    async def test_foreground_service_always_exits_even_on_failure(self):
        import sys
        import tempfile
        from unittest.mock import patch

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("subprocess.check_output", return_value=b"") as driver,
        ):
            target = Path(tmp) / "child.log"
            with self.assertRaisesRegex(RuntimeError, "test exception"):
                async with sc.matrix.server_process(
                    [sys.executable, "-c", "import time; time.sleep(60)"], target, 0
                ) as process:
                    self.assertIsNone(process.returncode)
                    raise RuntimeError("test exception")
            self.assertTrue(target.exists())
            self.assertIsNotNone(process.returncode)
            driver.assert_called_once()

    async def test_do_not_touch_a_busy_device(self):
        import tempfile
        from unittest.mock import patch

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("subprocess.check_output", return_value=b"6443\n"),
        ):
            target = Path(tmp) / "child.log"
            with self.assertRaisesRegex(RuntimeError, "GPU already active"):
                async with sc.matrix.server_process(["never-start"], target, 0):
                    self.fail("unexpected service")
            self.assertFalse(target.exists())


class TransportLimits(unittest.TestCase):
    def test_body_budget_recovery_requires_a_release_and_one_refusal(self):
        _, args = sc.SCENARIOS["uploads"]
        for flag in ("--max-request-bytes", "--max-buffered-bytes"):
            self.assertEqual(args[args.index(flag) + 1], "8192")
        state = {
            ("http_body_reserved_bytes", ()): 0,
            ("http_body_rejections_total", ()): 1,
            ("http_body_limit_bytes", ()): 8192,
        }
        self.assertTrue(sc.upload_recovered(state))
        for key in state:
            sample = dict(state)
            sample[key] += 1
            self.assertFalse(sc.upload_recovered(sample))

    def test_connections_and_headroom_recover_without_inference_ingress(self):
        _, args = sc.SCENARIOS["transport"]
        self.assertEqual(args[args.index("--max-http-connections") + 1], "2")
        self.assertIn("--header-timeout-ms", args)
        self.assertIn("--write-timeout-ms", args)
        state = {
            (name, ()): value
            for name, value in {
                "max_http_connections": 2,
                "http_connections": 1,
                "http_rejections_total": 1,
                "http_header_timeouts_total": 1,
                "http_write_timeouts_total": 0,
                "requests_in_flight": 0,
            }.items()
        }
        self.assertTrue(sc.transport_recovered(state))
        for key in state:
            sample = dict(state)
            sample[key] += 1
            self.assertFalse(sc.transport_recovered(sample))


class WebsocketLimits(unittest.TestCase):
    def test_scoped_websocket_metrics(self):
        _, options = sc.SCENARIOS["sockets"]
        self.assertEqual(options[options.index("--max-websockets") + 1], "1")
        self.assertIn("--ws-session-bytes", options)
        self.assertIn("--ws-idle-timeout-ms", options)
        state = {
            (name, ()): value
            for name, value in {
                "max_websockets": 1,
                "websocket_connections": 0,
                "websocket_rejections_total": 1,
                "websocket_session_limits_total": 1,
                "websocket_idle_timeouts_total": 1,
                "websocket_write_timeouts_total": 0,
            }.items()
        }
        self.assertTrue(sc.realtime_recovered(state))
        for key in state:
            sample = dict(state)
            sample[key] += 1
            self.assertFalse(sc.realtime_recovered(sample))


class ManagementListener(unittest.TestCase):
    def test_admin_binding_is_explicit_local_and_distinct(self):
        a = SimpleNamespace(
            binary=Path("bin/live"),
            model=Path("fp8"),
            draft=Path("draft"),
            image=None,
            depth=3,
            kv="bf16",
        )
        self.assertNotIn("--admin-listen", sc.command(a, 9899, []))
        _, opts = sc.SCENARIOS["admin"]
        cmd = sc.command(a, 9899, opts, 9900)
        self.assertEqual(cmd[cmd.index("--admin-listen") + 1], "127.0.0.1:9900")
        self.assertEqual(cmd[cmd.index("--max-http-connections") + 1], "1")
        for invalid in (0, -1, 9899, 65536):
            with self.assertRaises(ValueError):
                sc.command(a, 9899, [], invalid)

    def test_management_is_serving_despite_exhaustion(self):
        sample = {
            (k, ()): v
            for k, v in {
                "ready": 1,
                "worker_live": 1,
                "http_connections": 1,
                "max_http_connections": 1,
                "http_rejections_total": 1,
                "admin_connections": 1,
                "max_admin_connections": 16,
                "admin_rejections_total": 0,
            }.items()
        }
        self.assertTrue(sc.admin_saturated(sample))
        for key, value in sample.items():
            self.assertFalse(sc.admin_saturated({**sample, key: value + 1}))


class TokenAdmission(unittest.TestCase):
    def test_context_and_output_limits_have_separate_evidence(self):
        _, flags = sc.SCENARIOS["tokens"]
        for k, v in (("--max-seq-len", "1151"), ("--max-output-tokens", "129")):
            self.assertEqual(flags[flags.index(k) + 1], v)
        fields = {
            "max_seq_len": 1151,
            "max_output_tokens": 129,
            "context_limit_rejections_total": 1,
            "output_limit_rejections_total": 2,
        }
        sample = {(k, ()): v for k, v in fields.items()}
        self.assertTrue(sc.token_limits_checked(sample))
        for label, v in sample.items():
            self.assertFalse(sc.token_limits_checked({**sample, label: v + 1}))
