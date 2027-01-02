import unittest
from types import SimpleNamespace

from aiohttp.test_utils import TestClient, TestServer
from prometheus_client.parser import text_string_to_metric_families

import gpu_metrics as gm

DEVICE = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"


class FakeNVML:
    NVML_TEMPERATURE_GPU = 0
    NVML_CLOCK_SM = 1
    NVML_MEMORY_ERROR_TYPE_UNCORRECTED = 2
    NVML_VOLATILE_ECC = 3

    class NVMLError(Exception):
        pass

    class NVMLError_NotSupported(NVMLError):
        pass

    def nvmlDeviceGetHandleByUUID(self, uuid):
        if uuid != DEVICE:
            raise AssertionError(uuid)
        return 16

    def nvmlDeviceGetUUID(self, d):
        return DEVICE

    def nvmlDeviceGetMigMode(self, d):
        return [0, 0]

    def nvmlDeviceGetMemoryInfo(self, d):
        return SimpleNamespace(total=128, used=72, free=56)

    def nvmlDeviceGetUtilizationRates(self, d):
        return SimpleNamespace(gpu=73, memory=40)

    def nvmlDeviceGetTemperature(self, d, kind):
        return 69

    def nvmlDeviceGetPowerUsage(self, d):
        return 298200

    def nvmlDeviceGetEnforcedPowerLimit(self, d):
        return 500000

    def nvmlDeviceGetClockInfo(self, d, kind):
        return 1980

    def nvmlDeviceGetTotalEccErrors(self, d, kind, scope):
        return 2


def parse(text):
    samples = [s for f in text_string_to_metric_families(text) for s in f.samples]
    if any(s.labels for s in samples):
        raise AssertionError("unexpected labels")
    return {s.name: s.value for s in samples}


class Hardware(unittest.TestCase):
    def test_only_explicit_full_gpu_uuid(self):
        n = FakeNVML()
        for bad in ["0", "", "GPU-aaaa", "MIG-" + DEVICE, DEVICE + "\n", DEVICE + "1"]:
            with self.assertRaises(ValueError):
                gm.validate_uuid(bad)
        self.assertEqual(gm.validate_uuid(DEVICE), DEVICE)
        self.assertEqual(gm.device(n, DEVICE), 16)
        n.nvmlDeviceGetUUID = lambda d: DEVICE.upper()
        with self.assertRaises(ValueError):
            gm.device(n, DEVICE)
        n.nvmlDeviceGetUUID = lambda d: DEVICE
        n.nvmlDeviceGetMigMode = lambda d: [1, 0]
        with self.assertRaises(ValueError):
            gm.device(n, DEVICE)

    def test_units_and_optional_features(self):
        n = FakeNVML()
        self.assertEqual(
            gm.sample(n, 16),
            {
                "utilization_ratio": 0.73,
                "memory_busy_ratio": 0.4,
                "memory_total_bytes": 128,
                "memory_used_bytes": 72,
                "clock_sm_hertz": 1980000000,
                "temperature_celsius": 69,
                "power_watts": 298.2,
                "power_limit_watts": 500,
                "uncorrected_ecc_errors_total": 2,
            },
        )

        def absent(*args):
            raise n.NVMLError_NotSupported()

        n.nvmlDeviceGetTotalEccErrors = absent
        self.assertNotIn("uncorrected_ecc_errors_total", gm.sample(n, 16))
        n.nvmlDeviceGetPowerUsage = lambda d: float("inf")
        with self.assertRaises(ValueError):
            gm.sample(n, 16)
        n = FakeNVML()
        n.nvmlDeviceGetUtilizationRates = lambda d: SimpleNamespace(gpu=101, memory=40)
        with self.assertRaises(ValueError):
            gm.sample(n, 16)
        n = FakeNVML()
        n.nvmlDeviceGetMemoryInfo = lambda d: SimpleNamespace(total=0, used=3)
        with self.assertRaises(ValueError):
            gm.sample(n, 16)

    def test_stuck_reads_do_not_make_old_values_look_current(self):
        store = gm.Cache()
        self.assertEqual(
            parse(store.render(1)),
            {"perence_gpu_sample_errors_total": 0, "perence_gpu_sample_ok": 0},
        )
        value = gm.sample(FakeNVML(), 16)
        store.publish(2, value)
        del value["memory_used_bytes"]
        ok = parse(store.render(5))
        self.assertEqual(ok["perence_gpu_memory_used_bytes"], 72)
        self.assertEqual(ok["perence_gpu_sample_age_seconds"], 3)
        self.assertEqual(ok["perence_gpu_sample_ok"], 1)
        self.assertNotIn(DEVICE, store.render(5))
        stale = parse(store.render(28))
        self.assertNotIn("perence_gpu_memory_used_bytes", stale)
        self.assertEqual(stale["perence_gpu_sample_ok"], 0)
        store.publish(29, None)
        err = parse(store.render(29))
        self.assertEqual(err["perence_gpu_sample_age_seconds"], 27)
        self.assertEqual(err["perence_gpu_sample_errors_total"], 1)
        store.publish(30, gm.sample(FakeNVML(), 16))
        store.publish(31, None)
        self.assertNotIn("perence_gpu_memory_used_bytes", parse(store.render(32)))
        store.publish(33, gm.sample(FakeNVML(), 16))
        self.assertEqual(parse(store.render(34))["perence_gpu_sample_ok"], 1)


class Endpoints(unittest.IsolatedAsyncioTestCase):
    async def test_ready_requires_a_fresh_sample(self):
        import time

        cache = gm.Cache()
        async with TestClient(TestServer(gm.make_app(cache))) as client:
            self.assertEqual((await client.get("/readyz")).status, 503)
            self.assertEqual((await client.get("/livez")).status, 200)
            self.assertEqual((await client.get("/v1/models")).status, 404)
            self.assertEqual((await client.post("/metrics")).status, 405)
            cache.publish(time.monotonic(), gm.sample(FakeNVML(), 16))
            self.assertEqual((await client.get("/readyz")).status, 200)
            r = await client.get("/metrics")
            self.assertEqual(r.status, 200)
            self.assertEqual(r.content_type, "text/plain")
            self.assertEqual(parse(await r.text())["perence_gpu_utilization_ratio"], 0.73)


class Integration(unittest.TestCase):
    def test_reconnect_and_stop_only_on_request(self):
        n = FakeNVML()
        cache = gm.Cache()

        class Stop:
            attempts = 0

            def is_set(self):
                return self.attempts > 1

            def wait(self, delay):
                self.attempts += 1
                if self.attempts == 1:
                    n.nvmlDeviceGetMemoryInfo = lambda d: SimpleNamespace(used=4, total=8)

        def transient(d):
            raise n.NVMLError("never expose device details")

        n.nvmlDeviceGetMemoryInfo = transient
        from unittest.mock import patch

        with patch("sys.stderr") as err:
            gm.poll(n, DEVICE, cache, Stop())
        self.assertNotIn("never expose", str(err.mock_calls))
        state = cache.snapshot(cache.at)
        self.assertEqual(state["sample_errors_total"], 1)
        self.assertEqual(state["sample_ok"], 1)
        self.assertEqual(state["memory_total_bytes"], 8)

    def test_separate_hardware_job_panels_and_rule_files(self):
        import json
        from pathlib import Path

        deploy = Path(__file__).resolve().parents[3] / "deploy/h20"
        cfg = (deploy / "prometheus-gpu.yml").read_text()
        self.assertIn("127.0.0.1:9401", cfg)
        self.assertIn("gpu.rules.yml", cfg)
        self.assertNotIn("gpu.rules.yml", (deploy / "prometheus.yml").read_text())
        board = json.loads((deploy / "grafana-gpu.json").read_text())
        self.assertNotEqual(board["uid"], "perence-h20")
        queries = [t["expr"] for p in board["panels"] for t in p.get("targets", [])]
        self.assertTrue(
            all(
                'job="perence-h20-gpu"' in q and 'instance=~"${instance:regex}"' in q
                for q in queries
            )
        )
        for k in gm.HELP:
            self.assertTrue(any("perence_gpu_" + k + "{" in q for q in queries), k)
        rules = (deploy / "gpu.rules.yml").read_text()
        for alert in [
            "PerenceGpuExporterUnavailable",
            "PerenceGpuSampleFailed",
            "PerenceGpuUncorrectedEcc",
            "PerenceGpuFramebufferPressure",
        ]:
            self.assertIn("- alert: " + alert, rules)
