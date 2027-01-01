import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import acceptance as ac
import arrival
import soak

import audit_prom as ap
import service_checks as sc


class TestAcceptance(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.base = Path(d.name)

    def test_growth_budgets_apply_to_tail_windows_and_require_samples(self):
        stats = {
            "anon_kib": {"tail_delta": 2048},
            "gpu_mib": {"tail_delta": 1},
            "fds": {"tail_delta": 0},
        }
        ac.check_drift(stats, 2, 1, 0)
        for budgets in [
            (1, None, None),
            (None, 0, None),
            (None, None, -1),
            (float("nan"), None, None),
        ]:
            with self.assertRaises(ValueError):
                ac.check_drift(stats, *budgets)
        stats["fds"]["tail_delta"] = None
        ac.check_drift(stats, 2, None, None)
        with self.assertRaises(ValueError):
            ac.check_drift(stats, 2, None, 4)

    def test_incomplete_arrival_series_and_client_drops_cannot_pass(self):
        tmp = self.base
        rows = [
            {
                "index": 0,
                "lag_ms": 1,
                "status": "success",
                "n": 1024,
                "m": 128,
                "reason": "length",
                "ttft_ms": 3,
                "tpot_ms": 2,
                "gap_ms": 4,
                "e2e_ms": 257,
            },
            {"index": 1, "status": "client_drop", "lag_ms": 10},
        ]
        report = arrival.summary(rows, 2, 1, 100, 50)
        report.update(
            rate=2.0, peak_clients=1, client_limit=1, burst=1, slo_ttft_ms=100, slo_tpot_ms=50
        )
        (tmp / "summary.json").write_text(json.dumps([report]))
        (tmp / "0").mkdir()
        (tmp / "0" / "rows.json").write_text(json.dumps(rows))
        with self.assertRaises(FileNotFoundError):
            ac.arrivals(tmp, 0.5)
        arrival.completed(tmp, [2.0], 2)
        result = ac.arrivals(tmp, 0.5)
        self.assertEqual(result["worst_attainment"], 0.5)
        with self.assertRaises(ValueError):
            ac.arrivals(tmp, 0.51)
        with self.assertRaises(ValueError):
            ac.arrivals(tmp, 1.1)
        report["met"] = 2
        (tmp / "summary.json").write_text(json.dumps([report]))
        with self.assertRaises(ValueError):
            ac.arrivals(tmp, 0.5)
        report["met"] = 1
        (tmp / "summary.json").write_text(json.dumps([report]))
        record = json.loads((tmp / "result.json").read_text())
        for wrong in ({"rates": [2, 3]}, {"exit": 1}, {"count": 3}):
            (tmp / "result.json").write_text(json.dumps(record | wrong))
            with self.assertRaises(ValueError):
                ac.arrivals(tmp, None)

    def test_soak_proves_each_wave_and_idle_recovery(self):
        events = []
        for i in range(8):
            tasks = soak.plan(8, i)
            n = sum(t.limit for t in tasks if not t.cancel)
            events.append(
                {
                    "wave": i,
                    "success": 15,
                    "cancelled": 1,
                    "seconds": 2.0,
                    "successful_tps": n / 2,
                    "tokens": n,
                    "emitted": n + 1,
                    "rss_kib": 40,
                    "anon_kib": 10,
                    "gpu_mib": 64,
                    "fds": 9,
                }
            )
        generation = sum(e["tokens"] for e in events)
        prompt = sum(t.length for i in range(8) for t in soak.plan(8, i) if not t.cancel)
        r = {
            "waves": 8,
            "concurrency": 8,
            "seconds": 16.7,
            "exit": 0,
            "recovered": True,
            "success": 120,
            "cancelled": 8,
            "invalid": 8,
            "tokens": generation,
            "emitted": generation + 8,
            "resources": soak.drift(events),
        }
        vals = dict.fromkeys(sc.ACTIVE, 0)
        vals.update(
            ready=1,
            worker_live=1,
            kv_free_tokens=2048,
            kv_capacity_tokens=2048,
            kv_headroom_tokens=2048,
            prompt_tokens_total=prompt,
            generation_tokens_total=generation,
            emitted_tokens_total=generation + 8,
            cached_tokens_total=0,
            stalled_responses_total=0,
            blocked_kv_requests=0,
            blocked_vision_requests=0,
        )
        metrics = {(k, ()): v for k, v in vals.items()}
        for status in ap.OUTCOMES:
            metrics["requests_total", (("operation", "chat"), ("outcome", status))] = r.get(
                status, 0
            )
        ac.check_soak(r, events, metrics)
        for key, v in [
            ("waves", 9),
            ("success", 121),
            ("emitted", generation),
            ("seconds", 0.4),
            ("exit", 2),
            ("recovered", False),
            ("resources", {}),
        ]:
            with self.assertRaises(ValueError):
                ac.check_soak(r | {key: v}, events, metrics)
        for key, v in [
            ("kv_headroom_tokens", 0),
            ("running_requests", 1),
            ("generation_tokens_total", 1),
        ]:
            with self.assertRaises(ValueError):
                ac.check_soak(r, events, metrics | {(key, ()): v})
        broken = copy.deepcopy(events)
        broken[2]["wave"] = 4
        with self.assertRaises(ValueError):
            ac.check_soak(r, broken, metrics)

    def test_identity_monitoring_and_enabled_goals(self):
        path = self.base / "binary"
        path.write_bytes(b"built")
        cfg = {"binary": hashlib.sha256(b"built").hexdigest()}
        ac.check_binary(cfg, path)
        path.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            ac.check_binary(cfg, path)
        data = {
            "up": 1,
            "worker": 1,
            "healthy_rules": len(soak.rule_names(True)),
            "dashboard_queries": len(soak.dashboard_queries(True)),
            "alerts": [],
        }
        ac.check_monitoring(data, True, True)
        ac.check_monitoring(data | {"alerts": ["A"]}, True, False)
        for bad in (
            {"up": 0},
            {"worker": 0},
            {"healthy_rules": 1},
            {"dashboard_queries": 2},
            {"alerts": ["A"]},
        ):
            with self.assertRaises(ValueError):
                ac.check_monitoring(data | bad, True, True)
        with self.assertRaises(ValueError):
            ac.check_monitoring(None, False, False)
