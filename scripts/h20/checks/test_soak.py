import unittest
from pathlib import Path

import soak


class TestSoak(unittest.TestCase):
    def test_plans_keep_caps_and_mix_cancellations_with_complete_streams(self):
        for c in [1, 8, 32, 64]:
            attempts = soak.plan(c, 4)
            self.assertEqual(len(attempts), 2 * c)
            self.assertEqual(len({r.index for r in attempts}), 2 * c)
            self.assertTrue(all(0 <= r.index < 128 for r in attempts))
            self.assertGreater(sum(not r.cancel for r in attempts), c)
            if c >= 8:
                self.assertTrue(any(r.cancel for r in attempts))
                self.assertGreaterEqual(len({r.length for r in attempts}), 3)
            self.assertEqual(attempts, soak.plan(c, 4))
            self.assertNotEqual(attempts, soak.plan(c, 5))
        for c in [0, 65]:
            with self.assertRaises(ValueError):
                soak.plan(c, 1)

    def test_audit_rejects_missing_events_cancel_leaks_and_mismatched_usage(self):
        row = {"cancelled": False, "m": 83, "n": 1024}
        batch = [row, dict(row, m=22, n=512), {"cancelled": True}]
        delta = {
            "success": 2,
            "cancelled": 1,
            "error": 0,
            "invalid": 1,
            "queue_timeout": 0,
            "inference_timeout": 0,
            "overloaded": 0,
            "unavailable": 0,
            "prompt_tokens_total": 1536,
            "generation_tokens_total": 105,
            "emitted_tokens_total": 108,
            "stalled_responses_total": 0,
            "cached_tokens_total": 0,
        }
        report = soak.audit_wave(batch, delta)
        self.assertEqual(report["success"], 2)
        self.assertEqual(report["tokens"], 105)
        self.assertEqual(report["cancelled"], 1)
        for key, value in delta.items():
            if key == "emitted_tokens_total":
                bad = dict(delta, emitted_tokens_total=104)
            else:
                bad = {**delta, key: value + 1}
            with self.subTest(key=key), self.assertRaises(ValueError):
                soak.audit_wave(batch, bad)

    def test_mapped_file_growth_is_separate_from_anonymous_memory(self):
        raw = "VmRSS:\t128 kB\nRssAnon: 57 kB\nRssFile: 70 kB\nRssShmem: 1 kB\nVmSwap: 0 kB\n"
        x = soak.proc_memory(raw)
        self.assertEqual(
            x, {"rss_kib": 128, "anon_kib": 57, "file_kib": 70, "shared_kib": 1, "swap_kib": 0}
        )
        self.assertEqual(soak.proc_memory("VmRSS: 32 kB\n"), {"rss_kib": 32})
        for bad in ["", "VmRSS: 32 MB", "VmRSS: -1 kB"]:
            with self.assertRaises(ValueError):
                soak.proc_memory(bad)
        points = [
            dict(x, rss_kib=128 + i, file_kib=70 + i, fds=4, gpu_mib=44000) for i in range(40)
        ]
        result = soak.drift(points)
        self.assertEqual(result["anon_kib"]["tail_delta"], 0)
        self.assertEqual(result["file_kib"]["tail_delta"], 20)
        del points[0]["file_kib"]
        self.assertNotIn("file_kib", soak.drift(points))

    def test_leak_summary_separates_warmup_from_growth(self):
        points = [{"rss_kib": 22, "fds": 20, "gpu_mib": 2048}] + [
            {"rss_kib": 100 + n, "fds": 6, "gpu_mib": 41462} for n in range(18)
        ]
        stats = soak.drift(points)
        self.assertEqual(stats["gpu_mib"]["tail_delta"], 0)
        self.assertEqual(stats["fds"]["high"], 20)
        self.assertEqual(stats["fds"]["tail_delta"], 0)
        self.assertGreater(stats["rss_kib"]["tail_delta"], 0)
        self.assertIsNone(soak.drift(points[:3])["rss_kib"]["tail_delta"])

    def test_sandboxed_prometheus_uses_one_private_target_and_local_rules(self):
        template = (Path(__file__).resolve().parents[3] / "deploy/h20/prometheus.yml").read_text()
        rendered = soak.scrape_config(template, 23017)
        self.assertIn("127.0.0.1:23017", rendered)
        self.assertIn("perence.rules.yml", rendered)
        self.assertIn("scrape_interval: 2s", rendered)
        self.assertNotIn("127.0.0.1:8000", rendered)
        for port in (0, 65536):
            with self.assertRaises(ValueError):
                soak.scrape_config(template, port)
        with self.assertRaises(ValueError):
            soak.scrape_config("bad example", 1)

    def test_prometheus_health_rejects_missing_series_and_failed_evaluations(self):
        rules = [{"health": "ok", "name": name} for name in sorted(soak.rule_names())]
        self.assertEqual(len(rules), 23)
        self.assertIn("PerenceCgroupAnonymousPressure", soak.rule_names())
        self.assertIn("PerenceCpuThrottling", soak.rule_names())
        self.assertIn("PerenceCgroupOomKilled", soak.rule_names())
        self.assertIn("PerenceSlowConsumers", soak.rule_names())
        self.assertIn("PerenceDescriptorPressure", soak.rule_names())
        soak.verify_group(rules, 1, 1)
        for args in [
            (rules, 0, 1),
            (rules, 1, 0),
            (rules[:-1], 1, 1),
            ([*rules[:-1], rules[0]], 1, 1),
            ([*rules[:-1], {"health": "ok", "name": "unrelated"}], 1, 1),
            ([*rules[:-1], {"health": "err"}], 1, 1),
        ]:
            with self.assertRaises(ValueError):
                soak.verify_group(*args)
