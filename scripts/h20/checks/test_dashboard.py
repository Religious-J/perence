import json
import unittest

import soak


class DashboardChecks(unittest.TestCase):
    def test_import_bindings_and_panel_geometry(self):
        board = json.loads((soak.DEPLOY / "grafana.json").read_text())
        self.assertIsNone(board["id"])
        self.assertEqual(board["__inputs"][0]["name"], "DS_PROMETHEUS")
        self.assertEqual(board["templating"]["list"][0]["name"], "instance")
        ids, used = set(), set()
        for p in board["panels"]:
            self.assertNotIn(p["id"], ids)
            ids.add(p["id"])
            g = p["gridPos"]
            self.assertLessEqual(g["x"] + g["w"], 24)
            for x in range(g["x"], g["x"] + g["w"]):
                for y in range(g["y"], g["y"] + g["h"]):
                    self.assertNotIn((x, y), used)
                    used.add((x, y))
            if p["type"] == "row":
                continue
            self.assertEqual(p["datasource"]["uid"], "${DS_PROMETHEUS}")
            for target in p["targets"]:
                self.assertIn('job="perence-h20"', target["expr"])
                self.assertIn('instance=~"${instance:regex}"', target["expr"])

    def test_queries_cover_latency_backpressure_gpu_steps_and_health(self):
        queries = soak.dashboard_queries()
        self.assertEqual(len(queries), len(set(queries)))
        self.assertGreaterEqual(len(queries), 40)
        expr = "\n".join(queries)
        self.assertNotIn("$", expr)
        for key in (
            "instance:perence_ttft_seconds:p95_5m",
            "instance:perence_tpot_seconds:p95_5m",
            "instance:perence_queue_seconds:p95_5m",
            "instance:perence_duration_seconds:p95_5m",
            "perence_prefill_resume_wait_seconds_bucket",
            "perence_inter_token_seconds_bucket",
            "perence_blocked_kv_requests",
            "perence_kv_admission_pauses_total",
            "perence_blocked_vision_requests",
            "perence_kv_headroom_tokens",
            "perence_max_output_tokens",
            "perence_max_seq_len",
            "perence_context_limit_rejections_total",
            "perence_output_limit_rejections_total",
            "perence_decode_step_seconds_bucket",
            "perence_prefill_ple_seconds_bucket",
            "perence_mixed_ple_seconds_bucket",
            "perence_decode_ple_seconds_bucket",
            "perence_mixed_step_seconds_bucket",
            "perence_http_body_reserved_bytes",
            "perence_image_buffer_limit_bytes",
            "perence_image_buffer_reserved_bytes",
            "perence_image_buffer_rejections_total",
            "perence_process_open_fds",
            "perence_process_resident_memory_bytes",
            "perence_process_cpu_seconds_total",
            "perence_process_major_faults_total",
            "perence_process_minor_faults_total",
            "perence_process_read_bytes_total",
            "perence_process_write_bytes_total",
            "perence_process_anonymous_memory_bytes",
            "perence_process_file_memory_bytes",
            "perence_cgroup_memory_cache_bytes",
            "perence_cgroup_memory_anonymous_bytes",
            "perence_cgroup_memory_limit_bytes",
            "perence_cgroup_cpu_throttled_periods_total",
            "perence_cgroup_oom_kills_total",
            "perence_server_info",
            "perence_startup_duration_seconds",
            "perence_queue_timeout_seconds",
            "perence_inference_timeout_seconds",
            "perence_worker_timeout_seconds",
            "perence_worker_live",
            "perence_vision_encode_seconds_bucket",
        ):
            self.assertIn(key, expr)

    def test_oom_panel_explains_both_counter_sources(self):
        board = json.loads((soak.DEPLOY / "grafana.json").read_text())
        [(panel, target)] = [
            (p, t)
            for p in board["panels"]
            for t in p.get("targets", [])
            if "perence_cgroup_oom_kills_total" in t["expr"]
        ]
        self.assertIn("memory.oom_control", panel["description"])
        self.assertIn("memory.events", panel["description"])
        self.assertNotIn("v2", target["legendFormat"])

    def test_cgroup_unavailable_is_explicit_and_typo_cannot_pass(self):
        s = {("cgroup_memory_cache_bytes", ()): 120}
        for name in (
            "cgroup_oom_kills_total",
            "cgroup_cpu_quota_cores",
            "process_swap_bytes",
            "process_major_faults_total",
            "process_minor_faults_total",
            "process_read_bytes_total",
            "process_write_bytes_total",
        ):
            self.assertTrue(soak.unavailable(f'perence_{name}{{job="perence-h20"}}', s))
        self.assertFalse(
            soak.unavailable(
                "rate(perence_cgroup_oom_kills_total[5m])", {("cgroup_oom_kills_total", ()): 0}
            )
        )
        for name in ("cgroup_memory_cache_bytes", "cgroup_cpu_typo", "worker_live"):
            self.assertFalse(soak.unavailable(f'perence_{name}{{job="perence-h20"}}', s))

    def test_linux_process_sample_must_be_fresh_and_healthy(self):
        good = {"age": 0.5, "rss": 1500, "threads": 5, "fds": 40, "errors": 0}
        soak.check_process(good)
        for k, v in [
            ("age", 31),
            ("age", -1),
            ("age", float("nan")),
            ("rss", 0),
            ("threads", 0),
            ("fds", 0),
            ("errors", 1),
            ("fds", float("inf")),
        ]:
            with self.subTest(k=k, v=v), self.assertRaises(ValueError):
                soak.check_process({**good, k: v})
