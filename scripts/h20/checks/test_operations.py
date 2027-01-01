"""Diagnose the dedicated probe listener, worker mailbox and resource limits."""

import json
import re
import unittest

import acceptance
import soak


class OperationsChecks(unittest.TestCase):
    def test_admin_dashboard_scopes_all_series_to_one_listener_per_instance(self):
        board = json.loads((soak.DEPLOY / "grafana-ops.json").read_text())
        self.assertIsNone(board["id"])
        self.assertEqual(board["uid"], "perence-h20-ops")
        self.assertEqual(board["__inputs"][0]["name"], "DS_PROMETHEUS")
        selector = board["templating"]["list"][0]
        self.assertEqual(selector["name"], "instance")
        self.assertEqual(
            selector["query"],
            'label_values(perence_max_admin_connections{job="perence-h20"}, instance)',
        )
        ids, positions, metrics = set(), set(), set()
        for panel in board["panels"]:
            self.assertNotIn(panel["id"], ids)
            ids.add(panel["id"])
            self.assertTrue(panel["description"])
            self.assertEqual(panel["datasource"]["uid"], "${DS_PROMETHEUS}")
            g = panel["gridPos"]
            self.assertLessEqual(g["x"] + g["w"], 24)
            for x in range(g["x"], g["x"] + g["w"]):
                for y in range(g["y"], g["y"] + g["h"]):
                    self.assertNotIn((x, y), positions)
                    positions.add((x, y))
            targets = panel["targets"]
            self.assertEqual(len(targets), len({t["refId"] for t in targets}))
            for target in targets:
                q = target["expr"]
                self.assertIn('job="perence-h20"', q)
                self.assertIn('instance=~"${instance:regex}"', q)
                self.assertIn("{{instance}}", target["legendFormat"])
                for name in re.findall(r"\bperence_(\w+)", q):
                    if name.endswith("_total"):
                        self.assertRegex(q, r"(rate|increase)\(perence_")
                    metrics.add(name)
        self.assertTrue(
            {
                "admin_connections",
                "max_admin_connections",
                "admin_rejections_total",
                "admin_header_timeouts_total",
                "admin_write_timeouts_total",
                "admin_connection_errors_total",
                "admission_used",
                "admission_capacity",
                "waiting_vision_requests",
                "prepared_image_tokens_total",
                "max_source_pixels",
                "process_locked_memory_bytes",
                "process_swap_bytes",
                "process_sample_errors_total",
                "uptime_seconds",
            }
            <= metrics
        )

    def test_ops_queries_are_independent_of_joint_objectives(self):
        for slo in (False, True):
            base = soak.dashboard_queries(slo)
            extended = soak.dashboard_queries(slo, ops=True)
            self.assertNotIn("perence_admin_connections", "\n".join(base))
            self.assertIn("perence_admin_connections", "\n".join(extended))
            self.assertTrue(set(base) < set(extended))
            self.assertEqual(len(set(extended)), len(extended))
            self.assertNotIn("$", "\n".join(extended))
            self.assertFalse(soak.unavailable("perence_admin_connections", {}))

    def test_acceptance_checks_the_recorded_dashboard_set(self):
        old = {
            "healthy_rules": len(soak.rule_names(False)),
            "dashboard_queries": len(soak.dashboard_queries()),
            "up": 1,
            "worker": 1,
            "alerts": [],
        }
        acceptance.check_monitoring(old, False, False)
        current = dict(
            old, ops_dashboard=True, dashboard_queries=len(soak.dashboard_queries(ops=True))
        )
        acceptance.check_monitoring(current, False, True, separate_admin=True)
        for bad in (
            dict(old, ops_dashboard=True),
            dict(current, ops_dashboard=False),
            dict(current, ops_dashboard=1),
            dict(current, ops_dashboard="yes"),
        ):
            with self.assertRaises(ValueError):
                acceptance.check_monitoring(bad, False, False, separate_admin=True)
        with self.assertRaises(ValueError):
            acceptance.check_monitoring(current, False, False, separate_admin=False)
