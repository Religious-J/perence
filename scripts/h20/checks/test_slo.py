import json
import unittest

import soak

import service_checks as sc


class ObjectiveChecks(unittest.TestCase):
    def test_joint_result_and_each_objective_are_checked_separately(self):
        self.assertIn("slo", sc.SCENARIOS)
        self.assertIn("slo_tight", sc.SCENARIOS)
        met = {
            "success": 3,
            "invalid": 1,
            "met": 3,
            "missed": 0,
            "empty": 0,
            "tokens": 161,
            "ttft": 0,
            "tpot": 0,
            "gap": 0,
            "duration": 0,
        }
        tight = dict(met, met=0, missed=3, tokens=0, ttft=3, duration=3)
        for strict, data in [(False, met), (True, tight)]:
            sc.check_slo(data, strict)
            for name in data:
                with self.assertRaises(ValueError):
                    sc.check_slo({**data, name: data[name] + 1}, strict)

    def test_opt_in_soak_checks_recording_rules_and_tight_thresholds(self):
        self.assertEqual(soak.slo_args(None), [])
        flags = soak.slo_args((400, 30, 200, 0))
        self.assertEqual(
            dict(zip(flags[::2], flags[1::2])),
            {
                "--slo-ttft-ms": "400",
                "--slo-tpot-ms": "30",
                "--slo-gap-ms": "200",
                "--slo-duration-ms": "0",
            },
        )
        for bad in [(0, 0, 0, 0), (10, -1, 5, 9), (500, 40, 100)]:
            with self.assertRaises(ValueError):
                soak.slo_args(bad)
        self.assertNotIn("PerenceGoodputDegraded", soak.rule_names())
        self.assertEqual(len(soak.rule_names(True) - soak.rule_names()), 4)
        self.assertIn("PerenceGoodputDegraded", soak.rule_names(True))
        self.assertIn(
            "instance:perence_good_tokens:rate5m", "\n".join(soak.dashboard_queries(True))
        )
        base = (soak.DEPLOY / "prometheus.yml").read_text()
        self.assertIn("slo.rules.yml", soak.scrape_config(base, 18733, True))
        self.assertNotIn("slo.rules.yml", soak.scrape_config(base, 18733))
        samples = {
            ("slo_enabled", ()): 1,
            ("slo_output_tokens_total", ()): 64,
            ("slo_requests_total", (("result", "met"),)): 2,
            ("slo_requests_total", (("result", "missed"),)): 2,
            ("slo_requests_total", (("result", "empty"),)): 0,
        }
        for objective, count in zip(("ttft", "tpot", "gap", "duration"), (2, 0, 1, 0)):
            samples["slo_misses_total", (("objective", objective),)] = count
        report = soak.audit_slo(samples, 4, 100)
        self.assertEqual((report["met"], report["missed"], report["tokens"]), (2, 2, 64))
        for key, value in [
            (("slo_enabled", ()), 0),
            (("slo_output_tokens_total", ()), 101),
            (("slo_requests_total", (("result", "met"),)), 1),
            (("slo_requests_total", (("result", "empty"),)), 1),
            (("slo_misses_total", (("objective", "ttft"),)), 0),
            (("slo_misses_total", (("objective", "tpot"),)), 3),
        ]:
            with self.assertRaises(ValueError):
                soak.audit_slo(samples | {key: value}, 4, 100)

    def test_optional_dashboard_is_scoped_to_each_target(self):
        board = json.loads((soak.DEPLOY / "grafana-slo.json").read_text())
        self.assertIsNone(board["id"])
        self.assertEqual(board["uid"], "perence-h20-slo")
        self.assertEqual(board["templating"]["list"][0]["name"], "instance")
        panels = board["panels"]
        self.assertEqual(len({x["id"] for x in panels}), len(panels))
        cells = set()
        exprs = []
        for p in panels:
            self.assertEqual(p["datasource"]["uid"], "${DS_PROMETHEUS}")
            g = p["gridPos"]
            self.assertLessEqual(g["x"] + g["w"], 24)
            for x in range(g["x"], g["x"] + g["w"]):
                for y in range(g["y"], g["y"] + g["h"]):
                    self.assertNotIn((x, y), cells)
                    cells.add((x, y))
            for target in p["targets"]:
                query = target["expr"]
                self.assertIn('job="perence-h20"', query)
                self.assertIn('instance=~"${instance:regex}"', query)
                exprs.append(query)
        for key in [
            "perence_slo_enabled",
            "perence_slo_threshold_seconds",
            "perence_slo_requests_total",
            "perence_slo_misses_total",
            "instance:perence_goodput:rate5m",
            "instance:perence_good_tokens:rate5m",
            "instance:perence_good_fraction:ratio5m",
            "instance:perence_serving:rate5m",
        ]:
            self.assertIn(key, "\n".join(exprs))
