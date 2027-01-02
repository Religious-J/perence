"""Nsight node accounting must conserve time and reject unexpected layouts."""

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import nsys_decode as n


def target():
    names = ["decode_embeddings"]
    for layer in range(40):
        attn = ["save_heads", "attend", "merge"] if layer % 4 == 3 else ["conv_gate", "step"]
        names += ["norm", "hc_up", "qkv", *attn, "out"]
        names += ["norm", "up", "router", "gate_up", "down"]
        if layer == 0:
            names.append("hc_add")
    return names + ["norm", "up", "lm", "max_word"]


def fake(names):
    return [
        n.Kernel(i * 1000, i * 1000 + (1300 if i < len(names) - 1 else 600), name)
        for i, name in enumerate(names)
    ]


class Decode(unittest.TestCase):
    def test_group_ranges_count_only_once_and_preserve_all_40_layers(self):
        names = target()
        nodes = fake(names)
        parts = n.attribute(nodes)
        self.assertEqual(parts["hc"], 162)
        self.assertEqual(parts["route"], 40)
        self.assertEqual(parts["qsa_core"], 30)
        self.assertEqual(parts["gdn_core"], 60)
        self.assertEqual(parts["moe_gate"], 40)
        self.assertEqual(parts["moe_down"], 40)
        self.assertEqual(parts["other"], 2)
        self.assertAlmostEqual(parts["head"], 1.6)
        self.assertAlmostEqual(sum(parts[k] for k in n.FIELDS), len(names) - 0.4)
        self.assertEqual(parts["nodes"], len(names))
        self.assertLess(parts["span"], sum(e.end - e.start for e in nodes) / 1000)

    def test_missing_kernel_or_second_stream_is_not_silently_attributed(self):
        nodes = fake(target())
        for name in ("hc_add", "norm", "up", "conv_gate", "save_heads", "merge", "down", "gate_up"):
            broken = nodes.copy()
            index = target().index(name)
            broken[index] = broken[index]._replace(name="unknown")
            self.assertRaises(ValueError, n.attribute, broken)
        nodes[5] = nodes[5]._replace(stream=1)
        self.assertRaises(ValueError, n.attribute, nodes)
        self.assertRaises(ValueError, n.attribute, [])

    def test_boundaries_drop_prompt_and_following_draft(self):
        names = (["embeddings", "max_word"] + target() + ["draft"] + target() + ["draft"]) * 2
        nodes = fake(names)
        pairs = n.target_indices(nodes, [2, 2])
        self.assertEqual(len(pairs), 4)
        for a, b in pairs:
            self.assertEqual([x.name for x in nodes[a:b]], target())
        self.assertRaises(ValueError, n.target_indices, nodes, [2, 1])
        self.assertRaises(
            ValueError, n.target_indices, fake(["embeddings", "decode_embeddings"]), [1]
        )
        self.assertRaises(ValueError, n.target_indices, [], [])

    def test_decode_rows_exclude_initializer_and_require_full_outputs(self):
        events = [
            {"elapsed_us": 1, "prefill": 1024},
            {"elapsed_us": 1, "batch": 1, "drafted": 3, "emitted": 2},
        ]
        self.assertEqual(
            n.decode_steps([events[0]] + [events[1]] * 63 + [dict(events[1], emitted=1)])[-1][
                "emitted"
            ],
            1,
        )
        self.assertRaises(ValueError, n.decode_steps, events)
        self.assertRaises(
            ValueError, n.decode_steps, [events[0]] + [dict(events[1], batch=2, emitted=1)] * 127
        )

    def test_minimal_sqlite_and_filter_short_verification(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ks = fake(["embeddings", "max_word"] + target() + ["draft"] + target())
            db = sqlite3.connect(root / "node.sqlite")
            db.executescript(
                "create table StringIds(id integer,value text);"
                "create table CUPTI_ACTIVITY_KIND_KERNEL(start integer,end integer,shortName integer,streamId integer);"
            )
            for i, k in enumerate(ks):
                db.execute("insert into StringIds values(?,?)", (i, k.name))
                db.execute(
                    "insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,?,?)", (k.start, k.end, i, 0)
                )
            db.commit()
            db.close()
            trace = {
                "rows": [{"steps": [{"drafted": 3, "emitted": 2}, {"drafted": 0, "emitted": 1}]}]
            }
            (root / "trace.json").write_text(json.dumps(trace))
            data = n.report(root)
            self.assertEqual(len(data), 1)
            self.assertEqual(data[0]["step"], 0)
            self.assertEqual(data[0]["emitted"], 2)
            trace["rows"][0]["steps"][0]["drafted"] = 0
            (root / "trace.json").write_text(json.dumps(trace))
            self.assertEqual(len(n.report(root)), 2)
