import json
import shutil
import tempfile
import unittest
from pathlib import Path

import analysis as a


class Analysis(unittest.TestCase):
    def test_splits(self):
        def piece(x, y):
            return {
                "segments": [[x, y]],
                "mixed_rows": y - x,
                "batch": 1,
                "emitted": int(y == 10),
                "packed": 1,
                "elapsed_us": 100,
            }

        parts = [piece(0, 8)] * 3 + [piece(8, 10)] * 3
        r = a.schedule(parts, 3, 10, 1)
        self.assertEqual(r["incomplete_peak"], 3)
        self.assertEqual(r["fragments"], 6)
        self.assertEqual(r["longest_incomplete_run"], 3)
        self.assertEqual(r["mixed_s"], 0.0006)
        for bad in [
            parts[:-1],
            parts[3:] + parts[:3],
            parts + [parts[-1]],
            parts[:-1] + [piece(4, 10)],
            parts[:-1] + [piece(8, 11)],
        ]:
            self.assertRaises(ValueError, a.schedule, bad, 3, 10, 1)

    def test_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {
                "row": False,
                "depth": 3,
                "kv": "bf16",
                "rounds": 1,
                "timings": True,
                "cases": "1:4,2:4",
                "input_len": 1024,
                "output_len": 128,
            }
            (root / "config.json").write_text(json.dumps(cfg))
            for c in (1, 2):
                dest = root / f"r1_c{c}"
                dest.mkdir()
                rows = [
                    {
                        "prompt": str(i),
                        "index": i,
                        "output_sha": str(i),
                        "worker": i % c,
                        "n": 1024,
                        "m": 128,
                        "reason": "length",
                        "ttft_ms": 10.0 + i,
                        "tpot_ms": 2.0,
                        "gap_ms": 5.0,
                        "e2e_ms": 300.0 + i,
                        "spec": None,
                    }
                    for i in range(4)
                ]
                trace = [
                    {
                        "segments": [[0, 1024]],
                        "prefill": 1024,
                        "elapsed_us": 555,
                        "packed": 1,
                        "emitted": 128,
                    }
                ] * 4
                for name, value in (
                    ("rows", {"seconds": 1, "rows": rows}),
                    ("trace", trace),
                    ("summary", a.matrix.summary(rows, c, 4, 1, 1024, 128)),
                ):
                    (dest / (name + ".json")).write_text(json.dumps(value))
            data = list(a.grid(root))
            self.assertEqual([x["c"] for x in data], [1, 2])
            self.assertEqual(data[1]["fragments"], 4)
            self.assertEqual(data[1]["steps"], 4)
            self.assertEqual(data[1]["tps"], 512.0)
            self.assertEqual(a.match(root, root, 1, 2)["same"], 4)
            self.assertRaises(ValueError, a.match, root, root, 1, 2, subset=5)
            self.assertEqual(a.summarize(data)[1]["ttft50"], 11.5)
            # Same basename in separate build directories must never silently
            # merge the two binaries or discard a failed round.
            second = Path(tmp) / "after"
            second.mkdir()
            for child in (root / "r1_c1", root / "r1_c2"):
                shutil.copytree(child, second / child.name)
            other_cfg = second / "config.json"
            other_cfg.write_text(json.dumps(cfg | {"binary": "new"}))
            rows_path = second / "r1_c1" / "rows.json"
            values = a.load(rows_path)
            values["rows"][0]["output_sha"] = "different"
            values["seconds"] = 0.8
            rows_path.write_text(json.dumps(values))
            (rows_path.parent / "summary.json").write_text(
                json.dumps(a.matrix.summary(values["rows"], 1, 4, 0.8, 1024, 128))
            )
            result = a.compare(root, second)
            self.assertEqual([r["c"] for r in result], [1, 2])
            self.assertEqual(result[0]["same"], 3)
            self.assertEqual(result[0]["compared"], 4)
            self.assertEqual(result[0]["tps_before"], 512)
            self.assertEqual(result[0]["tps_after"], 640)
            self.assertAlmostEqual(result[0]["tps_pct"], 25.0)
            self.assertEqual(result[1]["ttft95_pct"], 0.0)
            self.assertRaises(ValueError, a.summarize, data + data)
            for change in [
                {"kv": "fp8"},
                {"rounds": 2},
                {"row": True},
                {"start": 50},
                {"depth": 0},
                {"cases": "2:4"},
                {"timings": False},
                {"extra": ["--timings"]},
                {"skip_warm_batch": True},
            ]:
                other_cfg.write_text(json.dumps(cfg | change))
                self.assertRaises(ValueError, a.compare, root, second)
            other_cfg.write_text(json.dumps(cfg))
            values["rows"][0]["prompt"] = "changed"
            rows_path.write_text(json.dumps(values))
            self.assertRaises(ValueError, a.compare, root, second)
            # Two repetitions must preserve integer folder keys and total
            # counts, even though their arithmetic median may be fractional.
            values["rows"][0]["prompt"] = "0"
            rows_path.write_text(json.dumps(values))
            for folder in (root, second):
                (folder / "config.json").write_text(json.dumps(cfg | {"rounds": 2}))
                for c in [1, 2]:
                    shutil.copytree(folder / f"r1_c{c}", folder / f"r2_c{c}")
            pair = a.compare(root, second)[0]
            self.assertEqual((pair["same"], pair["compared"]), (6, 8))
            self.assertIsInstance(pair["c"], int)
            self.assertIsInstance(pair["depth"], int)
            summary = dest / "summary.json"
            summary.write_text(json.dumps(a.load(summary) | {"tps": 500.0}))
            self.assertRaises(ValueError, a.read, root, 1, 2)

    def test_stalls(self):
        r = a.window(
            [
                {"start_ms": i, "ttft_ms": 100 + i, "e2e_ms": 600 + i, "tpot_ms": 2}
                for i in range(11)
            ],
            4,
        )
        self.assertEqual(r["first_ttft50"], 101.5)
        self.assertEqual(r["remaining_ttft50"], 107.0)
        self.assertEqual(r["first_ttft_max"], 103.0)


if __name__ == "__main__":
    unittest.main()
