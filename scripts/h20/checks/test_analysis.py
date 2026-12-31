import json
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
