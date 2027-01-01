import argparse
import hashlib
import unittest
from pathlib import Path
from types import SimpleNamespace

import matrix as m


class Matrix(unittest.TestCase):
    def test_prompt_seed_and_spec_fields(self):
        tok = SimpleNamespace(
            encode=lambda s, **_: SimpleNamespace(ids=list(s)), decode=lambda ids: "".join(ids)
        )
        self.assertEqual(
            hashlib.sha256(m.prompt(tok, 1024, 0).encode()).hexdigest(),
            "e44f634a3a27dc27570d445005e1f73b972dc96949f7a992e27146ff273704ff",
        )
        details = {"checked_prediction_tokens": 4}
        self.assertEqual(m.details({"usage": {"completion_tokens_details": details}}), details)
        self.assertEqual(m.details({"sglext": {"spec_tokens_details": details}}), details)

    def test_commands(self):
        a = argparse.Namespace(
            binary=Path("bin/perence"),
            model=Path("tok"),
            image=None,
            draft=Path("df"),
            depth=3,
            kv="bf16",
            timings=False,
            extra=[],
        )
        c = m.command(a, 18343)
        self.assertEqual(
            c,
            [
                "bin/perence",
                "tok",
                "--direct-safetensors",
                "--host",
                "127.0.0.1",
                "--port",
                "18343",
                "--draft-model",
                "df",
                "--draft",
                "3",
                "--shortlist",
                "0",
                "--prefixes",
                "0",
                "--kv-dtype",
                "bf16",
            ],
        )
        a.image = Path("row.h8")
        c = m.command(a, 8811)
        self.assertNotIn("--draft-model", c)
        self.assertEqual(c[:3], ["bin/perence", "row.h8", "tok"])
        self.assertEqual(c[c.index("--draft") + 1], "3")
        a.depth = 0
        a.timings = True
        self.assertIn("--timings", m.command(a, 8811))
        a.image = None
        a.draft = None
        self.assertNotIn("--draft-model", m.command(a, 8811))
        a.depth = 3
        self.assertRaises(ValueError, m.command, a, 1881)

    def test_configuration_preserves_unwarmed_runs(self):
        a = SimpleNamespace(
            binary=Path(__file__),
            image=None,
            depth=3,
            kv="bf16",
            timings=False,
            extra=[],
            rounds=2,
            cases="1:3",
            input_len=1024,
            output_len=128,
            start=0,
            skip_warm_batch=True,
        )
        self.assertTrue(m.configuration(a)["skip_warm_batch"])
        a.rounds = 0
        self.assertRaises(ValueError, m.configuration, a)

    def test_parse(self):
        self.assertEqual(
            m.parse("1:10,8:32,16:64,32:96,64:192"),
            [(1, 10), (8, 32), (16, 64), (32, 96), (64, 192)],
        )
        for invalid in ("1:0", "8:4", "65:128", "1:1,1:1", "-1:10", "NAN", "0:10"):
            self.assertRaises(ValueError, m.parse, invalid)

    def test_summary(self):
        rows = [
            {
                "prompt": str(i),
                "output_sha": str(i),
                "n": 1024,
                "m": 128,
                "reason": "length",
                "ttft_ms": i + 0.3,
                "tpot_ms": 2.0,
                "gap_ms": i + 3,
                "e2e_ms": 255 + i,
                "start_ms": i,
                "worker": i % 8,
                "spec": None,
            }
            for i in range(32)
        ]
        r = m.summary(rows, 8, 32, 2.0, 1024, 128)
        self.assertEqual(r["tps"], 2048.0)
        self.assertEqual(r["decode50"], 500.0)
        self.assertEqual(r["ttft95"], 30.3)
        self.assertEqual(r["end95"], 285)
        self.assertEqual(r["gap95"], 33)
        self.assertEqual(r["ttft50"], 15.8)
        for x in [
            rows[1:],
            [rows[0]] * 32,
            [rows[0] | {"n": 2000}] + rows[1:],
            [rows[0] | {"reason": "stop"}] + rows[1:],
        ]:
            self.assertRaises(ValueError, m.summary, x, 8, 32, 2.0, 1024, 128)

    def test_traces(self):
        trace = m.traces(
            'text\n{"prefill":1024,"elapsed_us":30000,"packed":1}\n'
            '{"batch":8,"elapsed_us":7777,"drafted":24,"emitted":8,"mixed_rows":992}\n'
        )
        self.assertEqual(len(trace), 2)
        self.assertEqual(trace[1]["batch"], 8)

    def test_stream(self):
        r = m.fold(
            [100.0, 100.002, 100.009],
            "hello",
            {"completion_tokens": 4, "prompt_tokens": 300},
            "length",
            99.9,
            100.010,
            True,
            None,
            "prompt",
        )
        self.assertAlmostEqual(r["gap_ms"], 7.0)
        self.assertAlmostEqual(r["tpot_ms"], 3.0)
        self.assertAlmostEqual(r["ttft_ms"], 100.0)
        self.assertNotIn("text", r)
        self.assertEqual(r["output_sha"], hashlib.sha256(b"hello").hexdigest())
        for complete, usage in [
            (False, {}),
            (True, {"prompt_tokens_details": {"cached_tokens": 12}}),
        ]:
            self.assertRaises(
                ValueError,
                m.fold,
                [2.0],
                "hello",
                usage,
                "length",
                1.0,
                2.1,
                complete,
                None,
                "prompt",
            )


if __name__ == "__main__":
    unittest.main()
