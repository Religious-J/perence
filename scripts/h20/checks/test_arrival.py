"""Open-loop scheduler/load probe must preserve offered load and count every outcome."""

import asyncio
import json
import unittest

import arrival as a

import audit_prom as ap


def success(i, ttft, tpot, lag):
    return {
        "index": i,
        "status": "success",
        "n": 1024,
        "m": 128,
        "reason": "length",
        "lag_ms": lag,
        "ttft_ms": ttft,
        "tpot_ms": tpot,
        "gap_ms": 100,
        "e2e_ms": ttft + 127 * tpot,
    }


def rejected(i, status):
    return {"index": i, "status": status, "lag_ms": 0.1}


class Arrival(unittest.IsolatedAsyncioTestCase):
    def test_warm_batch_fits_the_kv_pool_before_overload(self):
        self.assertEqual(a.warm_count(8192, 8, 32, 64), 4)
        self.assertEqual(a.warm_count(1 << 20, 64, 64, 64), 8)
        self.assertEqual(a.warm_count(1 << 20, 64, 64, 1), 1)
        self.assertEqual(a.warm_count(4096, 1, 8, 8), 1)
        self.assertEqual(a.warm_count(4096, 8, 1, 8), 1)
        self.assertRaises(ValueError, a.warm_count, 0, 8, 8, 8)

    def test_offsets_keep_the_last_partial_burst_and_no_oversubscription(self):
        self.assertEqual(a.offsets(7, 6, 3, 4), [0, 0, 0, 0.5, 0.5, 0.5, 1])
        for args in [
            (0, 3, 1, 1),
            (1, 0, 1, 1),
            (1, float("nan"), 1, 1),
            (1, float("inf"), 1, 1),
            (1, 1, 0, 1),
            (7, 6, 65, 1),
            (1, 1, 1, 0),
            (1, 1, 1, 65),
        ]:
            with self.assertRaises(ValueError):
                a.offsets(*args)

    def test_error_classification_is_strict(self):
        for code, msg, status in [
            (429, "inference capacity exhausted", "overloaded"),
            (503, "request queue deadline exceeded", "queue_timeout"),
            (503, "inference worker unavailable", None),
            (500, "request queue deadline exceeded", None),
        ]:
            error = RuntimeError((code, json.dumps({"error": {"message": msg}})))
            self.assertEqual(a.pressure(error), status)
        for exc in [RuntimeError({"error": None}), RuntimeError(), RuntimeError((429, ""))]:
            self.assertIsNone(a.pressure(exc))

    async def test_offered_clients_dont_queue_in_load_generator(self):
        called = []

        async def send(idx):
            called.append(idx)
            await asyncio.sleep(0.01)
            return {**success(idx, 5, 10, 0), "response": "not persisted"}

        rows, elapsed, peak = await a.drive(send, 8, 100, 8, 3)
        self.assertListEqual(called, [0, 1, 2])
        self.assertEqual(peak, 3)
        self.assertGreaterEqual(elapsed, 0.08)
        self.assertEqual([r["status"] for r in rows], ["success"] * 3 + ["client_drop"] * 5)
        for row in rows:
            self.assertNotIn("response", row)
            self.assertGreaterEqual(row["lag_ms"], 0)

    async def test_independent_arrivals_release_slots_and_propagate_faults(self):
        async def send(i):
            if i == 0:
                raise RuntimeError((503, '{"error":{"message":"request queue deadline exceeded"}}'))
            if i == 1:
                raise RuntimeError((429, '{"error":{"message":"inference capacity exhausted"}}'))
            return success(i, 1, 1, 0)

        rows, _, peak = await a.drive(send, 3, 30, 1, 1)
        self.assertEqual([r["status"] for r in rows], ["queue_timeout", "overloaded", "success"])
        self.assertEqual(peak, 1)

        async def broken(i):
            raise RuntimeError("failure")

        with self.assertRaisesRegex(RuntimeError, "failure"):
            await a.drive(broken, 1, 60, 1, 1)

    def test_slo_counts_lag_and_fails_closed(self):
        rows = [
            success(0, 10, 2, 1),
            success(1, 10, 2, 20),
            success(2, 5, 6, 0.2),
            rejected(3, "queue_timeout"),
            rejected(4, "overloaded"),
            rejected(5, "client_drop"),
        ]
        stats = a.summary(rows, 6, 2, 20, 5)
        for field, value in {
            "offered": 6,
            "launched": 5,
            "success": 3,
            "overloaded": 1,
            "queue_timeout": 1,
            "client_drop": 1,
            "output_tps": 192,
            "met": 1,
            "goodput_rps": 0.5,
            "success_fraction": 0.5,
            "ttft_ms_p95": 10,
            "lag_ms_p99": 20,
            "arrival_ttft_ms_p95": 30,
            "tpot_ms_p99": 6,
        }.items():
            self.assertEqual(stats[field], value)
        empty = a.summary([rejected(0, "overloaded")], 1, 1, 20, 5)
        self.assertEqual(empty["goodput_rps"], 0)
        self.assertIsNone(empty["e2e_ms_p95"])
        for bad in [
            rows[1:],
            rows[:-1] + [rows[1]],
            rows[0:5] + [rejected(5, "bad")],
            [dict(rows[0], m=127)] + rows[1:],
            [dict(rows[0], ttft_ms=float("nan"))] + rows[1:],
        ]:
            with self.assertRaises(ValueError):
                a.summary(bad, 6, 2, 20, 5)

    def test_reconcile_prometheus_rejects_silent_timeouts_and_token_loss(self):
        stats = a.summary(
            [
                success(0, 1, 2, 0),
                rejected(1, "overloaded"),
                rejected(2, "queue_timeout"),
                rejected(3, "client_drop"),
            ],
            4,
            2,
            20,
            5,
        )

        def samples(count):
            gauges = {
                ("requests_total", (("operation", "chat"), ("outcome", name))): count
                * int(name in ("success", "queue_timeout", "overloaded"))
                for name in ap.OUTCOMES
            }
            for key, val in [
                ("generation_tokens_total", 128),
                ("cached_tokens_total", 0),
                ("prompt_tokens_total", 1024),
            ]:
                gauges[(key, ())] = val * count
            return gauges

        before, after = samples(2), samples(3)
        a.reconcile(stats, before, after)
        for key in after:
            with self.assertRaises(ValueError):
                a.reconcile(stats, before, {**after, key: after[key] + 1})
