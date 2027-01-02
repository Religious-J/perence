import unittest

import audit_prom as ap


class TestProm(unittest.TestCase):
    def test_read_inference_timeout_separately_from_queue_and_server_errors(self):
        s = 'perence_requests_total{operation="chat",outcome="inference_timeout"} 2'
        self.assertEqual(
            ap.get(ap.parse(s), "requests_total", operation="chat", outcome="inference_timeout"),
            2.0,
        )
        with self.assertRaises(ValueError):
            ap.parse(s.replace("inference_timeout", "timeout_42"))

    def test_slo_labels_are_bounded_and_scrapes_keep_them(self):
        for key, name, values in (
            ("slo_threshold_seconds", "objective", ("ttft", "tpot", "gap", "duration")),
            ("slo_misses_total", "objective", ("ttft", "tpot", "gap", "duration")),
            ("slo_requests_total", "result", ("met", "missed", "empty")),
        ):
            for value in values:
                line = f'perence_{key}{{{name}="{value}"}} 1'
                self.assertEqual(ap.get(ap.parse(line), key, **{name: value}), 1.0)
                for bad in (
                    line.replace(value, "unknown-0"),
                    line.replace("} 1", ',tenant="demo"} 1'),
                    line.replace(name + "=", "label="),
                    f"perence_{key} 1",
                ):
                    with self.assertRaises(ValueError):
                        ap.parse(bad)

    def test_bounded_modes_accept_one_server_info_and_reject_dynamic_values(self):
        line = 'perence_server_info{weights="official_fp8",kv="bf16",scheduler="h20",draft="3",loader="direct"} 1'
        samples = ap.parse(line)
        self.assertEqual(
            ap.get(
                samples,
                "server_info",
                weights="official_fp8",
                kv="bf16",
                scheduler="h20",
                draft="3",
                loader="direct",
            ),
            1,
        )
        for invalid in (
            line.replace("3", "8"),
            line.replace("bf16", "int4"),
            line.replace("official_fp8", "hostname"),
            line.replace('="h20"', '="pod_42"'),
            line.replace('="direct"', '="/local/path"'),
            line.replace("} 1", ',user="a"} 1'),
            line.replace("} 1", "} 0"),
            line + "\n" + line.replace("bf16", "fp8_e4m3"),
        ):
            with self.assertRaises(ValueError):
                ap.parse(invalid)

    def test_read_fixed_labels_and_counters(self):
        samples = ap.parse("""# HELP perence_requests_total Ended
# TYPE perence_requests_total counter
perence_requests_total{operation="chat",outcome="success"} 4
# TYPE perence_ready gauge
perence_ready 1
# HELP perence_interval_seconds Token arrivals
# TYPE perence_interval_seconds histogram
perence_interval_seconds_bucket{le="0.001"} 1
perence_interval_seconds_bucket{le="+Inf"} 2
perence_interval_seconds_count 2
perence_interval_seconds_sum 1.5
""")
        self.assertEqual(ap.get(samples, "requests_total", outcome="success", operation="chat"), 4)
        self.assertEqual(ap.get(samples, "ready"), 1)
        self.assertEqual(ap.get(samples, "interval_seconds_count"), 2)
        with self.assertRaises(ValueError):
            ap.get(samples, "unknown")

    def test_reject_duplicate_identifier_unbounded_label_or_private_series(self):
        for text in (
            "perence_ready 1\nperence_ready 0",
            'perence_requests_total{tenant="alice"} 1',
            'perence_requests_total{operation="private"} 1',
            "perence_ready +Inf",
            "perence_ready -1",
            "perence_ready NaN",
            "rogue_metric 2",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                ap.parse(text + "\n")

    def test_reject_invalid_histogram(self):
        for lo, hi, n in ((3, 2, 2), (1, 1, 2), (1, 2, 1)):
            with self.assertRaises(ValueError):
                ap.parse(f"""# TYPE perence_test_seconds histogram
perence_test_seconds_bucket{{le="0.001"}} {lo}
perence_test_seconds_bucket{{le="+Inf"}} {hi}
perence_test_seconds_count {n}
perence_test_seconds_sum 1
""")

    def test_trace_consistency(self):
        records = [
            {"prefill": 9, "elapsed_us": 20, "segments": [[0, 4], [0, 5]]},
            {"mixed_rows": 2, "batch": 2, "elapsed_us": 30, "segments": [[4, 6]]},
            {"mixed_rows": 0, "batch": 3, "elapsed_us": 15, "segments": []},
        ]
        self.assertEqual(
            ap.expected_steps(records),
            {
                "prefill_step_seconds_count": 1,
                "mixed_step_seconds_count": 1,
                "decode_step_seconds_count": 1,
                "decode_sequences_total": 5,
                "prefill_tokens_total": 11,
                "prefill_wait_seconds_count": 2,
                "prefill_resume_wait_seconds_count": 1,
            },
        )

    def test_lexical_trace_rejects_unaccounted_time_and_missing_steps(self):
        sample = {"prefill": 2, "elapsed_us": 30, "segments": [[0, 2]], "ple_us": 5}
        mixed = {"mixed_rows": 2, "batch": 1, "elapsed_us": 25, "segments": [[0, 2]], "ple_us": 10}
        decode = dict(mixed, mixed_rows=0, segments=[], ple_us=0)
        expected = ap.expected_steps([sample, mixed, decode, decode])
        self.assertEqual(expected["prefill_ple_seconds_count"], 1)
        self.assertEqual(expected["mixed_ple_seconds_count"], 1)
        self.assertEqual(expected["decode_ple_seconds_count"], 2)
        for bad in (-1, None, 31):
            self.assertRaises(ValueError, ap.expected_steps, [dict(sample, ple_us=bad)])
        old = dict(mixed)
        del old["ple_us"]
        self.assertRaises(ValueError, ap.expected_steps, [old, sample])

    def test_readouts_cover_draft_rows_and_extra_rows_in_partial_packs(self):
        trace = [
            {"prefill": 128, "packed": 1, "emitted": 0},
            {"prefill": 768, "packed": 2, "emitted": 1},
            {"mixed_rows": 0, "mixed_output": False, "packed": 0, "batch": 1, "drafted": 3},
            {"mixed_rows": 1024, "mixed_output": True, "packed": 2, "batch": 1, "drafted": 3},
            {"mixed_rows": 256, "mixed_output": False, "packed": 1, "batch": 3, "drafted": 0},
        ]
        self.assertEqual(
            ap.readouts(trace),
            {
                "greedy_rows_total": 15,
                "ranked_rows_total": 0,
                "full_logit_rows_total": 0,
                "decode_sampling_seconds_count": 3,
            },
        )
        with self.assertRaises(ValueError):
            ap.readouts([dict(trace[2], stochastic=True)])

    def test_live_and_completed_metrics_match_without_cancellations(self):
        actual = {
            "emitted_tokens_total": 12,
            "prompt_preparation_seconds_count": 3,
            "preparation_wait_seconds_count": 3,
            "prepared_image_tokens_total": 0,
        }
        samples = {(k, ()): n for k, n in actual.items()}
        self.assertEqual(ap.additional(samples, 3, 12), actual)
        self.assertEqual(ap.additional({}, 3, 12), {})

    def test_old_scrapes_have_no_dispatch_estimate_in_compatibility_mode(self):
        expected = {
            "generation_tokens_total": 7,
            "prefill_wait_seconds_count": 3,
            "prefill_resume_wait_seconds_count": 2,
        }
        before = {("generation_tokens_total", ()): 0}
        with self.assertRaisesRegex(ValueError, "dispatch"):
            ap.dispatch_available(before, expected, False)
        self.assertFalse(ap.dispatch_available(before, expected, True))
        self.assertEqual(expected, {"generation_tokens_total": 7})
        with self.assertRaisesRegex(ValueError, "dispatch"):
            ap.dispatch_available({("prefill_wait_seconds_count", ()): 0}, expected, True)
