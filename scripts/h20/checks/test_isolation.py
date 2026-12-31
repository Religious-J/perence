import unittest
from types import SimpleNamespace

import isolation as iso


class Isolation(unittest.TestCase):
    def test_unique_visible_ids_and_uneven_lengths(self):
        tok = SimpleNamespace(
            encode=lambda s, **_: SimpleNamespace(ids=list(s)), decode=lambda ids: "".join(ids)
        )
        items = iso.workload(tok, [768, 1024, 1025], 20, 931)
        self.assertEqual([x["length"] for x in items[:6]], [768, 1024, 1025] * 2)
        self.assertEqual(len({x["code"] for x in items}), 20)
        self.assertEqual(items, iso.workload(tok, [768, 1024, 1025], 20, 931))
        for item in items:
            self.assertRegex(item["code"], r"^[0-9]{6}$")
            self.assertEqual(item["text"].count("Incident ID: " + item["code"]), 1)
        for bad in ([], [127], [-1], [1_000_000]):
            with self.assertRaises(ValueError):
                iso.workload(tok, bad, 2, 931)

    def test_exact_miss_and_foreign_are_distinct(self):
        pool = {"402817", "902345"}

        def reply(answer):
            return {
                "choices": [{"message": {"content": answer}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1024, "completion_tokens": 3},
            }

        def check(obj):
            return iso.score("402817", pool, 1024, obj)

        self.assertTrue(check(reply(" 402817\n"))["correct"])
        self.assertFalse(check(reply("**402817**"))["correct"])
        self.assertEqual(check(reply("502817"))["foreign"], [])
        self.assertEqual(check(reply("ID: 902345 and 402817"))["foreign"], ["902345"])
        self.assertEqual(check(reply("9023457"))["foreign"], [])
        x = reply("402817")
        x["choices"][0]["finish_reason"] = "length"
        self.assertFalse(check(x)["correct"])
        x["usage"]["prompt_tokens"] = 1023
        with self.assertRaises(ValueError):
            check(x)
        x = reply("402817")
        x["usage"]["prompt_tokens_details"] = {"cached_tokens": 33}
        with self.assertRaises(ValueError):
            check(x)
        x = reply("402817")
        x["choices"][0]["message"]["reasoning"] = "oops"
        with self.assertRaises(ValueError):
            check(x)
