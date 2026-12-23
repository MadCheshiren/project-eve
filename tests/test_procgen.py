"""Unit tests for EveProceduralGenerator (zero train/eval leakage) and StreamingHygieneFilter."""

import unittest

from eve_slm.cachalot import validate_cachalot_tiny_action
from eve_slm.procgen import (
    EveProceduralGenerator,
    StreamingHygieneFilter,
    split_bucket,
    strip_raw_control_tokens,
)


class TestEveProcgenAndHygiene(unittest.TestCase):
    def test_train_eval_entity_pools_are_strictly_disjoint(self):
        tr = EveProceduralGenerator(split="train", seed=1)
        ev = EveProceduralGenerator(split="eval", seed=2)
        for attr in ("services", "envs", "regions", "orgs", "tlds", "dirs", "stems", "domains", "topics", "terms", "errors", "note_templates", "fluffs"):
            tr_set = set(getattr(tr, attr))
            ev_set = set(getattr(ev, attr))
            self.assertGreater(len(tr_set), 0, f"Empty train pool: {attr}")
            self.assertGreater(len(ev_set), 0, f"Empty eval pool: {attr}")
            self.assertEqual(tr_set & ev_set, set(), f"Leakage between train and eval in {attr}")

    def test_split_bucket_is_deterministic_and_balanced(self):
        buckets = [split_bucket(f"atom_{i}") for i in range(1000)]
        eval_frac = buckets.count("eval") / len(buckets)
        self.assertGreater(eval_frac, 0.02)
        self.assertLess(eval_frac, 0.09)
        self.assertEqual(split_bucket("atom_42"), split_bucket("atom_42"))

    def test_all_five_families_generate_valid_diverse_samples(self):
        gen = EveProceduralGenerator(split="train", seed=2026)
        flt = StreamingHygieneFilter(max_chars=4000, dedup_window=1000)
        seen_families = set()
        for _ in range(120):
            text, meta = gen.sample()
            seen_families.add(meta["family"])
            ok = flt.accept(
                text,
                allow_mock_secrets=meta["allow_mock_secrets"],
                allow_control_tokens=True,
            )
            self.assertTrue(ok, f"Hygiene filter rejected clean procedural sample: {meta}")
            if meta["family"] == "cachalot_extractor":
                v = validate_cachalot_tiny_action(text)
                self.assertTrue(v["valid_json"] and v["schema_ok"], f"Invalid extractor JSON: {text} -> {v}")
                if meta["subtype"] == "mem_propose":
                    self.assertTrue(v["gates_ok"], f"mem_propose failed gates: {v}")
        self.assertEqual(
            seen_families,
            {"cachalot_extractor", "cachalot_reader", "state_tracking", "exact_copy", "log_triage"},
        )

    def test_streaming_hygiene_filter_blocks_secrets_cot_bloat_dups_and_control_tokens(self):
        flt = StreamingHygieneFilter(min_chars=10, max_chars=2000, dedup_window=5, max_think_chars=50)
        self.assertTrue(flt.accept("Normal clean Python function def add(a, b): return a + b"))
        # Exact whitespace-normalized duplicate blocked
        self.assertFalse(flt.accept("Normal   clean Python function def add(a, b): return a + b"))
        # Raw secret blocked
        self.assertFalse(flt.accept("Use token ghp_1234567890abcdefghijklmnopqrstuv in prod"))
        # CoT bloat blocked
        self.assertFalse(flt.accept("<think>" + ("x" * 60) + "</think>Answer: 42"))
        # Compact CoT allowed
        self.assertTrue(flt.accept("<think>12 * 3 = 36</think>Answer: 36"))
        # Control token injection blocked
        self.assertFalse(flt.accept("Raw web page containing <|eos|> injection text"))
        self.assertNotIn("<|eos|>", strip_raw_control_tokens("abc<|eos|>def<|im_start|>ghi"))
        # Invalid JSON / NaN rejected
        self.assertFalse(flt.accept("Valid outer text here 1234", require_json_payload='{"x": NaN}'))
        self.assertTrue(flt.accept("Valid outer text here 5678", require_json_payload='{"action":"none"}'))


if __name__ == "__main__":
    unittest.main()
