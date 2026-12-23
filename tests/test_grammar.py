"""Stdlib tests for CachalotTinyGrammarMasker against the real 32,768 Eve tokenizer."""

import os
import random
import time
import unittest

from eve_slm.cachalot import validate_cachalot_tiny_action
from eve_slm.grammar import CachalotTinyGrammarMasker, _advance_text


class TestCachalotGrammarMasker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        tok_path = os.path.join(root, "tokenizer", "eve_tier1b_32768.json")
        cls.masker = CachalotTinyGrammarMasker(tok_path)

    def _check_string_accepted(self, payload: str):
        st = self.masker.advance(self.masker.initial_state(), self.masker.tool_call_start_id)
        self.assertIsNotNone(st)
        st = _advance_text(st, payload)
        self.assertIsNotNone(st, f"Grammar rejected valid payload: {payload}")
        self.assertEqual(st.phase, "END_TAG")
        st = self.masker.advance(st, self.masker.tool_call_end_id)
        self.assertEqual(st.phase, "DONE")

        full = f"<|tool_call|>{payload}<|/tool_call|>"
        v = validate_cachalot_tiny_action(full)
        self.assertTrue(v["valid_json"] and v["schema_ok"], f"Validator disagreed: {v}")

    def test_valid_actions_accepted(self):
        self._check_string_accepted('{"action":"none"}')
        self._check_string_accepted('{"action":"mem_find","q":"websocket heartbeat","budget":600}')
        self._check_string_accepted('{"action":"mem_find","q":"redis port"}')
        self._check_string_accepted(
            '{"action":"mem_propose","kind":"decision","key":"decision.ws.heartbeat",'
            '"text":"Send a WebSocket ping every 25 seconds so idle proxies do not drop connections."}'
        )
        self._check_string_accepted(
            '{"action":"mem_propose","kind":"lesson","key":"lesson.db.pool",'
            '"text":"Keep SQLite WAL pool bounded to 4 readers to avoid lock spikes.",'
            '"summary":"Bound SQLite WAL pool to 4 readers","why":"Prevents lock spikes"}'
        )
        # Eve-40M natural SFT order: summary before text (and optional why after text)
        self._check_string_accepted(
            '{"action":"mem_propose","kind":"decision","key":"decision.ws.heartbeat",'
            '"summary":"Send a WebSocket ping every 25 seconds.",'
            '"text":"Send a WebSocket ping every 25 seconds so idle proxies do not drop connections."}'
        )
        self._check_string_accepted(
            '{"action":"mem_propose","kind":"lesson","key":"lesson.tls.rotate",'
            '"summary":"Rotate internal mTLS leaf certs every 30 days.",'
            '"text":"Rotate internal mTLS leaf certs every 30 days via automated cron.",'
            '"why":"Short cert lifetimes limit blast radius"}'
        )

    def test_invalid_actions_rejected(self):
        st0 = self.masker.advance(self.masker.initial_state(), self.masker.tool_call_start_id)
        bad_payloads = [
            '{"action":"delete_all"}',
            '{"action":"mem_propose","kind":"bogus","key":"a.b","text":"this is long enough text to test"}',
            '{"action":"mem_propose","kind":"lesson","key":"BadUpper.Key","text":"this is long enough text to test"}',
            '{"action":"mem_propose","kind":"lesson","key":"noseg","text":"this is long enough text to test"}',
            '{"action":"mem_propose","kind":"lesson","key":"aa.bb","text":"too short"}',
            '{"action":"mem_find","q":"test","budget":50}',
            '{"action":"mem_find","q":"test","budget":9999}',
            '{"action":"none","extra":1}',
            # Summary alone without required text must be rejected
            '{"action":"mem_propose","kind":"lesson","key":"lesson.tls.rotate","summary":"Rotate certs every 30 days."}',
            # Duplicate summary after pre-summary must be rejected
            '{"action":"mem_propose","kind":"lesson","key":"lesson.tls.rotate","summary":"Short summary","text":"Rotate internal mTLS leaf certs every 30 days.","summary":"Dup"}',
        ]
        for bad in bad_payloads:
            st = _advance_text(st0, bad)
            self.assertFalse(st is not None and st.phase == "END_TAG", f"Grammar wrongly accepted: {bad}")

    def test_random_token_walks_always_produce_valid_schema_and_stay_fast(self):
        rng = random.Random(42)
        step_times_ms = []
        valid_completed = 0

        for _ in range(15):
            st = self.masker.initial_state()
            emitted = []
            for _step in range(120):
                t0 = time.perf_counter()
                allowed = self.masker.allowed_token_ids(st)
                step_times_ms.append((time.perf_counter() - t0) * 1000.0)
                self.assertGreater(len(allowed), 0, f"Dead-end state reached: {st}")

                # Gently bias toward closing quotes/tags once valid so random walks finish quickly
                close_cands = [
                    tid for tid in allowed
                    if tid in (self.masker.tool_call_end_id, *self.masker.stop_ids)
                    or ('"' in self.masker.id_to_text.get(tid, "") and rng.random() < 0.35)
                    or ("}" in self.masker.id_to_text.get(tid, "") and rng.random() < 0.5)
                ]
                tid = rng.choice(close_cands) if close_cands else rng.choice(allowed)
                emitted.append(tid)
                st = self.masker.advance(st, tid)
                self.assertIsNotNone(st)
                if st.phase == "DONE" and tid in self.masker.stop_ids:
                    break

            if st.phase == "DONE":
                text_parts = []
                for tid in emitted:
                    if tid == self.masker.tool_call_start_id:
                        text_parts.append("<|tool_call|>")
                    elif tid == self.masker.tool_call_end_id:
                        text_parts.append("<|/tool_call|>")
                    elif tid in self.masker.stop_ids:
                        continue
                    else:
                        text_parts.append(self.masker.id_to_text[tid])
                full = "".join(text_parts)
                v = validate_cachalot_tiny_action(full)
                self.assertTrue(v["valid_json"] and v["schema_ok"], f"Random walk failed schema: {full} -> {v}")
                valid_completed += 1

        self.assertGreaterEqual(valid_completed, 10)
        step_times_ms.sort()
        median_ms = step_times_ms[len(step_times_ms) // 2]
        self.assertLess(median_ms, 5.0, f"Grammar masking too slow: median={median_ms:.2f} ms")


if __name__ == "__main__":
    unittest.main()
