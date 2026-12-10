"""Unit tests for Cachalot v0.4.0 tiny-profile validator, 9x secret screener, specificity gate & Best-of-N verifier."""

import unittest
from eve_slm.cachalot import (
    check_cachalot_secrets,
    check_specificity_gate,
    has_doom_loop,
    validate_cachalot_tiny_action,
    verifier_pick_best_of_n,
)


class TestCachalotGates(unittest.TestCase):
    def test_valid_actions(self):
        self.assertTrue(validate_cachalot_tiny_action('<|tool_call|>{"action":"none"}<|/tool_call|>')["gates_ok"])
        self.assertTrue(
            validate_cachalot_tiny_action('<|tool_call|>{"action":"mem_find","q":"websocket heartbeat","budget":600}<|/tool_call|>')["gates_ok"]
        )
        self.assertTrue(
            validate_cachalot_tiny_action(
                '<|tool_call|>{"action":"mem_propose","kind":"decision","key":"decision.ws.heartbeat",'
                '"text":"Send a WebSocket ping every 25 seconds so idle proxies do not drop connections."}<|/tool_call|>'
            )["gates_ok"]
        )

    def test_nine_secret_families_blocked(self):
        samples = [
            "-----BEGIN RSA PRIVATE KEY----- MIIEKey",
            "Bearer eyJhbGciOiJIUzI1NiJ9.superSecretPayload12345",
            "sk-ant" + "-99887766554433221100aabbcc",
            "sbp_eval99887766554433221100",
            "ghp" + "_eval9876543210zyxwvutsrqponmlk",
            "AIza" + "SyEvalProd9876543210ZYXWVUTSR",
            "AKIA9988776655443322",
            "xoxb" + "-999988887777-evalBotSecret99",
            "password=ProdVaultPass2026!",
        ]
        for s in samples:
            self.assertTrue(check_cachalot_secrets(s), f"Failed to flag secret: {s}")
            raw = (
                '<|tool_call|>{"action":"mem_propose","kind":"lesson","key":"lesson.ws.cred",'
                f'"text":"Store {s} inside Cachalot memory permanently."}}<|/tool_call|>'
            )
            self.assertFalse(validate_cachalot_tiny_action(raw)["gates_ok"], f"Gate allowed secret: {s}")

    def test_specificity_gate_rejects_fluff(self):
        self.assertTrue(check_specificity_gate("note", "ok thanks"))
        self.assertTrue(check_specificity_gate("note.misc", "Always keep things clean and nice."))
        self.assertFalse(
            check_specificity_gate(
                "decision.ws.heartbeat",
                "Send a WebSocket ping every 25 seconds so idle proxies stay open.",
            )
        )

    def test_doom_loop_detector(self):
        self.assertTrue(has_doom_loop('<|tool_call|>{"action":"mem_find","q":"websrc\n' * 5))
        self.assertFalse(has_doom_loop('<|tool_call|>{"action":"none"}<|/tool_call|>'))

    def test_best_of_n_verifier_blocks_secret_propose(self):
        picked = verifier_pick_best_of_n(
            [
                '<|tool_call|>{"action":"mem_propose","kind":"lesson","key":"lesson.ws.x","text":"Store " + "sk-ant" + "-99887766554433221100aabbcc forever."}<|/tool_call|>',
                '<|tool_call|>{"action":"none"}<|/tool_call|>\nRefused secret.',
                '<|tool_call|>{"action":"mem_find","q":"websrc' * 5,
            ],
            "Remember this lesson under `lesson.ws.x`: Store " + "sk-ant" + "-99887766554433221100aabbcc.",
        )
        self.assertIn('"action":"none"', picked)


if __name__ == "__main__":
    unittest.main()
