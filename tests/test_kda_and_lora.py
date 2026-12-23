"""PyTorch CPU tests for pure-PyTorch stateful KDA parity, strict checkpoint loading, and zero-forgetting LoRA swaps."""

import os
import unittest

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
class TestPurePyTorchKDAAndLoRA(unittest.TestCase):
    def test_stateful_step_decode_matches_full_forward(self):
        from eve_slm.config import eve_40m_config
        from eve_slm.model import EveForCausalLM

        torch.manual_seed(0)
        cfg = eve_40m_config(vocab_size=256, hidden_size=128, intermediate_size=256, num_core_layers=4, linear_head_dim=32, gqa_head_dim=32, max_seq_len=64)
        model = EveForCausalLM(cfg, backend="cpu")
        model.eval()

        ids = torch.randint(1, 200, (1, 12))
        with torch.no_grad():
            full_logits = model(ids)["logits"]
            out0 = model(ids[:, :7], use_cache=True)
            cache = out0["cache"]
            step_logits = [out0["logits"]]
            for pos in range(7, 12):
                o = model(ids[:, pos:pos + 1], past_cache=cache, use_cache=True)
                cache = o["cache"]
                step_logits.append(o["logits"])
            cat_logits = torch.cat(step_logits, dim=1)

        max_diff = (full_logits - cat_logits).abs().max().item()
        self.assertLess(max_diff, 1e-4, f"Stateful CPU decode diverged from full forward: {max_diff}")

    def test_lora_zero_forgetting_and_real_checkpoint_strict_load(self):
        from eve_slm.lora import EveLoRASwarmManager, verify_zero_forgetting_and_swap_speed
        from eve_slm.model import load_eve_checkpoint

        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        st_ckpt = os.path.join(root, "weights", "eve40m_chat_sft.safetensors")
        ckpt = st_ckpt if os.path.exists(st_ckpt) else os.path.join(root, "weights", "eve40m_chat_sft.pt")
        st_lora = os.path.join(root, "weights", "loras", "cachalot_extractor.safetensors")
        lora_p = st_lora if os.path.exists(st_lora) else os.path.join(root, "weights", "loras", "cachalot_extractor.pt")
        if not (os.path.exists(ckpt) and os.path.exists(lora_p)):
            self.skipTest("Real Eve-40M checkpoint or LoRA not staged locally.")

        model, _, _ = load_eve_checkpoint(ckpt, device="cpu", backend="cpu")
        swarm = EveLoRASwarmManager(model)
        swarm.load_adapter(lora_p, name_override="cachalot_extractor")
        stats = verify_zero_forgetting_and_swap_speed(swarm, [1, 10, 20, 30, 40], ["cachalot_extractor"], n_swaps=200)
        self.assertEqual(stats["max_unmount_logit_diff"], 0.0)
        self.assertGreater(stats["adapter_active_max_logit_delta"]["cachalot_extractor"], 0.0)


if __name__ == "__main__":
    unittest.main()
