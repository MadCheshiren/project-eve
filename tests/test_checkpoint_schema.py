"""Verifies that `eve_slm`'s pure-PyTorch KDA + GQA parameter schema matches saved Eve-40M checkpoints 1:1.

Runs using only Python stdlib (`zipfile` + `pickletools`) so checkpoint compatibility can be
audited even in lightweight environments without PyTorch installed.
"""

import os
import pickletools
import unittest
import zipfile


EXPECTED_KDA_SUFFIXES = {
    "A_log",
    "dt_bias",
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "q_conv1d.weight",
    "k_conv1d.weight",
    "v_conv1d.weight",
    "f_proj.0.weight",
    "f_proj.1.weight",
    "b_proj.weight",
    "g_proj.0.weight",
    "g_proj.1.weight",
    "g_proj.1.bias",
    "o_norm.weight",
    "o_proj.weight",
}

EXPECTED_GQA_SUFFIXES = {
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "g_proj.weight",
    "o_proj.weight",
    "q_norm.weight",
    "k_norm.weight",
}


def extract_pickle_strings(pt_path: str) -> set[str]:
    with zipfile.ZipFile(pt_path, "r") as z:
        pkl_name = [n for n in z.namelist() if n.endswith("data.pkl")][0]
        data = z.read(pkl_name)
    return {
        arg
        for op, arg, _ in pickletools.genops(data)
        if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "SHORT_BINSTRING", "BINSTRING") and isinstance(arg, str)
    }


class TestCheckpointSchema(unittest.TestCase):
    def setUp(self):
        self.root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.ckpt = os.path.join(self.root, "weights", "eve40m_chat_sft.pt")
        self.lora = os.path.join(self.root, "weights", "loras", "cachalot_extractor.pt")

    def test_base_checkpoint_keys_match_pure_pytorch_kda_and_gqa(self):
        if not os.path.exists(self.ckpt):
            self.skipTest(f"Checkpoint not staged locally at {self.ckpt}")
        keys = extract_pickle_strings(self.ckpt)
        self.assertIn("embed.weight", keys)
        self.assertIn("final_norm.weight", keys)

        # Prelude + 9 core KDA blocks
        kda_prefixes = ["prelude.mixer."] + [f"core.{i}.mixer." for i in range(12) if (i + 1) % 4 != 0]
        for pref in kda_prefixes:
            found = {k[len(pref):] for k in keys if k.startswith(pref)}
            self.assertEqual(found, EXPECTED_KDA_SUFFIXES, f"KDA key mismatch under {pref}")

        # 3 core GQA blocks + Polish GQA
        gqa_prefixes = [f"core.{i}.mixer." for i in range(12) if (i + 1) % 4 == 0] + ["polish.mixer."]
        for pref in gqa_prefixes:
            found = {k[len(pref):] for k in keys if k.startswith(pref)}
            self.assertEqual(found, EXPECTED_GQA_SUFFIXES, f"GQA key mismatch under {pref}")

    def test_lora_cartridge_targets_only_four_gqa_layers(self):
        if not os.path.exists(self.lora):
            self.skipTest(f"LoRA cartridge not staged locally at {self.lora}")
        keys = extract_pickle_strings(self.lora)
        lora_keys = {k for k in keys if k.endswith((".lora_A", ".lora_B"))}
        expected = {
            f"{blk}.mixer.{proj}.{ab}"
            for blk in ("core.3", "core.7", "core.11", "polish")
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj")
            for ab in ("lora_A", "lora_B")
        }
        self.assertEqual(lora_keys, expected)


if __name__ == "__main__":
    unittest.main()
