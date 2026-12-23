"""Verifies that `eve_slm`'s pure-PyTorch KDA + GQA parameter schema matches saved Eve-40M checkpoints 1:1.

Runs using only Python stdlib (`safetensors_io.read_safetensors_header`, plus legacy `.pt`
fallback) so checkpoint compatibility can be audited without PyTorch installed.
"""

import json
import os
import pickletools
import unittest
import zipfile

from eve_slm.safetensors_io import read_safetensors_header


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


def extract_checkpoint_keys(path: str) -> tuple[set[str], dict]:
    if path.endswith(".safetensors"):
        header, meta, _ = read_safetensors_header(path)
        return set(header.keys()), meta
    with zipfile.ZipFile(path, "r") as z:
        pkl_name = [n for n in z.namelist() if n.endswith("data.pkl")][0]
        data = z.read(pkl_name)
    keys = {
        arg
        for op, arg, _ in pickletools.genops(data)
        if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "SHORT_BINSTRING", "BINSTRING") and isinstance(arg, str)
    }
    return keys, {}


class TestCheckpointSchema(unittest.TestCase):
    def setUp(self):
        self.root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        st_ckpt = os.path.join(self.root, "weights", "eve40m_chat_sft.safetensors")
        pt_ckpt = os.path.join(self.root, "weights", "eve40m_chat_sft.pt")
        self.ckpt = st_ckpt if os.path.exists(st_ckpt) else pt_ckpt

        st_lora = os.path.join(self.root, "weights", "loras", "cachalot_extractor.safetensors")
        pt_lora = os.path.join(self.root, "weights", "loras", "cachalot_extractor.pt")
        self.lora = st_lora if os.path.exists(st_lora) else pt_lora

    def test_base_checkpoint_keys_match_pure_pytorch_kda_and_gqa(self):
        if not os.path.exists(self.ckpt):
            self.skipTest(f"Checkpoint not staged locally at {self.ckpt}")
        keys, meta = extract_checkpoint_keys(self.ckpt)
        self.assertIn("embed.weight", keys)
        self.assertIn("final_norm.weight", keys)
        if self.ckpt.endswith(".safetensors"):
            self.assertIn("cfg_json", meta)
            cfg = json.loads(meta["cfg_json"])
            self.assertEqual(cfg["hidden_size"], 384)
            self.assertEqual(cfg["num_loops"], 3)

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
        keys, meta = extract_checkpoint_keys(self.lora)
        if self.lora.endswith(".safetensors"):
            self.assertIn("meta_json", meta)
            self.assertEqual(json.loads(meta["meta_json"])["rank"], 16)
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
