"""Zero-dependency hot-swappable Attention-only GQA LoRA Swarm manager.

Attaches LoRA adapters strictly to `q_proj`, `k_proj`, `v_proj`, and `o_proj` on Eve's 4
sparse physical GQA layers (`core.3`, `core.7`, `core.11`, `polish`) while keeping all 10
physical KDA linear layers, FFNs, and embeddings frozen.
"""

from __future__ import annotations

import json
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import EveForCausalLM, GatedGQA
from .safetensors_io import load_safetensors_state

LORA_TARGET_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj")


class GQALoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear):
        super().__init__()
        self.base = base_linear
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        for p in self.base.parameters():
            p.requires_grad = False

        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        self.scalings: dict[str, float] = {}
        self.dropouts: dict[str, nn.Module] = {}
        self.active_adapter: str | None = None

    def add_adapter(self, name: str, rank: int = 16, alpha: float = 32.0, dropout: float = 0.0):
        device = self.base.weight.device
        a = nn.Parameter(torch.empty(rank, self.in_features, device=device, dtype=torch.float32))
        b = nn.Parameter(torch.zeros(self.out_features, rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        self.lora_A[name] = a
        self.lora_B[name] = b
        self.scalings[name] = alpha / float(rank)
        self.dropouts[name] = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        name = self.active_adapter
        if name is None or name not in self.lora_A:
            return out
        x_d = self.dropouts[name](x) if self.training else x
        a_w = self.lora_A[name].to(x_d.dtype)
        b_w = self.lora_B[name].to(x_d.dtype)
        return out + F.linear(F.linear(x_d, a_w), b_w) * self.scalings[name]


class EveLoRASwarmManager:
    """Manages hot-swappable ~330 KB GQA LoRA cartridges over one frozen Eve trunk."""

    def __init__(self, model: EveForCausalLM):
        self.model = model
        for p in self.model.parameters():
            p.requires_grad = False

        self.wrapped: dict[str, GQALoRALinear] = {}
        self.adapter_meta: dict[str, dict] = {}
        self.active_adapter: str | None = None

        gqa_blocks = [(f"core.{i}", blk) for i, blk in enumerate(model.core) if isinstance(blk.mixer, GatedGQA)]
        gqa_blocks.append(("polish", model.polish))
        assert len(gqa_blocks) == 4, f"Expected 4 physical GQA blocks, found {len(gqa_blocks)}"

        for blk_name, blk in gqa_blocks:
            for proj in LORA_TARGET_PROJS:
                orig = getattr(blk.mixer, proj)
                if not isinstance(orig, GQALoRALinear):
                    wrapped_mod = GQALoRALinear(orig)
                    setattr(blk.mixer, proj, wrapped_mod)
                else:
                    wrapped_mod = orig
                self.wrapped[f"{blk_name}.mixer.{proj}"] = wrapped_mod

    def add_adapter(self, name: str, rank: int = 16, alpha: float = 32.0, dropout: float = 0.0):
        for mod in self.wrapped.values():
            mod.add_adapter(name, rank=rank, alpha=alpha, dropout=dropout)
        self.adapter_meta[name] = {
            "rank": rank,
            "alpha": alpha,
            "dropout": dropout,
            "num_matrices": len(self.wrapped),
            "trainable_params": sum(p.numel() for p in self.adapter_parameters(name)),
        }

    def adapter_parameters(self, name: str) -> list[nn.Parameter]:
        params = []
        for mod in self.wrapped.values():
            params.append(mod.lora_A[name])
            params.append(mod.lora_B[name])
        return params

    def set_adapter(self, name: str | None, trainable: bool = False):
        """Hot-swaps active adapter in microseconds. Pass `None` for bit-exact frozen base."""
        self.active_adapter = name
        for mod in self.wrapped.values():
            mod.active_adapter = name
            for aname in mod.lora_A.keys():
                req = bool(trainable and aname == name)
                mod.lora_A[aname].requires_grad = req
                mod.lora_B[aname].requires_grad = req

    def load_adapter(self, path: str, name_override: str | None = None) -> str:
        """Loads a GQA LoRA cartridge (`.safetensors` preferred, legacy `.pt` supported)."""
        if path.endswith(".safetensors"):
            weights, st_meta = load_safetensors_state(path)
            name = name_override or st_meta.get("name") or "adapter"
            meta = json.loads(st_meta["meta_json"]) if "meta_json" in st_meta else {"rank": 16, "alpha": 32.0}
        else:
            payload = torch.load(path, map_location="cpu", weights_only=False)
            name = name_override or payload["name"]
            meta = payload["meta"]
            weights = payload["weights"]

        self.add_adapter(name, rank=meta["rank"], alpha=meta["alpha"], dropout=0.0)
        self.adapter_meta[name] = meta
        device = next(self.model.parameters()).device
        with torch.no_grad():
            for key, mod in self.wrapped.items():
                mod.lora_A[name].copy_(weights[f"{key}.lora_A"].to(device=device, dtype=torch.float32))
                mod.lora_B[name].copy_(weights[f"{key}.lora_B"].to(device=device, dtype=torch.float32))
        return name


@torch.no_grad()
def verify_zero_forgetting_and_swap_speed(
    swarm: EveLoRASwarmManager,
    sample_ids: list[int],
    adapter_names: list[str],
    n_swaps: int = 1000,
) -> dict:
    """Verifies bit-exact 0.0 unmount logit diff and times `n_swaps` adapter switches in microseconds."""
    m = swarm.model
    m.eval()
    device = next(m.parameters()).device
    x = torch.tensor([sample_ids], dtype=torch.long, device=device)

    swarm.set_adapter(None)
    base_0 = m(x)["logits"].float().clone()

    active_deltas = {}
    for name in adapter_names:
        swarm.set_adapter(name)
        la = m(x)["logits"].float()
        active_deltas[name] = round(float((la - base_0).abs().max().item()), 5)

    swarm.set_adapter(None)
    base_1 = m(x)["logits"].float()
    max_drift = float((base_1 - base_0).abs().max().item())
    assert max_drift == 0.0, f"Zero-forgetting violated: {max_drift}"

    cycle = [None] + list(adapter_names)
    times_us = []
    for i in range(n_swaps):
        t0 = time.perf_counter_ns()
        swarm.set_adapter(cycle[i % len(cycle)])
        times_us.append((time.perf_counter_ns() - t0) / 1000.0)
    swarm.set_adapter(None)
    times_us.sort()

    return {
        "max_unmount_logit_diff": max_drift,
        "adapter_active_max_logit_delta": active_deltas,
        "swap_median_us": round(times_us[len(times_us) // 2], 2),
        "swap_p99_us": round(times_us[int(len(times_us) * 0.99)], 2),
    }
