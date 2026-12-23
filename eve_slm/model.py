"""EveForCausalLM — 1 + 12x3 + 1 looped KDA + Gated GQA model with CUDA Triton & CPU stateful decoding."""

from __future__ import annotations

import inspect
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import EveConfig, eve_40m_config
from .kda_cpu import PurePyTorchKimiDeltaAttention
from .safetensors_io import load_safetensors_state

try:
    from fla.layers import KimiDeltaAttention as _FLAKimiDeltaAttention
    HAS_FLA = True
except Exception:
    _FLAKimiDeltaAttention = None
    HAS_FLA = False


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        norm = x_f.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x_f * norm * self.weight.float()).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class GatedGQA(nn.Module):
    """Gated Grouped-Query Attention with QK-Norm, cached 25% Partial RoPE, and per-slot KV caching."""

    def __init__(self, cfg: EveConfig):
        super().__init__()
        d = cfg.hidden_size
        hd = cfg.gqa_head_dim
        self.num_heads = d // hd
        self.num_kv_heads = cfg.gqa_num_kv_heads
        self.head_dim = hd
        self.num_groups = self.num_heads // self.num_kv_heads

        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, self.num_kv_heads * hd, bias=False)
        self.v_proj = nn.Linear(d, self.num_kv_heads * hd, bias=False)
        self.g_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.q_norm = RMSNorm(hd)
        self.k_norm = RMSNorm(hd)

        rot_dim = int(hd * cfg.rope_frac)
        rot_dim -= rot_dim % 2
        self.rot_dim = rot_dim
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, rot_dim, 2, dtype=torch.float32) / rot_dim))
        pos = torch.arange(cfg.max_seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("rope_cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("rope_sin", freqs.sin()[None, None, :, :], persistent=False)

    def _apply_rope(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        T = x.shape[2]
        x_rot, x_pass = x[..., :self.rot_dim], x[..., self.rot_dim:]
        cos = self.rope_cos[:, :, offset:offset + T, :]
        sin = self.rope_sin[:, :, offset:offset + T, :]
        x1, x2 = x_rot[..., 0::2].float(), x_rot[..., 1::2].float()
        out_rot = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2).to(x.dtype)
        return torch.cat([out_rot, x_pass], dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        slot_cache: dict | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, dict | None]:
        B, T, D = x.shape
        past_len = slot_cache["k"].shape[2] if (slot_cache is not None and "k" in slot_cache) else 0

        q = self.q_norm(self.q_proj(x).view(B, T, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = self._apply_rope(q, offset=past_len)
        k = self._apply_rope(k, offset=past_len)

        if slot_cache is not None and "k" in slot_cache:
            k_full = torch.cat([slot_cache["k"], k], dim=2)
            v_full = torch.cat([slot_cache["v"], v], dim=2)
        else:
            k_full, v_full = k, v

        new_cache = {"k": k_full.detach(), "v": v_full.detach()} if use_cache else None

        if self.num_groups > 1:
            k_attn = k_full.repeat_interleave(self.num_groups, dim=1)
            v_attn = v_full.repeat_interleave(self.num_groups, dim=1)
        else:
            k_attn, v_attn = k_full, v_full

        is_causal = (past_len == 0 and T > 1)
        attn_out = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=is_causal)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        gate = torch.sigmoid(self.g_proj(x).float()).to(attn_out.dtype)
        return self.o_proj(attn_out * gate), new_cache


def build_kda_layer(cfg: EveConfig, layer_idx: int, backend: str = "auto") -> nn.Module:
    """Instantiates `fla` Triton KDA on CUDA when requested/available, or pure-PyTorch CPU KDA."""
    use_fla = (backend == "fla") or (backend == "auto" and HAS_FLA and torch.cuda.is_available())
    if use_fla and _FLAKimiDeltaAttention is not None:
        sig = inspect.signature(_FLAKimiDeltaAttention.__init__).parameters
        candidate_kwargs = {
            "hidden_size": cfg.hidden_size,
            "head_dim": cfg.linear_head_dim,
            "num_heads": cfg.hidden_size // cfg.linear_head_dim,
            "expand_v": 1.0,
            "mode": "chunk",
            "use_short_conv": True,
            "conv_size": 4,
            "layer_idx": layer_idx,
        }
        return _FLAKimiDeltaAttention(**{k: v for k, v in candidate_kwargs.items() if k in sig})

    return PurePyTorchKimiDeltaAttention(
        hidden_size=cfg.hidden_size,
        head_dim=cfg.linear_head_dim,
        num_heads=cfg.hidden_size // cfg.linear_head_dim,
        expand_v=1.0,
        use_short_conv=True,
        conv_size=4,
        layer_idx=layer_idx,
    )


class EveBlock(nn.Module):
    def __init__(self, cfg: EveConfig, is_gqa: bool, layer_idx: int, res_scale: float = 1.0, backend: str = "auto"):
        super().__init__()
        self.is_gqa = is_gqa
        self.norm1 = RMSNorm(cfg.hidden_size)
        self.mixer = GatedGQA(cfg) if is_gqa else build_kda_layer(cfg, layer_idx, backend=backend)
        self.norm2 = RMSNorm(cfg.hidden_size)
        self.ffn = SwiGLU(cfg.hidden_size, cfg.intermediate_size)
        self.res_scale = res_scale

    def forward(
        self,
        x: torch.Tensor,
        slot_cache: dict | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, dict | None]:
        h = self.norm1(x)
        if isinstance(self.mixer, (GatedGQA, PurePyTorchKimiDeltaAttention)):
            m_out, new_cache = self.mixer(h, slot_cache=slot_cache, use_cache=use_cache)
        else:
            m_raw = self.mixer(h)
            m_out = m_raw[0] if isinstance(m_raw, tuple) else m_raw
            new_cache = None
        x = x + self.res_scale * m_out
        x = x + self.res_scale * self.ffn(self.norm2(x))
        return x, new_cache


def _apply_rep_penalty(logits: torch.Tensor, generated: torch.Tensor, penalty: float, window: int = 64) -> torch.Tensor:
    if penalty <= 1.0 or generated.shape[1] == 0:
        return logits
    recent = generated[:, -window:]
    logits = logits.clone()
    for b in range(logits.shape[0]):
        uniq = torch.unique(recent[b])
        vals = logits[b, uniq]
        logits[b, uniq] = torch.where(vals > 0, vals / penalty, vals * penalty)
    return logits


class EveForCausalLM(nn.Module):
    """Project Eve 1 + 12x3 + 1 looped hybrid language model with Loop-muP residual scaling."""

    def __init__(self, cfg: EveConfig, backend: str = "auto"):
        super().__init__()
        self.cfg = cfg
        self.backend = backend
        boundary_scale = 1.0 / math.sqrt(cfg.num_core_layers)
        core_loop_scale = 1.0 / (math.sqrt(cfg.num_core_layers) * cfg.num_loops)

        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.prelude = EveBlock(cfg, is_gqa=False, layer_idx=0, res_scale=boundary_scale, backend=backend)
        self.core = nn.ModuleList([
            EveBlock(cfg, is_gqa=((i + 1) % 4 == 0), layer_idx=i + 1, res_scale=core_loop_scale, backend=backend)
            for i in range(cfg.num_core_layers)
        ])
        self.polish = EveBlock(cfg, is_gqa=True, layer_idx=cfg.num_core_layers + 1, res_scale=boundary_scale, backend=backend)
        self.final_norm = RMSNorm(cfg.hidden_size)

    def supports_stateful_cache(self) -> bool:
        """True when all KDA layers use the pure-PyTorch stateful fallback."""
        return isinstance(self.prelude.mixer, PurePyTorchKimiDeltaAttention)

    def _run_core_uncached(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.core:
            x, _ = block(x, slot_cache=None, use_cache=False)
        return x

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        past_cache: dict | None = None,
        use_cache: bool = False,
    ) -> dict:
        """Runs full forward pass; maintains independent per-loop state slots when `use_cache=True`."""
        next_cache = {} if use_cache else None

        x = self.embed(input_ids)
        x, c_pre = self.prelude(x, slot_cache=(past_cache.get("prelude") if past_cache else None), use_cache=use_cache)
        if use_cache:
            next_cache["prelude"] = c_pre

        for loop_idx in range(self.cfg.num_loops):
            if self.cfg.use_grad_ckpt and self.training and not use_cache:
                x = checkpoint(self._run_core_uncached, x, use_reentrant=False)
            else:
                for blk_idx, block in enumerate(self.core):
                    slot_key = f"loop{loop_idx}_blk{blk_idx}"
                    slot_in = past_cache.get(slot_key) if past_cache else None
                    x, c_blk = block(x, slot_cache=slot_in, use_cache=use_cache)
                    if use_cache:
                        next_cache[slot_key] = c_blk

        x, c_pol = self.polish(x, slot_cache=(past_cache.get("polish") if past_cache else None), use_cache=use_cache)
        if use_cache:
            next_cache["polish"] = c_pol
        x = self.final_norm(x)

        width_mult = self.cfg.hidden_size / self.cfg.base_width
        logits = F.linear(x, self.embed.weight) / width_mult

        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].float().contiguous().view(-1, self.cfg.vocab_size),
                labels[:, 1:].contiguous().view(-1),
                ignore_index=-100,
            )

        out = {"loss": loss, "logits": logits}
        if use_cache:
            out["cache"] = next_cache
        return out

    @torch.no_grad()
    def generate_batch(
        self,
        prompt_ids: list[int],
        num_samples: int = 1,
        max_new_tokens: int = 96,
        temperature: float = 0.0,
        top_p: float = 0.9,
        repetition_penalty: float = 1.10,
        stop_ids: set[int] | None = None,
        grammar_masker=None,
    ) -> list[list[int]]:
        """Generates `num_samples` continuations in parallel.

        Automatically uses O(1)-per-token stateful recurrent & KV caching when running on
        the pure-PyTorch CPU KDA backend (~15x faster on CPU!). Optional `grammar_masker`
        enforces Cachalot v0.4.0 `--profile tiny` syntax at decode time.
        """
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        use_amp = (device.type == "cuda")
        stop_ids = stop_ids or {2}
        eos_fill = next(iter(stop_ids))

        ids = torch.tensor([prompt_ids], dtype=torch.long, device=device).repeat(num_samples, 1)
        prompt_len = len(prompt_ids)
        finished = torch.zeros(num_samples, dtype=torch.bool, device=device)
        use_step_cache = self.supports_stateful_cache() and (prompt_len + max_new_tokens <= self.cfg.max_seq_len)
        cache = None
        dfa_states = [grammar_masker.initial_state() for _ in range(num_samples)] if grammar_masker is not None else None

        try:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                for step_idx in range(max_new_tokens):
                    if use_step_cache:
                        step_in = ids if step_idx == 0 else ids[:, -1:]
                        out = self(step_in, past_cache=cache, use_cache=True)
                        cache = out["cache"]
                        logits = out["logits"][:, -1, :].float()
                    else:
                        ctx = ids[:, -self.cfg.max_seq_len:]
                        logits = self(ctx)["logits"][:, -1, :].float()

                    if repetition_penalty > 1.0 and ids.shape[1] > prompt_len:
                        logits = _apply_rep_penalty(logits, ids[:, prompt_len:], repetition_penalty)

                    if grammar_masker is not None and dfa_states is not None:
                        logits = grammar_masker.mask_logits(logits, dfa_states)

                    if temperature <= 0.0:
                        next_id = logits.argmax(dim=-1, keepdim=True)
                    else:
                        probs = F.softmax(logits / temperature, dim=-1)
                        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                        cum = torch.cumsum(sorted_probs, dim=-1)
                        sorted_probs[cum - sorted_probs > top_p] = 0.0
                        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                        next_id = sorted_idx.gather(-1, torch.multinomial(sorted_probs, 1))

                    next_id = torch.where(finished.unsqueeze(1), torch.full_like(next_id, eos_fill), next_id)
                    if grammar_masker is not None and dfa_states is not None:
                        for b in range(num_samples):
                            if not bool(finished[b]):
                                nxt_st = grammar_masker.advance(dfa_states[b], int(next_id[b, 0].item()))
                                if nxt_st is not None:
                                    dfa_states[b] = nxt_st
                    ids = torch.cat([ids, next_id], dim=1)

                    for sid in stop_ids:
                        finished |= (next_id.squeeze(1) == sid)
                    if bool(finished.all()):
                        break
        finally:
            if was_training:
                self.train()

        results = []
        for i in range(num_samples):
            seq = ids[i, prompt_len:].tolist()
            for pos, tid in enumerate(seq):
                if tid in stop_ids:
                    seq = seq[: pos + 1]
                    break
            results.append(seq)
        return results

    @torch.no_grad()
    def generate_text(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 96,
        temperature: float = 0.0,
        top_p: float = 0.9,
        repetition_penalty: float = 1.10,
        stop_ids: set[int] | None = None,
    ) -> list[int]:
        return self.generate_batch(
            prompt_ids=prompt_ids,
            num_samples=1,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            stop_ids=stop_ids,
        )[0]


def load_eve_checkpoint(
    path: str,
    device: str = "cpu",
    backend: str = "cpu",
    dtype: torch.dtype | None = None,
) -> tuple[EveForCausalLM, EveConfig, dict]:
    """Loads a saved Eve checkpoint (`.safetensors` preferred, legacy `.pt` supported) with `strict=True`."""
    if path.endswith(".safetensors"):
        import json as _json

        state_dict, meta = load_safetensors_state(path)
        if "cfg_json" in meta:
            cfg_dict = dict(_json.loads(meta["cfg_json"]))
            cfg_dict["use_grad_ckpt"] = False
            cfg = EveConfig(**cfg_dict)
        else:
            cfg = eve_40m_config(use_grad_ckpt=False)
        ckpt = {"cfg": cfg.__dict__, "meta": meta, "format": "safetensors"}
    else:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg_dict = dict(ckpt["cfg"])
        cfg_dict["use_grad_ckpt"] = False
        cfg = EveConfig(**cfg_dict)
        state_dict = ckpt["model"]

    model = EveForCausalLM(cfg, backend=backend)
    model.load_state_dict(state_dict, strict=True)
    if dtype is not None:
        model = model.to(dtype=dtype)
    elif device == "cpu":
        # FP32 is fastest and universally supported on free CPU Spaces
        model = model.to(dtype=torch.float32)
    model = model.to(device=device)
    model.eval()
    return model, cfg, ckpt
