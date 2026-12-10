"""Pure-PyTorch bit-exact KimiDeltaAttention (KDA) fallback for CPU / non-Triton inference.

Matches `fla.layers.KimiDeltaAttention` parameter names and forward mathematics 1:1 so
checkpoints trained with CUDA Triton kernels (`eve40m_chat_sft.pt`) load cleanly with
`strict=True` on CPU, Apple Silicon, or GPU without installing `flash-linear-attention`.

Supports O(1)-per-token stateful recurrent decoding (`conv_state` + `[B, H, K, V]` linear
state) with independent per-loop state slots for Project Eve's 3-pass looped core.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PureShortConv1d(nn.Module):
    """Causal depthwise Conv1d + SiLU matching `fla.modules.ShortConvolution` state_dict keys."""

    def __init__(self, hidden_size: int, kernel_size: int = 4, bias: bool = False):
        super().__init__()
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        # Matches nn.Conv1d(hidden_size, hidden_size, kernel_size, groups=hidden_size) weight shape [C, 1, K]
        self.weight = nn.Parameter(torch.empty(hidden_size, 1, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.zeros(hidden_size))
        else:
            self.register_parameter("bias", None)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(
        self,
        x: torch.Tensor,
        conv_state: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Runs causal depthwise conv1d + SiLU.

        Args:
            x: Input tensor of shape `[B, T, C]`.
            conv_state: Optional cached left context `[B, C, K-1]` from prior tokens.
            use_cache: When True, returns updated `[B, C, K-1]` tail buffer.
        """
        B, T, C = x.shape
        K = self.kernel_size
        x_t = x.transpose(1, 2)  # [B, C, T]

        if conv_state is not None:
            x_padded = torch.cat([conv_state.to(x_t.dtype), x_t], dim=-1)  # [B, C, K-1+T]
        else:
            x_padded = F.pad(x_t, (K - 1, 0))  # [B, C, K-1+T]

        new_state = x_padded[:, :, -(K - 1):].detach() if (use_cache and K > 1) else None

        y = F.conv1d(
            x_padded.float(),
            self.weight.float(),
            self.bias.float() if self.bias is not None else None,
            groups=C,
        )
        y = F.silu(y).transpose(1, 2).to(x.dtype)  # [B, T, C]
        return y, new_state


class PureRMSNormGated(nn.Module):
    """Sigmoid-gated RMSNorm matching `fla.modules.FusedRMSNormGated(activation='sigmoid')`."""

    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        norm = x_f.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        normed = x_f * norm * self.weight.float()
        out = normed * torch.sigmoid(gate.float())
        return out.to(x.dtype)


class PurePyTorchKimiDeltaAttention(nn.Module):
    """Exact pure-PyTorch reference & CPU-cacheable implementation of `fla.layers.KimiDeltaAttention`."""

    def __init__(
        self,
        hidden_size: int = 384,
        expand_v: float = 1.0,
        head_dim: int = 64,
        num_heads: int = 6,
        num_v_heads: int | None = None,
        use_short_conv: bool = True,
        conv_size: int = 4,
        conv_bias: bool = False,
        allow_neg_eigval: bool = False,
        norm_eps: float = 1e-5,
        layer_idx: int | None = None,
        **kwargs,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.expand_v = expand_v
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.num_v_heads = num_v_heads if num_v_heads is not None else num_heads
        self.use_short_conv = use_short_conv
        self.conv_size = conv_size
        self.allow_neg_eigval = allow_neg_eigval
        self.layer_idx = layer_idx

        self.head_k_dim = head_dim
        self.head_v_dim = int(head_dim * expand_v)
        self.key_dim = int(self.num_heads * self.head_k_dim)
        self.value_dim = int(self.num_v_heads * self.head_v_dim)
        self.gate_dim = int(self.num_v_heads * self.head_k_dim)

        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)

        if use_short_conv:
            self.q_conv1d = PureShortConv1d(self.key_dim, kernel_size=conv_size, bias=conv_bias)
            self.k_conv1d = PureShortConv1d(self.key_dim, kernel_size=conv_size, bias=conv_bias)
            self.v_conv1d = PureShortConv1d(self.value_dim, kernel_size=conv_size, bias=conv_bias)

        self.f_proj = nn.Sequential(
            nn.Linear(hidden_size, self.head_v_dim, bias=False),
            nn.Linear(self.head_v_dim, self.gate_dim, bias=False),
        )
        self.b_proj = nn.Linear(hidden_size, self.num_v_heads, bias=False)

        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.zeros(self.gate_dim, dtype=torch.float32))

        self.g_proj = nn.Sequential(
            nn.Linear(hidden_size, self.head_v_dim, bias=False),
            nn.Linear(self.head_v_dim, self.value_dim, bias=True),
        )
        self.o_norm = PureRMSNormGated(self.head_v_dim, eps=norm_eps)
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        slot_cache: dict | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, dict | None]:
        """Forward pass supporting both full-sequence prefill and O(1) 1-token recurrent steps.

        Args:
            hidden_states: `[B, T, D]` input tensor.
            slot_cache: Optional per-pass dict `{"conv": (cq, ck, cv), "S": [B, HV, K, V]}`.
            use_cache: If True, returns updated `slot_cache` for incremental decoding.
        """
        B, T, _ = hidden_states.shape
        H, HV = self.num_heads, self.num_v_heads
        K, V = self.head_k_dim, self.head_v_dim
        G = HV // H

        q_in = self.q_proj(hidden_states)
        k_in = self.k_proj(hidden_states)
        v_in = self.v_proj(hidden_states)

        if self.use_short_conv:
            cq, ck, cv = slot_cache["conv"] if (slot_cache is not None and "conv" in slot_cache) else (None, None, None)
            q, cq_new = self.q_conv1d(q_in, conv_state=cq, use_cache=use_cache)
            k, ck_new = self.k_conv1d(k_in, conv_state=ck, use_cache=use_cache)
            v, cv_new = self.v_conv1d(v_in, conv_state=cv, use_cache=use_cache)
        else:
            q, k, v = F.silu(q_in), F.silu(k_in), F.silu(v_in)
            cq_new = ck_new = cv_new = None

        g_raw = self.f_proj(hidden_states).view(B, T, HV, K).float()
        beta_raw = self.b_proj(hidden_states).view(B, T, HV).float()

        # Exact fla KDA gate & beta transforms:
        # g = -exp(A_log) * softplus(f_proj(x) + dt_bias), beta = sigmoid(b_proj(x))
        neg_exp_a = -self.A_log.float().exp().view(1, 1, HV, 1)
        g = neg_exp_a * F.softplus(g_raw + self.dt_bias.float().view(1, 1, HV, K))
        beta = torch.sigmoid(beta_raw)
        if self.allow_neg_eigval:
            beta = beta * 2.0

        # Exact fla `use_qk_l2norm_in_kernel=True` + query scale 1 / sqrt(K)
        q_f = F.normalize(q.view(B, T, H, K).float(), p=2, dim=-1, eps=1e-6)
        k_f = F.normalize(k.view(B, T, H, K).float(), p=2, dim=-1, eps=1e-6)
        v_f = v.view(B, T, HV, V).float()

        if G > 1:
            q_f = q_f.repeat_interleave(G, dim=2)
            k_f = k_f.repeat_interleave(G, dim=2)
        q_f = q_f * (K ** -0.5)

        if slot_cache is not None and slot_cache.get("S") is not None:
            S = slot_cache["S"].float().clone()
        else:
            S = torch.zeros(B, HV, K, V, dtype=torch.float32, device=hidden_states.device)

        o = torch.empty(B, T, HV, V, dtype=torch.float32, device=hidden_states.device)
        for t in range(T):
            q_t = q_f[:, t]       # [B, HV, K]
            k_t = k_f[:, t]       # [B, HV, K]
            v_t = v_f[:, t]       # [B, HV, V]
            decay_t = g[:, t].exp().unsqueeze(-1)  # [B, HV, K, 1]
            b_t = beta[:, t].unsqueeze(-1)         # [B, HV, 1]

            S = S * decay_t
            # Delta-rule update: S <- S + (beta * k)^T (v - k^T S)
            pred_v = (k_t.unsqueeze(-1) * S).sum(dim=-2)  # [B, HV, V]
            delta_v = v_t - pred_v
            S = S + (b_t * k_t).unsqueeze(-1) * delta_v.unsqueeze(-2)
            o[:, t] = (q_t.unsqueeze(-1) * S).sum(dim=-2)

        o = o.to(hidden_states.dtype)
        g_out = self.g_proj(hidden_states).view(B, T, HV, V)
        o = self.o_norm(o, g_out).reshape(B, T, self.value_dim)
        out = self.o_proj(o)

        new_cache = None
        if use_cache:
            new_cache = {
                "S": S.detach(),
                "conv": (cq_new, ck_new, cv_new) if self.use_short_conv else None,
            }
        return out, new_cache
