"""Configuration dataclasses and canonical tier presets for Project Eve."""

from dataclasses import dataclass


@dataclass
class EveConfig:
    """Unified 1 + 12x3 + 1 (38 effective layer) looped KDA + Gated GQA configuration."""

    vocab_size: int = 32768
    hidden_size: int = 384
    intermediate_size: int = 1024
    num_core_layers: int = 12
    num_loops: int = 3
    linear_head_dim: int = 64
    gqa_head_dim: int = 64
    gqa_num_kv_heads: int = 2
    rope_theta: float = 1e7
    rope_frac: float = 0.25
    max_seq_len: int = 2048
    base_width: int = 256
    mup_init_std: float = 0.02
    use_grad_ckpt: bool = False


def eve_40m_config(**overrides) -> EveConfig:
    """Eve-40M (Milestone 2.5 & 2.6 verified): 38.23M physical / ~82M effective active params."""
    return EveConfig(**overrides)


def eve_100m_config(**overrides) -> EveConfig:
    """Tier 1B Eve-100M (Milestone 3 target): ~92.9M–101.9M physical / ~242M effective active params."""
    defaults = dict(
        hidden_size=640,
        intermediate_size=1792,
        gqa_num_kv_heads=2,
        max_seq_len=32768,
    )
    defaults.update(overrides)
    return EveConfig(**defaults)


def eve_400m_config(**overrides) -> EveConfig:
    """Tier 2 Eve-400M v3 (Endgame target): ~388M–395M physical / ~950M effective active params."""
    defaults = dict(
        hidden_size=1024,
        intermediate_size=4864,
        gqa_num_kv_heads=4,
        max_seq_len=32768,
    )
    defaults.update(overrides)
    return EveConfig(**defaults)
