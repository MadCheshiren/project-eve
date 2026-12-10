"""Project Eve (eve_slm) — Ultra-Efficient Looped Hybrid SLMs with Hot-Swappable GQA LoRAs."""

from .config import EveConfig, eve_40m_config, eve_100m_config, eve_400m_config
from .cachalot import (
    CACHALOT_TINY_SYS,
    CACHALOT_FULL_SYS,
    format_eve_prompt,
    validate_cachalot_tiny_action,
    check_cachalot_secrets,
    check_specificity_gate,
    has_doom_loop,
    verifier_pick_best_of_n,
)

__all__ = [
    "EveConfig",
    "eve_40m_config",
    "eve_100m_config",
    "eve_400m_config",
    "EveForCausalLM",
    "load_eve_checkpoint",
    "GQALoRALinear",
    "EveLoRASwarmManager",
    "verify_zero_forgetting_and_swap_speed",
    "CACHALOT_TINY_SYS",
    "CACHALOT_FULL_SYS",
    "format_eve_prompt",
    "validate_cachalot_tiny_action",
    "check_cachalot_secrets",
    "check_specificity_gate",
    "has_doom_loop",
    "verifier_pick_best_of_n",
]


def __getattr__(name: str):
    if name in ("EveForCausalLM", "load_eve_checkpoint"):
        from . import model
        return getattr(model, name)
    if name in ("GQALoRALinear", "EveLoRASwarmManager", "verify_zero_forgetting_and_swap_speed"):
        from . import lora
        return getattr(lora, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
