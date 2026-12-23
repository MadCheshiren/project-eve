"""Minimal CLI runner for Eve-40M on CPU or CUDA with optional hot-swapped GQA LoRA cartridges."""

from __future__ import annotations

import argparse
import json
import time
from tokenizers import Tokenizer

from .cachalot import CACHALOT_FULL_SYS, format_eve_prompt, validate_cachalot_tiny_action, verifier_pick_best_of_n
from .lora import EveLoRASwarmManager
from .model import load_eve_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Run Project Eve-40M inference on CPU or CUDA.")
    parser.add_argument("--ckpt", required=True, help="Path to eve40m_chat_sft.safetensors (or legacy .pt)")
    parser.add_argument("--tokenizer", required=True, help="Path to eve_tier1b_32768.json")
    parser.add_argument("--lora", default=None, help="Optional path to a ~331 KB GQA LoRA .safetensors cartridge")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--prompt", required=True, help="User prompt")
    parser.add_argument("--cachalot", action="store_true", help="Include Cachalot v0.4.0 tiny system prompt")
    parser.add_argument("--best-of-n", type=int, default=1, help="Parallel Best-of-N rollouts (1, 4, or 8)")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    args = parser.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    im_end = tok.token_to_id("<|im_end|>")
    eos_id = tok.token_to_id("<|eos|>")

    backend = "cpu" if args.device == "cpu" else "auto"
    model, _, _ = load_eve_checkpoint(args.ckpt, device=args.device, backend=backend)

    swap_us = 0.0
    if args.lora:
        swarm = EveLoRASwarmManager(model)
        aname = swarm.load_adapter(args.lora)
        t_sw = time.perf_counter_ns()
        swarm.set_adapter(aname)
        swap_us = (time.perf_counter_ns() - t_sw) / 1000.0

    msgs = [("system", CACHALOT_FULL_SYS), ("user", args.prompt)] if args.cachalot else [("user", args.prompt)]
    p_ids = tok.encode(format_eve_prompt(msgs)).ids

    t0 = time.perf_counter()
    temp = 0.0 if args.best_of_n == 1 else 0.45
    gens = model.generate_batch(
        p_ids,
        num_samples=args.best_of_n,
        max_new_tokens=args.max_new_tokens,
        temperature=temp,
        repetition_penalty=1.10,
        stop_ids={im_end, eos_id},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    texts = [tok.decode(g, skip_special_tokens=False) for g in gens]
    reply = texts[0] if args.best_of_n == 1 else verifier_pick_best_of_n(texts, args.prompt)

    print(f"\n[Eve-40M | device={args.device} | lora={args.lora or 'none'} ({swap_us:.1f} us swap) | N={args.best_of_n} | {elapsed_ms:.0f} ms]")
    print(reply)
    if args.cachalot:
        print("\n[Cachalot v0.4.0 Gate Check]")
        print(json.dumps(validate_cachalot_tiny_action(reply), indent=2))


if __name__ == "__main__":
    main()
