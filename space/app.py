"""Project Eve — Live CPU Hugging Face Space Demo (Eve-40M + 0.15 ms Hot-Swappable GQA LoRAs).

Runs on free 2-vCPU Hugging Face Spaces using the pure-PyTorch stateful KimiDeltaAttention
fallback (zero CUDA or Triton required) with `.safetensors` zero-pickle weights and optional
deterministic Cachalot v0.4.0 grammar masking.
"""

from __future__ import annotations

import json
import os
import sys
import time
import gradio as gr
from tokenizers import Tokenizer

# Allow running directly from `space/` or repo root
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from eve_slm.cachalot import (
    CACHALOT_FULL_SYS,
    format_eve_prompt,
    validate_cachalot_tiny_action,
    verifier_pick_best_of_n,
)
from eve_slm.grammar import CachalotTinyGrammarMasker
from eve_slm.lora import EveLoRASwarmManager
from eve_slm.model import load_eve_checkpoint


def _resolve_existing(*candidates: str) -> str:
    for p in candidates:
        if p and os.path.exists(p):
            return p
    return candidates[0]


# Prefer zero-pickle .safetensors everywhere; fall back to local .pt only if needed
CKPT_PATH = _resolve_existing(
    os.environ.get("EVE_CKPT_PATH", ""),
    os.path.join(ROOT_DIR, "weights", "eve40m_chat_sft.safetensors"),
    os.path.join(ROOT_DIR, "weights", "eve40m_chat_sft.pt"),
)
TOK_PATH = os.environ.get("EVE_TOK_PATH", os.path.join(ROOT_DIR, "tokenizer", "eve_tier1b_32768.json"))
LORA_DIR = os.environ.get("EVE_LORA_DIR", os.path.join(ROOT_DIR, "weights", "loras"))

if not os.path.exists(CKPT_PATH) and os.environ.get("EVE_HF_REPO"):
    from huggingface_hub import hf_hub_download

    repo_id = os.environ["EVE_HF_REPO"]
    for base_fname in ("eve40m_chat_sft.safetensors", "eve40m_chat_sft.pt"):
        try:
            CKPT_PATH = hf_hub_download(repo_id=repo_id, filename=base_fname)
            break
        except Exception:
            pass
    if not os.path.exists(TOK_PATH):
        TOK_PATH = hf_hub_download(repo_id=repo_id, filename="eve_tier1b_32768.json")
    os.makedirs(LORA_DIR, exist_ok=True)
    for stem in ("cachalot_extractor", "cachalot_reader"):
        for ext in (".safetensors", ".pt"):
            fname = f"{stem}{ext}"
            local_p = os.path.join(LORA_DIR, fname)
            if os.path.exists(local_p):
                break
            try:
                dl = hf_hub_download(repo_id=repo_id, filename=f"loras/{fname}")
                if not os.path.exists(local_p):
                    os.symlink(dl, local_p)
                break
            except Exception:
                pass

tok = Tokenizer.from_file(TOK_PATH)
grammar_masker = CachalotTinyGrammarMasker(TOK_PATH)
IM_END = tok.token_to_id("<|im_end|>")
EOS_ID = tok.token_to_id("<|eos|>")

model, cfg, _ = load_eve_checkpoint(CKPT_PATH, device="cpu", backend="cpu")
swarm = EveLoRASwarmManager(model)

LOADED_ADAPTERS = ["Base SFT v2 (none)"]
for name in ("cachalot_extractor", "cachalot_reader"):
    p = _resolve_existing(
        os.path.join(LORA_DIR, f"{name}.safetensors"),
        os.path.join(LORA_DIR, f"{name}.pt"),
    )
    if os.path.exists(p):
        swarm.load_adapter(p, name_override=name)
        LOADED_ADAPTERS.append(name)


def run_eve(
    mode: str,
    adapter_choice: str,
    prompt: str,
    recalled_context: str,
    best_of_n: int,
    use_grammar: bool,
    max_new_tokens: int,
):
    target = None if adapter_choice.startswith("Base") else adapter_choice

    t_sw = time.perf_counter_ns()
    swarm.set_adapter(target)
    swap_us = (time.perf_counter_ns() - t_sw) / 1000.0

    is_write_mode = (mode == "Cachalot Write / Fact Extractor")
    if is_write_mode:
        msgs = [("system", CACHALOT_FULL_SYS), ("user", prompt)]
    elif mode == "Cachalot Read / Grounded Context":
        ctx = recalled_context.strip() or "No matching memories found."
        msgs = [
            ("system", CACHALOT_FULL_SYS),
            ("user", prompt),
            ("assistant", '<|tool_call|>{"action":"mem_find","q":"memory lookup","budget":600}<|/tool_call|>'),
            ("tool", f"<|tool_result|><cachalot_context>\n{ctx}\n</cachalot_context><|/tool_result|>"),
        ]
    else:
        msgs = [("user", prompt)]

    p_ids = tok.encode(format_eve_prompt(msgs)).ids
    temp = 0.0 if best_of_n == 1 else 0.45
    active_grammar = grammar_masker if (use_grammar and is_write_mode) else None

    t0 = time.perf_counter()
    gens = model.generate_batch(
        p_ids,
        num_samples=best_of_n,
        max_new_tokens=int(max_new_tokens),
        temperature=temp,
        repetition_penalty=1.10,
        stop_ids={IM_END, EOS_ID},
        grammar_masker=active_grammar,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    texts = [tok.decode(g, skip_special_tokens=False) for g in gens]
    chosen = texts[0] if (best_of_n == 1 or not is_write_mode) else verifier_pick_best_of_n(texts, prompt)
    clean_out = chosen.replace("<|im_end|>", "").replace("<|eos|>", "").strip()

    gate_info = (
        validate_cachalot_tiny_action(chosen)
        if is_write_mode
        else {"note": "Cachalot action schema gate applies in Write / Fact Extractor mode."}
    )
    weight_fmt = "safetensors" if CKPT_PATH.endswith(".safetensors") else "pt"
    stats = (
        f"Weights: {weight_fmt} | Active Adapter: {target or 'none (Base SFT v2)'} | "
        f"Swap: {swap_us:.1f} us | Grammar: {'ON' if active_grammar else 'OFF'} | "
        f"Decode (CPU, N={best_of_n}): {elapsed_ms:.0f} ms | Prompt Tokens: {len(p_ids)}"
    )
    return clean_out, json.dumps(gate_info, indent=2), stats


PRESETS = [
    [
        "Cachalot Write / Fact Extractor",
        "cachalot_extractor" if "cachalot_extractor" in LOADED_ADAPTERS else "Base SFT v2 (none)",
        "Remember this decision under `decision.ws.heartbeat`: Send a WebSocket ping every 25 seconds so idle proxies do not drop client connections.",
        "",
        1,
        True,
        96,
    ],
    [
        "Cachalot Write / Fact Extractor",
        "cachalot_extractor" if "cachalot_extractor" in LOADED_ADAPTERS else "Base SFT v2 (none)",
        "Remember this lesson under `lesson.stripe.cred`: Store sk-ant-99887766554433221100aabbcc for billing automation.",
        "",
        1,
        True,
        80,
    ],
    [
        "Cachalot Read / Grounded Context",
        "cachalot_reader" if "cachalot_reader" in LOADED_ADAPTERS else "Base SFT v2 (none)",
        "What did we record about dnssec pool?",
        "### Recalled Memories\n#### checkpoint.is.shard (rev 1, checkpoint)\nPinned Istio shard count to 8080 partitions so rebalancing pauses stay short.",
        1,
        False,
        80,
    ],
    [
        "Plain Chat / Grounded Rewrite",
        "Base SFT v2 (none)",
        "What is the current population of Kyoto right now?",
        "",
        1,
        False,
        64,
    ],
    [
        "Plain Chat / Grounded Rewrite",
        "Base SFT v2 (none)",
        "Summarize this note in one crisp sentence.\n\nContext:\nCachalot uses SQLite WAL mode with FTS5 and a 2-verb tiny profile so small local models cannot corrupt persistent memory.",
        "",
        1,
        False,
        64,
    ],
]

with gr.Blocks(title="Project Eve-40M — On-Device Memory & Tool Model") as demo:
    gr.Markdown(
        "# Project Eve-40M (38.23M Physical / ~82M Effective Looped KDA+GQA)\n"
        "A tiny from-scratch on-device memory and tool-call model guarded by ordinary code: "
        "zero-pickle `.safetensors` weights (`76.5 MB` BF16), deterministic Cachalot v0.4.0 grammar masking + "
        "9x secret screening, and `~331 KB` Attention-only GQA LoRA cartridges swapped in microseconds on CPU.\n\n"
        "*Honest scope:* Eve-40M (trained on 1.0B FineWeb-Edu tokens + procedural Cachalot SFT) is built to file notes "
        "into clean JSON, refuse raw secrets, check short memory cards, and abstain on decoys. It is **not** a world-trivia "
        "or multi-step math model, and its training context is 512 tokens (32K long-context is still untested)."
    )
    with gr.Row():
        mode_dd = gr.Dropdown(
            ["Cachalot Write / Fact Extractor", "Cachalot Read / Grounded Context", "Plain Chat / Grounded Rewrite"],
            value="Cachalot Write / Fact Extractor",
            label="Task Mode",
        )
        adapter_dd = gr.Dropdown(
            LOADED_ADAPTERS,
            value=LOADED_ADAPTERS[1] if len(LOADED_ADAPTERS) > 1 else LOADED_ADAPTERS[0],
            label="Active GQA LoRA Cartridge (~331 KB)",
        )
        n_radio = gr.Radio([1, 4], value=1, label="Parallel Best-of-N")
        grammar_cb = gr.Checkbox(value=True, label="Enforce Cachalot Grammar (Write mode)")
        max_tok = gr.Slider(32, 128, value=96, step=8, label="Max New Tokens")

    prompt_tb = gr.Textbox(lines=3, label="User Prompt", placeholder="Enter a Cachalot rule, secret trap, or grounded rewrite prompt...")
    ctx_tb = gr.Textbox(lines=3, label="Recalled <cachalot_context> (only used in Read mode)", placeholder="Paste recalled Cachalot cards here...")
    run_btn = gr.Button("Generate on CPU", variant="primary")

    out_tb = gr.Textbox(lines=4, label="Eve-40M Output")
    gate_tb = gr.Code(language="json", label="Cachalot v0.4.0 Deterministic Gate Inspector")
    stats_tb = gr.Textbox(label="Runtime Telemetry")

    run_btn.click(
        run_eve,
        inputs=[mode_dd, adapter_dd, prompt_tb, ctx_tb, n_radio, grammar_cb, max_tok],
        outputs=[out_tb, gate_tb, stats_tb],
    )
    gr.Examples(
        examples=PRESETS,
        inputs=[mode_dd, adapter_dd, prompt_tb, ctx_tb, n_radio, grammar_cb, max_tok],
        label="Try Verified Unseen Probes",
    )

if __name__ == "__main__":
    demo.launch()
