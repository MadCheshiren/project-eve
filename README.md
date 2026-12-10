# Project Eve

**Ultra-Efficient Looped Hybrid Small Language Models (`1 + 12x3 + 1` KDA + Gated GQA) with Hot-Swappable Attention-Only LoRA Cartridges and External Zettelkasten Memory (Cachalot v0.4.0)**

Project Eve is an independent AI systems research project exploring how far a 40M–400M parameter edge co-processor can go when parameter budget is reinvested into **recurrent depth** (reusing 12 physical core layers across 3 passes for 38 effective layers), **3:1 linear-global hybrid attention** (`KimiDeltaAttention` + Gated GQA with 25% Partial RoPE), **hot-swappable ~330 KB Attention-only GQA LoRA cartridges**, and **external atomic memory** (Cachalot v0.4.0 SQLite WAL + FTS5) instead of memorizing world trivia inside dense weights.

Everything verified in `results/` was executed end-to-end on a single **Google Colab Pro NVIDIA L4** at **$0 extra cloud spend**.

---

## Architecture (`EveConfig v3.0`)

```
input_ids (32,768 single-digit-locked BPE vocab, 29 atomic agent/MCP tokens)
   │
   ▼
Prelude (1 unlooped KDA layer, conv1d k=4, res_scale = 1/sqrt(12))
   │
   ▼  ┌────────────────────────────────────────────────────────┐
   └─▶│ Looped Core — 12 physical layers × R=3 passes (36 eff) │
      │   3 × [3 KDA linear layers + 1 Gated GQA layer]        │
      │   True Loop-muP core res_scale = 1 / (sqrt(12) * 3)    │
      │   Separate per-pass recurrent & KV state slots         │
      └────────────────────────────────────────────────────────┘
   │
   ▼
Polish (1 unlooped Gated GQA layer + QK-Norm, res_scale = 1/sqrt(12))
   │
   ▼
RMSNorm → Tied LM Head (width-scaled 1 / width_mult)
```

- **Eve-40M (Verified in M2.5 & M2.6):** `d=384`, `intermediate=1024`, `38.23M` physical (`12.58M` embeddings + `25.65M` trunk) / `~82M` effective active, `76.5 MB` BF16 (`~28 MB` Q4 trunk + Q8 emb), `~63–70 MB` RAM at 32K context.
- **CPU Inference without Triton:** `eve_slm/kda_cpu.py` provides a pure-PyTorch bit-exact `KimiDeltaAttention` fallback with `O(1)`-per-token stateful recurrent and conv1d caching so checkpoints trained with `fla` Triton kernels load with `strict=True` on CPU and free Hugging Face Spaces.

---

## Key Verified Results (`results/`)

### 1. Milestone 2.5 — 1.0B-Token Pretraining & SFT v1→v2 Ablation (Eve-40M, Colab L4)

- **1.0B Pretrain (`results/eve40m_pretrain_log.json`):** Single unbroken 20.4h L4 run (`40,690` steps, `24,576` tok/step, dead-flat `7.73 GB` VRAM, `~13.4K tok/s`). Final & global-best **`val_loss = 3.3872` (`ppl = 29.58`)** with zero NaNs and flat recurrent activations (`L1/L2/L3 RMS = 0.069 / 0.124 / 0.212`, peak `0.248`) after fixing true Loop-muP scaling `1/(sqrt(L)*R)`, FP32 master weights, and `generate_text()` eval-mode leakage.
- **60-Item Strictly Unseen Cachalot v0.4.0 Benchmark (`0%` train tech overlap, `results/eve40m_sft_v2_eval_report.json`):**

| Configuration (n=60 Unseen) | Valid JSON | Cachalot Gates | Action Acc | Exact Copy Pass | Doom Loops | FineWeb PPL | Latency (ms/prompt) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SFT v1 (Greedy N=1) | 36.7% | 31.7% | 25.0% | 20.0% | 55.0% | 57.61 | 9,303.5 |
| SFT v2 (Greedy N=1) | 88.3% | 70.0% | 70.0% | 60.0% | 1.7% | 35.45 | 5,306.0 |
| SFT v2 + Best-of-4 | 91.7% | 85.0% | 85.0% | 73.3% | 0.0% | 35.45 | 5,822.6 (+9.7%) |
| SFT v2 + Best-of-8 | **96.7%** | **91.7%** | **91.7%** | **78.3%** | **0.0%** | **35.45** | 6,770.6 (+27.6%) |

### 2. Milestone 2.6 — Attention-Only GQA LoRA Swarm & Routed MOPD (`results/eve40m_lora_swarm_bench_report.json`)

Three isolated **`330.7 KB` BF16** LoRA cartridges (`rank=16`, `163,840` params = `0.43%` of Eve-40M) attached strictly to `q/k/v/o` of the 4 sparse GQA layers with **all 10 physical KDA layers frozen**, evaluated across **120 strictly unseen zero-overlap prompts** (`40` per domain):

| Configuration (0% Train Overlap) | Bench 1: Fact Extract | Bench 2: Reader & STALE | Bench 3: Strict JSON | FineWeb PPL | Key Signal |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Base SFT v2 (no adapter) | 32.5% | 32.5% | 0.0% (0% JSON) | 35.45 | propose 1/16 · secret 1/10 · decoy 0/5 |
| + LoRA: `cachalot_extractor` | **72.5% (+40.0 pp)** | 40.0% (n=15) | 0.0% (n=15) | 36.35 | propose 6/16 · secret **9/10** · low_spec **6/6** · 0% loops |
| + LoRA: `cachalot_reader` | 33.3% (n=15) | **40.0% (+7.5 pp)** | 0.0% (n=15) | 36.24 | decoy abstain **5/5** (was 0/5) · empty **5/5** |
| + LoRA: `strict_json_extractor` | 13.3% (n=15) | 20.0% (n=15) | 0.0% (20% JSON) | 36.97 | Proves wrong-LoRA interference on B1/B2 |
| 0 ms Routed Swarm (Greedy N=1) | **72.5%** | **40.0%** | 0.0% | **35.45*** | Macro avg 21.7% → **37.5% (+15.8 pp)**; `0.0` unmount drift |
| Routed Swarm + Best-of-4 | **75.0% (+42.5 pp)** | — | 0.0% (45% JSON) | 35.45* | B1: **97.5% JSON**, **92.5% Gates**, 7/16 propose |
| Routed MOPD (1 Unified Model) | 60.0% | 30.0% | — | 36.82 | secret 10/10, but propose 0/16 & decoy 0/5 |

- **Systems proof:** Bit-exact **`0.0`** unmount logit drift across all adapters; **`148.73 us` (`0.149 ms`) median hot-swap latency** (`160.55 us` p99 over 1,000 switches).

---

## Candid Limitations (Documented Honestly)

1. **No reliable ungrounded world trivia:** A 25.65M trunk stores ~6.4 MB of factual capacity; facts are intentionally externalized to Cachalot.
2. **Zero-shot schema limit for `0.43%` GQA LoRAs:** `strict_json_extractor` lifted Valid JSON from `0.0% -> 45.0%` (Best-of-4) but scored `0.0%` all-4-unseen-keys exact pass — showing tiny GQA LoRAs sharpen partially learned base skills (`+40.0 pp`) rather than teaching brand-new formats from a `0.0%` base.
3. **Suffix-positioned `STALE:` warnings (`0/10`):** `cachalot_reader` stopped at `<|im_end|>` right after copying the rule before emitting a trailing warning; prefixing `STALE:` at token 1 resolves this.
4. **Rare unseen compound subword morphs** (`zstd`, `db/crdb.sql`) and the **512-token trained window** (architecture already supports 2K–32K via KDA + 25% Partial RoPE `theta=1e7` with a short long-context extension pass).

---

## Quickstart (CPU Inference & Live Demo)

```bash
pip install -e ".[space]"

# CLI inference on CPU with 330.7 KB cachalot_extractor LoRA
python -m eve_slm.cli \
  --ckpt weights/eve40m_chat_sft.pt \
  --tokenizer tokenizer/eve_tier1b_32768.json \
  --lora weights/loras/cachalot_extractor.pt \
  --device cpu \
  --cachalot \
  --prompt "Remember this decision under \`decision.ws.heartbeat\`: Send a WebSocket ping every 25 seconds so idle proxies do not drop client connections."

# Launch the Gradio Space locally on CPU
python space/app.py
```

---

## Repository Structure

- [`eve_slm/`](eve_slm/) — Clean Python package (`config.py`, pure-PyTorch stateful `kda_cpu.py`, `model.py`, `lora.py`, `cachalot.py`, `cli.py`).
- [`space/`](space/) — Free-tier CPU Hugging Face Space Gradio app (`app.py`, `requirements.txt`, `README.md`).
- [`paper/project_eve_paper.md`](paper/project_eve_paper.md) — Complete technical paper draft synthesizing Milestones 0–2.6.
- [`results/`](results/) — Raw ground-truth JSON logs from all verified Colab Pro L4 runs.
- [`notebooks/`](notebooks/) — Reproducible Colab Pro notebooks from Milestone 0 through Milestone 2.6.
- [`tokenizer/`](tokenizer/) — Permanent 32,768 single-digit-locked STEM/code BPE tokenizer (`eve_tier1b_32768.json`).
- [`tests/`](tests/) — Automated unit tests for Cachalot v0.4.0 gates, checkpoint tensor-schema parity, stateful CPU KDA decoding, and zero-forgetting LoRA swaps.

## License

Apache-2.0
