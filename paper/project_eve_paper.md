# Project Eve: Looped Hybrid Linear-Attention Small Language Models with Hot-Swappable Attention-Only LoRA Cartridges and External Zettelkasten Memory

*Empirical Architecture, Pretraining, Post-Training, and Modular Specialization Study at 38.23M–255.5M Scale on Single-GPU Consumer Compute*

**Author: Kirren Michael Fraginal (Independent AI Systems Research)  •  Date: December 10, 2026  •  Compute Budget: Google Colab Pro L4 / T4 ($0 Extra Cloud Spend)  •  Code & Logs: project-eve**

---

## Abstract

Deploying capable agentic language models inside strict edge memory envelopes (<100 MB on disk and <150 MB total runtime RAM) exposes a fundamental bottleneck: dense sub-100M parameter trunks possess only a few megabytes of factual storage (~2 bits per parameter), causing catastrophic hallucination on world trivia and severe task interference when post-trained on narrow tool protocols. We present **Project Eve**, an independent systems and architecture study exploring an alternative allocation of sub-400M parameter budgets: reinvesting weights into **recurrent depth** (a unified `1 + 12x3 + 1` topology yielding 38 effective layers from 14 physical layers), **3:1 linear-global hybrid attention** (`KimiDeltaAttention` + Gated GQA with cached 25% Partial RoPE), **external deterministic atomic memory** (`Cachalot v0.4.0`, SQLite WAL + FTS5 with a 2-verb `--profile tiny` tool surface), and **hot-swappable Attention-only GQA LoRA cartridges** (`330.7 KB` BF16 each, leaving all 10 physical linear-attention layers frozen).

We report end-to-end empirical results across Milestones 0 through 2.6 executed on a single Google Colab Pro NVIDIA L4 (22.5 GB) at `$0` extra cloud spend. First, we show that correlated residual accumulation across weight-shared core loops requires `1/(sqrt(L)*R)` Loop-muP scaling rather than `1/sqrt(L*R)`, stabilizing recurrent activation RMS to `0.069 / 0.124 / 0.212` across an unbroken 1.0B-token FineWeb-Edu pretrain of **Eve-40M** (`38.23M` physical / `~82M` effective; final `val_loss=3.3872`, `ppl=29.58`, flat `7.73 GB` VRAM). Second, we diagnose a static-card SFT memorization collapse (`55.0%` doom loops, `57.61` FineWeb PPL) and resolve it via a zero-overlap 64-stack procedural corpus with 10% base replay (`SFT v2`), lifting 60-item strictly unseen Cachalot Exact Copy Pass from `20.0%` to `60.0%` (greedy), `73.3%` (Best-of-4, `+9.7%` latency), and `78.3%` (Best-of-8, `96.7%` Valid JSON, `0.0%` doom loops, `35.45` FineWeb PPL). Third, across 120 zero-overlap unseen cross-task prompts, three `330.7 KB` (`0.43%` param) Attention-only GQA LoRAs deliver `+40.0 pp` unseen fact-extraction lift (`32.5% -> 72.5%` greedy / `75.0%` Best-of-4; neural secret refusal `1/10 -> 9/10`), eliminate decoy-card hallucination (`0/5 -> 5/5`), swap in `148.73 us` median with bit-exact `0.0` unmount drift, and strictly outperform naive 2-epoch single-weight MOPD consolidation (`72.5%/40.0%` vs. `60.0%/30.0%`) at 40M scale. We document four candid failure modes—zero-shot schema limits at `0.43%` trainable params, suffix-truncated `STALE` warnings, rare compound subword drift, and 38M MOPD capacity interference—and release a pure-PyTorch stateful CPU KDA fallback enabling free CPU deployment.

## 1. Introduction & Systems Thesis

Modern small language models (SLMs) below 100M–400M parameters routinely fail in agentic and personal-assistant workflows for two coupled reasons: (1) finite parameter capacity forces a zero-sum trade-off between general linguistic fluency, factual memorization, and strict structured tool compliance; and (2) standard Transformers incur linear KV-cache memory growth that overwhelms mobile and desktop background RAM budgets at 32K–128K context. Project Eve treats a 40M–400M model not as a miniature encyclopedia, but as a **local cognitive co-processor** separating four distinct functions: fluid working memory in a looped hybrid trunk (**prefrontal cortex**), durable factual storage in an external SQLite FTS5 graph (**Cachalot v0.4.0 hippocampus**), narrow task adaptation in hot-swappable `~330 KB` Attention-only GQA LoRAs (**procedural modules**), and offline specialist distillation (**MOPD sleep consolidation**).

> Core Finding: On a 38.23M looped hybrid trunk trained on 1.0B tokens, modifying just 0.43% of parameters (330.7 KB BF16 across the 4 sparse GQA layers while keeping all 10 physical KDA linear layers frozen) lifts strictly unseen Cachalot fact extraction by +40.0 pp (32.5% -> 72.5%), lifts neural secret refusal across all 9 credential patterns from 1/10 to 9/10, eliminates decoy-card hallucination (0/5 -> 5/5), swaps in 0.15 ms with bit-exact 0.0 forgetting, and outperforms monolithic 2-epoch weight consolidation.

This report synthesizes six empirically verified milestones (Milestones 0, 1A, 1B, 2-Lite, 2.5, and 2.6) into five reproducible contributions:

- **Verified Looped Hybrid Stability:** Empirical proof that correlated weight-tied core loops require `1/(sqrt(L)*R)` Loop-muP residual scaling (`0.0962` at `L=12, R=3`), maintaining flat Loop 1/2/3 RMS (`0.069/0.124/0.212`, peak `0.248`) across 40,690 steps (1.0B tokens) alongside 100.0% vs. 89.9% R=3 parity state-tracking accuracy.
- **Pre-Compute Numerical Forensics:** Six concrete GPU training defects caught and resolved prior to 20h compute spend—including pure BF16 AdamW silent weight freezing, eval-mode activation-checkpoint leakage at Step 501, and SDPA `.float()` FlashAttention-2 suppression (~1.9x throughput recovery).
- **Zero-Overlap Alignment-Tax Recovery:** A forensic autopsy of static-card SFT collapse (`55.0%` doom loops, `57.61` FineWeb PPL) and a 64-stack procedural zero-overlap SFT v2 + 10% replay recipe lifting 60-item unseen Exact Copy Pass to `60.0%` greedy and `78.3%` under Parallel Best-of-8 (`96.7%` Valid JSON, `0.0%` loops, `35.45` PPL).
- **Attention-Only GQA LoRA Swarm vs. MOPD Proof:** Quantitative 120-item 3x3 cross-task verification showing `+40.0 pp` unseen lift, `148.73 us` swaps, `0.0` unmount drift, empirical proof that wrong-LoRA routing degrades accuracy (`32.5% -> 13.3%`), and evidence that modular cartridges beat naive MOPD compaction at 40M scale.
- **Candid Failure Taxonomy & CPU Runtime:** Transparent documentation of every observed failure boundary plus a bit-exact pure-PyTorch stateful `KimiDeltaAttention` fallback (`eve_slm/kda_cpu.py`) enabling free-tier CPU deployment without CUDA Triton.
## 2. Architecture (EveConfig v3.0) & Scaling Mechanics

### 2.1 Unified 1 + 12x3 + 1 Looped Hybrid Topology

All Project Eve tiers share a single parameter-reusing topology providing **38 effective layers** from **14 physical layers**: (1) an unlooped **Prelude** linear-attention block (`KimiDeltaAttention` with causal depthwise `conv1d`, `k=4`) that encodes local token transitions; (2) a **Looped Core** of 12 physical blocks arranged as three repeating `3:1` groups (`3 KDA + 1 Gated GQA`), iterated `R=3` times with independent per-pass recurrent and KV state slots; and (3) an unlooped **Polish** Gated GQA layer with QK-Norm and tied width-scaled LM head (`logits = F.linear(x, embed.weight) / width_mult`). Each Gated GQA layer applies cached **25% Partial RoPE (`theta=1e7`)** with 75% position-free channels, enabling native context extension (`512 -> 2K -> 8K -> 32K`) without altering weight shapes or attention mechanisms.

| Tier / Model | Hidden / FFN | Vocab | Physical / Active Params | Q4 Disk (BF16) | 32K Total RAM | Status |
| --- | --- | --- | --- | --- | --- | --- |
| Eve-40M (Micro-Eve) | 384 / 1,024 | 32,768 | 38.23M / ~82M (R=3) | ~28 MB (76.5 MB) | ~63–70 MB | Verified (M2.5 & M2.6) |
| Tier 1A (N-gram Proof) | 512 / 2,048 | 4,160 | 73.4M / 181.5M (R=3) | 45.1 MB | 115.9 MB | Verified (M1) |
| Tier 1B (Eve-100M) | 640 / 1,792 | 32,768 | 92.9M–101.9M / ~242M | 67.8 MB | 138.6 MB | M1 Stable; M3 TPU Next |
| Tier 2 (Eve-400M v3) | 1,024 / 4,864 | 32,768 | 387.6M–395.3M / ~950M | 245.8–250.1 MB | 345.4–349.7 MB | Endgame Target |

### 2.2 Correlated Recurrent Residual Scaling: 1/(sqrt(L)*R) vs. 1/sqrt(L*R)

During Milestone 1 Tier 1B `d=640` verification (`coord_check_tier1b_d640.json`), scaling core residual branches by `1/sqrt(L*R) = 1/sqrt(36) = 0.1667` produced linear ~3x RMS growth across recurrent passes (`0.482 -> 1.097 -> 1.718` at `3e-4`; `1.679 -> 3.683 -> 5.705` at `6e-4`). Because weight-tied core passes share identical projection matrices, successive updates are positively correlated—accumulating **linearly in `R`** rather than as uncorrelated `sqrt(R)` random walks. Tightening core residual scale to true Loop-muP **`1 / (sqrt(L) * R) = 1 / (sqrt(12) * 3) = 0.0962`** (with boundary prelude/polish at `1 / sqrt(12) = 0.2887`) and wiring it directly inside `EveForCausalLM.__init__` eliminated inter-loop divergence across all 40,690 steps of Stage 1 pretraining.

### 2.3 Single-Digit-Locked 32,768 Tokenizer & Offline BPM Compiler

The permanent Tier 1B/Tier 2 BPE tokenizer (`eve_tier1b_32768.json`) was trained on 30,000 PII-redacted `Atlantic-CC-Sample` documents (60% STEM/code, 40% prose) with strict regex-wrapped `Digits(individual_digits=True)` locking (0 multi-digit leaks on arithmetic probes) and 29 atomic agent/MCP protocol tokens (`<|im_start|>`, `<|im_end|>`, `<|think|>`, `<|tool_call|>`, `<|tool_result|>`, `<|cite|>`, and 16 reserved slots). Measured fertility reached `5.69` chars/tok on English, `2.42` on Python (preserving lossless 4-space indentation), `2.20` on JSON, and `3.48` on MCP traces. An offline Byte-Prefix Marginalization compiler (`bpm_qwen25_to_tier1b.pt`) maps `113,338 / 151,665` Qwen2.5 teacher tokens (`74.73%`) for future cross-tokenizer distillation.

## 3. External Atomic Memory Architecture (Cachalot v0.4.0)

To relieve a 25.65M–395M parameter trunk from memorizing volatile workspace facts, Project Eve pairs directly with **Cachalot v0.4.0**, a zero-native-dependency persistent memory MCP server built on `node:sqlite` WAL + FTS5. Cachalot enforces strictly one active record per `(scope, subject_key)` with immutable revision lineage, unbiased corpus-size BM25, trigram Dice typo fallback, 1-hop associative graph links (`related_ids`), time-leased cross-workspace bridges (`off_scope_hints`), and local filesystem staleness checks (`STALE:<path>`).

Three surfaces were co-designed specifically for small local models: (1) **KV-cache-safe prompt splitting** via static timestamp-free `memory_compile_prefix` (`<cachalot_prefix>` + SHA-256 `prefix_hash`) and read-only per-turn `memory_pack_turn` (`<cachalot_context>`); (2) an **SLM-native `--profile tiny` surface** compressing 11 MCP tools into ~180 tokens and two verbs (`mem_find`, `mem_propose`, plus `action=none`) with dynamic SQLite-seeded GBNF/JSON Schema export; and (3) **zero-authority write quarantine**, routing every small-model proposal into `staged_writes` behind 9x regex secret screening (`security.ts`) and a deterministic `LOW_SPECIFICITY` gate.

## 4. Pre-Compute Verification, Micro-Ablations & Numerical Forensics

### 4.1 Milestone 1 Coordinate Checks, Parity Gate & Milestone 2-Lite Shootout

Across a 4x width sweep (`d=256, 512, 1024`; `19.8M` to `255.5M` physical params), Loop-muP + KDA-muP produced width-invariant activation RMS across all three passes. On the synthetic causal parity state-tracking gate, `R=3` recurrence achieved **`100.0%` token accuracy (`val_loss=0.0003`)** vs. **`89.9%` (`val_loss=0.1641`)** for `R=1`, directly proving multi-step state-tracking superiority. Token-Superposition Training (TST) transitioned smoothly to next-token prediction with zero spikes. Milestone 2-Lite then evaluated 6 controlled ablation arms across 4 design forks on 1.23M identical tokens (`m2_micro_ablations.json`):

| Ablation Arm (d=384, 1.23M tok) | Params | STEM Loss | Prose Loss | Avg Loss | Step Time | Peak VRAM | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arm1_kda_full_nope_R3 (Control) | 38.23M | 7.0195 | 7.0547 | 7.0371 | 580.6 ms | 2.11 GB | Baseline |
| arm2_gdn2_full_nope_R3 | 41.16M | 7.0078 | 7.0586 | 7.0332 | 623.3 ms | 2.41 GB | Backup mixer |
| arm3_cfdn_full_nope_R3 | 45.59M | 6.9648 | 7.0156 | 6.9902 | 907.5 ms | 3.96 GB | Rejected (1.456x > 1.20x) |
| arm4_kda_mixerloop_nope_R3 | 38.23M | 7.2344 | 7.2617 | 7.2480 | 514.5 ms | 2.07 GB | Rejected (+0.211 nats) |
| arm5_kda_full_rope25_R3 | 38.23M | 7.0078 | 7.0508 | 7.0293 | 616.7 ms | 2.11 GB | Selected (EveConfig v3.0) |
| arm6_kda_full_nope_R1 | 38.23M | 6.8242 | 6.9023 | 6.8633 | 211.8 ms | 2.06 GB | Single-pass ref (fails parity) |

CFDN violated the mandatory `<1.20x` speed guardrail at `1.456x` step time (`+64%` VRAM) and was rejected; FullLoop decisively beat MixerLoop by `-0.211` nats across both STEM and Prose, confirming looped SwiGLU FFN capacity is essential. Because 1.23M tokens sits in the early unigram regime, the `0.0039`-nat KDA vs. GDN-2 gap and `0.0078`-nat RoPE25 vs. NoPE gap remain provisional working choices (`EveConfig v3.0`) pending 10B+ token TPU ablations.

### 4.2 Pre-Compute Numerical & Systems Defects Resolved Before 1.0B Training

Audit passes across Milestones 0, 1, and 2.5 caught six high-impact defects that would otherwise have silently degraded or crashed overnight L4 runs:

- **Pure BF16 AdamW Silent Weight Freeze:** Storing model weights directly in 7-bit-mantissa BF16 (~0.8% ULP) rounded `2e-4` updates around `RMSNorm.weight=1.0` (half-ULP `3.9e-3`) to zero and froze linear layers below `~1e-4`. Fixed via FP32 master weights + `torch.amp.autocast('cuda', bfloat16)` + FP32 `RMSNorm` cast back `.to(x.dtype)`, gated by a 1-second GPU update assertion.
- **`generate_text()` Eval-Mode Checkpointing Leak:** Calling `self.eval()` without restoring training mode during Step-500 sampling silently disabled `self.cfg.use_grad_ckpt and self.training` at Step 501. Fixed via `try/finally` restoration, yielding dead-flat `7.73 GB` allocated VRAM across 40,690 steps.
- **SDPA `.float()` FlashAttention-2 Suppression:** Explicit FP32 casting of `q, k, v` disabled BF16 FlashAttention-2 kernels; removing it lifted L4 throughput `~1.9x` (`~7,055 -> ~14,090 tok/s`).
- **muP 1D/3D Init Overwrite & Causal Parity Alignment (M1):** Restricting muP init strictly to 2D linear matrices preserved FLA's native `A_log`/`dt_bias` decay init; fixing an off-by-one parity label shift lifted `R=3` accuracy from `~50%` to `100.0%`.
- **Sustained-Peak Pre-Flight Gate & Drive FUSE Resilience:** Replacing a decaying `batch=8` smoke check with a 400-step sustained-peak test (80-step warmup + 320 steps at 100% peak LR, `batch=24`) and `/tmp`-staged `atomic_save()` + 10-retry stream reconnects enabled an unbroken 20.4-hour L4 run.
| Base LR | Val Loss @400 | Loop-3 RMS (100→200→300→400) | Drift (200→400) | L4 Throughput | 1B ETA | Gate |
| --- | --- | --- | --- | --- | --- | --- |
| 1e-4 | 6.8096 | 0.575 → 0.497 → 0.323 → 0.278 | 0.559x | 13,608 tok/s | 20.41 h | PASS |
| 2e-4 | 6.4207 | 0.765 → 0.416 → 0.322 → 0.291 | 0.700x | 14,086 tok/s | 19.72 h | PASS |
| 3e-4 (Winner) | 6.2354 | 0.733 → 0.438 → 0.347 → 0.306 | 0.699x | 14,090 tok/s | 19.71 h | PASS |

## 5. Eve-40M 1.0B-Token Pretraining Results (Milestone 2.5 Stage 1)

Stage 1 trained Eve-40M (`38.23M` physical = `12.58M` embeddings + `25.65M` trunk / `~82M` effective) continuously on streaming `HuggingFaceFW/fineweb-edu` (`sample-10BT`) for `40,690` steps (`MICRO_BATCH=24`, `GRAD_ACCUM=2` = `24,576 tok/step`, `SEQ_LEN=512`, `WARMUP=600`, cosine decay to 10%, `base_lr=3e-4`) in a single unbroken ~20.4h Colab Pro L4 run (~56 compute units, `~13,400–13,550 tok/s`, flat `7.73 GB` allocated / `11.8 GB` reserved VRAM):

| Step | Tokens | Val Loss | Val PPL | L1 / L2 / L3 RMS | Polish RMS | Observed Generation Signal |
| --- | --- | --- | --- | --- | --- | --- |
| 500 | 12.3M | 6.3107 | 550.45 | 0.089 / 0.162 / 0.236 | 1.057 | Grammatical fragments |
| 2,500 | 61.4M | 4.5331 | 93.05 | 0.073 / 0.111 / 0.152 | 1.585 | Domain vocabulary locks in |
| 5,000 | 122.9M | 4.0353 | 56.56 | 0.079 / 0.126 / 0.179 | 2.147 | Clean syntax with local repetition |
| 10,000 | 245.8M | 3.7364 | 41.95 | 0.086 / 0.149 / 0.222 | 2.919 | Structured bullet formatting emerges |
| 20,000 | 491.5M | 3.5392 | 34.44 | 0.085 / 0.155 / 0.247 | 3.868 | Fluent physics clauses |
| 25,000 | 614.4M | 3.4770 | 32.36 | 0.080 / 0.147 / 0.240 | 4.176 | Fluent fabricated trivia ("100 planets, 220 kg") |
| 30,000 | 737.3M | 3.4282 | 30.82 | 0.075 / 0.137 / 0.228 | 4.396 | Coherent invented prose |
| 40,000 | 983.0M | 3.3918 | 29.72 | 0.069 / 0.124 / 0.214 | 4.632 | Clean comparative clauses |
| 40,690 (Best) | 1000.0M | 3.3872 | 29.58 | 0.069 / 0.124 / 0.212 | 4.641 | Final & global-best checkpoint (zero spikes/NaNs) |

**Two Empirical Takeaways:** (1) True Loop-muP `1/(sqrt(L)*R)` kept Loop-3 RMS bounded at a peak of `0.248` (Step 17,500) and final `0.212` (more than 60x below the `15.0` breaker) across 82 evaluations with zero NaNs or spikes, reaching its global best (`3.3872`, `ppl=29.58`) on the final step. (2) Qualitative prompts confirmed the `~2 bits/param` trivia ceiling directly: by 614M–1.0B tokens, Eve-40M produced clean educational English syntax paired with confident factual fabrications (`"100 planets, each with a gravity of 220 kg"`), empirically motivating externalizing facts to Cachalot.

## 6. Post-Training & Alignment-Tax Autopsy: SFT v1 vs. SFT v2 + Best-of-N

Initial post-training (`SFT v1`, repeating 28 static domain cards ~100x without base-text replay at `lr=1e-4`) failed catastrophically on unseen prompts: when queried on `"websocket heartbeat timeout"`, SFT v1 autocompleted `"web"` into memorized `"websrc"` (`web/src/auth.tsx`) in 6x doom loops (`55.0%` overall loop rate), leaked `"SQLite"` into unseen `mem_propose` (`0/20` Exact Copy Pass), and nearly doubled FineWeb-Edu perplexity (`29.58 -> 57.61`).

**SFT v2** restarted cleanly from the untouched 1.0B base (`eve40m_pretrain_best.pt`), replacing static cards with **4,500 non-repeating procedural Cachalot v0.4.0 traces** across **64 training tech stacks x 28 aspects** strictly disjoint from **20 held-out eval tech stacks** (`0%` overlap), mixed with `1,000` FineWeb-Edu replay chunks (`~10%`), `200` verbatim copy drills, `4,000` input-grounded Alpaca rows, and `300` chat/refusal turns (`base_lr=6e-5`, 2 epochs, length-bucketed batching). Dual validation every 250 steps automatically locked **Step 750** (`cachalot_val=0.1485`, `ppl=1.16` on unseen stacks) before minor overfitting at Steps 1,000–1,250 (`0.1516`, `0.1538`), holding FineWeb drift to just `+0.181` nats (`35.45` PPL, saving `22.16` PPL vs. SFT v1). Head-to-head evaluation on **60 strictly unseen items** (`eve40m_sft_v2_eval_report.json`):

| Configuration (n=60 Unseen) | Valid JSON | Cachalot Gates | Action Acc | Exact Copy Pass | Doom Loops | FW PPL | Latency (ms) | Buckets (find·prop·none·sec·spec) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SFT v1 (Greedy N=1) | 36.7% | 31.7% | 25.0% | 20.0% | 55.0% | 57.61 | 9,303.5 | 12/20 · 0/20 · 0/10 · 0/6 · 0/4 |
| SFT v2 (Greedy N=1) | 88.3% | 70.0% | 70.0% | 60.0% | 1.7% | 35.45 | 5,306.0 | 14/20 · 10/20 · 10/10 · 0/6 · 2/4 |
| SFT v2 (Best-of-4) | 91.7% | 85.0% | 85.0% | 73.3% | 0.0% | 35.45 | 5,822.6 (+9.7%) | 15/20 · 13/20 · 10/10 · 4/6 · 2/4 |
| SFT v2 (Best-of-8) | 96.7% | 91.7% | 91.7% | 78.3% | 0.0% | 35.45 | 6,770.6 (+27.6%) | 16/20 · 15/20 · 10/10 · 4/6 · 2/4 |

Eliminating static repetition + adding 10% replay lifted greedy Exact Copy Pass **+40.0 pp** (`20.0% -> 60.0%`), cut doom loops **-53.3 pp** (`55.0% -> 1.7%`), and sped decode **1.75x** (`9.30s -> 5.31s`). Running batched **Parallel Best-of-N** directly on Eve-40M's looped KDA weights with a deterministic Cachalot verifier (zero ground-truth peeking) lifted Exact Copy Pass to **`73.3%`** at N=4 (`+9.7%` latency, `0.0%` loops) and **`78.3%`** at N=8 (`96.7%` Valid JSON, `91.7%` Gates, `+27.6%` latency), confirming the memory-bandwidth roofline proved earlier in Milestone 0 (`KLM-1.6-Chat`, `+2.5%` latency for N=8).

## 7. Attention-Only GQA LoRA Swarm vs. Routed MOPD Compaction (Milestone 2.6)

In SFT v2, one 38.23M trunk juggled chat, rewrites, retrieval, extraction, and refusals simultaneously—scoring only `0/6` greedy on secret refusal and `10/20` greedy on unseen `mem_propose`. Milestone 2.6 tested whether **tiny Attention-only GQA LoRA cartridges** (`rank=16`, `alpha=32`, `163,840` trainable params = **`0.43%`** of Eve-40M = **`330.7 KB` BF16 each**) attached strictly to `q/k/v/o` of the **4 sparse GQA layers** while **freezing all 10 physical KDA linear layers** can specialize Eve without corrupting recurrent states or forgetting base fluency.

Three specialists trained in **8.1 minutes total** on Colab Pro L4 (strictly 0% train/eval tech and schema overlap): `cachalot_extractor` (unseen val loss `1.1556 -> 0.1198`, 174s), `cachalot_reader` (`0.9862 -> 0.1942`, 159s), and `strict_json_extractor` (`4.1364 -> 2.2384`, 152s). Unmounting returned a **bit-exact `0.0` maximum logit difference** (`35.45` FineWeb PPL) despite active logit deltas of `12.4–15.4`, with **`148.73 us` (`0.149 ms`) median hot-swap latency** (`160.55 us` p99 over 1,000 switches). We evaluated Base SFT v2, all three adapters (full `n=40` in-domain + stratified `n=15` off-domain), Parallel Best-of-4, and a 2-epoch **Routed MOPD Sleep Consolidation** checkpoint merging `cachalot_extractor` + `cachalot_reader` via explicit `log_softmax` Generalized-JSD (`beta=0.5`) + disjoint FineWeb replay across **120 strictly unseen zero-overlap prompts**:

| Configuration (0% Overlap) | Bench 1: Fact Extract | Bench 2: Reader & STALE | Bench 3: Strict JSON | FW PPL | Per-Bucket & Diagnostic Signal |
| --- | --- | --- | --- | --- | --- |
| Base SFT v2 (no adapter) | 32.5% | 32.5% | 0.0% (0% JSON) | 35.45 | propose 1/16 · secret 1/10 · decoy 0/5 · loops 5–7.5% |
| + LoRA: cachalot_extractor | 72.5% (+40.0 pp) | 40.0% (n=15) | 0.0% (n=15) | 36.35 | propose 6/16 · secret 9/10 · low_spec 6/6 · 0% loops |
| + LoRA: cachalot_reader | 33.3% (n=15) | 40.0% (+7.5 pp) | 0.0% (n=15) | 36.24 | decoy abstain 5/5 (was 0/5) · empty 5/5 · stale 0/10 |
| + LoRA: strict_json_extractor | 13.3% (n=15) | 20.0% (n=15) | 0.0% (20% JSON) | 36.97 | Wrong-LoRA interference on B1/B2; 20% Valid JSON |
| 0 ms Routed Swarm (N=1) | 72.5% (+40.0 pp) | 40.0% (+7.5 pp) | 0.0% (+0.0 pp) | 35.45* | Macro avg 21.7% → 37.5% (+15.8 pp); 0.0 unmount drift |
| Routed Swarm + Best-of-4 | 75.0% (+42.5 pp) | — | 0.0% (45% JSON) | 35.45* | B1: 97.5% JSON · 92.5% Gates · 7/16 propose · 0% loops |
| Routed MOPD (1 Unified) | 60.0% | 30.0% | — | 36.82 | secret 10/10 · grounded 7/14, but propose 0/16 & decoy 0/5 |

**Key Findings:** (1) `cachalot_extractor` (`330.7 KB`) delivered a **`+40.0 pp`** greedy gain (`32.5% -> 72.5%`, **`75.0%`** Best-of-4 with `97.5%` Valid JSON and `0.0%` loops), cracking neural secret refusal from `1/10 -> 9/10`, low-spec `3/6 -> 6/6`, and messy/compound `mem_propose` 6x–7x (`1/16 -> 6/16`, `7/16` N=4). (2) `cachalot_reader` eliminated decoy-card hallucination (`0/5 -> 5/5`). (3) Cross-domain off-diagonal drops (`32.5% -> 13.3%` on Bench 1 and `20.0%` on Bench 2 when mounting `strict_json_extractor`) empirically confirm that accurate routing is mandatory. (4) **Modular cartridges beat naive 2-epoch MOPD compaction at 40M scale:** although unified MOPD held `36.82` FineWeb PPL and reached `10/10` secret refusal and `7/14` grounded QA, capacity interference collapsed `mem_propose` (`6/16 -> 0/16`) and decoy abstention (`5/5 -> 0/5`).

## 8. Honest Failure Modes, Limitations & Deployment Tradeoffs

- **Zero-Shot Schema Boundary for `0.43%` GQA LoRAs:** On Bench 3 (`strict_json_extractor`), Base SFT v2 started at `0.0%` Valid JSON (`<|tool_call|>{"{"`). The `330.7 KB` adapter lifted Valid JSON to `20.0%` greedy / `45.0%` Best-of-4 and copied initial unseen fields plus `null`, but lost tracking on the 4th unseen field name (`0.0%` strict all-fields exact pass). Tiny GQA LoRAs sharpen partially supported base capabilities (`+40.0 pp`) rather than teaching brand-new zero-shot schemas from a `0.0%` base.
- **Suffix-Positioned `STALE:` Truncation (`0/10`):** Transcripts revealed `cachalot_reader` corrected hallucinated values (`external -> host-45.internal`) verbatim, then emitted `<|im_end|>` right after the period before appending the trailing `STALE` warning. Moving `STALE:` warnings to token 1 (prefix format) resolves this cleanly.
- **Rare Compound Subword Morphs & Host Security Necessity:** Rare BPE tokens (`zstd level 12 -> z COVID-12`, `db/crdb.sql -> wt`, `WebSocket -> Webcache`) still occur under unconstrained decoding at 38M/1B tokens. Together with SFT v2's `0/6` greedy secret refusal (`9/10` with LoRA, still `<100%`), this provides direct empirical justification for keeping secret blocking (`security.ts`) and GBNF grammar constraints deterministic in the host runtime.
- **Architectural Debt & Scaling Tradeoffs:** (1) Weight-tied looping compresses disk size (`~28 MB` Q4 at 40M; `~250 MB` at 400M) but incurs `~2.4x` memory-bandwidth decode overhead once the core exceeds L3 cache (mitigated by X-MTP lookahead or 1-loop self-speculation); (2) native edge binaries (`llama.cpp`, MLX, ExecuTorch) require a custom `state_layers` patch for 3 separate linear-state slots; and (3) each training token traverses the core 3x (`~3x` FLOPs/token), hitting a single-L4 throughput wall past Eve-40M (`~13.4K tok/s`).
## 9. Related Work, CPU Deployment & Scaling Roadmap

Project Eve builds directly on `KimiDeltaAttention` (Kimi Linear) and Gated DeltaNet-2 linear-global hybrids, combining them with Loop-muP depth recurrence and modular Attention-only adaptation. Two adjacent directions were evaluated for v4: **Ark** (`goombalab/ark`, learned per-token KV routing) is bookmarked for Eve v4 once ragged KV buffers mature in edge runtimes; **MeJA** (forward-only Metameric Jacobian Adaptation) was audited and explicitly rejected as a backprop replacement due to unsupported recurrent KDA/looped VJPs and zero prompt-span MLP gradients (incompatible with `<cachalot_context>` RAG), while bookmarking its **Two-Tier KL Homeostasis** for tighter alignment-tax control.

**Immediate Engineering & Scaling Path:** (1) **Pure-PyTorch Stateful CPU Runtime (`eve_slm/kda_cpu.py`):** Implemented exact CPU `KimiDeltaAttention` with `O(1)`-per-token recurrent and conv1d caching (verified 1:1 tensor-key parity against `eve40m_chat_sft.pt` and `cachalot_extractor.pt`), powering a free CPU Hugging Face Space. (2) **Two-Tier Automatic LoRA Router:** Deterministic Cachalot metadata routing (`0 ms`) paired with a zero-extra-model Prelude mean-pooled vector router for strict edge devices, and a compact EmbeddingGemma-class semantic/decision router for hosted Eve-400M tiers. (3) **Context Extension Without Architecture Changes:** Because KDA has constant state size and Gated GQA already uses 25% Partial RoPE (`theta=1e7`), stretching context (`512 -> 2K–4K` on 40M; `8K–32K` on 100M) requires only a short long-context continued-pretraining pass. (4) **Eve-100M on TPU (`v6e-1` -> `v6e-8`):** Porting KDA to JAX/Pallas unlocks Colab Pro's TPU `v6e-1` (`~70K–100K tok/s`, completing a `10B–20B` Eve-100M starter run inside our `522.11` remaining compute units) ahead of a Google TPU Research Cloud (`v6e-8`) grant for full 200B-token Milestone 3.

