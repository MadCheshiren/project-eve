# Project Eve — Reproducible Colab Notebooks

All experiments in `results/` were executed on Google Colab Pro (Tesla T4 for M0; NVIDIA L4 22.5 GB for M1–M2.6) at $0 extra cloud spend.

## Execution Order

1. `eve_milestone0_sandbox_colab.ipynb` — Milestone 0 zero-budget harness sandbox on `MinimaLabs/KLM-1.6-Chat` (SEAL-Lite rollback gate, routed MOPD stability, Parallel Best-of-8 roofline).
2. `eve_milestone1_tier1a_colab.ipynb` — Tier 1A 4,160-vocab single-digit-locked tokenizer, BPM compiler, 3-width Loop-muP coordinate check (d=256/512/1024), 100% 3-loop parity gate, TST-to-NTP handoff.
3. `eve_milestone1_tier1b_colab.ipynb` — Permanent 32,768-vocab tokenizer (`eve_tier1b_32768.json`, 29 atomic agent tokens), 32K Qwen2.5 BPM map (74.73%), and d=640 stability pass.
4. `eve_milestone2_micro_ablations_colab.ipynb` — Milestone 2-Lite 6-arm, 4-fork controlled micro-ablation shootout (KDA vs GDN-2 vs CFDN, FullLoop vs MixerLoop, 25% Partial RoPE vs NoPE, R=3 vs R=1).
5. `eve40m_pretrain_sft_demo_colab.ipynb` — Milestone 2.5 Stage 1: 400-step sustained-peak pre-flight gate + unbroken 1.0B-token FineWeb-Edu pretrain (`val_loss=3.3872`, `ppl=29.58`, flat Loop-3 RMS `0.212`).
6. `eve40m_sft_v2_eval_colab.ipynb` — Milestone 2.5 Stage 2: non-repeating 64-stack procedural Cachalot v0.4.0 SFT v2 + 10% FineWeb replay + 60-item strictly unseen A/B & Best-of-4/8 benchmark.
7. `eve40m_lora_swarm_train_colab.ipynb` — Milestone 2.6 Training: 3 isolated 330.7 KB Attention-only GQA LoRA cartridges (`rank=16`, 0.43% params, all 10 KDA layers frozen) + bit-exact zero-forgetting & swap latency proof.
8. `eve40m_lora_swarm_eval_mopd_colab.ipynb` — Milestone 2.6 Evaluation: 120-item 3x3 unseen cross-task matrix, Best-of-4 roofline, side-by-side transcripts, and 2-epoch Routed MOPD consolidation comparison.
