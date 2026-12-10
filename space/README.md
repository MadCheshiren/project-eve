---
title: Project Eve-40M (Looped KDA+GQA + GQA LoRA Swarm)
emoji: "\U0001F9E0"
colorFrom: slate
colorTo: green
sdk: gradio
sdk_version: 4.44.1
app_file: space/app.py
pinned: false
license: apache-2.0
---

# Project Eve-40M — Live CPU Space Deployment

Runs Eve-40M (`76.5 MB` BF16 checkpoint + `330.7 KB` Attention-only GQA LoRA cartridges) on a **free 2-vCPU Hugging Face Space** via `eve_slm/kda_cpu.py` (no CUDA or Triton required).

## Quick Deploy to Hugging Face Spaces

1. Create a new **Gradio (CPU basic — free)** Space on Hugging Face.
2. Copy `eve_slm/`, `space/`, `tokenizer/eve_tier1b_32768.json`, `weights/eve40m_chat_sft.pt` (via Git LFS or HF Hub), and `weights/loras/*.pt` into the Space repo (or set `EVE_HF_REPO=<your-user>/<your-model-repo>` in Space Settings -> Variables).
3. Copy `space/requirements.txt` to the Space root `requirements.txt` and keep `app_file: space/app.py` in the Space root `README.md` YAML header.
