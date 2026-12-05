# LLM Prompt History & Decision Log

> **Purpose (Ground Rule #3):** Track prompts used during development of the Retinal Image Review Tool, along with what was **adopted**, **modified**, or **discarded** and why.

## Logging Convention

Each entry records:
- **Entry ID** (`001`, `002`, ...) and **Timestamp** (ISO-8601 local time)
- **Phase** (e.g., `Planning`, `Setup`, `Training`, `Evaluation`, `UI`, `Testing`)
- **Tool / Model**
- **Prompt** (exact or faithfully summarized user/assistant prompt)
- **Adopted**: What was accepted as proposed
- **Modified**: What was changed or adapted and why
- **Discarded**: What was rejected or deferred and why

You can append new entries using:
```bash
python3 scripts/log_prompt.py \
  --phase "PhaseName" \
  --tool "Antigravity" \
  --prompt "..." \
  --adopted "..." \
  --modified "..." \
  --discarded "..."
```

---

## Entries

### Entry 001 — 2026-12-05T13:26:29+01:00
- **Phase:** Planning
- **Tool / Model:** Antigravity
- **Prompt:** `/plan how to best implement the given task for the MLE engineering job with the given time and available resources. weigh pros & cons. start with MVP. then plan for the WOW demo if there is time. read the paper and the task in the folder. keep in mind the specs of my macbook pro : MacBook Pro with an Apple M5 (10 CPU and 10 GPU cores) and 16 GB of memory shared between CPU and GPU, running macOS 26.6, with 174 GB of free disk. i also have an nvidia 4090 RTC with 25 GB VRAM`
- **Adopted:**
  - Two-machine split: fine-tuning, calibration, and validation on RTX 4090 (WSL/PyTorch); offline-capable Streamlit + SQLite + MPS inference demo on M5 MacBook Pro.
  - Phased MVP -> WOW Demo roadmap: `SwinV2-tiny` (27.6M) fine-tuned on EAM and externally validated/demoed on IDRiD (516 images) with Temperature Scaling and Blind-First review UI.
  - WOW extensions targeted directly at the PLOS One paper's Limitations section (Grad-CAM, `RETFound-DINOv2-CFP` side-by-side + hardware profiling, red-free/CLAHE view, image quality + agreement dashboard).
- **Modified:**
  - Confirmed RTX 4090 is on a separate Windows+WSL machine, so training/evaluation scripts will be standalone (`scripts/train.py`, `scripts/evaluate.py`) with checkpoint export back to the MacBook Pro.
- **Discarded:**
  - Using unverified community Hugging Face DR checkpoints as the primary model (kept only as a fallback if training/data download were blocked).

### Entry 002 — 2026-12-05T13:51:12+01:00
- **Phase:** Setup
- **Tool / Model:** Antigravity
- **Prompt:** `first Initialize repo with uv (Python 3.12) and pyproject.toml. Create docs/llm_prompts_log.md to track prompts used and what we adopted, modified, or discarded (required by Ground Rules). and setup prompt history trackig.`
- **Adopted:**
  - Git repository initialization with `.gitignore` excluding `.venv/`, datasets, checkpoints, and SQLite `.db` files.
  - `uv` project configuration pinned to Python `3.12` (`.python-version`, `pyproject.toml`) with optional dependency groups (`explain`, `train`, `dev`).
  - `docs/llm_prompts_log.md`, `scripts/log_prompt.py` CLI helper, and `AGENTS.md` workspace rule for automatic prompt logging.
- **Modified:**
  - Deferred `uv sync` of heavy ML packages until the next step per user instruction to pause after initial setup.
- **Discarded:**
  - None.

### Entry 003 — 2026-12-05T14:05:46+01:00
- **Phase:** Phase 1 - Parallel Tracks
- **Tool / Model:** Antigravity
- **Prompt:** `plan phase 1: parallel tracks (fine-tuning Swin on RTX 4090 vs Streamlit clinical review app on M5 MacBook Pro) with separate git branches`
- **Adopted:** Shared artifact contract (src/constants.py, src/calibration.py) on main; disjoint branches gpu-swin-training and streamlit-clinical-review; HuggingFace AutoImageProcessor + calibration.json drop-in contract
- **Modified:** Added explicit demo_fallback mode in DRModelService so Mac UI is testable before 4090 weights arrive without silent fake confidence
- **Discarded:** Modifying pyproject.toml separately per branch (finalized requests dependency on main first to prevent merge conflicts)
