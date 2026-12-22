"""Generate the cloud training notebooks in this folder (single source of truth).

Outputs:
  notebooks/colab_lora_training.ipynb   — Google Colab (Google Drive-backed)
  notebooks/runpod_lora_training.ipynb  — RunPod JupyterLab (/workspace-backed)

Usage (from the repo root):
  python notebooks/build_training_notebooks.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _src(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _src(text)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _src(text),
    }


NOTEBOOK_METADATA = {
    "colab": {"provenance": []},
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}

# ── Shared cell bodies ──────────────────────────────────────────────────────

GPU_CHECK = '''!nvidia-smi

import torch

vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f"\\nGPU : {torch.cuda.get_device_name(0)}")
print(f"VRAM: {vram_gb:.1f} GB")
if vram_gb < 40:
    print("⚠️  Under 40 GB: in the Settings cell (Step 2) set BATCH_SIZE = 1 and GRAD_ACCUM = 1.")'''

INSTALL = '''import os

if not os.path.isdir(AI_TOOLKIT_DIR):
    !git clone https://github.com/ostris/ai-toolkit {AI_TOOLKIT_DIR}
else:
    print("ai-toolkit already present — reusing")

!cd {AI_TOOLKIT_DIR} && git submodule update --init --recursive

# Install requirements_base.txt — NOT requirements.txt: its extra `scipy==1.12.0` pin has no
# wheel for modern Python and kills pip during metadata generation.
!pip install --disable-pip-version-check -r {AI_TOOLKIT_DIR}/requirements_base.txt
!pip install --disable-pip-version-check scipy

# Smoke-check the imports run.py needs — catches silent pip failures HERE, not at launch
import importlib.util

missing = [m for m in ("oyaml", "flatten_json", "safetensors", "transformers",
                       "diffusers", "peft", "accelerate", "scipy")
           if importlib.util.find_spec(m) is None]
if missing:
    raise RuntimeError(f"Missing deps after install: {missing} — scroll up and read the pip output")
print("✔ ai-toolkit installed (key imports OK)")'''

HF_TOKEN = '''# Optional — needed only if the model repo is gated or you hit HF rate limits.
# Leave blank and press Enter to skip.
import getpass
import os

token = getpass.getpass("HF token (blank = skip): ").strip()
if token:
    os.environ["HF_TOKEN"] = token
    print("✔ HF_TOKEN set")
else:
    print("ℹ Continuing without HF_TOKEN")'''

EXTRACT = '''import os
import shutil
import zipfile

os.makedirs(DATASET_DIR, exist_ok=True)
with zipfile.ZipFile(DATASET_ZIP) as zf:
    zf.extractall(DATASET_DIR)

# Tolerate zips that wrapped everything in a single top-level folder → flatten it
if not any(f.lower().endswith(".png") for f in os.listdir(DATASET_DIR)):
    subdirs = [d for d in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, d))]
    if len(subdirs) == 1:
        inner = os.path.join(DATASET_DIR, subdirs[0])
        for f in os.listdir(inner):
            shutil.move(os.path.join(inner, f), os.path.join(DATASET_DIR, f))
        os.rmdir(inner)
        print(f"Flattened nested folder '{subdirs[0]}' → {DATASET_DIR}")

# Drop macOS zip junk
mac_junk = os.path.join(DATASET_DIR, "__MACOSX")
if os.path.isdir(mac_junk):
    shutil.rmtree(mac_junk)

# Verify the repo-standard 1:1 PNG ↔ TXT pairing
stems_png = {os.path.splitext(f)[0] for f in os.listdir(DATASET_DIR) if f.lower().endswith(".png")}
stems_txt = {os.path.splitext(f)[0] for f in os.listdir(DATASET_DIR) if f.lower().endswith(".txt")}
missing_txt = sorted(stems_png - stems_txt)
missing_png = sorted(stems_txt - stems_png)

print(f"PNG: {len(stems_png)} | TXT: {len(stems_txt)} | paired: {len(stems_png & stems_txt)}")
if missing_txt:
    print(f"⚠️  no caption for: {missing_txt[:8]}")
if missing_png:
    print(f"⚠️  no image for  : {missing_png[:8]}")
assert not missing_txt and not missing_png, "Dataset is not 1:1 paired — fix the zip and re-run this cell"
print(f"✔ {len(stems_png)} paired image/caption files ready in {DATASET_DIR}")'''

WRITE_CONFIG = '''import os
import yaml

os.makedirs(OUTPUT_DIR, exist_ok=True)

process = {
    "type": "sd_trainer",
    "training_folder": OUTPUT_DIR,
    "device": "cuda:0",
    "datasets": [{
        "folder_path": DATASET_DIR,
        "caption_ext": "txt",
        "caption_dropout_rate": CAPTION_DROPOUT,
        "shuffle_tokens": False,
        "resolution": [RESOLUTION],
        "cache_latents_to_disk": True,
        "cache_text_embeddings": False,   # required for caption_dropout_rate to apply
    }],
    "model": {
        "name_or_path": MODEL_NAME,
        "arch": ARCH,
        "quantize": True,
        "qtype": "qfloat8",
        "quantize_te": True,
        "qtype_te": "qfloat8",
        "low_vram": False,
    },
    "training_adapter": TRAIN_ADAPTER,
    "save": {
        "dtype": "bfloat16",
        "save_every": SAVE_EVERY,
        "max_step_saves_to_keep": KEEP_SAVES,
    },
    "train": {
        "batch_size": BATCH_SIZE,
        "gradient_accumulation_steps": GRAD_ACCUM,
        "steps": STEPS,
        "gradient_checkpointing": True,
        "train_unet": True,
        "train_text_encoder": False,
        "lr": LR,
        "optimizer": OPTIMIZER,
        "dtype": "bf16",
        "disable_sampling": True,
        "max_grad_norm": 1.0,
    },
    "network": {"type": "lora", "rank": RANK, "alpha": ALPHA, "transformer_only": False},
}
if TRIGGER:
    process["trigger_word"] = TRIGGER   # ai-toolkit adds it only if a caption is missing it

cfg = {
    "job": "extension",
    "config": {"name": RUN_NAME, "process": [process]},
    "meta": {"name": RUN_NAME, "version": "1.0"},
}

os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
with open(CONFIG_PATH, "w", encoding="utf-8") as fh:
    yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)

print(f"✔ Config written → {CONFIG_PATH}\\n")
print(open(CONFIG_PATH, encoding="utf-8").read())'''

LAUNCH = "!cd {AI_TOOLKIT_DIR} && python run.py {RUN_NAME}"

CHECKPOINTS = '''import glob
import os

save_root = os.path.join(OUTPUT_DIR, RUN_NAME)
saves = sorted(glob.glob(os.path.join(save_root, "*.safetensors")))
print(f"Checkpoints in {save_root}:")
for s in saves:
    print(f"  {os.path.basename(s)}  ({os.path.getsize(s) / 1e6:.0f} MB)")'''

COLAB_SETTINGS = '''import os

# ── User settings — edit these ──────────────────────────────────────────────
WORK_ROOT   = "/content/drive/MyDrive/Lora_training"   # Drive folder holding the zip
DATASET_ZIP = "my_dataset.zip"                         # zip name inside WORK_ROOT (or an absolute path)
RUN_NAME    = "my_character_zimage_v1"                 # job name → config name → output folder
TRIGGER     = "mychar"                                 # caption trigger word ("" if captions carry none)

# ── Model ───────────────────────────────────────────────────────────────────
MODEL_NAME    = "Tongyi-MAI/Z-Image"                   # HF repo id or local path
ARCH          = "zimage"
TRAIN_ADAPTER = "ostris/zimage_turbo_training_adapterV2"

# ── Hyperparameters — ZIT-proven defaults, tuned for A100 / H100 (40-80 GB) ─
RESOLUTION      = 1024     # 1024 for square 1024² renders
STEPS           = 3000
BATCH_SIZE      = 2        # 24 GB GPU (L4 / 4090 / A10G)? set 1 and GRAD_ACCUM 1
GRAD_ACCUM      = 2
LR              = 0.00015
RANK            = 64
ALPHA           = 64
OPTIMIZER       = "adamw8bit"   # or "adamw"
CAPTION_DROPOUT = 0.05
SAVE_EVERY      = 250
KEEP_SAVES      = 12

# ── Derived paths — no need to edit ────────────────────────────────────────
AI_TOOLKIT_DIR = "/content/ai-toolkit"          # cloned to fast local disk
DATASET_DIR    = "/content/dataset"             # ai-toolkit reads the PNG+TXT pairs from here
OUTPUT_DIR     = f"{WORK_ROOT}/output/{RUN_NAME}"
CONFIG_PATH    = f"{AI_TOOLKIT_DIR}/config/{RUN_NAME}.yaml"

if not os.path.isabs(DATASET_ZIP):
    DATASET_ZIP = os.path.join(WORK_ROOT, DATASET_ZIP)

assert os.path.isfile(DATASET_ZIP), (
    f"Dataset zip not found: {DATASET_ZIP}\\n"
    f"→ Upload your paired PNG+TXT zip to {WORK_ROOT}/ (or set DATASET_ZIP to an absolute path)."
)
print(f"✔ Zip    : {DATASET_ZIP} ({os.path.getsize(DATASET_ZIP) / 1e6:.1f} MB)")
print(f"✔ Output : {OUTPUT_DIR}")'''

RUNPOD_SETTINGS = '''import os

# ── User settings — edit these ──────────────────────────────────────────────
WORK_ROOT   = "/workspace"                             # persistent RunPod volume
DATASET_ZIP = "my_dataset.zip"                         # zip name inside WORK_ROOT (or an absolute path)
RUN_NAME    = "my_character_zimage_v1"                 # job name → config name → output folder
TRIGGER     = "mychar"                                 # caption trigger word ("" if captions carry none)

# ── Model ───────────────────────────────────────────────────────────────────
MODEL_NAME    = "Tongyi-MAI/Z-Image"                   # HF repo id or local path
ARCH          = "zimage"
TRAIN_ADAPTER = "ostris/zimage_turbo_training_adapterV2"

# ── Hyperparameters — ZIT-proven defaults, tuned for A100 / H100 (40-80 GB) ─
RESOLUTION      = 1024     # 1024 for square 1024² renders
STEPS           = 3000
BATCH_SIZE      = 2        # 24 GB GPU (L40 / 4090 / A10G)? set 1 and GRAD_ACCUM 1
GRAD_ACCUM      = 2
LR              = 0.00015
RANK            = 64
ALPHA           = 64
OPTIMIZER       = "adamw8bit"   # or "adamw"
CAPTION_DROPOUT = 0.05
SAVE_EVERY      = 250
KEEP_SAVES      = 12

# ── Derived paths — no need to edit ────────────────────────────────────────
AI_TOOLKIT_DIR = "/workspace/ai-toolkit"
DATASET_DIR    = "/workspace/dataset"
OUTPUT_DIR     = f"{WORK_ROOT}/output/{RUN_NAME}"
CONFIG_PATH    = f"{AI_TOOLKIT_DIR}/config/{RUN_NAME}.yaml"

if not os.path.isabs(DATASET_ZIP):
    DATASET_ZIP = os.path.join(WORK_ROOT, DATASET_ZIP)

assert os.path.isfile(DATASET_ZIP), (
    f"Dataset zip not found: {DATASET_ZIP}\\n"
    f"→ Upload your paired PNG+TXT zip to {WORK_ROOT}/ (or set DATASET_ZIP to an absolute path)."
)
print(f"✔ Zip    : {DATASET_ZIP} ({os.path.getsize(DATASET_ZIP) / 1e6:.1f} MB)")
print(f"✔ Output : {OUTPUT_DIR}")'''

COLAB_TITLE = '''# 🧪 Cloud LoRA Training — Google Colab

Out-of-the-box **ai-toolkit** character LoRA training for a captioned **ComfyUI Dataset Workstation** dataset.

**9 steps, run top to bottom.** Training takes roughly 1–3 hours on an A100.

| | |
|---|---|
| Dataset | a zip of paired `PNG + TXT` files (flat root — one `.txt` per `.png`) |
| Default model | `Tongyi-MAI/Z-Image` (`zimage`) + `ostris/zimage_turbo_training_adapterV2` |
| Defaults | 1024 px · 3000 steps · rank 64 · batch 2 · grad-accum 2 · lr 0.00015 · qfloat8 |
| Output | `{WORK_ROOT}/output/{RUN_NAME}/` on **Google Drive** |

**Before you run**

1. Zip your captioned staging folder — the `*.png` + `*.txt` pairs — and upload it to `MyDrive/Lora_training/` (edit `WORK_ROOT` / `DATASET_ZIP` in Step 2 if you keep it elsewhere).
2. **Runtime → Change runtime type → A100 GPU** (a 24 GB L4 works too — drop `BATCH_SIZE` to 1).
3. Edit the **Settings** cell (Step 2) — `DATASET_ZIP`, `RUN_NAME`, `TRIGGER` — then **Run all**.'''

RUNPOD_TITLE = '''# 🧪 Cloud LoRA Training — RunPod

Out-of-the-box **ai-toolkit** character LoRA training for a captioned **ComfyUI Dataset Workstation** dataset.

**8 steps, run top to bottom.** Training takes roughly 1–3 hours on an A100 / H100.

| | |
|---|---|
| Dataset | a zip of paired `PNG + TXT` files (flat root — one `.txt` per `.png`) |
| Default model | `Tongyi-MAI/Z-Image` (`zimage`) + `ostris/zimage_turbo_training_adapterV2` |
| Defaults | 1024 px · 3000 steps · rank 64 · batch 2 · grad-accum 2 · lr 0.00015 · qfloat8 |
| Output | `/workspace/output/{RUN_NAME}/` (pod volume) |

**Before you run**

1. Start a **RunPod GPU Pod** with a Jupyter / PyTorch template (A100 80 GB or H100 recommended; 24 GB GPUs work with `BATCH_SIZE` 1).
2. Upload your paired `PNG + TXT` zip (flat root) into **`/workspace/`**.
3. Upload this notebook to the pod's JupyterLab, edit the **Settings** cell (Step 2), then **Run all**.'''

LAUNCH_MD = '''Runs `python run.py <RUN_NAME>` from the ai-toolkit folder.

- Checkpoints every `SAVE_EVERY` steps → `<WORK_ROOT>/output/<RUN_NAME>/<RUN_NAME>/`
  (ai-toolkit nests `training_folder / name`)
- The config is regenerated from the Settings cell whenever you re-run the config-writing cell
- **If the session dies:** re-run the notebook top-to-bottom — ai-toolkit auto-resumes from the
  newest checkpoint in the output folder'''

DONE_MD = '''## ✅ Done — next steps

Checkpoints land in `<WORK_ROOT>/output/<RUN_NAME>/<RUN_NAME>/` — for example
`<RUN_NAME>_000003000.safetensors` (every `SAVE_EVERY` steps, newest `KEEP_SAVES` kept).

1. Download your preferred checkpoint (the sweet spot is usually mid-to-late).
2. Copy the `.safetensors` into ComfyUI `models/loras/`.
3. Prompt with your trigger word (`TRIGGER`).'''


def build_notebook(provider: str) -> dict:
    if provider == "colab":
        cells = [
            md(COLAB_TITLE),
            md("## Step 1 — Verify the GPU"),
            code(GPU_CHECK),
            md("## Step 2 — Settings & paths"),
            code(COLAB_SETTINGS),
            md("## Step 3 — Mount Google Drive"),
            code('''from google.colab import drive

drive.mount("/content/drive")'''),
            md("## Step 4 — Install ai-toolkit"),
            code(INSTALL),
            md("## Step 5 — Hugging Face token (optional)"),
            code(HF_TOKEN),
            md("## Step 6 — Extract the dataset"),
            code(EXTRACT),
            md("## Step 7 — Write the training config"),
            code(WRITE_CONFIG),
            md("## Step 8 — Launch training\n\n" + LAUNCH_MD),
            code(LAUNCH),
            md("## Step 9 — Review checkpoints"),
            code(CHECKPOINTS),
            md(DONE_MD),
        ]
    elif provider == "runpod":
        cells = [
            md(RUNPOD_TITLE),
            md("## Step 1 — Verify the GPU"),
            code(GPU_CHECK),
            md("## Step 2 — Settings & paths"),
            code(RUNPOD_SETTINGS),
            md("## Step 3 — Install ai-toolkit"),
            code(INSTALL),
            md("## Step 4 — Hugging Face token (optional)"),
            code(HF_TOKEN),
            md("## Step 5 — Extract the dataset"),
            code(EXTRACT),
            md("## Step 6 — Write the training config"),
            code(WRITE_CONFIG),
            md("## Step 7 — Launch training\n\n" + LAUNCH_MD),
            code(LAUNCH),
            md("## Step 8 — Review checkpoints"),
            code(CHECKPOINTS),
            md(DONE_MD),
        ]
    else:
        raise ValueError(f"Unknown provider: {provider}")

    return {
        "cells": cells,
        "metadata": NOTEBOOK_METADATA,
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def main() -> None:
    for provider, filename in (
        ("colab", "colab_lora_training.ipynb"),
        ("runpod", "runpod_lora_training.ipynb"),
    ):
        nb = build_notebook(provider)
        out = HERE / filename
        out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"Wrote {filename} ({out.stat().st_size} bytes, {len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
