# Cloud Training Notebooks (`notebooks/`)

Train a captioned **ComfyUI Dataset Workstation** dataset into a character LoRA on a rented GPU — no local CUDA, no 12 GB VRAM ceiling, no hand-written config.

| Notebook | Provider | Storage root | Suggested GPU |
| :--- | :--- | :--- | :--- |
| [colab_lora_training.ipynb](colab_lora_training.ipynb) | Google Colab | Google Drive (`/content/drive/MyDrive/Lora_training`) | A100 40–80 GB (L4 24 GB → set `BATCH_SIZE = 1`) |
| [runpod_lora_training.ipynb](runpod_lora_training.ipynb) | RunPod (JupyterLab) | Pod volume (`/workspace`) | A100 / H100 80 GB (L40 / 4090 24 GB → `BATCH_SIZE = 1`) |

## What the notebook does

1. Verify the GPU (VRAM warning below 40 GB)
2. **Settings cell** — dataset zip, run name, trigger word, model, hyperparameters
3. Mount Google Drive *(Colab only)*
4. Clone `ostris/ai-toolkit` + install dependencies
5. Optional Hugging Face token
6. Extract the zip → enforce the repo-standard **1:1 PNG ↔ TXT pairing**
7. Generate the ai-toolkit training config (`<RUN_NAME>.yaml`) from your settings
8. Launch training (`python run.py <RUN_NAME>`)
9. Review saved checkpoints

## Preparing the dataset zip

The zip holds your captioned staging folder contents — **flat**, one `.txt` per `.png`:

```
my_dataset.zip
├── T1_S01_R12.png
├── T1_S01_R12.txt
├── ...
```

```powershell
# Windows (PowerShell) — zip the folder contents, not the folder itself
Compress-Archive -Path "C:\path\to\Your_Staging_Folder\*" -DestinationPath "my_dataset.zip"
```

```bash
# macOS / Linux
cd /path/to/Your_Staging_Folder && zip -r /path/to/my_dataset.zip .
```

A single nested top-level folder is flattened automatically; `__MACOSX` junk is removed; pairing mismatches are reported before training starts.

## Default hyperparameters (ZIT-proven)

| Setting | Default | Notes |
| :--- | :--- | :--- |
| `RESOLUTION` | `1024` | matches 1024×1024 square renders |
| `STEPS` | `3000` | ≈ 24 epochs on 250 images at batch 2 × grad-accum 2 |
| `BATCH_SIZE` / `GRAD_ACCUM` | `2` / `2` | 24 GB GPUs → `1` / `1` |
| `LR` | `0.00015` | |
| `RANK` / `ALPHA` | `64` / `64` | |
| `OPTIMIZER` | `adamw8bit` | or `adamw` |
| `CAPTION_DROPOUT` | `0.05` | requires `cache_text_embeddings: false` (the generated config sets it) |
| `SAVE_EVERY` / `KEEP_SAVES` | `250` / `12` | |

Model defaults: `Tongyi-MAI/Z-Image` (`arch: zimage`) + `ostris/zimage_turbo_training_adapterV2` — the same stack as the workstation's Phase 1–3 masters.

## Outputs

Checkpoints land in the storage root, nested `training_folder / name`:

```
<WORK_ROOT>/output/<RUN_NAME>/<RUN_NAME>/
├── <RUN_NAME>_000000250.safetensors
├── ...
└── <RUN_NAME>_000003000.safetensors
```

Copy your chosen checkpoint into ComfyUI `models/loras/` and prompt with your trigger word. The trainer also writes `optimizer.pt` there — that's resume state, safe to delete after you've picked a winner.

**Resume:** if the session drops, re-run the notebook top-to-bottom — ai-toolkit auto-resumes from the newest checkpoint in the output folder.

## Troubleshooting

| Symptom | Fix |
| :--- | :--- |
| `ModuleNotFoundError: oyaml` at launch | The install cell aborted. Re-run it — it installs `requirements_base.txt`, **not** `requirements.txt` (the latter pins `scipy==1.12.0`, which fails to build on newer Pythons) |
| CUDA OOM at `batch_size 2` | Settings cell: `BATCH_SIZE = 1`, `GRAD_ACCUM = 1` |
| "Dataset is not 1:1 paired" assert | One `.txt` per `.png` — the cell prints the exact missing names |
| Gated model / HF 401 | Run the optional HF token cell with a Read token |

## Regenerating the notebooks

Both `.ipynb` files are generated from [`build_training_notebooks.py`](build_training_notebooks.py):

```bash
python notebooks/build_training_notebooks.py
```

Edit the builder (single source of truth) — not the `.ipynb` JSON — and re-run.

## Other backbones

The defaults target the workstation's flagship **Z-Image-Turbo** stack. For another ai-toolkit-supported architecture, change `MODEL_NAME`, `ARCH`, and `TRAIN_ADAPTER` in the Settings cell to match that model's recipe.
