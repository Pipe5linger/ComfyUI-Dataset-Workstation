# ComfyUI Dataset Workstation (v2.4.1)

[![Release](https://img.shields.io/github/v/release/Pipe5linger/ComfyUI-Dataset-Workstation?color=6366f1&label=Release)](https://github.com/Pipe5linger/ComfyUI-Dataset-Workstation/releases/latest)
[![ComfyUI-Manager](https://img.shields.io/badge/ComfyUI--Manager-Registered-10b981.svg)](https://github.com/Comfy-Org/ComfyUI-Manager/pull/3756)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![Backbones](https://img.shields.io/badge/Backbones-Flux%20%7C%20SDXL%20%7C%20Illustrious%20%7C%20ZIT-8b5cf6.svg)](#adapting-to-other-base-models-flux--sdxl--pony--illustrious)

A cross-platform, SFW-by-default ComfyUI custom-node suite, deterministic 5-tier pose/wardrobe matrix (`2,275` authored poses), dual-channel prompt/caption compiler, and FastAPI curation studio for building high-parity, **model-agnostic** character **LoRA (Low-Rank Adaptation)** datasets (Flux, SDXL, Illustrious, Pony, Z-Image-Turbo, and any diffusion backbone).

---

> ### 🔞 Looking for the Optional Adult Pack? (18+)
> The public repo is **SFW-by-default**, so the mature/boudoir vaults are **not on GitHub**. They ship as a separate drop-in pack hosted on **[civitai.red → Adult Content Pack](https://civitai.red/models/3075130)**.
>
> **Install in 3 steps**
> 1. **Download & extract** `ComfyUI-Dataset-Workstation-Adult-Pack-v*.zip` from the listing above into this repo's root folder, so `data/packs/adult/manifest.json` exists.
> 2. **Enable it:** copy `.env.example` to `.env` (if you haven't) and set `ZIT_ENABLE_ADULT_PACK=1`.
> 3. **Restart** ComfyUI and the `:8886` Curation Studio.
>
> **What it unlocks:** 540 boudoir/implied-nude cosplay scenes (9 universes), the 10th *Velvet Bondage, Fishnets & Ill Repose* cosplay universe (90 scenes), 350 Tier-2 anatomy/boudoir poses, 150 legacy Tier-5 poses, and the boudoir wardrobe vaults (11 JSON files total).
> **Not working?** Make sure `data/packs/adult/manifest.json` exists and the flag is `1`, then restart. Packagers can validate with `python scripts/export_adult_pack.py --verify`. Details: [SFW-by-Default Core & Optional Adult Pack](#sfw-by-default-core--optional-adult-pack).

---

## Visual Showcase

![Phase 2 Gold Master Showcase Grid](docs/assets/hero_phase2_showcase_grid.png)

### Dataset Balance & Curation Studio (`:8886`) — Live UI Walkthrough

![Cockpit, Caption Coverage & ComfyUI Surgical Deficit Dispatcher](docs/assets/showcase/01_studio_cockpit_and_dispatcher.gif)

| Fast Portrait Triage Grid (`ACCEPT INTO 450` + BioSim) | Live Tier & Status Filter Chips |
| :---: | :---: |
| ![Fast Portrait Triage Grid](docs/assets/showcase/02_studio_portrait_triage_grid.gif) | ![Live Tier & Status Filter Chips](docs/assets/showcase/03_studio_tier_filter_chips.gif) |

<details>
<summary>📸 More Screenshots — Static Cockpit, Side-by-Side Ref Inspector & ComfyUI HyperStudio Canvas</summary>

### Dataset Balance & Curation Studio Cockpit (High-Res Still)
![Dataset Balance & Curation Studio Cockpit](docs/assets/studio_curation_cockpit.png)

### Lightbox Fast Triage & Side-by-Side Reference Inspector
![Lightbox Side-by-Side Reference Inspector & Visual QA](docs/assets/studio_lightbox_ref_qa.png)

### ComfyUI HyperStudio v2.0 Node Canvas
![ComfyUI HyperStudio v2.0 Node Canvas](docs/assets/comfyui_hyperstudio_canvas.png)

</details>

---

## Phase 2 Gold Master Benchmark

| Metric | Verified Value | Notes |
| :--- | :--- | :--- |
| **Checkpoint** | `vespera_zit_phase2_h100_cont.safetensors` | Pure solo Phase 2 continuation (zero secondary modifier LoRAs required) |
| **Training Steps** | `3500` | High-parity convergence across macro, boudoir/anatomy, wardrobe, spatial, and lifestyle tiers |
| **InsightFace BioSim** | `0.7379` | Cosine similarity against Golden Anchor centroid via `InsightFace buffalo_l` (`CPUExecutionProvider`) |
| **Face Sharpness** | `274.6` | Laplacian variance dermal pore acutance (far above the `85.0` culling gate floor) |
| **Recipes** | `data/phase2_3500_solo_recipe.json`<br>`data/phase2_3500_cosplay_recipe.json` | Solo `1.0` anchor stack and Cosplay Pro variant (optional `Experimental-Scene_Smith.safetensors` @ `0.4`) |

---

## Architecture Overview

The workstation separates **generation**, **curation**, and **captioning** into clean, deterministic stages:

1. **8-Node ComfyUI v2.0 Core** (`__init__.py`):
   - `📁 0. Master Output Render Path` (`ZITOutputPathNode`) — Portable relative/absolute output routing via ComfyUI `folder_paths` with zero hardcoded machine paths.
   - `👑 1. Character Profile & Invariant Core` (`ZITCharacterProfileNode`) — Loads `data/characters/*.json` and emits `CHARACTER_PROFILE` with Phase 1/2/3 injection modes.
   - `👑 2. 65-Pose Matrix Sequencer (T1-T5)` (`ZITMatrixSequencerNode`) — Cycles 5 tiers / 65 slots × 35 rounds (`2,275` poses in `data/zit_matrix_poses_2275.json`), shuffles `270` outfits from `data/wardrobe_vault.json`, supports 9 Cosplay Studio universes (`345` SFW scenes in `data/cosplay_themes_vault.json`, expandable to `975` scenes across 10 universes with the Optional Adult Pack), and optionally runs VRAM-safe Hybrid Ollama synthesis (`keep_alive=0`).
   - `👑 3. Prompt & Caption Compiler (Dual-Output)` (`ZITPromptCaptionCompilerNode`) — Compiles full biometric diffusion prompts alongside regex-dissociated `.txt` training captions (`trigger_word` + variable traits only), with framing-aware T1/T3/T4 wardrobe/crop sanitization (`_sanitize_macro_wardrobe`).
   - `🔀 3b. Prompt Override Switch (Auto / Custom / ZIT Prompt Generator)` (`ZITPromptOverrideSwitchNode`) — Switches between matrix prompts, manual overrides, and the external ZIT Prompt Generator (Ollama Studio) without canvas rewiring.
   - `👑 4. Hyper LoRA Loader (Forge)` (`ZITHyperLoRALoader`) — Unified or per-tier LoRA patching with Anti-Burn weight normalization, safetensors trigger harvesting, and a live LiteGraph UI (`web/tier_lora_router_ui.js`).
   - `👑 4b. Curation Phase Selector` (`CurationPhaseSelector`) — Emits `PHASE_CONFIG` for Phase 1, 2, or 3 runs.
   - `👑 5. Biometric & Quality Culling Gate` (`ZITBiometricCullingGateNode`) — Evaluates Laplacian variance dermal pore acutance (`>= 85.0`), inner-crop skin Red/Green ratio (`<= 1.65`), and tier-aware `InsightFace buffalo_l` Golden Centroid similarity (`min_biometric_sim`, default `0.65`), exporting `.png`, 512px face crop, optional `.txt`, and `.meta.json`.
2. **5-Tier Character Dataset Methodology (65 Slots)**:
   - **Tier 1 (`T1`, Slots `0–14`)**: Identity Anchors & Macro Facial Portraits (bare-face enforced).
   - **Tier 2 (`T2`, Slots `15–24`)**: Raw Anatomy & Boudoir (SFW athletic/editorial default; optional explicit pack via `ZIT_ENABLE_ADULT_PACK=1`).
   - **Tier 3 (`T3`, Slots `25–39`)**: Wardrobe Agnosticism & Editorial Styling (clothed silhouette + bottom-garment & crop guards).
   - **Tier 4 (`T4`, Slots `40–49`)**: 3D Spatial Awareness & Dynamic Movement (full-body perspective + de-conflicted lighting).
   - **Tier 5 (`T5`, Slots `50–64`)**: Candid Lifestyle & Micro-Expressions (natural everyday lighting & framing).
3. **Dataset Balance & Curation Studio** (`python run_studio.py` / `tools/curation/dataset_450_webui.py`, `http://127.0.0.1:8886`):
   - **Collapsible Cockpit Drawer**: Keeps the 65-slot quota matrix, ComfyUI deficit dispatcher, JoyCaption staging panel, and Global LoRA Stack editor tucked behind a 1-click drawer so curation stays distraction-free.
   - **Character-Agnostic 3-Step Onboarding**: Clean empty-state card guiding new users through Workspace selection, Render population / parity sweep queueing, and Fast Triage.
   - **Side-by-Side Reference Inspector (`6-Panel` / `Face` / `Body`)**: Pinned top-shade drawer and Lightbox companion with wheel zoom, drag pan, and multi-anchor stepping.
   - **Fast Triage (`K`/`L`/`X`) & Keyboard Shortcuts Modal (`?`)**: Binary keep/accept (`K`/`L`) and skip/reject (`X`) triage alongside direct `S`/`A`/`B`/`C`/`F` rating hotkeys and a `?` cheat-sheet overlay.
   - **Ollama Visual QA + Auto-QA**: Background inspector (`/api/qa/run`, `/api/qa/status`, `/api/qa/cancel`) checking biometric gate flags and vision-model mutation detection with optional Auto-QA on queue completion.
   - **Bottom-Right Toast Notifications & Calibration Lab**: Non-blocking `.toast-stack` status feedback, Calibration Lab sweep ranking/promotion, and background JoyCaption Beta One captioning (`scripts/run_joycaption_folder.py`) backed by SQLite **WAL (Write-Ahead Logging)** (`data/dataset_450_manifest.db`).

---

## Curated Flagship Workflows (`workflows/` & `example_workflows/`)

All **8 public GUI workflows** are graph-validated, free of hardcoded local paths, and mirrored into `example_workflows/` so ComfyUI automatically lists them under **Workflow → Browse Templates**:

1. `workflows/01_Minimal_Quickstart.json` — Streamlined 16-node ZIT quickstart canvas (`896×1152`, `LoraLoader` and `FaceDetailer` bypassed by default with 1-click `rgthree` Fast Groups Bypasser toggle).
2. `workflows/02_Creative_Studio_ZIT.json` — 26-node unified ZIT Creative Studio with `ZITMatrixSequencerNode` (`🎲 Prompt Generator`, `🎰 Vault Roulette`, 9-universe Cosplay, 65-Pose Matrix), `ZITPromptOverrideSwitchNode` (Ollama Studio + starter vault), `ZITHyperLoRALoader`, and 1-click `rgthree` toggles for **FaceDetailer** and **Upscaler** (both OFF by default for fast base passes).
3. `workflows/03_Dataset_Generator_ZIT.json` — 18-node ZIT Phase 1/2 dataset generation & biometric culling canvas (SFW & raw-model safe out of the box).
4. `workflows/04_Dataset_Template_Blank.json` — 15-node portable Phase 1 template canvas with `ZITManualPromptBypassNode`.
5. `workflows/05_LoRA_StressTest_Lab.json` — 22-node **Side-by-Side A/B LoRA Comparison Lab**: one shared prompt, shared seed, and shared base backbone feeding two parallel `rgthree` LoRA stacks (`Stack A — Baseline` vs `Stack B — Challenger`) in a single queue run.
6. `workflows/06_Dataset_Generator_Flux.json` — Native **Flux.1** (`DualCLIPLoader` `t5xxl` + `clip_l` + `FluxGuidance` `3.5` + `24`-step `euler`/`simple`) dataset generator.
7. `workflows/07_Dataset_Generator_SDXL_Illustrious.json` — Native **SDXL / Pony / Illustrious** (`CheckpointLoaderSimple` + `EmptyLatentImage` + `28`-step `dpmpp_2m`/`karras`) dataset generator.
8. `workflows/08_Dataset_Generator_Chroma.json` — Native **Chroma** (`UnetLoaderGGUF` `Chroma1-HD-Q6_K.gguf` + `CLIPLoader` `t5xxl` `chroma` + `EmptySD3LatentImage` + `30`-step `euler`/`simple`, `FluxGuidance` bypassed for native CFG) dataset generator.

> **Workflow Sync Rule**: Use `python scripts/sync_to_comfy.py` to synchronize public workflows into `<ComfyUI>/user/default/workflows/public_templates/` (keeping your top-level personal ComfyUI menu clean). `sync_to_comfy.py` reverse-syncs newer GUI canvas layouts back into `workflows/` and mirrors them into `example_workflows/` using true file copies (`shutil.copy2`, zero hardlinks).

---

## SFW-by-Default Core & Optional Adult Pack

Public installations ship **SFW-by-default** (`ZIT_ENABLE_ADULT_PACK=0`) via `zit_content_packs.py` so every ComfyUI node dropdown (`COMBO` schema) and saved workflow loads cleanly out of the box without explicit prompts or boudoir pools:

- **Default (`ZIT_ENABLE_ADULT_PACK=0`)**: `ZITMatrixSequencerNode`, `zit_data.py`, and `zit_nodes.py` restrict Tier 2, Tier 5, wardrobe pools, and Cosplay spice filters to SFW editorial/athletic entries. Selecting legacy NSFW options falls back safely without `KeyError` or broken node schemas.
- **Enable Optional Adult Pack (`ZIT_ENABLE_ADULT_PACK=1`)**: Download the companion pack from the mature-content listing on [civitai.red](https://civitai.red/models/3075130) (it is intentionally not hosted on GitHub), extract the pack files into `data/packs/adult/` and set `ZIT_ENABLE_ADULT_PACK=1` in your `.env` file, then restart ComfyUI / the Curation Studio.
- **Maintainer Packaging**: Validate and bundle the companion pack cleanly with:
  ```bash
  python scripts/export_adult_pack.py --verify
  python scripts/export_adult_pack.py
  ```

---

## Cross-Platform Quick Start

Portable path resolution (`zit_paths.py`) auto-detects when installed inside `<ComfyUI>/custom_nodes/`, checks sibling `../ComfyUI` directories, respects `ZIT_*` overrides in `.env`, and falls back to `./comfyui_local` cleanly on both Windows and Linux/macOS.

### Option A — ComfyUI-Manager / Comfy Registry (Recommended)

**ComfyUI Dataset Workstation** is officially registered in **ComfyUI-Manager** (`custom-node-list.json`) and published on the **Comfy Registry** (`comfyui-dataset-workstation`):

1. Open **ComfyUI → Manager → Custom Nodes Manager**.
2. Search for **`ComfyUI Dataset Workstation`** and click **Install**.
3. Restart ComfyUI and open **Workflow → Browse Templates → `ComfyUI-Dataset-Workstation`** to load any of the 8 built-in flagship workflows (`01_Minimal_Quickstart.json` through `08_Dataset_Generator_Chroma.json`).
4. *(Optional — Curation Studio)* From `<ComfyUI>/custom_nodes/ComfyUI-Dataset-Workstation`, copy `.env.example` to `.env` and run `python run_studio.py` (`http://127.0.0.1:8886`).

*(Or install via CLI with `comfy node install comfyui-dataset-workstation`.)*

### Option B — Manual Git Install (~30 MB Shallow Clone)

Clone directly into your ComfyUI `custom_nodes` directory using `--depth 1` so you only download the current release (~30 MB) instead of full git history:

```powershell
# Windows (PowerShell) / Linux / macOS
cd <ComfyUI>/custom_nodes
git clone --depth 1 https://github.com/Pipe5linger/ComfyUI-Dataset-Workstation.git
cd ComfyUI-Dataset-Workstation
pip install -r requirements.txt
Copy-Item .env.example .env   # or: cp .env.example .env
python run_studio.py
```

Restart ComfyUI and open **Workflow → Browse Templates → `ComfyUI-Dataset-Workstation`** to load any of the 8 built-in flagship workflows (`01_Minimal_Quickstart.json` through `08_Dataset_Generator_Chroma.json`).

### Option C — External Workspace Sync (Windows / Linux)

If you prefer keeping the git repo outside `ComfyUI/custom_nodes/`:

```powershell
git clone --depth 1 https://github.com/Pipe5linger/ComfyUI-Dataset-Workstation.git
cd ComfyUI-Dataset-Workstation
pip install -r requirements.txt
Copy-Item .env.example .env   # set ZIT_COMFY_ROOT if ComfyUI isn't a sibling folder
python scripts/sync_to_comfy.py
python run_studio.py
```
*(Or invoke `python tools/curation/dataset_450_webui.py` directly.)*

1. Restart ComfyUI after `sync_to_comfy.py` so all custom nodes and `web/tier_lora_router_ui.js` register cleanly.
2. Open `http://127.0.0.1:8886` in your browser to launch the **Dataset Balance & Curation Studio**.

### Optional Companion Node Packs

The core 8 workstation nodes and `02`/`04`/`09`/`10` work standalone. Some optional upscale, FaceDetailer, and preview workflows (`01`, `03`, `06`, `08`) use these standard ComfyUI Manager packs:

| Pack | Nodes Used | Required By |
| :--- | :--- | :--- |
| `ComfyUI-Impact-Pack` | `FaceDetailer`, `SAMLoader` | `01`, `03`, `06`, `08` |
| `ComfyUI-Impact-Subpack` | `UltralyticsDetectorProvider` | `01`, `03`, `06`, `08` |
| `ComfyUI-Custom-Scripts` | `ShowText\|pysssss` | `02`, `03`, `04`, `05`, `06`, `08`, `09`, `10` |
| `rgthree-comfy` | `Lora Loader Stack (rgthree)` | `03`, `06`, `08` |

---

## Starting From Scratch at Phase 1 (Your Own Character)

Want to build a brand-new character LoRA from zero? Follow these 5 steps:

1. **Create Your Character Profile**: Copy `data/characters/character_template.json` to `data/characters/<your_character>.json` and update `trigger_word`, `invariant_traits`, and `invariant_strip_regex` (or paste your description directly into `custom_biometric_override` on `ZITCharacterProfileNode`).
2. **Open `workflows/03_Dataset_Generator_ZIT.json` in ComfyUI**: Pre-configured out of the box for `Phase 1: Full Biometric Injection (Foundation)`, `Full 65-Pose Master Matrix (1 Round: T1->T5)`, incrementing seed from `0`, and the character-agnostic `data/tier_lora_recipes_phase1_template.json` recipe. Pick your character JSON and queue 65–250 renders.
3. **Curate & Balance in the Studio (`python run_studio.py`)**: Open `http://127.0.0.1:8886`, load `ZIT_Phase1_Workspace`, Fast Triage with `K`/`L` (Accept) and `X` (Skip), and use the **ComfyUI Deficit Dispatcher** inside the Pipeline drawer to fill any underfilled slots until the balance pill turns green.
4. **Stage & Auto-Caption**: Enter a target staging folder in the Pipeline drawer and click **Stage & Queue JoyCaption** to copy accepted renders (`shutil.copy2`, zero hardlinks) and generate regex-dissociated `.txt` captions with zero biometric bleed.
5. **Train & Graduate to Phase 2**: Train your foundation LoRA (e.g., `ai-toolkit` or `kohya_ss` — or the drop-in Colab / RunPod notebooks in [`notebooks/`](notebooks/README.md)), drop the resulting `.safetensors` into ComfyUI `models/loras/`, and switch to `workflows/02_Creative_Studio_ZIT.json` or `workflows/01_Minimal_Quickstart.json`.

*(For deeper curation background, see [Zero_to_Hero_ZIT_Curation_Guide.md](docs/Zero_to_Hero_ZIT_Curation_Guide.md) and [WORKFLOW_AND_NODE_GUIDES.md](docs/WORKFLOW_AND_NODE_GUIDES.md).)*

---

## Adapting to Other Base Models (Flux / SDXL / Pony / Illustrious)

The core dataset engine (`ZITCharacterProfileNode`, `ZITMatrixSequencerNode`, `ZITPromptCaptionCompilerNode`, and the FastAPI Curation Studio) is model-agnostic and outputs plain text strings (`positive_prompt`, `negative_prompt`, `training_caption_txt`, `filename_prefix`). Only the loader, sampler, and LoRAs at the end of the graph are Z-Image-Turbo specific:

- **Model / CLIP / VAE Loaders**: Replace `UNETLoader` (`z_image_turbo_bf16`) + `CLIPLoader` (`qwen_3_4b` / `lumina2`) + `VAELoader` with your target model's loader (e.g., `CheckpointLoaderSimple` for SDXL/Pony/Illustrious, or `DualCLIPLoader` `t5xxl` + `clip_l` for Flux).
- **Latent & KSampler**:
  - **Flux**: Keep `EmptySD3LatentImage` (16-channel) and `FlowMatch` / `euler`, and bump steps from `8` to `20–28` (with `FluxGuidance ~3.5`).
  - **SDXL / Pony / Illustrious**: Swap `EmptySD3LatentImage` for standard `EmptyLatentImage` (4-channel), and set `KSampler` to your usual settings (e.g., `25–35` steps, `CFG 5–7`, `dpmpp_2m` / `euler_a`, `karras`).
- **LoRAs (`ZITHyperLoRALoader`)**: The bundled recipe JSONs (`data/*.json`) reference Z-Image-Turbo LoRAs, which will not load on SDXL/Flux. Either bypass `ZITHyperLoRALoader` (set `tier_override` to `Bypass (Raw Model)` or remove it) or point the recipe JSONs at LoRAs trained for your target base model.
- **Prompt Style**: The compiler outputs rich natural-language prompts (ideal for ZIT, Flux, SD3.5, and Lumina2). For Pony / Illustrious, add quality/booru tags into `custom_prompt_suffix`.

---

## Cloud Training Notebooks (`notebooks/`)

Train a captioned dataset on a rented GPU without local CUDA or 12 GB VRAM — two drop-in **ai-toolkit** notebooks:

| Notebook | Provider | Storage root |
| :--- | :--- | :--- |
| [colab_lora_training.ipynb](notebooks/colab_lora_training.ipynb) | Google Colab | Google Drive (`MyDrive/Lora_training`) |
| [runpod_lora_training.ipynb](notebooks/runpod_lora_training.ipynb) | RunPod (JupyterLab) | Pod volume (`/workspace`) |

Both are settings-driven: verify GPU → edit the Settings cell (zip, `RUN_NAME`, `TRIGGER`, hyperparameters) → install ai-toolkit → unzip dataset (1:1 PNG↔TXT pairing enforced) → auto-generated training config → train → review checkpoints. Defaults are the ZIT-proven recipe (`1024 px · 3000 steps · rank 64 · qfloat8`). Full walkthrough: [notebooks/README.md](notebooks/README.md).

---

## Documentation Suite (`docs/`)

| Document | Purpose |
| :--- | :--- |
| [EVOLUTION_CHRONICLE.md](docs/EVOLUTION_CHRONICLE.md) | Chronological narrative from v1.0 through Phase 1, the Phase 2 Gold Master (`3500` steps), and v2.0.0 release hardening. |
| [ARCHITECTURE_DECISIONS.md](docs/ARCHITECTURE_DECISIONS.md) | Numbered Architecture Decision Records (`ADR-001` through `ADR-008`) explaining key system trade-offs from first principles. |
| [EXPERIMENT_LEDGER.json](docs/EXPERIMENT_LEDGER.json) | Machine-readable ledger of vault inventories, dataset blueprints, LoRA stacks, Wave 01 QA, and Phase 2 Gold Master metrics. |
| [WORKFLOW_AND_NODE_GUIDES.md](docs/WORKFLOW_AND_NODE_GUIDES.md) | Code-grounded reference for all 8 v2.0 custom nodes, `zit_paths.py`, `zit_content_packs.py`, `:8886` endpoints, and 8 flagship workflows. |
| [CHANGELOG.md](CHANGELOG.md) | Release history in Keep a Changelog + SemVer format (`v2.0.0` & `v1.0.0-phase1`). |

---

## Credits & Acknowledgments

This workstation builds on the shoulders of the open-source AI, ComfyUI, and dataset-curation community:

- **Special Thanks**: **My Wife** — For her patience.
- **Core Diffusion & ComfyUI Ecosystem**:
  - **[ComfyUI](https://github.com/comfyanonymous/ComfyUI)** (`comfyanonymous` & contributors) — Node-graph inference engine and LiteGraph frontend.
  - **Z-Image-Turbo** (`Tongyi-MAI` / Alibaba) & **Qwen 3 4B** (`Qwen Team`) — High-speed diffusion backbone (`z_image_turbo_bf16`) and natural-language text encoder.
  - **[ComfyUI-Impact-Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack)** (`ltdrdata`) & **Ultralytics** — `FaceDetailer` and `face_yolov8m` face-refinement passes used in the flagship workflows.
- **Biometric QA, Captioning & Local Inference**:
  - **[InsightFace](https://github.com/deepinsight/insightface)** (`deepinsight`, `buffalo_l`) & **ONNX Runtime** — Facial embedding extraction and Golden Centroid cosine-similarity culling.
  - **[JoyCaption](https://github.com/fpgaminer/joycaption)** (`fpgaminer` / Fancyfeast) — Automated dataset captioning via `scripts/run_joycaption_folder.py`.
  - **[Ollama](https://ollama.com/)** — Local LLM prompt synthesis, scene coherence, and vision-model mutation QA.
- **Training & Studio Stack**:
  - **[ai-toolkit](https://github.com/ostris/ai-toolkit)** (`ostris`) & **[kohya_ss](https://github.com/bmaltais/kohya_ss)** — Downstream character LoRA training pipelines.
  - **FastAPI**, **Uvicorn**, **Pydantic**, **Pillow**, **NumPy**, **OpenCV**, **PyYAML**, and **pytest** — Powering the `:8886` Curation Studio, image telemetry, and test suite.
- **Community LoRA Creators (Z-Image-Turbo)**:
  - **[sekoseko](https://civitai.com/user/sekoseko)** — *Skinny / Voluptuous Slider* (`Body-Skinny_Voluptuous_Slider`, `ZIB_SkinnyVoluptousSlider_v5.1`).
  - **[alcaitiff](https://civitai.com/user/alcaitiff)** — *Z-Hip-Slider* & *[ZIT] Mystic XXX*.
  - **crypswolf69** — *Z IMAGE PAWG*.
  - **[EauDeNoire](https://civitai.com/user/EauDeNoire)** — *Realistic Skin Texture style (Detailed Skin) v4.5*.
  - **[Anti_Plastic](https://civitai.com/user/Anti_Plastic)** — *ANTI-PLASTIC | The Analog Texture Engine*.
  - **[thezveroboy](https://civitai.com/user/thezveroboy)** — *z-image realistic twisted light*.
  - **[jhonny09](https://civitai.com/user/jhonny09)** — *Eye detail LoRA [Illustrious+FLUX+Z Image Turbo]*.
  - **[Razane (`razzz`)](https://civitai.com/user/razzz)** — *Raz's SceneSmith*.
  - **[Shopon_Skp](https://civitai.com/user/Shopon_Skp)** — *NSFW MASTER [ZIT]*.
- **AI Engineering Co-Pilot**: **Google Antigravity / Gemini** (with the *Vespera* neural-link persona) — Co-architecture, refactoring, test automation, and documentation synthesis.

---

## License

MIT License. Free for open-source AI community use and dataset curation pipelines.
