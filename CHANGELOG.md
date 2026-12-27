# Changelog

All notable changes to `ComfyUI-Dataset-Workstation` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning (SemVer)](https://semver.org/spec/v2.0.0.html).

---

## [2.4.1] - 2026-12-27

### Changed
- **Removed Deprecated `set_exploration_mode` (`zit_hyper_lora_loader_node.py`)**: Cleanly removed legacy `Set A / B / C` exploration dropdown from `ZITHyperLoRALoader` (retaining `**kwargs` compatibility for legacy API payloads) and surgically migrated `widgets_values` across all 6 affected flagship workflows (`02`, `03`, `04`, `06`, `07`, `08`), `example_workflows/` mirrors, and API prompt templates.
- **Clarified Dispatch Node Overrides UX (`tools/curation/dataset_450_studio.html`)**: Replaced legacy `#20/#5/#4` node-ID labels with clear human names, added `(Use Workflow Default)` to every dropdown, added an explicit `Override LoRA Sliders` checkbox (auto-checks on drag; unchecked preserves ComfyUI canvas sliders), and added a 1-click `↺ Reset to Workflow Defaults` button.

### Fixed
- **Parity & Half-Tier Queue Now Obey Dispatch Overrides (`tools/curation/dataset_450_webui.py`, `dataset_450_studio.html`)**: Unified `/api/queue_parity_test` and `/api/queue_deficit_comfy` through `_build_dispatch_overrides()` so Parity and Half-Tier runs respect every user override instead of dropping them.
- **Stopped Folder Switches from Silently Overwriting Overrides (`dataset_450_studio.html`)**: `syncFolderMetadata()` no longer silently overwrites `tier_override` or `anti_burn_limiter` from old PNG metadata on folder switch.
- **Fixed `custom_recipe_path` Override Precedence (`dataset_450_webui.py`)**: Setting `custom_recipe_path` now clears baked `live_recipe_json` so the chosen recipe file actually loads instead of being silently trumped.
- **Dynamic Node Dropdown Sync (`dataset_450_webui.py`)**: `/api/workflow_options` now reads `tier_override` and `anti_burn_limiter` directly from `ZITHyperLoRALoader.INPUT_TYPES()`, backed by new regression coverage in `tests/test_dataset_450_webui.py` (`90 passed`).

---

## [2.4.0] - 2026-12-26

### Added
- **True Side-by-Side A/B LoRA Stress-Test Lab (`workflows/05_LoRA_StressTest_Lab.json`)**: Upgraded to a true dual-branch A/B comparison canvas with `ZITOutputPathNode` (`LoRA_AB_Lab`) wired directly to both `SaveImage` `filename_prefix` inputs for side-by-side checkpoint, weight, and stack evaluation.
- **Prompt Generator Pass-Through & Coherent Vault Roulette (`zit_matrix_sequencer_node.py`, `ollama_coherent_prompt_node.py`)**: Added Prompt Generator pass-through support, Coherent Vault Roulette for automatic non-repetitive scene/wardrobe pairing, a clean starter vault, and package-relative imports.
- **Master Output Routing in Flagship Creative & Stress-Test Canvases**: Wired `ZITOutputPathNode` ("📁 0. Master Output Render Path") into `02_Creative_Studio_ZIT.json` (`ZIT_Creative_Studio`) and `05_LoRA_StressTest_Lab.json` (`LoRA_AB_Lab`) and mirrored updates to `example_workflows/`.

### Changed
- **Consolidated 8-Flagship Workflow Suite (`workflows/`, `example_workflows/`)**: Streamlined the public templates to 8 clean, model-agnostic flagships (`01_Minimal_Quickstart` through `08_Dataset_Generator_Chroma`) with `rgthree` group toggles covering Z-Image-Turbo, Flux, SDXL/Illustrious, and Chroma; removed 20+ legacy/personal templates and routed `scripts/sync_to_comfy.py` to `public_templates`.
- **Canonical Biometric Baseline Sync**: Synchronized canonical Vespera biometric baseline defaults across nodes, workflows, and documentation.

### Fixed
- **ComfyUI-Manager `#3756` Security Review Hardening (`zit_path_safety.py`, `tools/curation/`, `zit_biometric_culling_gate_node.py`)**: Hardened UNC and text-first path confinement, enforced `GET` `Origin` header validation, added strict `T1`–`T5` tier and sidecar path guards, and added `tests/test_manager_security_fixes.py` regression coverage.

---

## [2.3.8] - 2026-12-22

### Added
- **Cloud Training Notebooks (`notebooks/`)**: Drop-in **ai-toolkit** training on rented GPUs — `colab_lora_training.ipynb` (Google Drive–backed) and `runpod_lora_training.ipynb` (`/workspace`-backed). Settings-driven: GPU check, dataset-zip extraction with 1:1 PNG↔TXT pairing gate, auto-generated `<RUN_NAME>.yaml` config (ZIT-proven defaults: 1024 px, 3000 steps, rank 64, qfloat8), checkpoint review, and resume via ai-toolkit's latest-save picker. `notebooks/build_training_notebooks.py` is the single source of truth for both `.ipynb` files.
- **`notebooks/README.md`**: Dataset-zip preparation, hyperparameter reference table, outputs layout, and troubleshooting (including the `scipy==1.12.0` install trap and 24 GB GPU batch settings).
- **Native Chroma Workflow (`11_Chroma_Dataset_Generator.json`)**: Added `workflows/11_Chroma_Dataset_Generator.json` (`UnetLoaderGGUF` `Chroma1-HD-Q6_K.gguf` + `CLIPLoader` `t5xxl` `chroma` + `EmptySD3LatentImage` + `30`-step `euler`/`simple`, `FluxGuidance` bypassed for native CFG) and mirrored it into `example_workflows/` for ComfyUI **Browse Templates** discovery.

### Fixed
- **Portable API Prompt Template (`data/phase1_api_prompt_template.json`)**: Replaced the hardcoded `D:\AI\Projects\ComfyUI\output\Amy_Dataset_Phase1` `output_path` with the portable relative `ZIT_Phase1_Workspace` subfolder (matching the FaceDetailer template and public workflows).
- **Path-Safety Confinement (`zit_path_safety.py`)**: `confine_to_root` now accepts absolute paths only when they resolve inside the configured root (rejecting escapes), so legitimate absolute workspace/staging/output paths work while traversal remains blocked. `dataset_450_webui.py` routes `queue_parity_test`, `queue_deficit_comfy`, `synthesize_and_queue`, `undo`, `coverage`, and `calibration/export_grid` through `resolve_workspace_dir`, and returns HTTP 400 for invalid `staging_dir` instead of raising.
- **Portable Studio Placeholder (`tools/curation/dataset_450_studio.html`)**: Replaced the hardcoded `D:\AI\refs\amy` reference-folder placeholder with `refs/amy`.
- **Test Isolation (`tests/`)**: WebUI and culling-gate tests now monkeypatch `COMFY_OUTPUT_ROOT` / `get_comfy_output_dir` to `tmp_path` so absolute temp paths stay inside the confined root.

---

## [2.3.1] - 2026-12-16

### Fixed
- **P0 `OllamaCoherentPromptNode` `NameError`**: Replaced undefined `tier2` references with `is_adult` across editorial and adult tier synthesis paths (`ollama_coherent_prompt_node.py`).
- **Missing `ZITManualPromptBypassNode` in Workflow 05**: Restored `ZITManualPromptBypassNode` in `zit_prompt_override_switch_node.py` and registered it in `__init__.py` so `05_Dataset_Template_Blank.json` loads with zero missing nodes.
- **Localhost CSRF & Host Guard (`tools/curation/dataset_450_webui.py`)**: Added `TrustedHostMiddleware` (localhost/127.0.0.1) and state-changing `Origin` header validation to block cross-origin requests from foreign browser tabs.
- **Honest InsightFace Fallback Telemetry (`zit_biometric_culling_gate_node.py`)**: Emits `"biometric_status": "NOT_CHECKED"` and logs an explicit warning when InsightFace/OpenCV is unavailable instead of silently passing.
- **Fresh-Clone Test Safety (`tests/test_content_packs.py`)**: Skips `test_adult_pack_enabled_mode` cleanly when the optional adult pack is not installed.

---

## [2.3.0] - 2026-12-16

### Added
- **Bokeh-Safe Tiled Quality Metrics (`tools/curation/image_quality.py`, `ZITBiometricCullingGateNode`)**: Pure-PIL 8×8 tiled 90th-percentile Laplacian sharpness, Gaussian-residual noise RMS, and grayscale uniformity std (`FAIL_FLAT_FRAME` guard on blank/corrupt frames).
- **Zero-GPU Caption Coverage & Phase 2 Budget Analyzer (`tools/curation/caption_coverage.py`, `GET /api/coverage`)**: Scans captions across 6 axes (`view`, `angle`, `lighting`, `setting`, `outfit`, `expression`), enforces the Phase 2 `<=10%` hosiery/sheer budget, and renders clickable filter chips in the Studio cockpit.
- **Conflict-Aware Server-Side Undo & Recycle Bin Purge (`tools/curation/undo_manager.py`, `GET/POST /api/undo`)**: Thread-safe 1-step bulk undo (`Auto-Fill S/A`) with manual-edit conflict skipping, plus `Send2Trash` Recycle Bin routing for `/api/purge_rejected`.
- **Guarded VRAM & Ollama Memory Release (`tools/curation/memory_release.py`, `POST /api/system/free_memory`)**: Refuses if ComfyUI, JoyCaption, or Visual QA is active; otherwise unloads idle ComfyUI & Ollama models and reports measured RAM/VRAM delta.
- **Wilson-Score Hybrid Calibration Ranking & Contact-Sheet Export (`tools/curation/calibration_eval.py`, `POST /api/calibration/export_grid`)**: Combines 95% Wilson lower-bound pass confidence with InsightFace BioSim and exports labelled PNG comparison grids.
- **Declarative Appearance Policy (`tools/curation/appearance_policy.py`, `ZITPromptCaptionCompilerNode`, `POST /api/caption/preview_policy`)**: Per-trait `"omit"` / `"describe"` toggles (`hair`, `makeup`, `glasses`, `jewelry`, `nails`) in character profiles.
- **Automated Privacy & Local-Path CI Guard (`tests/test_privacy_guard.py`)**: Scans tracked and unstaged working-tree files for hardcoded Windows user paths, API tokens, and optional `.privacy-names`.

---

## [2.2.1] - 2026-12-16

### Added
- **6× SFW Cosplay Vault Expansion (`data/cosplay_themes_vault.json`)**: Expanded the public SFW Cosplay Studio from `59` to **`345` curated couture scenes** across all 9 universes (verified `0` explicit/lingerie tokens).
- **Expanded Optional Adult Pack (`v2.2.1`)**: Bundled `cosplay_themes_adult.json` (`540` boudoir & implied-nude Cosplay scenes) and `bondage_lingerie_vault.json` (`90` Velvet Bondage/Fishnet scenes) into the `11`-file Adult Content Pack (`975` total Cosplay scenes when `ZIT_ENABLE_ADULT_PACK=1`), and wired automatic hydration + SFW fallback in `ZITMatrixSequencerNode`.

---

## [2.2.0] - 2026-12-16

### Added
- **Native Multi-Backbone Workflows (`09` & `10`)**: Added `workflows/09_Flux_Dataset_Generator.json` (`DualCLIPLoader` + `FluxGuidance` `3.5`) and `workflows/10_SDXL_Illustrious_Dataset_Generator.json` (`CheckpointLoaderSimple` + `EmptyLatentImage`).
- **Native ComfyUI Template Discovery (`example_workflows/`)**: Mirrored all 10 flagship workflows into `example_workflows/` so ComfyUI's **Workflow → Browse Templates** menu auto-discovers them on install.
- **Comfy Registry CI & Community Polish**: Added `.github/workflows/publish.yml` (`Comfy-Org/publish-node-action@v1`), `.github/ISSUE_TEMPLATE/config.yml`, and `docs/assets/github_social_preview_1280x640.png`.

### Fixed
- **Prevented Duplicate Node Installations (`zit_paths.py`, `scripts/sync_to_comfy.py`)**: `get_comfy_custom_nodes_dir()` now detects in-place `custom_nodes/` installs and defaults external syncs to `ComfyUI-Dataset-Workstation` (preserving legacy `ComfyUI-Vespera-ZIT` if already present).
- **Cleaned Poisoned `cnr_id` Workflow Metadata**: Remapped `comfyui-workflow-encrypt` `cnr_id` stamps across all workflows to accurate ComfyUI Registry pack IDs (`comfyui-dataset-workstation`, `comfyui-impact-pack`, `comfyui-impact-subpack`, `comfyui-custom-scripts`, `rgthree-comfy`).
- **First-Run SFW & Newcomer Safety**: Updated `workflows/01_Solo_Minimal.json` and `workflows/04_Dataset_Generator_Phase1.json` to SFW editorial defaults with bypassed private LoRAs, and registered `ExecutionWatchdogNode`, `OllamaCoherentPromptNode`, and `DynamicBackboneLoaderNode` in `__init__.py`.

---

## [2.1.0] - 2026-12-16

### Added
- **Backbone Adaptation Guide**: Added step-by-step instructions in `README.md` for adapting the workstation to Flux, SDXL, Pony, and Illustrious (`691cd2b`).
- **Open-Source & ComfyUI Registry Manifest**: Added MIT `LICENSE`, Credits section, and `pyproject.toml` with `[tool.comfy]` registry metadata and studio icon (`e941280`).
- **GitHub Community Templates & Release Bundle**: Added `CONTRIBUTING.md`, `.github/ISSUE_TEMPLATE/` (`bug_report.md`, `feature_request.md`), `.github/PULL_REQUEST_TEMPLATE.md`, and the `ComfyUI-Dataset-Workstation-Workflows-v2.1.0.zip` release asset.

### Changed
- **Model-Agnostic Rebrand (`ComfyUI Dataset Workstation`)**: Renamed repository, ComfyUI custom-node categories, and the 8 flagship workflows (`01_Solo_Minimal.json` through `08_LoRA_StressTest_Lab.json`) for full model-agnosticism (`e4136f5`).

---

## [2.0.0] - 2026-12-05

### Added
- **Phase 2 `3500`-Step Gold Master Solo Workflows & Recipes**:
  - Verified Phase 2 Gold Master checkpoint (`vespera_zit_phase2_h100_cont.safetensors`, `3500` steps, `0.7379` InsightFace BioSim, `274.6` face sharpness).
  - Added `data/phase2_3500_solo_recipe.json` (pure solo `1.0` anchor stack with zero secondary LoRAs) and `data/phase2_3500_cosplay_recipe.json` (with optional `Experimental-Scene_Smith.safetensors` @ `0.4`).
  - Added 3 flagship Phase 2 solo GUI workflows: `workflows/01_Solo_Minimal.json`, `workflows/02_Solo_HyperStudio.json`, and `workflows/03_Solo_CosplayPro.json`.
- **InsightFace Biometric Parity Gate (`ZITBiometricCullingGateNode`)**:
  - Wired CPU-bound `InsightFace buffalo_l` Golden Anchor centroid cosine similarity (`biometric_sim` output, `min_biometric_sim` default `0.65`) with tier- and angle-aware thresholds (`0.55` on T1/T2 profile slots, `0.58` on T3–T5) and optional `save_txt_caption` toggle.
- **Optional Adult Content Pack Architecture (`zit_content_packs.py`)**:
  - Implemented SFW-by-default core (`ZIT_ENABLE_ADULT_PACK=0`) with drop-in `data/packs/adult/` activation (`ZIT_ENABLE_ADULT_PACK=1`), schema-preserving `COMBO` fallback across `zit_nodes.py`, `zit_data.py`, and `zit_matrix_sequencer_node.py`, and pack validation/bundling CLI (`scripts/export_adult_pack.py`).
- **Cross-Platform Portability & Verification Suite**:
  - Added `zit_paths.py` (portable `.env` + `folder_paths` + sibling ComfyUI auto-detection), `requirements.txt`, `.env.example`, `.gitattributes` (enforcing LF/CRLF normalization), and `data/dataset_450_config.example.json`.
  - Added automated pytest suites: `tests/test_content_packs.py`, `tests/test_portability.py`, and `tests/test_workflows_and_recipes.py`.
- **`:8886` Curation Studio v2.0 UX Polish & Visual QA**:
  - Added root `run_studio.py` launcher (`python run_studio.py`), Collapsible Cockpit Drawer, character-agnostic branding with 3-step empty-state onboarding, bottom-right Toast notification stack, and `?` Keyboard Shortcuts cheat-sheet modal.
  - Added Side-by-Side Reference Inspector (`6-Panel` / `Face` / `Body` tabs, wheel zoom, drag pan, multi-anchor stepping), Fast Triage binary mode (`K`/`L`/`X` hotkeys), Calibration Lab (`/api/calibration/*`), silent UX telemetry (`/api/telemetry/event`, `/api/telemetry/summary`), and background Ollama Visual QA + Auto-QA (`/api/qa/run`, `/api/qa/status`, `/api/qa/cancel`).
  - Extracted shared LoRA catalog and recipe helpers into `tools/curation/recipe_core.py`.

### Changed
- **Relative Path Routing (`ZITOutputPathNode` & `golden_anchor_dir`)**: Removed hardcoded workstation drive paths across custom nodes, templates, and Curation Studio defaults; `ZITBiometricCullingGateNode` now resolves relative `golden_anchor_dir` paths against `get_comfy_output_dir()`, and `ZITOutputPathNode` resolves relative/absolute paths via ComfyUI `folder_paths`.
- **Promoted Phase 2 Calibration Stack**: Updated `data/tier_lora_recipes_phase1.json` and `data/dataset_450_recipes.json` to the Calibration Lab winning stack (`vespera_zit_fresh250_6000ada_v4.safetensors` @ `1.0` + `Body-Skinny_Voluptuous_Slider` @ `0.35` + `Realism-Rebel_Authentic` @ `0.24` + `Detailer-Detail_Daemon` @ `0.24`).
- **4-Gate Vault Hygiene**: Enforced Phase 2 statistical budget gates across pose/wardrobe vaults and updated `README.md`, `docs/`, and the 8 flagship public workflows to zero hardcoded local paths.

### Fixed
- **Compiler T1/T3/T4 Wardrobe & Crop Sanitization (`ZITPromptCaptionCompilerNode`)**: Hardened `_sanitize_macro_wardrobe()` in `zit_prompt_caption_compiler_node.py` to normalize mangled bare-legs phrasing, enforce mutual exclusion between dresses/skirts and trousers/pants, and strip footwear/lower-body descriptors on macro (`T1`) and three-quarter/medium (`T3`) crops.

### Removed
- **Public Repository Hygiene Scrub**: Untracked `scratch/` scripts, volatile runtime JSON dumps (`data/dataset_450_config.json`, `data/last_comfy_api_prompt.json`, `data/latest_synthesis_dossier.json`, `data/latest_vespera_bridge_request.json`, `data/dataset_450_synthesis_dossier.json`), legacy explicit Tier-5 vaults/generators, and legacy personal/benchmark workflows via `git rm --cached` (retaining only the 8 curated flagship workflows in Git).
- **Legacy `:8885` Studio Archived**: Retired `curation_studio_webui.py` (`:8885`) into `tools/curation/archive/` in favor of the unified `:8886` Dataset Balance & Curation Studio (`tools/curation/dataset_450_webui.py`).

---

## [1.0.0-phase1] - 2026-11-26

### Added
- **v2.0 Modular 8-Node Core** (`__init__.py`):
  - `ZITOutputPathNode` (`zit_output_path_node.py`) — Centralized output path router removing hardcoded paths from downstream nodes.
  - `ZITCharacterProfileNode` (`zit_character_profile_node.py`) — Invariant identity loader emitting `CHARACTER_PROFILE` with Phase 1/2/3 modes and `invariant_strip_regex`.
  - `ZITMatrixSequencerNode` (`zit_matrix_sequencer_node.py`) — 5-tier / 65-slot × 35-round sequencer (`2,275` uniquely authored poses in `data/zit_matrix_poses_2275.json`), deterministic `wardrobe_vault.json` shuffling (`270` outfits across 10 categories), and VRAM-safe Hybrid Ollama synthesis (`keep_alive=0`).
  - `ZITPromptCaptionCompilerNode` (`zit_prompt_caption_compiler_node.py`) — Dual-channel compiler separating inference `positive_prompt` from dissociated `.txt` `training_caption_txt` plus FaceDetailer micro-prompts.
  - `ZITPromptOverrideSwitchNode` (`zit_prompt_override_switch_node.py`) — Auto-vs-Custom prompt switch (`Smart Override`, `Force Auto`, `Force Custom`) with automatic trigger prepending and LoRA trigger appending.
  - `ZITHyperLoRALoader` (`zit_hyper_lora_loader_node.py`) — Unified/per-tier LoRA loader with safetensors metadata trigger harvesting, Anti-Burn dynamic weight normalization, in-memory weight caching, and live `/vespera/tier_recipes/*` REST endpoints.
  - `CurationPhaseSelector` (`phase_selector_node.py`) — Phase 1/2/3 selector emitting `PHASE_CONFIG` and sampler parameters.
  - `ZITBiometricCullingGateNode` (`zit_biometric_culling_gate_node.py`) — Laplacian variance dermal pore acutance gate (`min_dermal_pore_score = 85.0`), inner-crop skin Red/Green ratio guard (`max_rg_ratio_guard = 1.65`), and `.png` + face crop + `.txt` + `.meta.json` export.
- **Interactive LiteGraph Frontend UI** (`web/tier_lora_router_ui.js`): Pinned Master Identity bar, `M/C` Model/CLIP split sliders, Separate vs. Unified stack toggle, Quick Tier Execution Lock, and dual-hook (`onNodeCreated` + `onConfigure`) hydration.
- **Cosplay Studio & StressTest Workflows**:
  - `data/cosplay_themes_vault.json` (9 universes, 59 curated scenes with spice-level filtering) and isolated `data/cosplay_lora_recipes.json` (anchoring `vespera_zit_fresh250_6000ada_v4.safetensors`).
  - `workflows/08_LoRA_StressTest_Lab.json` and `workflows/06_CosplayPro_Upscale_FaceDetailer.json`.
- **Dual FastAPI Curation Studios & JoyCaption Pipeline**:
  - `tools/curation/curation_studio_webui.py` (Port `8885`, SQLite WAL mode) and `tools/curation/dataset_450_webui.py` (Port `8886`, SQLite WAL mode, 65-slot quota tracking, deficit-only ComfyUI queuing, and `shutil.copy2` staging).
  - `scripts/run_joycaption_folder.py` — Resumable JoyCaption Beta One (`fancyfeast/llama-joycaption-beta-one-hf-llava`, 4-bit NF4) batch captioner with grammar-safe invariant stripping.
- **QA Governance, Agent Skill & Documentation Suite**:
  - `data/experimental_lora_audit.json` — Wave 01 Experimental LoRA QA ledger (8 LoRAs evaluated, 3 blacklisted).
  - `.agents/skills/comfyui-node-craft/SKILL.md` — Custom node, LiteGraph, safetensors, and canvas-sanctity playbook.
  - 4-Document `docs/` Suite: `docs/EVOLUTION_CHRONICLE.md`, `docs/ARCHITECTURE_DECISIONS.md` (`ADR-001`–`ADR-006`), `docs/EXPERIMENT_LEDGER.json`, and `docs/WORKFLOW_AND_NODE_GUIDES.md`.

### Changed
- **Unified Phase 1 LoRA Stack** (`data/tier_lora_recipes_phase1.json`): Converged `T1`–`T5` onto a single locked 4-LoRA stack (`cumulative model weight = 1.55`) for cross-tier facial and dermal parity.
- **T3/T4 Clothed Tier Sanitization**: Added `_sanitize_t3_t4_fields()` in `ZITMatrixSequencerNode` and anti-malfunction negative guards in `ZITPromptCaptionCompilerNode` to eliminate clothed-tier lighting and wardrobe contradictions.
- **Canvas-Protecting Workflow Sync** (`scripts/sync_to_comfy.py`): Enforced bi-directional timestamp-aware reverse-sync from ComfyUI's user workflows directory and zero-hardlink `shutil.copy2` verification.
- **Repository Hygiene** (`.gitignore`): Blocked runtime SQLite databases/WAL sidecars, logs, rolling `data/backups/`, `data/recipe_snapshots/`, generated media/weights, and Python/OS caches.

### Removed
- **Untracked Runtime State from Git Index** (preserved locally on disk via `git rm --cached`): `data/curation_manifest.db`, `data/dataset_450_manifest.db`, `data/sweep_rankings.db`, `sweep_rankings.db`, `data/synthesis.log`, `data/backups/`, and `data/recipe_snapshots/`.
