# AGENTS.md — ComfyUI Dataset Workstation Governance & ComfyUI-Manager Compliance

## 1. Official Registration Status (Permanent)

**ComfyUI Dataset Workstation** (`Pipe5linger/ComfyUI-Dataset-Workstation`) is officially registered and listed in:

- **ComfyUI-Manager (`custom-node-list.json`)** — Accepted and merged via [`Comfy-Org/ComfyUI-Manager#3756`](https://github.com/Comfy-Org/ComfyUI-Manager/pull/3756) (merged `2026-12-27` by `ltdrdata` / Dr.Lt.Data after a 3-round security audit).
- **Comfy Registry** — Published as `comfyui-dataset-workstation` (`PublisherId = "pipeslinger"` in `pyproject.toml`).

Because this repository is distributed to end users via **ComfyUI-Manager**, **every future commit, PR, node, route, script, and frontend edit MUST strictly comply with all ComfyUI-Manager code and security acceptance guidelines below.** Any regression in these invariants risks delisting or security advisories and is strictly forbidden.

---

## 2. Mandatory ComfyUI-Manager Security & Code Guidelines

All code added or modified in this repository MUST satisfy every rule below:

### 2.1 Text-First Path Rejection (Before Any Filesystem Access)
- Reject untrusted path inputs **purely by string inspection BEFORE calling `Path.resolve()`, `Path.is_file()`, `Path.exists()`, `os.stat()`, or any disk/network syscall**:
  - Reject absolute paths (`/etc/...`, `\...`).
  - Reject Windows drive-qualified paths (`C:...`, `D:\...`).
  - Reject UNC / SMB network share paths (`\\server\share`, `//server/share`) so Windows never initiates outbound SMB/NTLM connections on untrusted input.
  - Reject home-directory expansion (`~`), null bytes (`\x00`), and parent/current traversal segments (`.`, `..`).
- Always use the shared helpers in `zit_path_safety.py` (`confine_to_root`, `is_within`, `safe_basename`, etc.) rather than ad-hoc path joining.

### 2.2 Strict Root Confinement & Basename Reduction
- **Pack Data & Vault Inputs** (`custom_recipe_path`, `starter_vault_path`, character profiles, JSON/SQLite vaults): Confine strictly inside the pack's `data/` directory. Never allow arbitrary host file reads or posting arbitrary file contents to external URLs (e.g., `generator_url`).
- **Node Output Paths** (`custom_output_dir`, `caption_subfolder`, culling gate exports): Confine strictly inside the ComfyUI output directory.
- **Studio / WebUI / Tooling Routes** (`tools/curation/dataset_450_webui.py`, `realism_ranker_webui.py`, `tools/curation/calibration_eval.py`, `tools/curation/vision_synthesis.py`, `scripts/run_joycaption_folder.py`):
  - Every directory parameter (`workspace_dir`, `staging_dir`, `output_dir`, `folder_path`) must be validated through `resolve_workspace_dir` / configured allowed roots.
  - Every filename or sidecar reference (from request parameters or workspace JSON/SQLite sidecars) must be reduced to a strict basename (`safe_basename`) inside the confined workspace before reading, copying, moving, deleting, or captioning.

### 2.3 Fixed Allowlists for Dynamic Identifiers
- Never construct file paths, manifest keys, or UI labels from unchecked strings (such as `slot_payload` tier values or `tier_recipes/stage` inputs).
- Enforce strict allowlists (e.g., tiers limited to `T1`–`T5`).

### 2.4 Zero XSS in Frontend & ComfyUI LiteGraph Extensions (`web/*.js`, `tools/curation/*.html`)
- Never inject dynamic or user-controlled values (e.g., `unified_source_tier`, recipe names, filenames, captions) into `innerHTML`.
- Always use `textContent`, `innerText`, or safe DOM APIs (`document.createElement` + `.textContent`).

### 2.5 CSRF / Local-Origin Enforcement on ALL HTTP Methods (Including `GET`)
- All local FastAPI / web endpoints must enforce `Origin` header validation (`enforce_local_origin_csrf` against `_LOCAL_ORIGINS`) on **every** HTTP method — **including `GET`** — returning HTTP `403` on cross-origin requests.

### 2.6 No Unhardened Legacy or Archive Apps
- Do not leave unhardened legacy apps, scripts, or web servers anywhere in the repository (including `_archive/` or `tools/curation/archive/`). Any code shipped in the repo must meet the exact same security bar or be removed.

### 2.7 Mandatory Security Regression Tests
- Any change touching file paths, node path inputs, HTTP routes, sidecar filenames, or frontend DOM rendering MUST add or update regression tests in `tests/test_manager_security_fixes.py`.
- Where path rejection must happen before disk access, tests should monkeypatch `Path.resolve` / `Path.is_file` to prove rejected inputs never touch the filesystem.

---

## 3. Repository & Packaging Invariants

1. **SFW-by-Default Core**: Keep the public repository strictly SFW-by-default (`ZIT_ENABLE_ADULT_PACK=0`). Mature vaults belong solely in optional external packs under `data/packs/adult/`.
2. **Zero Hardcoded Local Paths**: Never commit machine-specific paths (`D:\...`, `C:\Users\...`, `/home/...`). Always resolve via `zit_paths.py` and ComfyUI `folder_paths`.
3. **Preserve ComfyUI Canvas Layouts**: Perform surgical in-place edits on `workflows/*.json` without clobbering LiteGraph coordinates (`pos`, `size`, `groups`, `ds`). Mirror updates into `example_workflows/` using true copies (`shutil.copy2`, never hardlinks).
4. **Packaging Metadata**: Keep `pyproject.toml` (`[tool.comfy]`), `requirements.txt`, and `LICENSE` (MIT) valid for ComfyUI-Manager and Comfy Registry releases.

---

## 4. Pre-Commit Verification Gate

Before committing or opening a PR, run:

```powershell
pytest tests/test_manager_security_fixes.py
pytest
```
