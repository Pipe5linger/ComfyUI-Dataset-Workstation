# Contributing to ComfyUI Dataset Workstation

Thank you for helping improve **ComfyUI Dataset Workstation**!

## Development Setup

```bash
git clone https://github.com/Pipe5linger/ComfyUI-Dataset-Workstation.git
cd ComfyUI-Dataset-Workstation
pip install -r requirements.txt
pip install pytest
```

## Running Tests

Run the test suite from the repository root before opening a pull request:

```bash
pytest
```

## ComfyUI-Manager Registration & Security Compliance

**ComfyUI Dataset Workstation** is officially registered in [`Comfy-Org/ComfyUI-Manager`](https://github.com/Comfy-Org/ComfyUI-Manager/pull/3756) (`custom-node-list.json`) and published on the **Comfy Registry** (`comfyui-dataset-workstation`).

All pull requests and updates **must** comply with ComfyUI-Manager's code and security acceptance guidelines (also enforced in [`AGENTS.md`](AGENTS.md)):

1. **Text-First Path Rejection**: Refuse absolute paths, Windows drive paths (`C:...`), UNC/SMB share paths (`\\`, `//`), `~`, null bytes, and `.`/`..` traversal segments **by string inspection before calling `Path.resolve()` or any filesystem syscall** (use `zit_path_safety.py`).
2. **Strict Root Confinement & Basename Reduction**:
   - Confine pack data/vault/recipe inputs strictly inside `data/`.
   - Confine node output paths strictly inside the ComfyUI output directory.
   - Confine all WebUI/Studio directory parameters (`workspace_dir`, `staging_dir`, `output_dir`, `folder_path`) to configured allowed roots and reduce all filenames/sidecar names to strict basenames.
3. **Fixed Allowlists**: Validate dynamic identifiers (such as tier names `T1`–`T5`) against fixed allowlists before building paths or UI state.
4. **XSS Prevention**: Never write dynamic or user-controlled values into `innerHTML` in `web/*.js` or Studio HTML/JS — always use `textContent` / safe DOM APIs.
5. **Local-Origin CSRF on All Methods (Including `GET`)**: Enforce `Origin` validation against local origins on every HTTP method (including `GET`), returning `403` on cross-origin requests.
6. **No Unhardened Archive/Legacy Routes**: Do not ship unhardened legacy apps or routes anywhere in the repository.
7. **Security Regression Tests**: Add or update coverage in `tests/test_manager_security_fixes.py` and verify `pytest tests/test_manager_security_fixes.py` passes cleanly.

## Contribution Guidelines

1. **SFW-by-Default Core**: Keep the public repository SFW-by-default (`ZIT_ENABLE_ADULT_PACK=0`). Mature/adult vaults belong strictly in optional external packs under `data/packs/adult/`.
2. **Zero Hardcoded Local Paths**: Never commit drive-letter or machine-specific paths (e.g., `D:\...`, `/home/user/...`). Resolve paths via `zit_paths.py` and ComfyUI `folder_paths`.
3. **Preserve ComfyUI Canvas Layouts**: When modifying `workflows/*.json`, perform surgical updates to node values/inputs without resetting existing LiteGraph coordinates (`pos`, `size`, `groups`).
4. **Commit Style**: Use [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `chore:`, `test:`).
