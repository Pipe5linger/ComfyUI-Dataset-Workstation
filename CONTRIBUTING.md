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

## Contribution Guidelines

1. **SFW-by-Default Core**: Keep the public repository SFW-by-default (`ZIT_ENABLE_ADULT_PACK=0`). Mature/adult vaults belong strictly in optional external packs under `data/packs/adult/`.
2. **Zero Hardcoded Local Paths**: Never commit drive-letter or machine-specific paths (e.g., `D:\...`, `/home/user/...`). Resolve paths via `zit_paths.py` and ComfyUI `folder_paths`.
3. **Preserve ComfyUI Canvas Layouts**: When modifying `workflows/*.json`, perform surgical updates to node values/inputs without resetting existing LiteGraph coordinates (`pos`, `size`, `groups`).
4. **Commit Style**: Use [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `chore:`, `test:`).
