## Summary
Briefly describe what this PR changes and why.

## Related Issue
Closes #(issue)

## Verification Checklist
- [ ] `pytest` (including `tests/test_manager_security_fixes.py`) passes locally with no regressions
- [ ] **ComfyUI-Manager Security Compliance** (see `AGENTS.md` / `CONTRIBUTING.md`):
  - [ ] All path inputs reject absolute, drive-qualified, UNC/share, `~`, and `..` paths **by text before any filesystem access** (`zit_path_safety.py`)
  - [ ] All data/vault, output, and Studio routes confine paths to allowed roots and reduce filenames/sidecars to strict basenames
  - [ ] Dynamic identifiers (e.g. tiers `T1`–`T5`) use fixed allowlists; frontend JS uses `textContent` (zero untrusted `innerHTML`)
  - [ ] Local web routes enforce `Origin` CSRF checks on all HTTP methods (including `GET`)
- [ ] Zero hardcoded local paths (`zit_paths.py` / `folder_paths` used)
- [ ] Core repository remains SFW-by-default (`ZIT_ENABLE_ADULT_PACK=0`)
- [ ] Existing ComfyUI LiteGraph canvas layouts in `workflows/*.json` remain intact
