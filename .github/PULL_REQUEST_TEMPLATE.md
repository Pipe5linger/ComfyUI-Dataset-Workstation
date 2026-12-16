## Summary
Briefly describe what this PR changes and why.

## Related Issue
Closes #(issue)

## Verification Checklist
- [ ] `pytest` passes locally with no regressions
- [ ] Zero hardcoded local paths (`zit_paths.py` / `folder_paths` used)
- [ ] Core repository remains SFW-by-default (`ZIT_ENABLE_ADULT_PACK=0`)
- [ ] Existing ComfyUI LiteGraph canvas layouts in `workflows/*.json` remain intact
