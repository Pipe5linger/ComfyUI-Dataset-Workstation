"""
File    : zit_path_safety.py
Purpose : Path-traversal and arbitrary-file-access guards for ComfyUI-ZIT-Dataset-Workstation.

All user-supplied path parameters (custom_output_dir, custom_path, workspace_dir,
staging_dir, output_dir, image_subfolder, caption_subfolder, file names, etc.) are
funneled through these helpers so a remote client cannot read, write, move, or delete
files outside the intended output/data directories.

Provides:
    safe_base_name(name)   -> str   # reduce a user string to a safe filesystem basename
    confine_to_root(user_path, root, default_name=None) -> Path  # confine to root dir
    is_within(path, root)  -> bool  # containment check

Absolute paths are permitted only when they resolve inside the configured root;
relative paths are reduced to a safe basename so traversal cannot escape the root.
"""

from __future__ import annotations

import re
from pathlib import Path


def _is_within(path: Path, root: Path) -> bool:
    """Return True if `path` is contained within `root` (resolved, symlink-aware)."""
    try:
        resolved = path.resolve()
        root_resolved = root.resolve()
        return root_resolved in resolved.parents or resolved == root_resolved
    except Exception:
        return False


_WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}


def safe_base_name(name: str) -> str:
    """Reduce a user-supplied string to a safe filesystem base name.

    Strips directory components, null bytes, and dangerous characters.
    Raises ValueError if the result is empty, ".", "..", or otherwise unsafe.
    """
    if not name:
        raise ValueError("empty path component")
    name = str(name).replace("\x00", "")
    base = Path(name).name
    if not base or base in (".", ".."):
        raise ValueError("unsafe path component")
    stem = base.split(".")[0].upper()
    if stem in _WINDOWS_RESERVED:
        raise ValueError("reserved filename")
    if re.search(r'[<>:"|?*]', base):
        raise ValueError("unsafe characters in filename")
    return base


def confine_to_root(user_path: str, root: Path, default_name: str | None = None) -> Path:
    """Confine a user-supplied path to within `root`.

    - Absolute paths are accepted only when they resolve inside `root`; otherwise rejected.
    - Relative paths are reduced to a safe basename (directory traversal stripped).
    - Returns root / safe_base_name(user_path) for relative input.
    - If user_path is empty and default_name is given, returns root / default_name.
    """
    root = root.resolve()
    if not user_path or not str(user_path).strip():
        if default_name:
            return root / safe_base_name(default_name)
        raise ValueError("empty path")
    raw = str(user_path).strip()
    candidate = Path(raw)
    if candidate.is_absolute():
        resolved = candidate.resolve()
        if not _is_within(resolved, root):
            raise ValueError("path escapes root")
        return resolved
    if ".." in candidate.parts:
        raise ValueError("path traversal not allowed")
    safe = safe_base_name(raw)
    target = root / safe
    if not _is_within(target, root):
        raise ValueError("path escapes root")
    return target