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

import os
import re
from pathlib import Path

_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")


def is_within(path: Path, root: Path) -> bool:
    """Return True if `path` is contained within `root` (resolved, symlink-aware)."""
    try:
        resolved = path.resolve()
        root_resolved = root.resolve()
        return root_resolved in resolved.parents or resolved == root_resolved
    except Exception:
        return False


_is_within = is_within


def is_external_or_absolute_text(raw: str) -> bool:
    """Pure-text check (zero OS/filesystem calls) for UNC/share, drive, or absolute paths."""
    if not raw:
        return False
    if raw.startswith("\\\\") or raw.startswith("//"):
        return True
    if raw.startswith("/") or raw.startswith("\\"):
        return True
    if _DRIVE_PREFIX_RE.match(raw):
        return True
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
    raw = str(name)
    if "\x00" in raw:
        raise ValueError("null byte in filename")
    if raw.startswith("\\\\") or raw.startswith("//") or _DRIVE_PREFIX_RE.match(raw):
        raise ValueError("share or drive path not allowed")
    base = Path(raw).name
    if not base or base in (".", ".."):
        raise ValueError("unsafe path component")
    stem = base.split(".")[0].upper()
    if stem in _WINDOWS_RESERVED:
        raise ValueError("reserved filename")
    if re.search(r'[<>:"|?*]', base):
        raise ValueError("unsafe characters in filename")
    return base


def _split_safe_relative(raw: str) -> list[str]:
    """Split a relative path string into validated safe components (no traversal, no empty parts)."""
    normalized = raw.replace("\\", "/")
    parts = [p for p in normalized.split("/") if p]
    if not parts:
        raise ValueError("empty relative path")
    safe_parts: list[str] = []
    for part in parts:
        if part in (".", ".."):
            raise ValueError("path traversal not allowed")
        safe_parts.append(safe_base_name(part))
    return safe_parts


def confine_to_root(
    user_path: str,
    root: Path,
    default_name: str | None = None,
    *,
    allow_root_prefix: bool = True,
) -> Path:
    """Confine a user-supplied path to within `root`.

    Refuses UNC/share (`\\\\...`, `//...`), drive-qualified (`C:...`), and absolute
    (`/...`, `\\...`) paths strictly by their text BEFORE calling `.resolve()`,
    preventing Windows SMB share connections or arbitrary path probing.

    When `allow_root_prefix=True`, an absolute path whose normalized text prefix
    already lies inside `root` (verified purely by string comparison before any
    filesystem call) has `root` stripped and its relative tail validated segment by
    segment.
    """
    root_resolved = root.resolve()
    if not user_path or not str(user_path).strip():
        if default_name:
            return root_resolved.joinpath(*_split_safe_relative(default_name))
        raise ValueError("empty path")
    raw = str(user_path).strip()
    if "\x00" in raw:
        raise ValueError("null byte in path")

    # Always refuse UNC / network share paths strictly by text first.
    if raw.startswith("\\\\") or raw.startswith("//"):
        raise ValueError("network share path not allowed")

    if is_external_or_absolute_text(raw):
        if not allow_root_prefix:
            raise ValueError("absolute or drive path not allowed")
        # Pure string-level containment check against root_resolved (zero OS/SMB calls).
        root_norm_str = os.path.normpath(str(root_resolved)).rstrip("\\/")
        norm_root = os.path.normcase(root_norm_str)
        raw_norm_str = os.path.normpath(raw)
        norm_raw = os.path.normcase(raw_norm_str)
        if norm_raw == norm_root:
            return root_resolved
        prefix = norm_root + os.sep
        if not norm_raw.startswith(prefix):
            raise ValueError("path escapes root")
        rel_tail = raw_norm_str[len(root_norm_str) + 1 :]
        if not rel_tail:
            return root_resolved
        target = root_resolved.joinpath(*_split_safe_relative(rel_tail))
        if not is_within(target, root_resolved):
            raise ValueError("path escapes root")
        return target

    safe_parts = _split_safe_relative(raw)
    target = root_resolved.joinpath(*safe_parts)
    if not is_within(target, root_resolved):
        raise ValueError("path escapes root")
    return target