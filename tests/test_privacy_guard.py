"""Automated privacy & local-path CI guard for ComfyUI-ZIT-Dataset-Workstation.

Scans both tracked and unstaged non-ignored working-tree files for:
1. Hardcoded Windows user profile paths (C:\\Users\\<name> or C:/Users/<name>)
2. High-confidence secret/API token patterns
3. Optional gitignored `.privacy-names` / `ZIT_PRIVACY_NAMES` forbidden identifiers
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

_SKIP_PREFIXES = (
    "docs/assets/",
    "Showcase_images/",
    "Assets/",
    "dist/",
    "_archive/",
    ".git/",
)
_SKIP_FILES = {"zit_data_backup.md", "env.txt"}
_TEXT_EXTS = {
    ".py",
    ".js",
    ".mjs",
    ".ts",
    ".html",
    ".css",
    ".json",
    ".md",
    ".txt",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".sh",
    ".bat",
    ".ps1",
}

_PLACEHOLDER_USERS = {"<user>", "<someone>", "<name>", "...", "user", "username", "yourname", "example", "public"}
_WIN_USER_PATH_RX = re.compile(r"(?i)\bC:[\\/]Users[\\/]([A-Za-z0-9._\-<>]+)")
_SECRET_PATTERNS: Tuple[Tuple[str, re.Pattern], ...] = (
    ("GitHub classic PAT", re.compile(r"\bghp_[A-Za-z0-9]{20,}\b")),
    ("GitHub fine-grained PAT", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("OpenAI project key", re.compile(r"\bsk-proj-[A-Za-z0-9_\-]{20,}\b")),
    ("Google API key", re.compile(r"\bAIzaSy[A-Za-z0-9_\-]{20,}\b")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
)


def _is_scannable(rel: str) -> bool:
    norm = rel.replace("\\", "/")
    if norm in _SKIP_FILES:
        return False
    if any(norm.startswith(p) for p in _SKIP_PREFIXES):
        return False
    return Path(norm).suffix.lower() in _TEXT_EXTS


def iter_publishable_files(repo_root: Path = REPO_ROOT) -> Iterator[str]:
    """Yield tracked + unstaged non-ignored files in repo_root."""
    proc = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        pytest.skip("Not a git checkout")
    for rel in proc.stdout.splitlines():
        if _is_scannable(rel):
            yield rel


def scan_text_for_leaks(text: str) -> List[Tuple[int, str, str]]:
    """Return [(line_no, kind, snippet)] for hardcoded user paths or secret tokens."""
    hits: List[Tuple[int, str, str]] = []
    for idx, line in enumerate(text.splitlines(), start=1):
        for m in _WIN_USER_PATH_RX.finditer(line):
            user_seg = m.group(1).strip().lower()
            if user_seg not in _PLACEHOLDER_USERS:
                hits.append((idx, "Windows user path", m.group(0)))
        for label, rx in _SECRET_PATTERNS:
            for m in rx.finditer(line):
                hits.append((idx, label, m.group(0)))
    return hits


def _git_common_dir(repo_root: Path = REPO_ROOT) -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "--git-common-dir"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=30,
    )
    return proc.stdout.strip() if proc.returncode == 0 else ""


def load_privacy_names(repo_root: Path = REPO_ROOT) -> Optional[List[str]]:
    """Load optional forbidden identifiers from ZIT_PRIVACY_NAMES or gitignored .privacy-names."""
    candidates: List[Optional[str]] = [
        os.environ.get("ZIT_PRIVACY_NAMES"),
        str(repo_root / ".privacy-names"),
    ]
    common = _git_common_dir(repo_root)
    if common:
        candidates.append(str(Path(common).resolve().parent / ".privacy-names"))
    for cand in candidates:
        if not cand:
            continue
        p = Path(cand)
        if p.exists() and p.is_file():
            names = [
                ln.strip()
                for ln in p.read_text(encoding="utf-8", errors="replace").splitlines()
                if ln.strip() and not ln.strip().startswith("#")
            ]
            return names
    return None


def test_no_hardcoded_user_paths_or_tokens() -> None:
    hits: List[str] = []
    for rel in iter_publishable_files():
        body = (REPO_ROOT / rel).read_text(encoding="utf-8", errors="replace")
        for line_no, label, found in scan_text_for_leaks(body):
            hits.append(f"{rel}:{line_no} - {label}: {found[:60]}")
    assert not hits, "Personal path or secret token found:\n  " + "\n  ".join(hits[:20])


def test_no_forbidden_privacy_names() -> None:
    names = load_privacy_names()
    if not names:
        pytest.skip("No .privacy-names or ZIT_PRIVACY_NAMES configured")
    rx = re.compile(r"\b(?:" + "|".join(re.escape(n) for n in names) + r")\b", re.IGNORECASE)
    hits: List[str] = []
    for rel in iter_publishable_files():
        body = (REPO_ROOT / rel).read_text(encoding="utf-8", errors="replace")
        for m in rx.finditer(body):
            line_no = body[: m.start()].count("\n") + 1
            hits.append(f"{rel}:{line_no} - {m.group(0)}")
    assert not hits, "Forbidden identifier found:\n  " + "\n  ".join(hits[:20])


def test_unstaged_scanned_and_gitignored_skipped(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    run = lambda *args: subprocess.run(args, cwd=str(repo), capture_output=True, text=True, check=True)
    run("git", "init", "-q")
    (repo / ".gitignore").write_text("secret.txt\n", encoding="utf-8")
    (repo / "tracked.py").write_text("x = 1\n", encoding="utf-8")
    run("git", "add", ".gitignore", "tracked.py")
    run("git", "-c", "user.email=test@example.com", "-c", "user.name=Test", "commit", "-qm", "init")

    (repo / "unstaged_new.py").write_text('p = "C:\\\\Users\\\\Alice\\\\data"\n', encoding="utf-8")
    (repo / "secret.txt").write_text('p = "C:\\\\Users\\\\Alice\\\\secret"\n', encoding="utf-8")

    scanned = set(iter_publishable_files(repo))
    assert "unstaged_new.py" in scanned
    assert "tracked.py" in scanned
    assert "secret.txt" not in scanned
