"""Thread-safe, conflict-aware 1-step server-side undo registry per workspace.

Stores (before, after) triage state tuples ({is_locked, is_skipped, rpg_tier})
for bulk curation actions (e.g. Auto-Fill S/A) so page reloads don't lose undo,
while detecting and skipping rows that were manually edited after the snapshot.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Dict, Optional, Tuple

UNDO_TTL_SECONDS = 3600

_lock = threading.Lock()
_snapshots: Dict[str, dict] = {}


def _norm_ws(workspace_dir: str) -> str:
    return os.path.normcase(os.path.normpath(str(workspace_dir or "").strip()))


def normalize_state(state: Dict[str, Any]) -> Tuple[bool, bool, str]:
    """Canonical (is_locked, is_skipped, rpg_tier) tuple for conflict detection."""
    return (
        bool(state.get("is_locked", False)),
        bool(state.get("is_skipped", False)),
        str(state.get("rpg_tier") or "").upper().strip(),
    )


class UndoSnapshot:
    """Collects per-filename before/after states for a single bulk operation."""

    def __init__(self, label: str) -> None:
        self.label = str(label or "Bulk Action")
        self.rows: Dict[str, dict] = {}

    def note(self, filename: str, before: Dict[str, Any], after: Dict[str, Any]) -> None:
        fname = str(filename or "").strip()
        if not fname:
            return
        b_norm = normalize_state(before)
        a_norm = normalize_state(after)
        existing = self.rows.get(fname)
        if existing is None:
            if b_norm == a_norm:
                return
            self.rows[fname] = {
                "before": {"is_locked": b_norm[0], "is_skipped": b_norm[1], "rpg_tier": b_norm[2]},
                "after": {"is_locked": a_norm[0], "is_skipped": a_norm[1], "rpg_tier": a_norm[2]},
            }
            return
        existing["after"] = {"is_locked": a_norm[0], "is_skipped": a_norm[1], "rpg_tier": a_norm[2]}
        if normalize_state(existing["before"]) == a_norm:
            self.rows.pop(fname, None)

    def commit(self, workspace_dir: str) -> int:
        """Publish this snapshot as the active undo offer for workspace_dir."""
        if not self.rows:
            return 0
        key = _norm_ws(workspace_dir)
        with _lock:
            _snapshots[key] = {
                "label": self.label,
                "rows": dict(self.rows),
                "at": time.time(),
            }
        return len(self.rows)


def peek_undo(workspace_dir: str) -> Optional[dict]:
    """Return {'label', 'count', 'at'} if a fresh undo offer exists, else None."""
    key = _norm_ws(workspace_dir)
    with _lock:
        snap = _snapshots.get(key)
        if not snap:
            return None
        if (time.time() - snap["at"]) > UNDO_TTL_SECONDS:
            _snapshots.pop(key, None)
            return None
        return {
            "label": snap["label"],
            "count": len(snap["rows"]),
            "at": snap["at"],
        }


def take_undo(workspace_dir: str) -> Optional[dict]:
    """Pop and return the active undo snapshot (one-shot), or None if absent/expired."""
    key = _norm_ws(workspace_dir)
    with _lock:
        snap = _snapshots.pop(key, None)
    if snap and (time.time() - snap["at"]) > UNDO_TTL_SECONDS:
        return None
    return snap


def clear_undo(workspace_dir: str) -> None:
    """Drop any pending undo offer (e.g. after destructive purge)."""
    key = _norm_ws(workspace_dir)
    with _lock:
        _snapshots.pop(key, None)


def reset_undo() -> None:
    """Clear all undo snapshots (test helper)."""
    with _lock:
        _snapshots.clear()
