"""
Auto-Save-safe bi-directional mirror between ComfyUI Bookmarks GUI workflows
and the 450 Curation WebUI API prompt templates.

Guardrails:
1. Semantic Hash: Ignores layout-only keys (pos, size, flags, order, groups,
   extra.ds, color, bgcolor) so ComfyUI Workflow Auto-Save ON never triggers
   false syncs on canvas pans/zooms/drags.
2. Surgical In-Place Patching: WebUI -> GUI modifies ONLY target node
   widgets_values; never regenerates nodes or clobbers LiteGraph coordinates.
3. Self-Write Hash Guard: Records the semantic hash written by WebUI -> GUI
   so subsequent mirror checks never ping-pong back into GUI -> API.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = REPO_ROOT / "data"
MIRROR_STATE_PATH = DATA_DIR / ".workflow_mirror_state.json"

COMFY_WORKFLOWS_DIR = Path(r"D:\AI\Projects\ComfyUI\user\default\workflows")
COMFY_INDEX_PATH = COMFY_WORKFLOWS_DIR / ".index.json"

# Default mappings from ComfyUI GUI workflow filename -> WebUI API template path
DEFAULT_WORKFLOW_MAP: Dict[str, Path] = {
    "Vespera_v2_Phase1_HyperStudio.json": DATA_DIR / "phase1_api_prompt_template.json",
    "Vespera_v2_Phase1_HyperStudio_FaceDetailer.json": DATA_DIR / "phase1_api_prompt_template_facedetailer.json",
}

_MODE_TO_GUI: Dict[str, str] = {
    "standard": "Vespera_v2_Phase1_HyperStudio.json",
    "facedetailer": "Vespera_v2_Phase1_HyperStudio_FaceDetailer.json",
}

# Known widgets_values index maps for surgical in-place patching
_NODE20_WIDGET_MAP = {
    "character_preset": 0,
    "phase_mode": 1,
}
_NODE5_WIDGET_MAP = {
    "sweep_mode": 1,
}
_NODE4_WIDGET_MAP = {
    "tier_override": 0,
    "set_exploration_mode": 1,
    "weight_jitter_bracket": 2,
    "master_identity_weight": 3,
    "tier_stack_multiplier": 4,
    "anti_burn_limiter": 5,
    "custom_recipe_path": 6,
}

_LAST_WRITTEN_HASH: Dict[str, str] = {}


def _load_state() -> Dict[str, Any]:
    if MIRROR_STATE_PATH.exists():
        try:
            data = json.loads(MIRROR_STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {"gui_hashes": {}}


def _save_state(state: Dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = MIRROR_STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(MIRROR_STATE_PATH)


def semantic_gui_hash(gui_data: Dict[str, Any]) -> str:
    """Hash ONLY semantic node types and widget values (ignores pos/size/ds/groups)."""
    nodes = gui_data.get("nodes", [])
    compact = []
    if isinstance(nodes, list):
        for n in sorted(nodes, key=lambda x: str(x.get("id", ""))):
            if not isinstance(n, dict):
                continue
            compact.append({
                "id": n.get("id"),
                "type": n.get("type"),
                "widgets_values": n.get("widgets_values"),
            })
    payload = json.dumps(compact, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def layout_gui_hash(gui_data: Dict[str, Any]) -> str:
    """Hash node canvas positions/sizes/groups so manual relocations are acknowledged and preserved."""
    nodes = gui_data.get("nodes", [])
    layout = []
    if isinstance(nodes, list):
        for n in sorted(nodes, key=lambda x: str(x.get("id", ""))):
            if not isinstance(n, dict):
                continue
            layout.append({
                "id": n.get("id"),
                "pos": n.get("pos"),
                "size": n.get("size"),
            })
    payload = json.dumps({"nodes": layout, "groups": gui_data.get("groups")}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_bookmarked_workflows(
    workflows_dir: Path = COMFY_WORKFLOWS_DIR,
    index_path: Path = COMFY_INDEX_PATH,
) -> List[Dict[str, Any]]:
    """Read ComfyUI .index.json favorites and return existing workflow files."""
    if not index_path.exists():
        return []
    try:
        idx = json.loads(index_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    favorites = idx.get("favorites", [])
    if not isinstance(favorites, list):
        return []

    results: List[Dict[str, Any]] = []
    for raw in favorites:
        name = Path(str(raw)).name
        full = workflows_dir / name
        if full.exists() and full.is_file():
            results.append({
                "name": name,
                "path": str(full),
                "mtime": full.stat().st_mtime,
                "mapped_api_template": str(DEFAULT_WORKFLOW_MAP[name]) if name in DEFAULT_WORKFLOW_MAP else None,
            })
    return results


def _extract_gui_overrides(gui_data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Extract Node #20, #5, and #4 widget values from a LiteGraph GUI workflow."""
    out: Dict[str, Dict[str, Any]] = {}
    for n in gui_data.get("nodes", []):
        if not isinstance(n, dict):
            continue
        ntype = n.get("type", "")
        wv = n.get("widgets_values")
        if not isinstance(wv, list):
            continue
        if ntype == "ZITCharacterProfileNode":
            vals = {}
            for k, i in _NODE20_WIDGET_MAP.items():
                if i < len(wv) and wv[i] is not None:
                    vals[k] = wv[i]
            if vals:
                out["ZITCharacterProfileNode"] = vals
        elif ntype == "ZITMatrixSequencerNode":
            vals = {}
            for k, i in _NODE5_WIDGET_MAP.items():
                if i < len(wv) and wv[i] is not None:
                    vals[k] = wv[i]
            if vals:
                out["ZITMatrixSequencerNode"] = vals
        elif ntype == "ZITHyperLoRALoader":
            vals = {}
            for k, i in _NODE4_WIDGET_MAP.items():
                if i < len(wv) and wv[i] is not None:
                    vals[k] = wv[i]
            if vals:
                out["ZITHyperLoRALoader"] = vals
    return out


def sync_gui_to_api(
    workflows_dir: Path = COMFY_WORKFLOWS_DIR,
    workflow_map: Optional[Dict[str, Path]] = None,
) -> Dict[str, Any]:
    """Check mapped GUI workflows; update API templates ONLY when semantic hash changes."""
    wmap = workflow_map or DEFAULT_WORKFLOW_MAP
    state = _load_state()
    hashes: Dict[str, str] = state.setdefault("gui_hashes", {})
    layout_hashes: Dict[str, str] = state.setdefault("layout_hashes", {})
    updated: List[str] = []
    layout_acknowledged: List[str] = []
    skipped: List[str] = []

    for gui_name, api_path in wmap.items():
        gui_path = workflows_dir / gui_name
        if not gui_path.exists() or not api_path.exists():
            continue
        try:
            gui_data = json.loads(gui_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        sem_hash = semantic_gui_hash(gui_data)
        lay_hash = layout_gui_hash(gui_data)
        key = str(gui_path)

        # Acknowledge manual node relocations without rewriting the GUI file
        if layout_hashes.get(key) != lay_hash:
            layout_hashes[key] = lay_hash
            layout_acknowledged.append(gui_name)

        if _LAST_WRITTEN_HASH.get(key) == sem_hash or hashes.get(key) == sem_hash:
            skipped.append(gui_name)
            continue

        overrides = _extract_gui_overrides(gui_data)
        if not overrides:
            hashes[key] = sem_hash
            skipped.append(gui_name)
            continue

        try:
            api_data = json.loads(api_path.read_text(encoding="utf-8"))
            for _, ninfo in api_data.items():
                if not isinstance(ninfo, dict):
                    continue
                ctype = ninfo.get("class_type", "")
                if ctype in overrides and isinstance(ninfo.get("inputs"), dict):
                    for k, v in overrides[ctype].items():
                        ninfo["inputs"][k] = v
            tmp = api_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(api_data, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(api_path)
            hashes[key] = sem_hash
            updated.append(gui_name)
        except Exception:
            continue

    _save_state(state)
    return {"updated": updated, "layout_acknowledged": layout_acknowledged, "skipped": skipped}


def sync_webui_to_gui(
    workflow_mode: str,
    overrides: Dict[str, Any],
    workflows_dir: Path = COMFY_WORKFLOWS_DIR,
) -> Dict[str, Any]:
    """Surgically patch ONLY target node widgets_values in the mirrored GUI workflow.

    Never modifies pos, size, flags, groups, links, or extra.ds.
    """
    mode = str(workflow_mode or "standard").strip().lower()
    gui_name = _MODE_TO_GUI.get(mode)
    if not gui_name:
        return {"status": "skipped", "reason": f"No GUI mirror mapped for workflow_mode='{mode}'"}

    gui_path = workflows_dir / gui_name
    if not gui_path.exists():
        return {"status": "skipped", "reason": f"GUI workflow not found: {gui_path}"}

    gui_data = json.loads(gui_path.read_text(encoding="utf-8"))
    changed = False

    for n in gui_data.get("nodes", []):
        if not isinstance(n, dict):
            continue
        ntype = n.get("type", "")
        wv = n.get("widgets_values")
        if not isinstance(wv, list):
            continue
        mapping = None
        if ntype == "ZITCharacterProfileNode":
            mapping = _NODE20_WIDGET_MAP
        elif ntype == "ZITMatrixSequencerNode":
            mapping = _NODE5_WIDGET_MAP
        elif ntype == "ZITHyperLoRALoader":
            mapping = _NODE4_WIDGET_MAP
        if not mapping:
            continue
        for key, idx in mapping.items():
            if key in overrides and overrides[key] is not None and idx < len(wv):
                new_val = overrides[key]
                if new_val == "" and key in ("character_preset", "phase_mode", "sweep_mode"):
                    continue
                if wv[idx] != new_val:
                    wv[idx] = new_val
                    changed = True

    if not changed:
        return {"status": "unchanged", "gui_workflow": gui_name}

    tmp = gui_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(gui_data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(gui_path)

    sem_hash = semantic_gui_hash(gui_data)
    lay_hash = layout_gui_hash(gui_data)
    key = str(gui_path)
    _LAST_WRITTEN_HASH[key] = sem_hash
    state = _load_state()
    state.setdefault("gui_hashes", {})[key] = sem_hash
    state.setdefault("layout_hashes", {})[key] = lay_hash
    _save_state(state)
    return {"status": "patched", "gui_workflow": gui_name, "semantic_hash": sem_hash, "layout_hash": lay_hash}
