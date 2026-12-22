"""Unit & API tests for Phase 1 clean-room upgrades."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
CURATION_DIR = ROOT / "tools" / "curation"
for p in (str(ROOT), str(CURATION_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import caption_coverage  # noqa: E402
import dataset_450_webui as webui  # noqa: E402
import image_quality  # noqa: E402
import memory_release  # noqa: E402
import undo_manager  # noqa: E402


# ---------------------------------------------------------------------------
# 1. image_quality tests
# ---------------------------------------------------------------------------

def test_image_quality_bokeh_portrait_not_penalized() -> None:
    """A sharp subject in the center surrounded by smooth bokeh should score high p90 sharpness."""
    img = Image.new("RGB", (512, 512), (40, 45, 50))
    draw = ImageDraw.Draw(img)
    # Crisp checkerboard pattern in center 128x128 (bokeh subject)
    for y in range(192, 320, 4):
        for x in range(192, 320, 4):
            c = 235 if ((x + y) // 4) % 2 == 0 else 20
            draw.rectangle((x, y, x + 3, y + 3), fill=(c, c, c))
    res = image_quality.compute_image_quality(img)
    assert res["tiled_sharpness_p90"] > 200.0
    assert "soft_focus" not in res["flags"]
    assert "flat_frame" not in res["flags"]


def test_image_quality_flat_frame_and_noise() -> None:
    flat = Image.new("RGB", (256, 256), (120, 120, 120))
    flat_res = image_quality.compute_image_quality(flat)
    assert "flat_frame" in flat_res["flags"]
    assert flat_res["uniformity_std"] == 0.0

    rng = np.random.default_rng(42)
    noisy_arr = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    noisy = Image.fromarray(noisy_arr, mode="RGB")
    noisy_res = image_quality.compute_image_quality(noisy)
    assert noisy_res["noise_rms"] > 14.0
    assert "high_noise" in noisy_res["flags"]


# ---------------------------------------------------------------------------
# 2. caption_coverage tests
# ---------------------------------------------------------------------------

def test_caption_coverage_axes_and_hosiery_budget() -> None:
    items = [
        {"filename": f"img_{i:02d}.png", "caption": "frontal portrait, daylight, outdoor park, casual t-shirt, smiling"}
        for i in range(8)
    ]
    items.append({"filename": "img_08.png", "caption": "three-quarter view, daylight, indoor room, dress, stockings"})
    items.append({"filename": "img_09.png", "caption": "frontal view, indoor lighting, bedroom, lingerie, fishnets"})
    items.append({"filename": "img_10.png", "caption": ""})

    report = caption_coverage.analyze_captions(items)
    assert report["total"] == 11
    assert report["captioned"] == 10
    assert report["uncaptioned"] == 1

    pb = report["phase2_budget"]
    assert pb["hosiery_count"] == 2
    assert pb["hosiery_pct"] == 20.0
    assert pb["hosiery_over_budget"] is True
    assert pb["hosiery_filenames"] == ["img_08.png", "img_09.png"]

    view_axis = next(a for a in report["axes"] if a["id"] == "view")
    assert "profile" in view_axis["missing_core"]
    frontal_bucket = next(b for b in view_axis["buckets"] if b["id"] == "frontal")
    assert frontal_bucket["count"] == 9
    assert "img_00.png" in frontal_bucket["filenames"]


# ---------------------------------------------------------------------------
# 3. undo_manager + /api/undo + send2trash purge tests
# ---------------------------------------------------------------------------

def _setup_temp_webui(tmp_path: Path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "crops").mkdir()
    cfg_path = tmp_path / "config.json"
    db_path = tmp_path / "manifest.db"
    monkeypatch.setattr(webui, "CONFIG_PATH", cfg_path)
    monkeypatch.setattr(webui, "DB_PATH", db_path)
    monkeypatch.setattr(webui, "DEFAULT_WORKSPACE_DIR", str(ws))
    monkeypatch.setattr(webui, "COMFY_OUTPUT_ROOT", tmp_path)
    webui.save_config({"workspace_dir": str(ws), "comfy_url": "http://127.0.0.1:8188"})
    webui.init_db()
    undo_manager.reset_undo()
    webui.invalidate_cache()
    return ws


def _write_render(ws: Path, fname: str, slot_id: int, tier: str = "T1", caption: str = "frontal, daylight, outdoor, casual, smiling") -> None:
    Image.new("RGB", (64, 64), (100, 140, 180)).save(ws / fname)
    stem = Path(fname).stem
    (ws / f"{stem}.meta.json").write_text(
        json.dumps({
            "filename": fname,
            "crop_filename": f"crop_{fname}",
            "slot_id": slot_id,
            "slot_in_tier": slot_id + 1,
            "round_number": 1,
            "tier": tier,
            "seed": 123,
            "training_caption": caption,
        }),
        encoding="utf-8",
    )


def test_undo_autofill_conflict_aware_and_purge_send2trash(tmp_path: Path, monkeypatch) -> None:
    ws = _setup_temp_webui(tmp_path, monkeypatch)
    _write_render(ws, "T1_S01_R01.png", slot_id=0)
    _write_render(ws, "T1_S02_R01.png", slot_id=1)

    client = TestClient(webui.app)
    assert client.post("/api/rate_render", json={"filename": "T1_S01_R01.png", "rpg_tier": "A"}).status_code == 200
    assert client.post("/api/rate_render", json={"filename": "T1_S02_R01.png", "rpg_tier": "A"}).status_code == 200

    fill_resp = client.post("/api/auto_fill_slots", json={"workspace_dir": str(ws)})
    assert fill_resp.status_code == 200
    assert fill_resp.json()["filled_count"] == 2

    peek = client.get("/api/undo", params={"workspace_dir": str(ws)}).json()["undo"]
    assert peek is not None
    assert peek["count"] == 2

    # Manually unlock T1_S02_R01.png so it becomes a conflict on undo
    assert client.post("/api/lock_render", json={"filename": "T1_S02_R01.png"}).status_code == 200

    undo_resp = client.post("/api/undo", json={"workspace_dir": str(ws)})
    assert undo_resp.status_code == 200
    udata = undo_resp.json()
    assert udata["restored"] == 1
    assert udata["skipped_conflicts"] == ["T1_S02_R01.png"]

    # Coverage endpoint works over active pool
    cov_resp = client.get("/api/coverage", params={"workspace_dir": str(ws)})
    assert cov_resp.status_code == 200
    assert cov_resp.json()["captioned"] == 2

    # Purge uses send2trash when available and clears undo
    trashed = []
    monkeypatch.setattr(webui, "send2trash", lambda p: (trashed.append(p), Path(p).unlink()))
    assert client.post("/api/rate_render", json={"filename": "T1_S01_R01.png", "rpg_tier": "F"}).status_code == 200
    purge_resp = client.post("/api/purge_rejected", json={"workspace_dir": str(ws)})
    assert purge_resp.status_code == 200
    assert purge_resp.json()["trash_mode"] == "recycle_bin"
    assert len(trashed) >= 1
    assert client.get("/api/undo", params={"workspace_dir": str(ws)}).json()["undo"] is None


# ---------------------------------------------------------------------------
# 4. memory_release + /api/system/free_memory tests
# ---------------------------------------------------------------------------

def test_free_memory_refuses_when_comfy_busy_and_succeeds_when_idle(tmp_path: Path, monkeypatch) -> None:
    _setup_temp_webui(tmp_path, monkeypatch)
    client = TestClient(webui.app)

    monkeypatch.setattr(memory_release, "check_comfy_queue_busy", lambda url: True)
    busy_resp = client.post("/api/system/free_memory")
    assert busy_resp.status_code == 409

    monkeypatch.setattr(memory_release, "check_comfy_queue_busy", lambda url: False)
    readings = iter([
        {"ram_used_gb": 18.0, "ram_total_gb": 32.0, "vram_used_gb": 9.5, "vram_total_gb": 12.0},
        {"ram_used_gb": 16.0, "ram_total_gb": 32.0, "vram_used_gb": 2.0, "vram_total_gb": 12.0},
    ])
    monkeypatch.setattr(memory_release, "probe_system_memory", lambda: next(readings))
    monkeypatch.setattr(memory_release, "unload_ollama_models", lambda url="": ["qwen2.5vl:7b"])

    class _FakeResp:
        status_code = 200

    monkeypatch.setattr(memory_release.httpx, "post", lambda *a, **kw: _FakeResp())
    monkeypatch.setattr(memory_release.time, "sleep", lambda _s: None)

    ok_resp = client.post("/api/system/free_memory")
    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert body["comfyui"] == "freed"
    assert body["ollama_unloaded"] == ["qwen2.5vl:7b"]
    assert body["vram_freed_gb"] == 7.5
    assert body["ram_freed_gb"] == 2.0
