"""Unit & API tests for Phase 2 upgrades: Wilson ranking, contact-sheet export, and appearance policy."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CURATION_DIR = ROOT / "tools" / "curation"
for p in (str(ROOT), str(CURATION_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import appearance_policy  # noqa: E402
import calibration_eval  # noqa: E402
import dataset_450_webui as webui  # noqa: E402
from zit_prompt_caption_compiler_node import ZITPromptCaptionCompilerNode  # noqa: E402


def test_wilson_lower_bound_penalizes_small_sample_flukes() -> None:
    assert calibration_eval.wilson_lower_bound(0, 0) == 0.0
    proven = calibration_eval.wilson_lower_bound(18, 20)
    fluke = calibration_eval.wilson_lower_bound(1, 1)
    assert proven > fluke


def test_calibration_leaderboard_wilson_and_export_grid(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(webui, "COMFY_OUTPUT_ROOT", tmp_path)
    calib_dir = tmp_path / "calib"
    calib_dir.mkdir()

    # Fluke candidate: 1/1 PASS, BioSim 0.72
    fluke_png = calib_dir / "fluke_01.png"
    Image.new("RGB", (128, 128), (180, 90, 90)).save(fluke_png)
    (calib_dir / "fluke_01.meta.json").write_text(
        json.dumps({
            "filename": "fluke_01.png",
            "culling_status": "PASS (10/10)",
            "biometric_sim": 0.72,
            "dermal_pore_score": 120.0,
            "rg_color_ratio": 1.25,
            "active_lora_stack": [{"name": "fluke_lora.safetensors", "strength_model": 0.85}],
        }),
        encoding="utf-8",
    )

    # Proven candidate: 5/5 PASS, BioSim 0.72
    for i in range(5):
        p = calib_dir / f"proven_{i:02d}.png"
        Image.new("RGB", (128, 128), (90, 140, 200)).save(p)
        (calib_dir / f"proven_{i:02d}.meta.json").write_text(
            json.dumps({
                "filename": p.name,
                "culling_status": "PASS (10/10)",
                "biometric_sim": 0.72,
                "dermal_pore_score": 140.0,
                "rg_color_ratio": 1.20,
                "active_lora_stack": [{"name": "proven_lora.safetensors", "strength_model": 0.85}],
            }),
            encoding="utf-8",
        )

    client = TestClient(webui.app)
    lb_resp = client.get("/api/calibration/leaderboard", params={"workspace_dir": str(calib_dir)})
    assert lb_resp.status_code == 200
    rows = lb_resp.json()["rows"]
    assert len(rows) == 2
    assert rows[0]["label"].startswith("proven_lora")
    assert rows[0]["wilson_score"] > rows[1]["wilson_score"]
    assert rows[0]["hybrid_score"] > rows[1]["hybrid_score"]

    grid_resp = client.post("/api/calibration/export_grid", json={"workspace_dir": str(calib_dir), "thumb_size": 128})
    assert grid_resp.status_code == 200
    gbody = grid_resp.json()
    out_png = Path(gbody["path"])
    assert out_png.exists()
    with Image.open(out_png) as sheet:
        assert sheet.width > 0 and sheet.height > 0


def test_appearance_policy_and_compiler_integration() -> None:
    sample = "close-up shot, jet-black spiral hair, smoky eyeliner, gold necklace, reading glasses, manicured nails, daylight"
    filtered = appearance_policy.apply_appearance_policy(
        sample,
        {"hair": "omit", "makeup": "describe", "glasses": "omit", "jewelry": "describe", "nails": "omit"},
    )
    assert "hair" not in filtered.lower()
    assert "glasses" not in filtered.lower()
    assert "nails" not in filtered.lower()
    assert "smoky eyeliner" in filtered.lower()
    assert "gold necklace" in filtered.lower()

    compiler = ZITPromptCaptionCompilerNode()
    profile = {
        "trigger_word": "subject_a",
        "phase_mode": "Phase 1: Full Biometric Injection (Foundation)",
        "invariant_traits": {"facial_structure": "oval face", "eyes": "brown eyes"},
        "default_bare_cosmetics": {"eyelids": "bare eyelids", "lips": "natural lips", "nails": "buffed nails"},
        "variable_cosmetic_palettes": ["natural daytime look"],
        "variable_hair_arrangements": ["shoulder-length dark chestnut wavy hair"],
        "negative_prompt_anchor": "blurry",
        "invariant_strip_regex": [r"\bsubject_a\b"],
        "appearance_policy": {"hair": "omit", "nails": "omit", "makeup": "describe"},
    }
    slot = {
        "slot_id": 0,
        "slot_in_tier": 1,
        "round_number": 1,
        "tier": "T1",
        "is_bare_face": True,
        "framing": "close-up",
        "pose": "standing",
        "expression": "smiling",
        "wardrobe": "casual tee",
        "footwear": "",
        "scene": "park",
        "lighting": "daylight",
    }
    _pos, _neg, caption_txt, _fd, _pref, _tel = compiler.compile_prompts(profile, slot)
    assert "chestnut wavy hair" not in caption_txt.lower()
    assert "nails" not in caption_txt.lower()

    client = TestClient(webui.app)
    prev = client.post("/api/caption/preview_policy", json={"caption": sample, "policy": {"hair": "omit", "glasses": "omit"}})
    assert prev.status_code == 200
    assert "glasses" not in prev.json()["cleaned"].lower()
