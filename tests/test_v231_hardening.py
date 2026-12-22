"""Hardening & regression tests for v2.3.1 P0 fixes and security guards."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
CURATION_DIR = ROOT / "tools" / "curation"
for p in (str(ROOT), str(CURATION_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import dataset_450_webui as webui  # noqa: E402
import ollama_coherent_prompt_node as ocp  # noqa: E402
import zit_biometric_culling_gate_node as gate_mod  # noqa: E402
from zit_prompt_override_switch_node import ZITManualPromptBypassNode  # noqa: E402


def test_ollama_coherent_prompt_node_editorial_and_adult_modes(monkeypatch) -> None:
    calls = []
    purged = []

    def fake_call(model, user_msg, sys_prompt, keep_loaded=False):
        calls.append((model, keep_loaded, "anatomical" if "anatomical" in user_msg else "editorial"))
        return {
            "pose": "standing three-quarter turn",
            "wardrobe": "linen blazer",
            "scene": "sunlit studio",
            "eye_makeup": "natural",
            "hair": "loose waves",
            "lip": "satin rose",
            "nail": "natural",
        }

    monkeypatch.setattr(ocp, "_call_ollama", fake_call)
    monkeypatch.setattr(ocp, "_purge_vram", lambda m: purged.append(m))

    node = ocp.OllamaCoherentPromptNode()
    ed_out = node.run(
        master_seed=123,
        ollama_model="qwen3:8b",
        t2_uncensored_model="huihui_ai/qwen3-abliterated:8b-v2",
        keep_model_loaded=True,
        active_tier_tag="T3 - Wardrobe",
        round_num=1,
    )
    assert ed_out[0] == "standing three-quarter turn"
    assert calls[-1][2] == "editorial"
    assert len(purged) == 0

    ad_out = node.run(
        master_seed=456,
        ollama_model="qwen3:8b",
        t2_uncensored_model="huihui_ai/qwen3-abliterated:8b-v2",
        keep_model_loaded=True,
        active_tier_tag="T2 - Anatomy",
        round_num=2,
    )
    assert ad_out[0] == "standing three-quarter turn"
    assert calls[-1][2] == "anatomical"
    assert calls[-1][1] is False
    assert len(purged) == 1


def test_manual_prompt_bypass_node_and_workflow_05() -> None:
    node = ZITManualPromptBypassNode()
    auto_res = node.route_prompt(
        mode="⚡ Automated Generator (PromptWorkstation)",
        manual_positive_prompt="manual prompt",
        manual_filename_prefix="manual_pref",
        generator_prompt="auto prompt",
        generator_filename_prefix="auto_pref",
    )
    assert auto_res == ("auto prompt", "auto_pref")

    man_res = node.route_prompt(
        mode="✍️ Manual Prompt Override",
        manual_positive_prompt="manual prompt",
        manual_filename_prefix="manual_pref",
        generator_prompt="auto prompt",
        generator_filename_prefix="auto_pref",
    )
    assert man_res == ("manual prompt", "manual_pref")

    wf05 = json.loads((ROOT / "workflows" / "05_Dataset_Template_Blank.json").read_text(encoding="utf-8"))
    node_types = {n.get("type") for n in wf05.get("nodes", [])}
    assert "ZITManualPromptBypassNode" in node_types


def test_webui_localhost_csrf_and_trusted_host_guard() -> None:
    client = TestClient(webui.app)

    # Foreign Origin on POST -> 403
    csrf_resp = client.post(
        "/api/purge_rejected",
        headers={"Origin": "https://evil.example"},
    )
    assert csrf_resp.status_code == 403

    # Foreign Host header -> 400 from TrustedHostMiddleware
    host_resp = client.get("/api/hud", headers={"Host": "evil.example"})
    assert host_resp.status_code == 400

    # Localhost Origin on POST -> 200
    ok_resp = client.post(
        "/api/caption/preview_policy",
        json={"caption": "jet-black hair, daylight", "policy": {"hair": "omit"}},
        headers={"Origin": "http://127.0.0.1:8886"},
    )
    assert ok_resp.status_code == 200


def test_culling_gate_reports_not_checked_without_insightface(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(gate_mod, "HAS_INSIGHTFACE", False)
    monkeypatch.setattr(gate_mod, "get_comfy_output_dir", lambda: tmp_path)
    anchor_dir = tmp_path / "anchors"
    anchor_dir.mkdir()
    out_dir = tmp_path / "out"

    gate = gate_mod.ZITBiometricCullingGateNode()
    dummy_img = torch.rand((1, 128, 128, 3), dtype=torch.float32)
    _img, _status, _pore, _rg, telemetry_json, bio_sim = gate.evaluate_and_save(
        image=dummy_img,
        training_caption_txt="subject_a, daylight",
        slot_payload={"slot_id": 0, "slot_in_tier": 1, "round_number": 1, "tier": "T1", "seed": 42},
        enable_culling_gate=False,
        custom_output_dir=str(out_dir),
        golden_anchor_dir=str(anchor_dir),
    )
    meta = json.loads(telemetry_json)
    assert bio_sim == -1.0
    assert meta["biometric_status"] == "NOT_CHECKED"


def test_culling_gate_records_phase_mode_from_character_profile(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(gate_mod, "get_comfy_output_dir", lambda: tmp_path)
    gate = gate_mod.ZITBiometricCullingGateNode()
    dummy_img = torch.rand((1, 128, 128, 3), dtype=torch.float32)
    profile = {
        "name": "Amy",
        "trigger_word": "amy",
        "phase_mode": "Phase 2/3: Trigger + Reinforce (Locked LoRA Active)",
    }
    _img, _status, _pore, _rg, telemetry_json, _bio = gate.evaluate_and_save(
        image=dummy_img,
        training_caption_txt="amy, daylight",
        slot_payload={"slot_id": 0, "slot_in_tier": 1, "round_number": 1, "tier": "T1", "seed": 42},
        enable_culling_gate=False,
        custom_output_dir=str(tmp_path / "out"),
        character_profile=profile,
    )
    meta = json.loads(telemetry_json)
    assert meta["phase_mode"] == "Phase 2/3: Trigger + Reinforce (Locked LoRA Active)"
    assert meta["character_name"] == "Amy"
    assert meta["trigger_word"] == "amy"


def test_invariant_strip_preserves_pose_hourglass_silhouette() -> None:
    """The hourglass strip rule must not eat pose vocabulary like 'hourglass silhouette'."""
    import re

    amy = json.loads((ROOT / "data" / "characters" / "amy.json").read_text(encoding="utf-8"))
    text = "standing in a confident hourglass silhouette, lean athletic hourglass figure"
    cleaned = text
    for pat in amy["invariant_strip_regex"]:
        cleaned = re.sub(pat, "", cleaned, flags=re.IGNORECASE)
    assert "hourglass silhouette" in cleaned
    assert "hourglass figure" not in cleaned


def test_training_caption_has_no_double_comma_when_wardrobe_stripped() -> None:
    from zit_prompt_caption_compiler_node import ZITPromptCaptionCompilerNode

    profile = {
        "trigger_word": "amy",
        "phase_mode": "Phase 1: Full Biometric Injection (Foundation)",
        "invariant_traits": {},
        "default_bare_cosmetics": {},
        "variable_cosmetic_palettes": ["bare natural face"],
        "variable_hair_arrangements": ["loose curls"],
        "negative_prompt_anchor": "",
        "invariant_strip_regex": [],
    }
    payload = {
        "tier": "T1",
        "slot_id": 1,
        "slot_in_tier": 2,
        "round_number": 1,
        "seed": 1,
        "framing": "close-up",
        "pose": "head tilted",
        "expression": "soft smile",
        "wardrobe": "wool trousers",
        "footwear": "leather boots",
        "scene": "quiet studio",
        "lighting": "soft key light",
        "is_bare_face": True,
    }
    _pos, _neg, caption, _fd, _prefix, _telem = ZITPromptCaptionCompilerNode().compile_prompts(
        character_profile=profile, slot_payload=payload
    )
    assert ", ," not in caption
    assert ",," not in caption
    assert "wool trousers" not in caption
    assert "leather boots" not in caption
