"""Security regression tests for ComfyUI-Manager PR #3756 review items (ltdrdata)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
CURATION_DIR = REPO_ROOT / "tools" / "curation"
if str(CURATION_DIR) not in sys.path:
    sys.path.insert(0, str(CURATION_DIR))

import zit_path_safety  # noqa: E402
from calibration_eval import build_contact_sheet  # noqa: E402
import dataset_450_webui as studio  # noqa: E402


def test_confine_to_root_refuses_unc_drive_and_absolute_by_text_before_resolve(tmp_path, monkeypatch):
    """Item 6: UNC/share, drive, and absolute paths are rejected purely by text before Path.resolve()."""
    root = tmp_path / "output"
    root.mkdir()
    root_resolved = root.resolve()

    orig_resolve = Path.resolve

    def guarded_resolve(self, *args, **kwargs):
        s = str(self)
        if s.startswith("\\\\") or s.startswith("//") or "evil" in s or "Windows" in s or "etc" in s:
            raise AssertionError(f"Path.resolve() must NEVER be called on untrusted path: {s!r}")
        return orig_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", guarded_resolve)

    for bad in (
        r"\\evil-host\share\payload",
        "//evil-host/share/payload",
        r"C:\Windows\System32",
        "/etc/passwd",
        r"\Windows\System32",
        "../escape",
        "sub/../../escape",
    ):
        with pytest.raises(ValueError):
            zit_path_safety.confine_to_root(bad, root_resolved)
        with pytest.raises(ValueError):
            zit_path_safety.confine_to_root(bad, root_resolved, allow_root_prefix=True)

    # Valid relative and nested relative paths succeed inside root.
    ok = zit_path_safety.confine_to_root("ZIT_Phase2_Workspace/Calibration_Stage0", root_resolved)
    assert ok == root_resolved / "ZIT_Phase2_Workspace" / "Calibration_Stage0"


def test_studio_get_routes_block_cross_origin_and_confine_reference_image(tmp_path, monkeypatch):
    """Items 3 & 6: GET routes enforce Origin header and confine reference_folder_image to output root."""
    out_root = tmp_path / "comfy_output"
    out_root.mkdir()
    outside_dir = tmp_path / "outside_secret"
    outside_dir.mkdir()
    secret_img = outside_dir / "secret.png"
    Image.new("RGB", (8, 8), (255, 0, 0)).save(secret_img)

    monkeypatch.setattr(studio, "COMFY_OUTPUT_ROOT", out_root)
    monkeypatch.setattr(studio, "get_workspace_dir", lambda: out_root / "ZIT_450_Sweeps")

    client = TestClient(studio.app)

    # Cross-origin GET must be blocked with 403.
    r_csrf = client.get(
        "/api/reference_folder_image",
        params={"folder_path": r"\\evil-host\share", "fname": "x.png"},
        headers={"Origin": "https://evil.example"},
    )
    assert r_csrf.status_code == 403

    # Outside folder_path cannot read secret_img (confined to out_root -> 404).
    r_outside = client.get(
        "/api/reference_folder_image",
        params={"folder_path": str(outside_dir), "fname": "secret.png"},
    )
    assert r_outside.status_code == 404

    # Inside output root works normally.
    inside_dir = out_root / "refs"
    inside_dir.mkdir()
    good_img = inside_dir / "ok.png"
    Image.new("RGB", (8, 8), (0, 255, 0)).save(good_img)
    r_ok = client.get(
        "/api/reference_folder_image",
        params={"folder_path": "refs", "fname": "ok.png"},
    )
    assert r_ok.status_code == 200


def test_calibration_queue_rejects_outside_output_dir(tmp_path, monkeypatch):
    """Item 2: /api/calibration/queue rejects output_dir escaping COMFY_OUTPUT_ROOT."""
    out_root = tmp_path / "comfy_output"
    out_root.mkdir()
    outside_target = tmp_path / "should_not_exist"
    monkeypatch.setattr(studio, "COMFY_OUTPUT_ROOT", out_root)

    client = TestClient(studio.app)
    r = client.post(
        "/api/calibration/queue",
        json={
            "stage": "stage0",
            "identity_lora": "test.safetensors",
            "output_dir": str(outside_target),
        },
    )
    assert r.status_code == 400
    assert not outside_target.exists()


def test_sidecar_filenames_cannot_escape_workspace(tmp_path):
    """Item 4: _quarantine_render and build_contact_sheet reject traversal sidecar filenames."""
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "victim.png"
    Image.new("RGB", (16, 16), (10, 20, 30)).save(outside)

    # _quarantine_render reduces traversal filename to base name inside ws and never touches outside file.
    studio._quarantine_render(ws, "../victim.png")
    assert outside.exists()
    assert not (ws / "_rejected_mutations" / "victim.png").exists()

    # build_contact_sheet must ignore traversal filenames (no outside image rendered).
    with pytest.raises(ValueError, match="No calibration images"):
        build_contact_sheet(ws, [{"label": "evil", "files": ["../victim.png"]}])


def test_culling_gate_rejects_invalid_tier(tmp_path, monkeypatch):
    """Item 1: ZITBiometricCullingGateNode accepts only T1-T5 in slot_payload['tier']."""
    import numpy as np
    import torch
    import zit_biometric_culling_gate_node as gate_mod

    monkeypatch.setattr(gate_mod, "get_comfy_output_dir", lambda: tmp_path)
    node = gate_mod.ZITBiometricCullingGateNode()
    dummy_img = torch.zeros((1, 64, 64, 3), dtype=torch.float32)

    for bad_tier in ("../../escape", "T0", "T6", "T1/../../pwn", ""):
        if bad_tier == "":
            continue  # empty defaults to T1
        with pytest.raises(ValueError, match="Invalid tier"):
            node.evaluate_and_save(
                image=dummy_img,
                slot_payload={"slot_id": 0, "tier": bad_tier, "seed": 1},
                training_caption_txt="test",
                enable_culling_gate=False,
            )


def test_archived_studio_advance_tier_rejects_invalid_tier():
    """Item 5: archived curation_studio_webui advance_tier rejects non T1-T5 tiers."""
    archive_dir = REPO_ROOT / "tools" / "curation" / "archive"
    if str(archive_dir) not in sys.path:
        sys.path.insert(0, str(archive_dir))
    import curation_studio_webui as archived

    client = TestClient(archived.app)
    r = client.post("/api/advance_tier", json={"current_tier": "../../escape", "next_tier": "T2", "dry_run": True})
    assert r.status_code == 400


def test_starter_vault_path_confined_to_data_dir_and_refuses_escape_before_file_access(tmp_path, monkeypatch):
    """ComfyUI-Manager #3756 round 3: starter_vault_path rejects absolute/UNC/parent paths before file access."""
    import zit_prompt_override_switch_node as switch_mod

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    good_vault = data_dir / "prompt_starter_vault.json"
    good_vault.write_text('{"entries": ["safe brief"]}', encoding="utf-8")
    outside_secret = tmp_path / "outside_secret.json"
    outside_secret.write_text('{"entries": ["secret host data"]}', encoding="utf-8")

    monkeypatch.setattr(switch_mod, "DATA_DIR", data_dir)

    orig_is_file = Path.is_file

    def guarded_is_file(self):
        s = str(self)
        if "outside_secret" in s or "evil-host" in s or "etc" in s or "Windows" in s:
            raise AssertionError(f"Path.is_file() must NEVER be called on rejected path: {s!r}")
        return orig_is_file(self)

    monkeypatch.setattr(Path, "is_file", guarded_is_file)

    for bad in (
        str(outside_secret),
        str(good_vault),  # even an absolute path inside data_dir is refused by text
        r"\\evil-host\share\vault.json",
        "//evil-host/share/vault.json",
        r"C:\Windows\win.ini",
        "/etc/passwd",
        "~/secrets.json",
        "../outside_secret.json",
        "data/../outside_secret.json",
        "sub/../../outside_secret.json",
    ):
        assert switch_mod.ZITPromptOverrideSwitchNode._resolve_starter_vault_path(bad) is None

    # Valid relative paths inside data/ resolve cleanly.
    assert switch_mod.ZITPromptOverrideSwitchNode._resolve_starter_vault_path("prompt_starter_vault.json") == good_vault.resolve()
    assert switch_mod.ZITPromptOverrideSwitchNode._resolve_starter_vault_path("data/prompt_starter_vault.json") == good_vault.resolve()
