"""
Unit & Integration Tests for Optional Adult Content Pack (`zit_content_packs`).
Verifies SFW-by-default core behavior and drop-in Adult Pack activation without
breaking ComfyUI node schemas or saved workflows.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import zit_content_packs as cp  # noqa: E402
import zit_data  # noqa: E402
from zit_matrix_sequencer_node import ZITMatrixSequencerNode  # noqa: E402
from zit_nodes import ZITDynamicWardrobeEngine, ZITMasterPromptWorkstation  # noqa: E402

EXPLICIT_PAT = re.compile(
    r"\b((?<!rose-)nude|naked|bondage|spreader|nipple|cupless|fetish|slutty|thong|erotic|crotch|genital|sexually|boudoir|lingerie|bralette|panties|topless)\b",
    re.IGNORECASE,
)


def test_sfw_default_mode(monkeypatch):
    monkeypatch.setenv("ZIT_ENABLE_ADULT_PACK", "0")
    cp.reload_pack_cache()
    zit_data.refresh_adult_content()

    assert cp.is_adult_pack_enabled() is False
    assert zit_data.POSES_POOL_NSFW == []
    assert zit_data.EXPRESSIONS_POOL_NSFW == []
    assert zit_data.PHYSICS_POOL_NSFW == []
    assert zit_data.LORA_TIER5_EXPLICIT == []
    assert "nudity" not in zit_data.WARDROBE_DATA
    assert "lingerie" not in zit_data.WARDROBE_DATA

    defaults = ZITMasterPromptWorkstation.INPUT_TYPES()["required"]
    assert defaults["rating_mode"][1]["default"] == "🍷 SFW Editorial & Haute Couture"
    assert "Glamorous" in defaults["wardrobe_level"][1]["default"]

    # Selecting an NSFW tier while disabled must fall back cleanly with zero KeyError
    wardrobe_node = ZITDynamicWardrobeEngine()
    clothing, _, tier = wardrobe_node.generate_wardrobe(
        wardrobe_level="🔞 Full Nudity (Anatomical Precision, Bare Realskin)",
        fabric_physics_detail="Natural Ambient Lighting & Raytracing",
        include_accessories_footwear=True,
        seed=42,
    )
    assert clothing
    assert tier == "GLAMOROUS"

    ws = ZITMasterPromptWorkstation()
    ws_out = ws.synthesize_master_prompt(
        rating_mode="🔥 NSFW Explicit & Boudoir",
        cohesion_equalizer="🧠 Smart Context Equalizer (Matched Venue, Attire & Poses)",
        character_anchor="👑 Vespera (Photographic Baseline)",
        hair_state_mode="🎲 Dynamic Stochastic Hair (Bedhead, Wet, Tousled, Styled)",
        wardrobe_level="🔞 Full Nudity (Anatomical Precision, Bare Realskin)",
        pose_action_mode="🎲 Dynamic Random Pose",
        material_skin_physics="🎲 Dynamic / Matched Physics",
        scene_environment="🎲 Dynamic Cinematics Matrix",
        director_camera_rig="Roger Deakins (Arri LF 32mm Tungsten)",
        prompt_engine_format="🎬 Natural Cinematic Prose (Flux / ZIT)",
        chaos_entropy=50,
        seed=7,
        inline_custom_subject="",
        auto_save_caption=False,
        caption_subfolder="dataset_captions",
        image_subfolder="dataset_images",
        upscale_subfolder="dataset_upscaled",
        mask_subfolder="dataset_masks",
    )
    assert ws_out[2]
    assert not EXPLICIT_PAT.search(ws_out[2])

    # Sequencer slots T1..T5 remain clean SFW when adult pack is off
    seq = ZITMatrixSequencerNode()
    eng = seq.GENERATION_ENGINES[0]
    for slot in (0, 15, 25, 40, 50):
        payload, _, _, _ = seq.sequence_slot(
            master_seed=0,
            sweep_mode="🎲 Single Slot Direct Index",
            generation_engine=eng,
            direct_slot_index=slot,
        )
        combined = f"{payload.get('pose', '')} {payload.get('wardrobe', '')} {payload.get('scene', '')}"
        assert not EXPLICIT_PAT.search(combined), f"Explicit token leaked in SFW slot {slot}: {combined}"

    # Public SFW cosplay vault (345 scenes) has zero explicit tokens & bondage mode falls back to SFW
    cos_raw = (ROOT / "data" / "cosplay_themes_vault.json").read_text(encoding="utf-8")
    cos_data = json.loads(cos_raw)
    assert sum(len(v) for v in cos_data.values() if isinstance(v, list)) == 345
    assert not EXPLICIT_PAT.search(cos_raw)

    seq._VAULT_CACHE.clear()
    cos_payload, _, _, _ = seq.sequence_slot(
        master_seed=0,
        sweep_mode="🎭 Cosplay: Velvet Bondage, Fishnets & Ill Repose",
        generation_engine=eng,
        cosplay_spice_level="Implied-Nude Fine Art",
    )
    cos_combined = f"{cos_payload.get('pose', '')} {cos_payload.get('wardrobe', '')} {cos_payload.get('scene', '')}"
    assert not EXPLICIT_PAT.search(cos_combined), f"Explicit token leaked in SFW cosplay fallback: {cos_combined}"


def test_adult_pack_enabled_mode(monkeypatch):
    if not (ROOT / "data" / "packs" / "adult").exists():
        pytest.skip("Optional adult pack not installed")
    monkeypatch.setenv("ZIT_ENABLE_ADULT_PACK", "1")
    cp.reload_pack_cache()
    zit_data.refresh_adult_content()

    assert cp.is_adult_pack_enabled() is True
    assert len(zit_data.POSES_POOL_NSFW) > 0
    assert len(zit_data.EXPRESSIONS_POOL_NSFW) > 0
    assert len(zit_data.PHYSICS_POOL_NSFW) > 0
    assert "nudity" in zit_data.WARDROBE_DATA
    assert "lingerie" in zit_data.WARDROBE_DATA
    assert len(zit_data.LORA_TIER5_EXPLICIT) > 0

    seq = ZITMatrixSequencerNode()
    payload, tier, _, _ = seq.sequence_slot(
        master_seed=0,
        sweep_mode="🎲 Single Slot Direct Index",
        generation_engine=seq.GENERATION_ENGINES[0],
        direct_slot_index=15,
    )
    assert tier == "T2"
    assert "nude" in payload["wardrobe"].lower() or "bare" in payload["wardrobe"].lower()

    adult_cos = cp.load_adult_pack_json("cosplay_themes_adult.json", {})
    assert sum(len(v) for v in adult_cos.values() if isinstance(v, list)) == 540
    bondage_cos = cp.load_adult_pack_json("bondage_lingerie_vault.json", {})
    assert len(bondage_cos.get("lingerie_fishnet_bondage", [])) == 180


def test_cosplay_cosmetics_vault_and_compiler_wiring():
    import json
    from zit_matrix_sequencer_node import ZITMatrixSequencerNode
    from zit_prompt_caption_compiler_node import ZITPromptCaptionCompilerNode

    cos_vault = json.loads((ROOT / "data" / "cosplay_cosmetics_vault.json").read_text(encoding="utf-8"))
    for key in ("eye_makeup", "lipsticks", "nail_polish"):
        assert len(cos_vault.get(key, [])) >= 50

    seq = ZITMatrixSequencerNode()
    compiler = ZITPromptCaptionCompilerNode()
    profile = {
        "trigger_word": "vespera",
        "phase_mode": "Strict Benchmark: Trigger Only",
        "invariant_traits": {},
        "variable_cosmetic_palettes": ["minimalist natural Parisian look"],
        "variable_hair_arrangements": ["voluminous 3B spiral curls"],
        "negative_prompt_anchor": "blond hair, dark lipstick, dark plum lipstick, heavy smoky eyeliner, overly_made_up_makeup",
        "invariant_strip_regex": [],
    }

    for mode in (
        "🎭 Cosplay: Velvet Bondage, Fishnets & Ill Repose",
        "🎭 Cosplay: Star Wars (OT Canon & Legends)",
    ):
        payload, _, _, telemetry = seq.sequence_slot(
            master_seed=7,
            sweep_mode=mode,
            generation_engine=seq.GENERATION_ENGINES[0],
        )
        assert payload["eye_makeup"]
        assert payload["lipstick"]
        assert payload["nail_polish"]
        assert payload["cosmetics_override"]
        assert payload["face_cosmetics_override"]
        assert "Cosmetics: eye+lip+nail" in telemetry

        pos, neg, cap, fd, _pref, _tel = compiler.compile_prompts(profile, payload)
        assert payload["eye_makeup"] in pos
        assert payload["lipstick"] in pos
        assert payload["nail_polish"] in pos
        assert payload["nail_polish"] in cap
        assert payload["eye_makeup"] in fd
        assert payload["lipstick"] in fd
        assert payload["nail_polish"] not in fd
        assert "dark lipstick" not in neg.lower()
        assert "heavy smoky eyeliner" not in neg.lower()
        assert "overly_made_up_makeup" not in neg.lower()
        assert "blond hair" in neg.lower()
