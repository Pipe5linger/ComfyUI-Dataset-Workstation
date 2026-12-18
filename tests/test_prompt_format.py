"""Unit tests for the opt-in Natural Prose (Qwen) prompt format toggle."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zit_prompt_caption_compiler_node import ZITPromptCaptionCompilerNode


def _sample_inputs():
    profile = {
        "trigger_word": "amy_face",
        "phase_mode": "Phase 2/3: Trigger + Reinforce (Locked LoRA Active)",
        "invariant_traits": {
            "t1_upper_frame": "curvy hourglass build",
            "clothed_silhouette": "toned curvy hourglass figure, narrow waist",
            "body_measurements": "curvy hourglass figure, full natural D-cup breasts",
        },
        "default_bare_cosmetics": {
            "eyelids": "bare natural eyelids",
            "lips": "bare rose satin lips",
            "face_finish": "raw dry satin-matte skin finish",
        },
        "negative_prompt_anchor": "plastic skin, airbrushed",
        "invariant_strip_regex": [r"\bamy_face\b"],
    }
    payload = {
        "tier": "T3",
        "slot_id": 2,
        "slot_in_tier": 3,
        "round_number": 1,
        "seed": 1234,
        "framing": "three-quarter",
        "pose": "seated on a wooden chair with one leg crossed",
        "expression": "a relaxed subtle half-smile",
        "hair_override": "mid-back jet-black 3B spiral curls",
        "cosmetics_override": "minimalist natural daytime look",
        "wardrobe": "fitted black ribbed top and dark trousers",
        "footwear": "leather loafers",
        "scene": "a quiet Parisian sidewalk cafe",
        "lighting": "warm late-afternoon overcast daylight",
        "optics": "50mm lens, shallow depth of field",
        "is_bare_face": False,
    }
    return profile, payload


def test_input_types_exposes_prompt_format_toggle():
    opts = ZITPromptCaptionCompilerNode.INPUT_TYPES()["optional"]
    assert "prompt_format" in opts
    choices, cfg = opts["prompt_format"]
    assert "Comma List (Legacy)" in choices
    assert "Natural Prose (Qwen)" in choices
    assert cfg["default"] == "Comma List (Legacy)"


def test_natural_prose_produces_sentences_and_strips_8k_buzzword():
    compiler = ZITPromptCaptionCompilerNode()
    profile, payload = _sample_inputs()
    pos, _neg, _cap, _fd, _pref, tel = compiler.compile_prompts(
        profile,
        payload,
        output_subfolder="test_out",
        custom_prompt_suffix="8k raw photograph, natural dermal texture, authentic pores",
        prompt_format="Natural Prose (Qwen)",
    )
    assert pos.startswith("A candid three-quarter photograph of amy_face")
    assert "8k" not in pos.lower()
    assert "natural dermal texture" in pos.lower()
    assert "In a quiet Parisian sidewalk cafe under warm late-afternoon overcast daylight." in pos
    assert pos.endswith(".")
    assert "Format: Natural Prose (Qwen)" in tel


def test_legacy_comma_list_remains_unchanged_default():
    compiler = ZITPromptCaptionCompilerNode()
    profile, payload = _sample_inputs()
    pos_default, *_ = compiler.compile_prompts(profile, payload, output_subfolder="test_out")
    pos_legacy, *_ = compiler.compile_prompts(
        profile, payload, output_subfolder="test_out", prompt_format="Comma List (Legacy)"
    )
    assert pos_default == pos_legacy
    assert pos_default.startswith("photograph of amy_face,")
    assert "8k raw photograph" in pos_default
