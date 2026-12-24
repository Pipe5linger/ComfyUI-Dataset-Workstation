"""
Node    : ZITCharacterProfileNode
Package : ComfyUI-Vespera-ZIT (v2.0 Core)
Purpose : Enforces mathematical separation of Invariant Identity from Forbidden Drift.
          Emits structured CHARACTER_PROFILE containing invariant biometrics, default bare states,
          and regex patterns for downstream dual-output compilation.
"""

import os
import json
from pathlib import Path
from typing import Dict, Any

CHARACTER_DATA_DIR = Path(__file__).resolve().parent / "data" / "characters"

class ZITCharacterProfileNode:
    PHASE_MODES = [
        "Phase 1: Full Biometric Injection (Foundation)",
        "Phase 2/3: Trigger + Reinforce (Locked LoRA Active)",
        "Strict Benchmark: Trigger Only"
    ]

    @classmethod
    def INPUT_TYPES(cls):
        presets = ["Vespera"]
        if CHARACTER_DATA_DIR.exists():
            custom = [f.stem for f in CHARACTER_DATA_DIR.glob("*.json") if f.stem.lower() != "vespera"]
            presets.extend(custom)
        presets.append("Custom Override")

        return {
            "required": {
                "character_preset": (presets, {"default": "Vespera"}),
                "phase_mode": (cls.PHASE_MODES, {"default": "Phase 1: Full Biometric Injection (Foundation)"}),
            },
            "optional": {
                "custom_json_path": ("STRING", {"default": "", "multiline": False}),
                "custom_biometric_override": ("STRING", {"default": "", "multiline": True}),
            }
        }

    RETURN_TYPES = ("CHARACTER_PROFILE", "STRING", "STRING")
    RETURN_NAMES = ("character_profile", "trigger_word", "profile_summary")
    FUNCTION = "build_profile"
    CATEGORY = "Dataset Workstation/Core"

    @classmethod
    def IS_CHANGED(
        cls,
        character_preset: str = "Vespera",
        phase_mode: str = "",
        custom_json_path: str = "",
        custom_biometric_override: str = "",
    ):
        mtime = 0.0
        if custom_json_path and os.path.exists(custom_json_path):
            mtime = os.path.getmtime(custom_json_path)
        else:
            evolved_file = CHARACTER_DATA_DIR / f"{character_preset.lower()}_evolved.json"
            preset_file = CHARACTER_DATA_DIR / f"{character_preset.lower()}.json"
            target_file = evolved_file if evolved_file.exists() else preset_file
            if target_file.exists():
                mtime = os.path.getmtime(target_file)
        return f"{character_preset}|{phase_mode}|{custom_json_path}|{mtime}|{custom_biometric_override}"

    def build_profile(
        self,
        character_preset: str,
        phase_mode: str,
        custom_json_path: str = "",
        custom_biometric_override: str = ""
    ):
        profile_data = {}
        # 1. Resolve JSON source
        if custom_json_path and os.path.exists(custom_json_path):
            with open(custom_json_path, "r", encoding="utf-8") as f:
                profile_data = json.load(f)
        else:
            evolved_file = CHARACTER_DATA_DIR / f"{character_preset.lower()}_evolved.json"
            preset_file = CHARACTER_DATA_DIR / f"{character_preset.lower()}.json"
            target_file = evolved_file if evolved_file.exists() else preset_file
            if target_file.exists():
                with open(target_file, "r", encoding="utf-8") as f:
                    profile_data = json.load(f)
            else:
                # Built-in fallback for Vespera if file missing
                profile_data = {
                    "character_name": "Vespera",
                    "trigger_word": "vespera",
                    "demographics": {"age": "late 30s", "height": "5'5\"", "heritage": "French-Levantine and Southern European Mediterranean"},
                    "invariant_traits": {
                        "facial_structure": "balanced soft oval-heart face with warm naturally full cheekbones, soft feminine jawline, and a slender straight nose with a gently rounded tip",
                        "eyes": "warm light hazel-green almond-shaped eyes with golden-amber inner rings, dark limbal rings, natural upper lashline, and full softly arched natural dark espresso eyebrows with visible individual hairs",
                        "lips": "naturally full, balanced dusty rose-nude satin lips with a soft cupid's bow",
                        "beauty_mark": "tiny faint 1mm beauty mark beside the upper-left lip corner",
                        "skin": "fair-to-light warm Mediterranean olive complexion with a natural dry satin-matte finish, visible epidermal micro-pores, subtle natural skin texture, zero bronzer, zero oily glare, zero plastic smoothing",
                        "hair_base": "mid-back-length airy jet-black 3B springy spiral ringlets cascading naturally with sparse, subtle deep violet-indigo strands woven lightly through the mid-lengths, parted naturally off-center with soft loose curls framing the temples and no bangs",
                        "body_measurements": "curvy voluptuous hourglass figure, narrow waist with natural vertical navel, wide generous hips, thick plush thighs, full rounded glutes, and full natural teardrop D-cup breasts"
                    },
                    "default_bare_cosmetics": {
                        "eyelids": "bare natural eyelids, untreated dark lashes, zero eyeliner, zero eyeshadow",
                        "lips": "bare uncolored dusty rose-nude satin lips, no lipstick",
                        "nails": "clean minimalist buffed sheer natural nails",
                        "face_finish": "raw un-retouched dry satin-matte skin finish, zero foundation, zero bronzer, zero blush, zero highlighter"
                    },
                    "variable_cosmetic_palettes": [
                        "chic minimalist Parisian daytime styling, soft diffused taupe eyeshadow wash, subtle tightlined upper lashline, neutral rose-nude satin lip",
                        "sultry smoky kohl evening look, diffused charcoal and dark espresso eyeshadow wing, defined black mascara, deep berry-rose satin lip",
                        "after-dark boudoir aesthetic, soft-smudged smoky kohl liner, glossy tinted berry lip, dewy skin highlights"
                    ],
                    "variable_hair_arrangements": [
                        "mid-back-length airy jet-black 3B springy spiral ringlets with sparse subtle deep violet-indigo strands cascading down shoulders and back",
                        "high-piled textured updo with loose spiral corkscrew tendrils framing sculpted cheekbones and neck",
                        "sweeping deep side-parted voluminous curls tumbling over one shoulder"
                    ],
                    "negative_prompt_anchor": "blond hair, blue eyes, pale porcelain skin, freckles, round face, chubby cheeks, double chin, overfilled lips, duck lips, plastic skin, airbrushed, cartoon, 3d render, anime, deformed, blurry, extra limbs, bad hands, mutated fingers, orange skin, bronzer, spray tan, sunburn, jaundiced yellow skin",
                    "invariant_strip_regex": [
                        "\\bvespera\\b", "\\bhazel[- ]green eyes\\b", "\\bwarm naturally full cheekbones\\b",
                        "\\bslender straight nose\\b", "\\bcupid'?s bow\\b", "\\bbeauty mark\\b",
                        "\\b3B springy spiral ringlets\\b", "\\bdeep violet-indigo strands\\b",
                        "\\bfair-to-light warm Mediterranean olive\\b", "\\bhourglass\\b"
                    ]
                }

        # Apply custom biometric override if specified
        if custom_biometric_override and custom_biometric_override.strip():
            profile_data.setdefault("invariant_traits", {})["custom_override"] = custom_biometric_override.strip()

        # Assemble full biometric baseline block
        demo = profile_data.get('demographics', {})
        inv = profile_data.get("invariant_traits", {})
        build_str = f"with a {demo.get('build', 'voluptuous athletic hourglass figure')}"
        full_bio_parts = [
            f"{profile_data.get('character_name', 'Subject')}, alluring woman of {demo.get('heritage', 'Mediterranean')} heritage {build_str}",
            inv.get("body_measurements", ""),
            inv.get("facial_structure", ""),
            inv.get("eyes", ""),
            inv.get("lips", ""),
            inv.get("beauty_mark", ""),
            inv.get("hair_base", ""),
            inv.get("skin", "")
        ]
        full_biometric_str = ", ".join([p for p in full_bio_parts if p])

        # Enforce phase mode
        profile_packet = {
            "name": profile_data.get("character_name", "Vespera"),
            "trigger_word": profile_data.get("trigger_word", "vespera"),
            "phase_mode": phase_mode,
            "full_biometric_str": full_biometric_str,
            "invariant_traits": inv,
            "default_bare_cosmetics": profile_data.get("default_bare_cosmetics", {}),
            "variable_cosmetic_palettes": profile_data.get("variable_cosmetic_palettes", []),
            "variable_hair_arrangements": profile_data.get("variable_hair_arrangements", []),
            "negative_prompt_anchor": profile_data.get("negative_prompt_anchor", ""),
            "invariant_strip_regex": profile_data.get("invariant_strip_regex", [])
        }

        trigger = profile_packet["trigger_word"]
        summary = (
            f"👑 CHARACTER: {profile_packet['name']} (trigger: '{trigger}')\n"
            f"⚙️ PHASE MODE: {phase_mode}\n"
            f"🧬 INVARIANT TRAITS: {len(inv)} locked features, {len(profile_packet['invariant_strip_regex'])} regex strip rules"
        )

        return (profile_packet, trigger, summary)
