"""
Node    : ZITPromptCaptionCompilerNode
Package : ComfyUI-Vespera-ZIT (v2.0 Core)
Purpose : Single source of truth for dual-channel compilation:
          1. Positive Prompt (Full Biometrics + Scene for Diffusion KSampler)
          2. Training Caption (Strictly Dissociated .txt for ai-toolkit training)
          Guarantees zero cosmetic or lighting burn-in by enforcing bare-face rules on T1/T2
          and writing variable cosmetics/lighting directly into the training caption for T3/T4.
"""

import re
from pathlib import Path
from typing import Dict, Any, Tuple

try:
    import folder_paths
except ModuleNotFoundError:
    folder_paths = None

try:
    from .tools.curation.appearance_policy import apply_appearance_policy
except Exception:
    try:
        from tools.curation.appearance_policy import apply_appearance_policy
    except Exception:
        apply_appearance_policy = None

class ZITPromptCaptionCompilerNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "character_profile": ("CHARACTER_PROFILE",),
                "slot_payload": ("MATRIX_SLOT_PAYLOAD",),
                "output_subfolder": ("STRING", {"default": "", "multiline": False}),
            },
            "optional": {
                "custom_prompt_suffix": ("STRING", {"default": "8k raw photograph, natural dermal texture, authentic pores", "multiline": False}),
                "custom_negative_suffix": ("STRING", {"default": "", "multiline": False}),
                "prompt_format": (["Comma List (Legacy)", "Natural Prose (Qwen)"], {"default": "Comma List (Legacy)"}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = (
        "positive_prompt",
        "negative_prompt",
        "training_caption_txt",
        "face_detailer_prompt",
        "filename_prefix",
        "compiler_telemetry"
    )
    FUNCTION = "compile_prompts"
    CATEGORY = "Dataset Workstation/Core"

    def _sanitize_macro_wardrobe(self, wardrobe: str, footwear: str, tier: str, framing: str) -> Tuple[str, str]:
        """Sanitize wardrobe & footwear:
        1. Normalize mangled hosiery-replacement phrases (e.g. 'matte black patterned bare legs' -> 'bare legs').
        2. Drop mutually exclusive bottom-garment collisions (e.g. 'midi skirt' + 'wool trousers').
        3. Strip footwear on medium/three-quarter/waist-up crops and both footwear & lower-body on macro/close-up crops.
        """
        f_low = (framing or "").lower()
        is_macro = tier == "T1" or any(k in f_low for k in ("macro", "close-up", "closeup", "headshot"))
        is_three_q = tier == "T3" or any(
            k in f_low for k in ("three-quarter", "three-quarters", "waist-up", "cowboy", "medium", "mid-shot", "mid shot", "half-body", "bust-up")
        )

        footwear_re = re.compile(
            r"\b(stockings?|tights|pantyhose|nylon|fishnet|hosiery|thigh-?highs?|garter|"
            r"socks?|heels?|stilettos?|pumps|mules?|oxfords?|monk\s*straps?|wedges?|moccasins?|slippers?|"
            r"boots?|booties|sneakers?|runners?|trainers?|sandals?|loafers?|flats|clogs?|espadrilles?|"
            r"brogues?|derbies?|slides?|flip-?flops?|shoes?|footwear|barefoot)\b",
            re.IGNORECASE,
        )
        lower_re = re.compile(
            r"\b(mini-?skirts?|midi-?skirts?|maxi-?skirts?|skirts?|trousers?|pants|jeans|"
            r"leggings|shorts|culottes?|capris?|chinos?|joggers?|slacks|bare\s+legs)\b",
            re.IGNORECASE,
        )
        mangled_bare_legs_re = re.compile(
            r"^(?:(?:matte|opaque|sheer|patterned|ribbed|lacy|floral|dark|black|tinted|"
            r"mesh|fishnet|seamed|nylon|silk|satin|velvet|burgundy|charcoal|navy|espresso|"
            r"ultra-?fine|\d+-?denier)\s+)+bare\s+legs$",
            re.IGNORECASE,
        )
        dress_or_skirt_re = re.compile(
            r"\b(?:midi-?dress|mini-?dress|maxi-?dress|slip\s+dress|bodycon\s+dress|evening\s+gown|"
            r"gown|dress(?!\s+(?:shirt|jacket|coat|shoes?|boots?|pants|trousers))|"
            r"mini-?skirts?|midi-?skirts?|maxi-?skirts?|pencil\s+skirts?|pleated\s+skirts?|skirts?)\b",
            re.IGNORECASE,
        )
        trousers_or_pants_re = re.compile(
            r"\b(?:trousers?|pants|jeans|leggings|shorts|culottes?|capris?|chinos?|joggers?|slacks)\b",
            re.IGNORECASE,
        )

        raw_clauses = [c.strip() for c in (wardrobe or "").split(",") if c.strip()]
        normalized = []
        seen_bottom_kind = None  # "dress_skirt" or "trousers"

        for clause in raw_clauses:
            # 1. Fix mangled hosiery->bare legs replacements (e.g. "matte black patterned bare legs" -> "bare legs")
            if mangled_bare_legs_re.match(clause):
                clause = "bare legs"

            # 2. Enforce bottom-garment mutual exclusion (avoid skirt+trousers or dress+trousers collisions)
            has_dress_skirt = bool(dress_or_skirt_re.search(clause))
            has_trousers = bool(trousers_or_pants_re.search(clause))
            if has_dress_skirt and not has_trousers:
                if seen_bottom_kind == "trousers":
                    continue
                seen_bottom_kind = "dress_skirt"
            elif has_trousers and not has_dress_skirt:
                if seen_bottom_kind == "dress_skirt":
                    continue
                seen_bottom_kind = "trousers"

            normalized.append(clause)

        # 3. Framing-aware stripping
        if is_macro:
            kept = [c for c in normalized if not footwear_re.search(c) and not lower_re.search(c)]
            return ", ".join(kept), ""
        if is_three_q:
            kept = [c for c in normalized if not footwear_re.search(c)]
            return ", ".join(kept), ""

        # Also clean mangled bare-legs in footwear slot if present
        fw_clean = (footwear or "").strip()
        if fw_clean and mangled_bare_legs_re.match(fw_clean):
            fw_clean = "bare legs"
        return ", ".join(normalized), fw_clean

    def _strip_invariants(self, text: str, strip_patterns: list) -> str:
        """Strips invariant biometric traits from text using regex to prevent training caption leakage."""
        cleaned = text
        for pat in strip_patterns:
            try:
                cleaned = re.sub(pat, "", cleaned, flags=re.IGNORECASE)
            except Exception:
                pass
        # Clean extra commas and spaces
        cleaned = re.sub(r',\s*,+', ',', cleaned)
        cleaned = re.sub(r'^\s*,\s*', '', cleaned)
        cleaned = re.sub(r'\s*,\s*$', '', cleaned)
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        return cleaned

    def _sanitize_sensory_suffix(self, suffix: str) -> str:
        """Replace empty resolution buzzwords like '8k raw photograph' with sensory detail phrasing."""
        text = (suffix or "").strip()
        if not text:
            return ""
        text = re.sub(r"\b(?:4k|8k|16k|uhd)\s*(?:raw\s*)?(?:photograph|photo|image|render)?\b", "", text, flags=re.IGNORECASE)
        text = re.sub(r",\s*,+", ",", text)
        text = re.sub(r"^\s*,\s*|\s*,\s*$", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text or "sharp focus on unretouched skin details and natural texture"

    def _format_natural_prose(
        self,
        subject_lead: str,
        framing_clean: str,
        pose: str,
        expression: str,
        hair_chunk: str,
        cosmetic_prompt_chunk: str,
        wardrobe_clean: str,
        footwear_clean: str,
        scene_part: str,
        lighting_part: str,
        optics: str,
        suffix: str,
    ) -> str:
        """Compile prompt chunks into crisp Qwen-friendly natural-language sentences."""
        def _clean(s: str) -> str:
            return re.sub(r"\s+", " ", (s or "").strip().strip(".,;")).strip()

        sentences = []

        # Sentence 1: Subject + framing + pose + expression (front-loaded)
        lead_parts = []
        subj = _clean(subject_lead)
        frm = _clean(framing_clean)
        ps = _clean(pose)
        expr = _clean(expression)
        if frm and subj:
            lead_parts.append(f"A candid {frm} photograph of {subj}")
        elif subj:
            lead_parts.append(f"A candid photograph of {subj}")
        if ps:
            lead_parts.append(ps)
        if expr:
            lead_parts.append(f"with {expr}")
        if lead_parts:
            sentences.append(", ".join(lead_parts) + ".")

        # Sentence 2: Hair, cosmetics, wardrobe & footwear
        styling = []
        if _clean(hair_chunk):
            styling.append(f"Hair is {_clean(hair_chunk)}")
        if _clean(cosmetic_prompt_chunk):
            styling.append(_clean(cosmetic_prompt_chunk).capitalize())
        wf_parts = [p for p in (_clean(wardrobe_clean), _clean(footwear_clean)) if p]
        if wf_parts:
            styling.append("Wearing " + ", ".join(wf_parts))
        if styling:
            sentences.append(". ".join(styling) + ".")

        # Sentence 3: Scene & lighting
        env_parts = [p for p in (_clean(scene_part), _clean(lighting_part)) if p]
        if env_parts:
            env_sentence = " ".join(env_parts)
            sentences.append(env_sentence[0].upper() + env_sentence[1:] + ".")

        # Sentence 4: Optics & sensory realism descriptors (no empty '8k' buzzwords)
        sens_parts = [p for p in (_clean(optics), _clean(self._sanitize_sensory_suffix(suffix))) if p]
        if sens_parts:
            sens_sentence = ", ".join(sens_parts)
            sentences.append(sens_sentence[0].upper() + sens_sentence[1:] + ".")

        return " ".join(sentences).strip()

    def compile_prompts(
        self,
        character_profile: dict,
        slot_payload: dict,
        output_subfolder: str = "",
        custom_prompt_suffix: str = "8k raw photograph, natural dermal texture, authentic pores",
        custom_negative_suffix: str = "",
        prompt_format: str = "Comma List (Legacy)",
    ):
        trigger = character_profile.get("trigger_word", "vespera")
        phase_mode = character_profile.get("phase_mode", "Phase 1: Full Biometric Injection (Foundation)")
        is_bare = slot_payload.get("is_bare_face", False)
        tier = slot_payload.get("tier", "T1")
        slot_id = slot_payload.get("slot_id", 0)
        seed = slot_payload.get("seed", 0)

        # Clean pass-through when Node 2 is in "🎲 Prompt Generator" sweep mode:
        # Emit zero vault/cosplay positive prose so Node 4 (ZIT Prompt Generator)
        # owns the positive prompt completely, while still supplying a clean negative
        # prompt, face-detailer prompt, and PromptGen filename prefix.
        if slot_payload.get("prompt_generator_mode", False):
            neg_anchor = (character_profile.get("negative_prompt_anchor", "") or "").strip()
            negative_prompt = ", ".join(
                p for p in (neg_anchor, (custom_negative_suffix or "").strip()) if p
            )
            face_detailer_prompt = (
                f"hyper-detailed photograph of {trigger}, warm light hazel-green almond eyes with golden-amber inner rings, "
                f"dark limbal rings, natural upper lashline, full softly arched natural dark espresso eyebrows, "
                f"warm naturally full cheekbones, slender straight nose with a gently rounded tip, tiny faint 1mm beauty mark beside the upper-left lip corner, "
                f"pristine eye focus, natural dermal pores"
            )
            raw_sub = (output_subfolder or "").strip()
            sub = ""
            if raw_sub:
                cand = Path(raw_sub)
                if cand.is_absolute():
                    base_out = Path(folder_paths.get_output_directory()).resolve() if (folder_paths and folder_paths.get_output_directory()) else None
                    if base_out:
                        try:
                            rel = cand.resolve().relative_to(base_out)
                            sub = "" if str(rel) == "." else rel.as_posix()
                        except ValueError:
                            sub = cand.name
                    else:
                        sub = cand.name
                else:
                    sub = raw_sub.strip("/\\").replace("\\", "/")
            round_num = slot_payload.get("round_number", 1)
            name_tag = f"PromptGen_R{round_num:02d}"
            filename_prefix = f"{sub}/{name_tag}" if sub else name_tag
            telemetry = (
                f"🎲 COMPILED PROMPT GENERATOR PASS-THROUGH ({name_tag}) | Trigger: '{trigger}' | "
                f"Zero Vault Bleed | Negative Length: {len(negative_prompt)} chars"
            )
            return (
                "",
                negative_prompt,
                "",
                face_detailer_prompt,
                filename_prefix,
                telemetry,
            )
        wardrobe_clean, footwear_clean = self._sanitize_macro_wardrobe(
            slot_payload.get("wardrobe", ""),
            slot_payload.get("footwear", ""),
            tier,
            slot_payload.get("framing", ""),
        )
        framing_clean = slot_payload.get("framing", "")
        if tier == "T4" and "head-to-toe" not in framing_clean.lower():
            framing_clean = f"{framing_clean}, full-length head-to-toe framing with feet planted on ground".strip(", ")

        # 1. Resolve Cosmetics & Hair Styling
        if is_bare:
            bare_cos = character_profile.get("default_bare_cosmetics", {})
            cosmetic_prompt_chunk = f"{bare_cos.get('eyelids', 'bare natural eyelids')}, {bare_cos.get('lips', 'bare uncolored natural satin lips')}, {bare_cos.get('face_finish', 'natural matte skin finish')}"
            cosmetic_caption_chunk = "bare natural face, zero makeup, uncolored lips"
            face_cosmetic_chunk = cosmetic_prompt_chunk
            hair_chunk = "mid-back-length airy jet-black 3B springy spiral ringlets with sparse subtle deep violet-indigo strands framing face"
        else:
            cos_override = (slot_payload.get("cosmetics_override") or "").strip()
            face_cos_override = (slot_payload.get("face_cosmetics_override") or "").strip()
            if cos_override:
                cosmetic_prompt_chunk = cos_override
                cosmetic_caption_chunk = cos_override
                face_cosmetic_chunk = face_cos_override or cos_override
            else:
                palettes = character_profile.get("variable_cosmetic_palettes", [])
                cos_idx = (seed + slot_id) % max(1, len(palettes))
                cosmetic_prompt_chunk = palettes[cos_idx] if palettes else "bare natural eyelids with satin lip"
                cosmetic_caption_chunk = cosmetic_prompt_chunk
                face_cosmetic_chunk = cosmetic_prompt_chunk

            hair_arr = character_profile.get("variable_hair_arrangements", [])
            h_idx = (seed + slot_id) % max(1, len(hair_arr))
            hair_chunk = hair_arr[h_idx] if hair_arr else "textured updo with spiral tendrils"

        # 2. Build Positive Diffusion Prompt (For KSampler)
        # Phase 1: Inject invariant biometric description to form identity without LoRA
        # Phase 2/3: Pure trigger + light reinforcement
        inv = character_profile.get("invariant_traits", {})
        if "Phase 1" in phase_mode:
            if tier == "T1":
                # Tier 1 (Macro Face & Headshots): Facial biometrics ONLY.
                # Never inject navel, gluteal contours, or bust into a close-up macro face framing!
                bio_parts = [
                    inv.get("facial_structure", ""),
                    inv.get("eyes", ""),
                    inv.get("lips", ""),
                    inv.get("beauty_mark", ""),
                    inv.get("hair_base", ""),
                    inv.get("skin", "")
                ]
                bio_core = ", ".join([p for p in bio_parts if p])
            elif tier in ["T3", "T4", "T5"]:
                # Tier 3 (Wardrobe Agnosticism), Tier 4 (3D Spatial Movement) & Tier 5 (Candid Lifestyle):
                # Clothed structural silhouette. Never demand exposed "defined vertical navel" or bare bust tokens
                # that force the latent diffusion model to unbutton or tear open garments.
                clothed_silhouette = (inv.get("clothed_silhouette") or "").strip()
                bio_parts = [
                    inv.get("facial_structure", ""),
                    inv.get("eyes", ""),
                    inv.get("lips", ""),
                    inv.get("beauty_mark", ""),
                    clothed_silhouette,
                    inv.get("hair_base", ""),
                    inv.get("skin", "")
                ]
                bio_core = ", ".join([p for p in bio_parts if p])
            else:
                # Tier 2 (Anatomy & Form Study) & Tier 5 (Candid Lifestyle):
                # Full uninhibited anatomical precision.
                bio_core = character_profile.get("full_biometric_str", "")

            scene_clean = re.sub(r"^\s*situated\s+", "", (slot_payload.get("scene", "") or "").strip(), flags=re.IGNORECASE)
            scene_part = f"in {scene_clean}" if scene_clean else ""
            lighting_clean = (slot_payload.get("lighting", "") or "").strip()
            lighting_part = f"under {lighting_clean}" if lighting_clean else ""

            pos_parts = [
                f"{bio_core}",
                f"{framing_clean} framing",
                f"{slot_payload.get('pose', '')}",
                f"with {slot_payload.get('expression', '')}",
                hair_chunk,
                cosmetic_prompt_chunk,
                wardrobe_clean,
                footwear_clean,
                scene_part,
                lighting_part,
                slot_payload.get("optics", ""),
                custom_prompt_suffix
            ]
        else:
            # Phase 2 or Phase 3: LoRA is active, rely on trigger word + optional T2-T5 body silhouette reinforcement
            scene_clean = re.sub(r"^\s*situated\s+", "", (slot_payload.get("scene", "") or "").strip(), flags=re.IGNORECASE)
            scene_part = f"in {scene_clean}" if scene_clean else ""
            lighting_clean = (slot_payload.get("lighting", "") or "").strip()
            lighting_part = f"under {lighting_clean}" if lighting_clean else ""

            body_reinforce = ""
            if "Strict Benchmark" not in phase_mode:
                if tier == "T1":
                    body_reinforce = (inv.get("t1_upper_frame") or "").strip()
                elif tier in ("T3", "T4", "T5"):
                    body_reinforce = (inv.get("clothed_silhouette") or "").strip()
                elif tier == "T2":
                    body_reinforce = (inv.get("body_measurements") or "").strip()

            pos_parts = [
                f"photograph of {trigger}",
                body_reinforce,
                f"{framing_clean} shot",
                f"{slot_payload.get('pose', '')}",
                f"with {slot_payload.get('expression', '')}",
                hair_chunk,
                cosmetic_prompt_chunk,
                wardrobe_clean,
                footwear_clean,
                scene_part,
                lighting_part,
                slot_payload.get("optics", ""),
                custom_prompt_suffix
            ]

        use_prose = (prompt_format or "").strip() == "Natural Prose (Qwen)"
        if use_prose:
            if "Phase 1" in phase_mode:
                subject_lead = bio_core
            else:
                subject_lead = ", ".join([p for p in (trigger, body_reinforce) if p and p.strip()])
            positive_prompt = self._format_natural_prose(
                subject_lead=subject_lead,
                framing_clean=framing_clean,
                pose=slot_payload.get("pose", ""),
                expression=slot_payload.get("expression", ""),
                hair_chunk=hair_chunk,
                cosmetic_prompt_chunk=cosmetic_prompt_chunk,
                wardrobe_clean=wardrobe_clean,
                footwear_clean=footwear_clean,
                scene_part=scene_part,
                lighting_part=lighting_part,
                optics=slot_payload.get("optics", ""),
                suffix=custom_prompt_suffix,
            )
        else:
            positive_prompt = ", ".join([p.strip() for p in pos_parts if p and p.strip()])

        # 3. Build Negative Prompt
        neg_anchor = character_profile.get("negative_prompt_anchor", "")
        if not is_bare and (slot_payload.get("cosmetics_override") or "").strip():
            neg_anchor = re.sub(
                r"\b(?:dark\s+plum\s+lipstick|dark\s+lipstick|heavy\s+smoky\s+eyeliner|overly_made_up_makeup)\b",
                "",
                neg_anchor,
                flags=re.IGNORECASE,
            )
            neg_anchor = re.sub(r",\s*,+", ",", neg_anchor)
            neg_anchor = re.sub(r"^\s*,\s*|\s*,\s*$", "", neg_anchor)
            neg_anchor = re.sub(r"\s+", " ", neg_anchor).strip()
        # In Tier 3 & Tier 4 (clothed dataset curation tiers), enforce anti-malfunction guards unless skipped (Cosplay Studio)
        if tier in ["T3", "T4"] and not slot_payload.get("skip_wardrobe_guard", False):
            wardrobe_guard = (
                "wardrobe malfunction, exposed breasts, topless, falling clothes, slipping straps, unbuttoned shirt showing breasts, exposed nipples, nude, naked, "
                "horse face, long face, narrow elongated jaw, gaunt hollow cheeks, long chin, pointed chin, severe angular jaw, stretched face, "
                "blush, rouge, pink cheeks, red cheeks, clown makeup, painted blush, rosy cheeks, "
                "blown out whites, clipped highlights, overexposed stone, oily skin, greasy sheen, shiny forehead, sweat"
            )
            negative_prompt = f"{neg_anchor}, {wardrobe_guard}, {custom_negative_suffix}".strip(", ")
        else:
            negative_prompt = f"{neg_anchor}, {custom_negative_suffix}".strip(", ")

        # 4. Build Training Caption (.txt for ai-toolkit)
        # CRITICAL DISSOCIATION: Start strictly with trigger_word, followed by VARIABLE features only.
        # Strips all invariant bone structure, eye color, and body measurements so the UNet isolates identity.
        caption_parts = [
            f"{slot_payload.get('framing', '')} shot".strip(),
            slot_payload.get("pose", ""),
            slot_payload.get("expression", ""),
            hair_chunk,
            cosmetic_caption_chunk,
            wardrobe_clean,
            footwear_clean,
            slot_payload.get("scene", ""),
            slot_payload.get("lighting", ""),
        ]
        raw_variable_caption = ", ".join(p.strip() for p in caption_parts if p and p.strip())
        
        # Scrub invariant patterns
        scrubbed_variables = self._strip_invariants(raw_variable_caption, character_profile.get("invariant_strip_regex", []))
        if apply_appearance_policy is not None and isinstance(character_profile.get("appearance_policy"), dict):
            scrubbed_variables = apply_appearance_policy(scrubbed_variables, character_profile["appearance_policy"])
        training_caption_txt = f"{trigger}, {scrubbed_variables}".strip(", ")

        # 5. Dedicated Face Detailer Dynamic Micro-Prompt
        face_detailer_prompt = (
            f"hyper-detailed photograph of {trigger}, warm light hazel-green almond eyes with golden-amber inner rings, "
            f"dark limbal rings, natural upper lashline, full softly arched natural dark espresso eyebrows, "
            f"warm naturally full cheekbones, slender straight nose with a gently rounded tip, tiny faint 1mm beauty mark beside the upper-left lip corner, "
            f"{face_cosmetic_chunk}, pristine eye focus, natural dermal pores"
        )

        # 6. Standardized Filename Prefix (supports relative subfolder or absolute path inside ComfyUI output)
        raw_sub = (output_subfolder or "").strip()
        sub = ""
        if raw_sub:
            cand = Path(raw_sub)
            if cand.is_absolute():
                base_out = Path(folder_paths.get_output_directory()).resolve() if (folder_paths and folder_paths.get_output_directory()) else None
                if base_out:
                    try:
                        rel = cand.resolve().relative_to(base_out)
                        sub = "" if str(rel) == "." else rel.as_posix()
                    except ValueError:
                        sub = cand.name
                else:
                    sub = cand.name
            else:
                sub = raw_sub.strip("/\\").replace("\\", "/")
        slot_in_tier = slot_payload.get("slot_in_tier", slot_id + 1)
        round_num = slot_payload.get("round_number", 1)
        if slot_payload.get("universe"):
            pose_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", str(slot_payload.get("pose_name", f"Cosplay_{slot_in_tier:02d}"))).strip("_")
            name_tag = f"{pose_slug}_R{round_num:02d}"
        else:
            name_tag = f"{tier}_S{slot_in_tier:02d}_R{round_num:02d}"
        filename_prefix = f"{sub}/{name_tag}" if sub else name_tag

        telemetry = (
            f"📝 COMPILED {name_tag} (Global #{slot_id:02d}) | Trigger: '{trigger}' | Format: {prompt_format} | "
            f"Positive Length: {len(positive_prompt)} chars | Caption Length: {len(training_caption_txt)} chars"
        )

        return (
            positive_prompt,
            negative_prompt,
            training_caption_txt,
            face_detailer_prompt,
            filename_prefix,
            telemetry
        )

