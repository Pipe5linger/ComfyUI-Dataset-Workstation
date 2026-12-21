"""
scripts/run_qwen_caption_folder.py
==================================
Parameterized, resume-capable **Qwen2.5-VL** batch captioner (via Ollama) for a
user-specified dataset staging directory.

This is the *newer* captioning engine that runs alongside the GPU-bound JoyCaption
Beta One LLaVA pass. It reuses the exact sanitization, formatting, and audit routines
from ``run_joycaption_folder.py`` so both engines emit identical clean `.txt` pairs.

Engines:
  * ``qwen``        -> this script (Qwen2.5-VL via Ollama; shares the 12GB VRAM budget
                       and unloads with ``keep_alive=0``).
  * ``joycaption``  -> ``run_joycaption_folder.py`` (JoyCaption Beta One, 4-bit NF4 LLaVA).
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import urllib.request
from pathlib import Path

# Reuse the exact sanitization / formatting / audit logic from the JoyCaption runner so
# both caption engines produce identical cleaning behavior.
from run_joycaption_folder import (
    DEFAULT_VESPERA_JSON,
    DEFAULT_TARGET_WORDS,
    audit_captions,
    format_final_caption,
    load_strip_regexes,
    sanitize_raw_caption,
)

if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen2.5vl:3b"
PREFERRED_MODELS = ("qwen2.5-vl-7b-instruct-q4_k_m", "qwen2.5vl:7b", DEFAULT_MODEL)


def build_qwen_prompt(trigger_name: str, target_words: int = DEFAULT_TARGET_WORDS) -> str:
    """Build a JoyCaption-equivalent captioning directive for Qwen2.5-VL."""
    name = trigger_name.strip(" ,") or "vespera"
    return (
        f"Write a descriptive caption for this image in a formal tone within {target_words} words. "
        f"If there is a person/character in the image you must refer to them as {name}. "
        "Do NOT include information about people/characters that cannot be changed "
        "(like ethnicity, gender, etc), but do still include changeable attributes (like hair style). "
        "Include information about lighting. "
        "Include information about camera angle. "
        "Avoid meta-descriptive phrases such as 'this image shows' or 'a photograph of'."
    )


def _encode_image(image_path: Path) -> str:
    with open(image_path, "rb") as fh:
        return base64.b64encode(fh.read()).decode("utf-8")


def _ollama_caption(model: str, image_path: Path, prompt: str, ollama_url: str,
                    timeout: float = 180.0) -> str:
    """Send one image + captioning prompt to Ollama and return the raw caption text."""
    payload = {
        "model": model,
        "prompt": prompt,
        "images": [_encode_image(image_path)],
        "stream": False,
        "keep_alive": 0,
        "options": {"temperature": 0.2, "num_predict": 300},
    }
    req = urllib.request.Request(
        f"{ollama_url}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data.get("response", "")).strip()


def _pick_model(requested: str, ollama_url: str) -> str:
    """Confirm the requested model exists; fall back through preferred list if not."""
    if requested and requested != "auto":
        return requested
    try:
        req = urllib.request.Request(f"{ollama_url}/api/tags")
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            tags = json.loads(resp.read().decode("utf-8"))
        installed = [m.get("name", "") for m in tags.get("models", [])]
        for cand in PREFERRED_MODELS:
            if any(cand in name or name.split(":")[0] == cand.split(":")[0] for name in installed):
                return cand
        for name in installed:
            if "vl" in name or "llava" in name:
                return name
    except Exception:
        pass
    return DEFAULT_MODEL


def run(target_dir: Path, trigger_prefix: str, overwrite: bool, model: str,
        ollama_url: str, vespera_json: Path, target_words: int,
        preserve_identity: bool = False) -> tuple[int, int]:
    if not target_dir.exists() or not target_dir.is_dir():
        print(f"[-] Target directory not found: {target_dir}", flush=True)
        return 0, 0

    all_images = sorted(target_dir.glob("*.png"))
    if overwrite:
        pending_images = all_images
    else:
        pending_images = [img for img in all_images if not img.with_suffix(".txt").exists()]

    trigger_name = trigger_prefix.strip(" ,") or "vespera"
    model = _pick_model(model, ollama_url)
    strip_patterns = load_strip_regexes(vespera_json)
    user_prompt = build_qwen_prompt(trigger_name, target_words)

    print("=" * 70, flush=True)
    print("  Qwen2.5-VL Batch Captioner (Ollama)", flush=True)
    print("=" * 70, flush=True)
    print(f"Target Directory : {target_dir}", flush=True)
    print(f"Ollama URL       : {ollama_url}", flush=True)
    print(f"Model            : {model}", flush=True)
    print(f"Trigger          : {trigger_name}", flush=True)
    print(f"Overwrite        : {overwrite}", flush=True)
    print(f"Total PNGs       : {len(all_images)}", flush=True)
    print(f"Pending Captions : {len(pending_images)}", flush=True)
    print("=" * 70, flush=True)

    if not pending_images:
        print("[+] All images already have captions. Running audit only...", flush=True)
        audit_captions(target_dir, strip_patterns, trigger_name=trigger_name)
        return 0, 0

    success_count = 0
    error_count = 0
    t_start = time.time()

    for idx, img_path in enumerate(pending_images, 1):
        t0 = time.time()
        txt_path = img_path.with_suffix(".txt")
        try:
            raw_caption = _ollama_caption(model, img_path, user_prompt, ollama_url)
            if not raw_caption:
                raise RuntimeError("empty caption returned by model")
            refined = sanitize_raw_caption(raw_caption, strip_patterns, trigger_name=trigger_name,
                                           preserve_identity=preserve_identity)
            final_text = format_final_caption(refined, trigger_prefix)
            txt_path.write_text(final_text, encoding="utf-8")
            success_count += 1
            dt = time.time() - t0
            print(
                f"[{idx}/{len(pending_images)}] ({idx / len(pending_images) * 100:.1f}%) "
                f"Captioned {img_path.name} ({len(final_text.split())}w, {dt:.2f}s)",
                flush=True,
            )
        except Exception as exc:
            error_count += 1
            print(f"[!] Error processing {img_path.name}: {exc}", flush=True)

    elapsed_min = (time.time() - t_start) / 60.0
    print(f"[+] Completed Qwen2.5-VL run in {elapsed_min:.2f}m: {success_count} ok, {error_count} errors.", flush=True)
    audit_captions(target_dir, strip_patterns, trigger_name=trigger_name)
    return success_count, error_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Qwen2.5-VL (Ollama) captioning over a dataset folder.")
    parser.add_argument("--target-dir", required=True, help="Directory containing staged PNG files.")
    parser.add_argument("--trigger", default="vespera, ", help="Trigger prefix prepended to captions.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing .txt captions.")
    parser.add_argument("--model", default="auto", help="Ollama VLM name (default: auto-detect qwen2.5-vl).")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help="Ollama base URL.")
    parser.add_argument("--vespera-json", default=str(DEFAULT_VESPERA_JSON), help="Character strip regex JSON.")
    parser.add_argument("--target-words", type=int, default=DEFAULT_TARGET_WORDS, help="Target word budget (default: 110).")
    parser.add_argument("--preserve-identity", action="store_true",
                        help="Keep hair/skin/eye/body descriptors in captions (vespera_phase3_250 style).")
    args = parser.parse_args()

    run(
        target_dir=Path(args.target_dir).resolve(),
        trigger_prefix=args.trigger,
        overwrite=args.overwrite,
        model=args.model,
        ollama_url=args.ollama_url.rstrip("/"),
        vespera_json=Path(args.vespera_json),
        target_words=args.target_words,
        preserve_identity=args.preserve_identity,
    )


if __name__ == "__main__":
    main()

