"""
Node    : ZITPromptOverrideSwitchNode
Package : ComfyUI-Vespera-ZIT (v2.0 Core)
Purpose : Clean Auto-vs-Custom prompt switch for LoRA stress-testing.
          Allows seamless switching between auto-generated custom node prompts
          (ZITMatrixSequencer + ZITPromptCaptionCompiler), a manual custom
          prompt override, and the external ZIT Prompt Generator app
          (sibling ZIT_prompt_generator project) without rewiring the canvas.
"""

from __future__ import annotations

import importlib.util
import json
import os
import random
import re
import time
import urllib.request
from pathlib import Path

try:
    from .zit_content_packs import REPO_ROOT, get_env_flag
except ImportError:
    from zit_content_packs import REPO_ROOT, get_env_flag

try:
    from .zit_paths import get_comfy_root, get_ollama_url
except ImportError:
    from zit_paths import get_comfy_root, get_ollama_url

try:
    from .zit_path_safety import confine_to_root, is_external_or_absolute_text, is_within
except ImportError:
    from zit_path_safety import confine_to_root, is_external_or_absolute_text, is_within


DATA_DIR = Path(__file__).resolve().parent / "data"
REPO_NAME = "ComfyUI-ZIT-Dataset-Workstation"

GENERATOR_SOURCE_LABEL = "🎲 ZIT Prompt Generator (Ollama Studio)"
WARDROBE_LEVELS = [
    "🍷 SFW Studio",
    "🔥 NSFW Studio",
]
GENERATOR_MODES = WARDROBE_LEVELS  # backward-compatible alias
STARTER_VAULT_MODES = [
    "📚 Vault Sequential (Auto-Advance)",
    "🎲 Vault Random",
    "📌 Vault Fixed Index",
    "✍️ Manual custom_prompt Only",
]
DEFAULT_STARTER_VAULT_PATH = "data/prompt_starter_vault.json"
DEFAULT_STARTER_VAULT_MODE = STARTER_VAULT_MODES[0]
DEFAULT_GENERATOR_URL = "http://127.0.0.1:9669"
DEFAULT_GENERATOR_BRIEF = (
    "adult woman in a cyberpunk 2099 android noir cosplay scene, "
    "neon-lit Parisian penthouse, cinematic editorial photograph"
)
DEFAULT_GENERATOR_MODEL = "huihui_ai/qwen3-abliterated:14b"
DEFAULT_GENERATOR_TIMEOUT = 300


class ZITPromptOverrideSwitchNode:
    PROMPT_SOURCES = [
        "✨ Smart Override (Custom if Typed, else Auto)",
        "🤖 Force Auto-Generated (ZIT Matrix)",
        "✍️ Force Custom Prompt",
        GENERATOR_SOURCE_LABEL,
    ]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt_source": (
                    cls.PROMPT_SOURCES,
                    {"default": "✨ Smart Override (Custom if Typed, else Auto)"},
                ),
                "custom_prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "placeholder": "Type or paste your own custom prompt here... When ZIT Prompt Generator is selected, this text becomes the short starting brief for Ollama.",
                    },
                ),
                "auto_prepend_trigger": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "auto_prompt": ("STRING", {"forceInput": True}),
                "trigger_word": ("STRING", {"default": "vespera", "multiline": False}),
                "extra_trigger_tags": ("STRING", {"forceInput": True}),
                "auto_append_extra_triggers": ("BOOLEAN", {"default": True}),
                "generator_url": (
                    "STRING",
                    {
                        "default": DEFAULT_GENERATOR_URL,
                        "multiline": False,
                        "tooltip": "ZIT Prompt Generator HTTP server (default http://127.0.0.1:9669). Falls back to direct app-module invocation if offline.",
                    },
                ),
                "wardrobe_level": (
                    WARDROBE_LEVELS,
                    {
                        "default": WARDROBE_LEVELS[0],
                        "tooltip": "Wardrobe level sent to the ZIT Prompt Generator: SFW Studio (clothed/editorial) or NSFW Studio (explicit/boudoir).",
                    },
                ),
                "generator_brief": (
                    "STRING",
                    {
                        "default": DEFAULT_GENERATOR_BRIEF,
                        "multiline": True,
                        "placeholder": "Fallback starting brief for the ZIT Prompt Generator when custom_prompt is empty...",
                        "tooltip": "Fallback starting brief for the ZIT Prompt Generator when custom_prompt is empty.",
                    },
                ),
                "generator_model": (
                    "STRING",
                    {"default": DEFAULT_GENERATOR_MODEL, "multiline": False},
                ),
                "generator_timeout": (
                    "INT",
                    {"default": DEFAULT_GENERATOR_TIMEOUT, "min": 10, "max": 900},
                ),
                "starter_vault_path": (
                    "STRING",
                    {
                        "default": DEFAULT_STARTER_VAULT_PATH,
                        "multiline": False,
                        "tooltip": "JSON (or SQLite .db) starter-prompt vault. Relative paths resolve against the node's data/ folder. Each queue run consumes the next entry.",
                    },
                ),
                "starter_vault_mode": (
                    STARTER_VAULT_MODES,
                    {
                        "default": DEFAULT_STARTER_VAULT_MODE,
                        "tooltip": "How the starter vault feeds custom_prompt: sequential auto-advance, random, fixed index, or manual custom_prompt only.",
                    },
                ),
                "starter_vault_index": (
                    "INT",
                    {"default": 0, "min": 0, "max": 100000, "tooltip": "Starting index for sequential mode (when reset is toggled) or the fixed index for Fixed Index mode."},
                ),
                "starter_vault_loop": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "Wrap back to the first vault entry after the last one. When off, the vault is exhausted and the node falls back to custom_prompt/generator_brief."},
                ),
                "starter_vault_reset": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "Edge-triggered: toggle on for one run to reset the sequential cursor to starter_vault_index, then toggle back off."},
                ),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("final_prompt", "active_source_telemetry")
    FUNCTION = "select_prompt"
    CATEGORY = "Dataset Workstation/Core"

    @classmethod
    def IS_CHANGED(cls, prompt_source: str = "", **kwargs):
        if "Prompt Generator" in (prompt_source or ""):
            return time.time_ns()
        return json.dumps({"prompt_source": prompt_source, **kwargs}, sort_keys=True, default=str)

    @staticmethod
    def _short_error(exc, limit: int = 180) -> str:
        text = str(exc).replace("\n", " ").strip()
        return text if len(text) <= limit else text[: limit - 3] + "..."

    @staticmethod
    def _resolve_starter_vault_path(raw_path: str):
        """Resolve a starter vault file strictly inside the pack's data/ directory.

        Refuses absolute paths, drive-qualified paths, UNC/share paths, home-dir
        expansion (`~`), and parent traversal segments (`..`) purely by text before
        any filesystem access.
        """
        raw = (raw_path or "").strip()
        if not raw or "\x00" in raw or raw.startswith("~"):
            return None
        if is_external_or_absolute_text(raw):
            return None

        normalized = raw.replace("\\", "/")
        parts = [part for part in normalized.split("/") if part]
        if not parts or any(part in (".", "..") for part in parts):
            return None
        if parts[0].lower() == "data":
            parts = parts[1:]
        if not parts:
            return None

        rel = "/".join(parts)
        try:
            cand = confine_to_root(rel, DATA_DIR, allow_root_prefix=False)
        except ValueError:
            return None
        if not is_within(cand, DATA_DIR) or not cand.is_file():
            return None
        return cand

    @staticmethod
    def _extract_starter_entries(data) -> list[str]:
        entries: list[str] = []

        def add_item(item) -> None:
            if isinstance(item, str):
                s = item.strip()
                if s:
                    entries.append(s)
            elif isinstance(item, dict):
                if item.get("enabled") is False:
                    return
                for key in ("prompt", "brief", "starter_prompt", "starter", "text", "custom_prompt", "content"):
                    val = item.get(key)
                    if isinstance(val, str) and val.strip():
                        entries.append(val.strip())
                        return

        if isinstance(data, list):
            for item in data:
                add_item(item)
        elif isinstance(data, dict):
            for key in ("entries", "prompts", "starters", "briefs", "items"):
                val = data.get(key)
                if isinstance(val, list):
                    for item in val:
                        add_item(item)
                    return entries
            for key, val in data.items():
                if str(key).startswith("_"):
                    continue
                if isinstance(val, list):
                    for item in val:
                        add_item(item)
                elif isinstance(val, dict):
                    for sub in val.values():
                        if isinstance(sub, list):
                            for item in sub:
                                add_item(item)
        return entries

    @staticmethod
    def _load_starter_vault_sqlite(path: Path) -> list[str]:
        import sqlite3

        entries: list[str] = []
        conn = sqlite3.connect(str(path))
        try:
            cur = conn.cursor()
            tables = [row[0] for row in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
            preferred = ("starter_prompts", "prompts", "prompt_vault", "starters", "briefs")
            ordered = [t for t in preferred if t in tables] + [
                t for t in tables if t not in preferred and not t.startswith("sqlite_")
            ]
            for table in ordered:
                cols = [row[1] for row in cur.execute(f'PRAGMA table_info("{table}")').fetchall()]
                text_col = None
                for cand in ("prompt", "brief", "starter_prompt", "starter", "text", "custom_prompt", "content"):
                    if cand in cols:
                        text_col = cand
                        break
                if not text_col:
                    continue
                enabled_col = "enabled" if "enabled" in cols else None
                select_cols = f'"{text_col}"' + (f', "{enabled_col}"' if enabled_col else "")
                rows = cur.execute(f'SELECT {select_cols} FROM "{table}"').fetchall()
                for row in rows:
                    if enabled_col and row[1] in (0, "0", "false", "False", False):
                        continue
                    val = row[0]
                    if isinstance(val, str) and val.strip():
                        entries.append(val.strip())
                if entries:
                    break
        finally:
            conn.close()
        return entries

    @classmethod
    def _load_starter_vault(cls, path: Path) -> list[str]:
        if path.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
            return cls._load_starter_vault_sqlite(path)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls._extract_starter_entries(data)

    @staticmethod
    def _starter_state_path() -> Path:
        # Keep the cursor next to the live vault (repo data/ when running from
        # the installed node), falling back to the node's own data/ folder.
        repo_data = get_comfy_root().parent / REPO_NAME / "data"
        if repo_data.is_dir():
            return repo_data / ".prompt_starter_cursor.json"
        return DATA_DIR / ".prompt_starter_cursor.json"

    @classmethod
    def _load_starter_state(cls) -> dict:
        p = cls._starter_state_path()
        if not p.is_file():
            return {}
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    @classmethod
    def _save_starter_state(cls, state: dict) -> None:
        p = cls._starter_state_path()
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(p.suffix + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False, indent=2)
            os.replace(tmp, p)
        except Exception:
            pass

    @classmethod
    def _next_starter_from_vault(
        cls,
        starter_vault_path: str = DEFAULT_STARTER_VAULT_PATH,
        starter_vault_mode: str = DEFAULT_STARTER_VAULT_MODE,
        starter_vault_index: int = 0,
        starter_vault_loop: bool = True,
        starter_vault_reset: bool = False,
    ):
        mode = (starter_vault_mode or DEFAULT_STARTER_VAULT_MODE).strip()
        if "Manual" in mode:
            return "", ""

        path = cls._resolve_starter_vault_path(starter_vault_path)
        if path is None:
            return "", f"⚠️ Starter vault not found: {starter_vault_path}"
        try:
            entries = cls._load_starter_vault(path)
        except Exception as exc:
            return "", f"⚠️ Starter vault error: {cls._short_error(exc)}"
        if not entries:
            return "", f"⚠️ Starter vault empty: {path.name}"

        total = len(entries)
        key = str(path.resolve())
        state = cls._load_starter_state()
        vault_state = state.get(key)
        if not isinstance(vault_state, dict):
            vault_state = {"cursor": max(0, int(starter_vault_index or 0)), "last_reset": False}

        reset_flag = bool(starter_vault_reset)
        if reset_flag and not vault_state.get("last_reset", False):
            vault_state["cursor"] = max(0, int(starter_vault_index or 0))
        vault_state["last_reset"] = reset_flag

        if "Random" in mode:
            idx = random.randrange(total)
            state[key] = vault_state
            cls._save_starter_state(state)
            return entries[idx], f"📚 Vault random {idx + 1}/{total}"

        if "Fixed" in mode:
            idx = max(0, int(starter_vault_index or 0))
            if idx >= total:
                idx = total - 1
            state[key] = vault_state
            cls._save_starter_state(state)
            return entries[idx], f"📚 Vault fixed {idx + 1}/{total}"

        cursor = int(vault_state.get("cursor", 0) or 0)
        if cursor < 0:
            cursor = 0
        if cursor >= total:
            if starter_vault_loop:
                cursor = 0
            else:
                state[key] = vault_state
                cls._save_starter_state(state)
                return "", f"⚠️ Starter vault exhausted ({total} entries; enable loop or reset)"

        idx = cursor
        next_cursor = idx + 1
        if next_cursor >= total:
            next_cursor = 0 if starter_vault_loop else total
        vault_state["cursor"] = next_cursor
        state[key] = vault_state
        cls._save_starter_state(state)
        return entries[idx], f"📚 Vault {idx + 1}/{total}"

    @staticmethod
    def _resolve_generator_script():
        script_override = get_env_flag("ZIT_PROMPT_GENERATOR_SCRIPT", "").strip()
        if script_override:
            p = Path(script_override).expanduser()
            if not p.is_absolute():
                p = REPO_ROOT / p
            return p if p.is_file() else None

        dir_override = get_env_flag("ZIT_PROMPT_GENERATOR_DIR", "").strip()
        if dir_override:
            p = Path(dir_override).expanduser()
            if not p.is_absolute():
                p = REPO_ROOT / p
            cand = p / "prompt_generator_app.py"
            return cand if cand.is_file() else None

        candidates = [
            REPO_ROOT.parent / "ZIT_prompt_generator" / "prompt_generator_app.py",
            REPO_ROOT.parent.parent / "ZIT_prompt_generator" / "prompt_generator_app.py",
            REPO_ROOT.parent.parent.parent / "ZIT_prompt_generator" / "prompt_generator_app.py",
        ]
        for cand in candidates:
            if cand.is_file():
                return cand
        return None

    @staticmethod
    def _purge_ollama_vram(model: str) -> None:
        try:
            base = get_ollama_url().rstrip("/")
            payload = json.dumps({"model": model, "prompt": "", "keep_alive": 0}).encode("utf-8")
            req = urllib.request.Request(
                f"{base}/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=3.0).close()
        except Exception:
            pass

    @classmethod
    def _generate_via_app_module(cls, mode: str, brief: str, model: str, timeout: int) -> str:
        script = cls._resolve_generator_script()
        if script is None:
            raise FileNotFoundError(
                "prompt_generator_app.py not found (set ZIT_PROMPT_GENERATOR_DIR or ZIT_PROMPT_GENERATOR_SCRIPT)"
            )

        spec = importlib.util.spec_from_file_location("zit_prompt_generator_app", str(script))
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load ZIT Prompt Generator module from {script}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        ollama_base = get_ollama_url().rstrip("/")
        module.OLLAMA_CHAT_URL = f"{ollama_base}/api/chat"

        orig_http_json = module.http_json
        effective_timeout = timeout

        def _patched_http_json(url, payload=None, timeout=10):
            return orig_http_json(url, payload, timeout=effective_timeout)

        module.http_json = _patched_http_json
        try:
            return module.generate_prompt(mode, brief, "", model, "start")
        finally:
            module.http_json = orig_http_json

    _http_offline_until: dict[str, float] = {}
    _HTTP_OFFLINE_COOLDOWN_SEC = 60.0

    @classmethod
    def _generate_with_zit_app(
        cls,
        generator_url: str,
        wardrobe_level: str = "",
        generator_brief: str = "",
        generator_model: str = DEFAULT_GENERATOR_MODEL,
        generator_timeout: int = DEFAULT_GENERATOR_TIMEOUT,
        generator_mode: str = "",
    ):
        brief = (generator_brief or "").strip()
        if not brief:
            return "", "⚠️ Generator brief is empty"

        # `generator_mode` is the legacy widget name; prefer it when explicitly supplied.
        level = (generator_mode or wardrobe_level or WARDROBE_LEVELS[0]).lower()
        mode = "nsfw" if "nsfw" in level else "sfw"
        model = (generator_model or DEFAULT_GENERATOR_MODEL).strip()
        url = (generator_url or DEFAULT_GENERATOR_URL).strip().rstrip("/")
        timeout = max(10, int(generator_timeout or DEFAULT_GENERATOR_TIMEOUT))

        http_error = None
        now = time.monotonic()
        if url and now < cls._http_offline_until.get(url, 0.0):
            http_error = "skipped (offline cooldown)"
        elif url:
            try:
                payload = json.dumps(
                    {
                        "mode": mode,
                        "brief": brief,
                        "triggers": "",
                        "model": model,
                        "position": "start",
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    f"{url}/api/generate",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                if data.get("error"):
                    http_error = str(data["error"])
                elif data.get("prompt"):
                    cls._http_offline_until.pop(url, None)
                    cls._purge_ollama_vram(model)
                    return str(data["prompt"]).strip(), f"🎲 ZIT Prompt Generator HTTP ({mode}/{model})"
                else:
                    http_error = "empty response"
            except Exception as exc:
                http_error = cls._short_error(exc)
                if "10061" in http_error or "refused" in http_error.lower():
                    cls._http_offline_until[url] = now + cls._HTTP_OFFLINE_COOLDOWN_SEC
        else:
            http_error = "disabled"

        try:
            prompt = cls._generate_via_app_module(mode, brief, model, timeout)
            if prompt:
                cls._purge_ollama_vram(model)
                return str(prompt).strip(), f"🎲 ZIT Prompt Generator direct ({mode}/{model})"
        except Exception as exc:
            return "", f"⚠️ Generator unavailable: HTTP={http_error}; direct={cls._short_error(exc)}"

        return "", f"⚠️ Generator unavailable: HTTP={http_error}"

    @staticmethod
    def _contains_token(text: str, token: str) -> bool:
        """Return True only when `token` appears as a standalone token, not inside another word."""
        cleaned = (token or "").strip()
        if not text or not cleaned:
            return False
        return bool(re.search(rf"(?<!\w){re.escape(cleaned)}(?!\w)", text, flags=re.IGNORECASE))

    def select_prompt(
        self,
        prompt_source: str,
        custom_prompt: str = "",
        auto_prepend_trigger: bool = True,
        auto_prompt: str = "",
        trigger_word: str = "vespera",
        extra_trigger_tags: str = "",
        auto_append_extra_triggers: bool = True,
        generator_url: str = DEFAULT_GENERATOR_URL,
        wardrobe_level: str = WARDROBE_LEVELS[0],
        generator_brief: str = DEFAULT_GENERATOR_BRIEF,
        generator_model: str = DEFAULT_GENERATOR_MODEL,
        generator_timeout: int = DEFAULT_GENERATOR_TIMEOUT,
        generator_mode: str = "",
        starter_vault_path: str = DEFAULT_STARTER_VAULT_PATH,
        starter_vault_mode: str = DEFAULT_STARTER_VAULT_MODE,
        starter_vault_index: int = 0,
        starter_vault_loop: bool = True,
        starter_vault_reset: bool = False,
    ):
        # `generator_mode` is accepted as a legacy alias for `wardrobe_level`.
        custom_clean = (custom_prompt or "").strip()
        auto_clean = (auto_prompt or "").strip()
        trig = (trigger_word or "vespera").strip(" ,")
        generator_note = ""
        vault_note = ""

        if "Prompt Generator" in (prompt_source or ""):
            # The starter vault feeds the short starting brief for Ollama; a typed
            # custom_prompt is the fallback when the vault is disabled/empty.
            vault_brief, vault_note = self._next_starter_from_vault(
                starter_vault_path=starter_vault_path,
                starter_vault_mode=starter_vault_mode,
                starter_vault_index=starter_vault_index,
                starter_vault_loop=starter_vault_loop,
                starter_vault_reset=starter_vault_reset,
            )
            starting_brief = vault_brief or custom_clean or (generator_brief or "").strip()
            gen_prompt, generator_note = self._generate_with_zit_app(
                generator_url=generator_url,
                wardrobe_level=wardrobe_level,
                generator_brief=starting_brief,
                generator_model=generator_model,
                generator_timeout=generator_timeout,
                generator_mode=generator_mode,
            )
            # If the generator failed, keep the failure note; fallback selection below handles the prompt.
            if not gen_prompt and not starting_brief:
                generator_note = "⚠️ Generator brief is empty (type a short starting prompt in custom_prompt)"
            if gen_prompt:
                chosen = gen_prompt
                mode_tag = "ZIT PROMPT GENERATOR"
            elif auto_clean:
                chosen = auto_clean
                mode_tag = "GENERATOR FALLBACK -> AUTO"
            elif custom_clean:
                chosen = custom_clean
                mode_tag = "GENERATOR FALLBACK -> CUSTOM"
            else:
                chosen = ""
                mode_tag = "GENERATOR FALLBACK -> EMPTY"
        elif "Force Auto" in prompt_source:
            chosen = auto_clean
            mode_tag = "AUTO (Forced)"
        elif "Force Custom" in prompt_source:
            chosen = custom_clean
            mode_tag = "CUSTOM (Forced)"
        else:
            # Smart Override: use custom prompt if anything is typed, else fall back to auto_prompt
            if custom_clean:
                chosen = custom_clean
                mode_tag = "CUSTOM (Smart Override)"
            else:
                chosen = auto_clean
                mode_tag = "AUTO (Custom Empty)"

        if auto_prepend_trigger and trig and chosen:
            if not self._contains_token(chosen, trig):
                chosen = f"{trig}, {chosen}"

        appended_tags = []
        if auto_append_extra_triggers and extra_trigger_tags and chosen:
            for raw_tag in str(extra_trigger_tags).split(","):
                t = raw_tag.strip()
                if not t or t.lower() == trig.lower():
                    continue
                if not self._contains_token(chosen, t):
                    appended_tags.append(t)
            if appended_tags:
                chosen = f"{chosen}, {', '.join(appended_tags)}"

        trig_note = f" | +LoRA triggers: {', '.join(appended_tags)}" if appended_tags else ""
        gen_note = f" | {generator_note}" if generator_note else ""
        vault_note_part = f" | {vault_note}" if vault_note else ""
        telemetry = f"🔀 {mode_tag} | {len(chosen.split())}w ({len(chosen)} chars){trig_note}{vault_note_part}{gen_note}"
        return (chosen, telemetry)


class ZITManualPromptBypassNode:
    """Compatibility bypass switch used by 05_Dataset_Template_Blank.json."""

    MODES = [
        "⚡ Automated Generator (PromptWorkstation)",
        "✍️ Manual Prompt Override",
    ]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": (cls.MODES, {"default": cls.MODES[0]}),
                "manual_positive_prompt": ("STRING", {"default": "", "multiline": True}),
                "manual_filename_prefix": (
                    "STRING",
                    {"default": "ZIT_Phase1_Studio/Manual/zit_manual", "multiline": False},
                ),
            },
            "optional": {
                "generator_prompt": ("STRING", {"forceInput": True}),
                "generator_filename_prefix": ("STRING", {"forceInput": True}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("positive_prompt", "filename_prefix")
    FUNCTION = "route_prompt"
    CATEGORY = "Dataset Workstation/Core"

    def route_prompt(
        self,
        mode: str,
        manual_positive_prompt: str = "",
        manual_filename_prefix: str = "ZIT_Phase1_Studio/Manual/zit_manual",
        generator_prompt: str = "",
        generator_filename_prefix: str = "",
    ):
        if "Manual" in (mode or ""):
            return (
                (manual_positive_prompt or "").strip(),
                (manual_filename_prefix or "ZIT_Phase1_Studio/Manual/zit_manual").strip(),
            )
        return (
            (generator_prompt or manual_positive_prompt or "").strip(),
            (generator_filename_prefix or manual_filename_prefix or "ZIT_Phase1_Studio/Manual/zit_manual").strip(),
        )
