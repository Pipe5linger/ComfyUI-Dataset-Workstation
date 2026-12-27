"""Tests for the ZIT Prompt Generator source on ZITPromptOverrideSwitchNode."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import zit_prompt_override_switch_node as mod  # noqa: E402
from zit_prompt_override_switch_node import (  # noqa: E402
    DEFAULT_GENERATOR_BRIEF,
    DEFAULT_GENERATOR_MODEL,
    DEFAULT_GENERATOR_TIMEOUT,
    DEFAULT_GENERATOR_URL,
    GENERATOR_SOURCE_LABEL,
    STARTER_VAULT_MODES,
    WARDROBE_LEVELS,
    ZITPromptOverrideSwitchNode,
)


@pytest.fixture(autouse=True)
def _isolate_starter_cursor(monkeypatch, tmp_path):
    """Keep tests from advancing the real data/.prompt_starter_cursor.json."""
    monkeypatch.setattr(
        ZITPromptOverrideSwitchNode,
        "_starter_state_path",
        staticmethod(lambda: tmp_path / "starter_cursor.json"),
    )


def test_generator_source_and_widgets_registered() -> None:
    assert GENERATOR_SOURCE_LABEL in ZITPromptOverrideSwitchNode.PROMPT_SOURCES
    assert ZITPromptOverrideSwitchNode.PROMPT_SOURCES[:3] == [
        "✨ Smart Override (Custom if Typed, else Auto)",
        "🤖 Force Auto-Generated (ZIT Matrix)",
        "✍️ Force Custom Prompt",
    ]

    optional = ZITPromptOverrideSwitchNode.INPUT_TYPES()["optional"]
    assert optional["generator_url"][1]["default"] == DEFAULT_GENERATOR_URL
    assert optional["wardrobe_level"][0] == WARDROBE_LEVELS
    assert optional["generator_brief"][1]["default"] == DEFAULT_GENERATOR_BRIEF
    assert optional["generator_model"][1]["default"] == DEFAULT_GENERATOR_MODEL
    assert optional["generator_timeout"][1]["default"] == DEFAULT_GENERATOR_TIMEOUT
    assert optional["starter_vault_path"][1]["default"] == "data/prompt_starter_vault.json"
    assert optional["starter_vault_mode"][0] == STARTER_VAULT_MODES
    assert optional["starter_vault_index"][1]["default"] == 0
    assert optional["starter_vault_loop"][1]["default"] is True
    assert optional["starter_vault_reset"][1]["default"] is False


def test_generator_source_uses_generated_prompt_and_prepends_trigger(monkeypatch) -> None:
    calls = []

    def fake_generate(**kwargs):
        calls.append(kwargs)
        return "neon-lit android portrait", "🎲 ZIT Prompt Generator HTTP (sfw/hermes3:8b)"

    monkeypatch.setattr(ZITPromptOverrideSwitchNode, "_generate_with_zit_app", staticmethod(fake_generate))

    prompt, telemetry = ZITPromptOverrideSwitchNode().select_prompt(
        prompt_source=GENERATOR_SOURCE_LABEL,
        custom_prompt="short starting brief",
        auto_prepend_trigger=True,
        auto_prompt="ignored auto",
        trigger_word="vespera",
        extra_trigger_tags="",
        auto_append_extra_triggers=True,
        generator_url="http://127.0.0.1:9669",
        wardrobe_level=WARDROBE_LEVELS[0],
        generator_brief="fallback brief",
        generator_model="hermes3:8b",
        generator_timeout=120,
        starter_vault_mode=STARTER_VAULT_MODES[3],
    )

    assert prompt == "vespera, neon-lit android portrait"
    assert "ZIT PROMPT GENERATOR" in telemetry
    assert "ZIT Prompt Generator HTTP" in telemetry
    assert calls == [
        {
            "generator_url": "http://127.0.0.1:9669",
            "wardrobe_level": WARDROBE_LEVELS[0],
            "generator_brief": "short starting brief",
            "generator_model": "hermes3:8b",
            "generator_timeout": 120,
            "generator_mode": "",
        }
    ]


def test_starter_vault_sequential_auto_advance(monkeypatch, tmp_path) -> None:
    import zit_prompt_override_switch_node as switch_mod

    vault = tmp_path / "starter_vault.json"
    vault.write_text(
        json.dumps({"entries": [{"prompt": "brief one"}, {"prompt": "brief two"}, {"prompt": "brief three"}]}),
        encoding="utf-8",
    )
    state = tmp_path / "cursor.json"
    monkeypatch.setattr(switch_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(ZITPromptOverrideSwitchNode, "_starter_state_path", staticmethod(lambda: state))

    node = ZITPromptOverrideSwitchNode()
    seen = []
    for _ in range(4):
        brief, note = node._next_starter_from_vault(
            starter_vault_path=vault.name,
            starter_vault_mode=STARTER_VAULT_MODES[0],
            starter_vault_index=0,
            starter_vault_loop=True,
            starter_vault_reset=False,
        )
        seen.append((brief, note))

    assert [b for b, _ in seen] == ["brief one", "brief two", "brief three", "brief one"]
    assert seen[0][1] == "📚 Vault 1/3"
    assert seen[3][1] == "📚 Vault 1/3"


def test_starter_vault_reset_and_exhaustion(monkeypatch, tmp_path) -> None:
    import zit_prompt_override_switch_node as switch_mod

    vault = tmp_path / "starter_vault.json"
    vault.write_text(json.dumps({"entries": ["brief one", "brief two"]}), encoding="utf-8")
    state = tmp_path / "cursor.json"
    monkeypatch.setattr(switch_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(ZITPromptOverrideSwitchNode, "_starter_state_path", staticmethod(lambda: state))

    node = ZITPromptOverrideSwitchNode()
    first, _ = node._next_starter_from_vault(
        starter_vault_path=vault.name,
        starter_vault_mode=STARTER_VAULT_MODES[0],
        starter_vault_loop=False,
    )
    second, _ = node._next_starter_from_vault(
        starter_vault_path=vault.name,
        starter_vault_mode=STARTER_VAULT_MODES[0],
        starter_vault_loop=False,
    )
    exhausted, note = node._next_starter_from_vault(
        starter_vault_path=vault.name,
        starter_vault_mode=STARTER_VAULT_MODES[0],
        starter_vault_loop=False,
    )
    assert (first, second) == ("brief one", "brief two")
    assert exhausted == ""
    assert "exhausted" in note

    reset_brief, reset_note = node._next_starter_from_vault(
        starter_vault_path=vault.name,
        starter_vault_mode=STARTER_VAULT_MODES[0],
        starter_vault_index=0,
        starter_vault_loop=False,
        starter_vault_reset=True,
    )
    assert reset_brief == "brief one"
    assert reset_note == "📚 Vault 1/2"


def test_starter_vault_feeds_generator_brief(monkeypatch, tmp_path) -> None:
    import zit_prompt_override_switch_node as switch_mod

    vault = tmp_path / "starter_vault.json"
    vault.write_text(json.dumps({"entries": ["vault brief one", "vault brief two"]}), encoding="utf-8")
    state = tmp_path / "cursor.json"
    monkeypatch.setattr(switch_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(ZITPromptOverrideSwitchNode, "_starter_state_path", staticmethod(lambda: state))

    calls = []

    def fake_generate(**kwargs):
        calls.append(kwargs)
        return "generated prompt", "🎲 ZIT Prompt Generator direct (sfw/hermes3:8b)"

    monkeypatch.setattr(ZITPromptOverrideSwitchNode, "_generate_with_zit_app", staticmethod(fake_generate))

    node = ZITPromptOverrideSwitchNode()
    for _ in range(2):
        prompt, telemetry = node.select_prompt(
            prompt_source=GENERATOR_SOURCE_LABEL,
            custom_prompt="manual fallback",
            auto_prepend_trigger=True,
            auto_prompt="auto fallback",
            trigger_word="vespera",
            extra_trigger_tags="",
            auto_append_extra_triggers=True,
            starter_vault_path=f"data/{vault.name}",
            starter_vault_mode=STARTER_VAULT_MODES[0],
            starter_vault_index=0,
            starter_vault_loop=True,
            starter_vault_reset=False,
        )
        assert prompt == "vespera, generated prompt"
        assert "📚 Vault" in telemetry

    assert [c["generator_brief"] for c in calls] == ["vault brief one", "vault brief two"]


def test_starter_vault_manual_mode_uses_custom_prompt(monkeypatch, tmp_path) -> None:
    import zit_prompt_override_switch_node as switch_mod

    vault = tmp_path / "starter_vault.json"
    vault.write_text(json.dumps({"entries": ["vault brief"]}), encoding="utf-8")
    state = tmp_path / "cursor.json"
    monkeypatch.setattr(switch_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(ZITPromptOverrideSwitchNode, "_starter_state_path", staticmethod(lambda: state))

    calls = []

    def fake_generate(**kwargs):
        calls.append(kwargs)
        return "generated prompt", "🎲 ZIT Prompt Generator direct (sfw/hermes3:8b)"

    monkeypatch.setattr(ZITPromptOverrideSwitchNode, "_generate_with_zit_app", staticmethod(fake_generate))

    prompt, telemetry = ZITPromptOverrideSwitchNode().select_prompt(
        prompt_source=GENERATOR_SOURCE_LABEL,
        custom_prompt="manual custom brief",
        auto_prepend_trigger=True,
        auto_prompt="auto fallback",
        trigger_word="vespera",
        extra_trigger_tags="",
        auto_append_extra_triggers=True,
        starter_vault_path=vault.name,
        starter_vault_mode=STARTER_VAULT_MODES[3],
    )
    assert prompt == "vespera, generated prompt"
    assert calls[0]["generator_brief"] == "manual custom brief"
    assert "📚 Vault" not in telemetry


def test_starter_vault_sqlite_and_dict_formats(tmp_path) -> None:
    import sqlite3

    db_path = tmp_path / "starter.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE starter_prompts (id INTEGER PRIMARY KEY, prompt TEXT, enabled INTEGER DEFAULT 1)")
    conn.executemany(
        "INSERT INTO starter_prompts (prompt, enabled) VALUES (?, ?)",
        [("db brief one", 1), ("db brief two", 1), ("db disabled", 0)],
    )
    conn.commit()
    conn.close()
    assert ZITPromptOverrideSwitchNode._load_starter_vault(db_path) == ["db brief one", "db brief two"]

    dict_path = tmp_path / "dict_vault.json"
    dict_path.write_text(
        json.dumps({"Category A": ["a1", "a2"], "Category B": ["b1"], "_description": "ignored"}),
        encoding="utf-8",
    )
    assert ZITPromptOverrideSwitchNode._load_starter_vault(dict_path) == ["a1", "a2", "b1"]

    list_path = tmp_path / "list_vault.json"
    list_path.write_text(json.dumps(["l1", "l2"]), encoding="utf-8")
    assert ZITPromptOverrideSwitchNode._load_starter_vault(list_path) == ["l1", "l2"]


def test_generator_uses_fallback_brief_when_custom_prompt_blank(monkeypatch) -> None:
    calls = []

    def fake_generate(**kwargs):
        calls.append(kwargs)
        return "generated prompt", "🎲 ZIT Prompt Generator direct (sfw/hermes3:8b)"

    monkeypatch.setattr(ZITPromptOverrideSwitchNode, "_generate_with_zit_app", staticmethod(fake_generate))

    prompt, _telemetry = ZITPromptOverrideSwitchNode().select_prompt(
        prompt_source=GENERATOR_SOURCE_LABEL,
        custom_prompt="   ",
        auto_prepend_trigger=True,
        auto_prompt="ignored auto",
        trigger_word="vespera",
        extra_trigger_tags="",
        auto_append_extra_triggers=True,
        generator_brief="fallback brief",
        starter_vault_mode=STARTER_VAULT_MODES[3],
    )

    assert prompt == "vespera, generated prompt"
    assert calls[0]["generator_brief"] == "fallback brief"


def test_generator_failure_falls_back_to_auto_then_custom(monkeypatch) -> None:
    monkeypatch.setattr(
        ZITPromptOverrideSwitchNode,
        "_generate_with_zit_app",
        staticmethod(lambda **kwargs: ("", "⚠️ Generator unavailable: offline")),
    )
    node = ZITPromptOverrideSwitchNode()

    auto_prompt, auto_telemetry = node.select_prompt(
        prompt_source=GENERATOR_SOURCE_LABEL,
        custom_prompt="custom fallback",
        auto_prepend_trigger=True,
        auto_prompt="auto fallback",
        trigger_word="vespera",
        extra_trigger_tags="",
        auto_append_extra_triggers=True,
    )
    assert auto_prompt == "vespera, auto fallback"
    assert "GENERATOR FALLBACK -> AUTO" in auto_telemetry
    assert "Generator unavailable" in auto_telemetry

    custom_prompt, custom_telemetry = node.select_prompt(
        prompt_source=GENERATOR_SOURCE_LABEL,
        custom_prompt="custom fallback",
        auto_prepend_trigger=True,
        auto_prompt="",
        trigger_word="vespera",
        extra_trigger_tags="",
        auto_append_extra_triggers=True,
    )
    assert custom_prompt == "vespera, custom fallback"
    assert "GENERATOR FALLBACK -> CUSTOM" in custom_telemetry


def test_generator_empty_brief_skips_ollama(monkeypatch) -> None:
    def fail_if_called(*args, **kwargs):
        raise AssertionError("generator should not be called for an empty brief")

    monkeypatch.setattr(mod.urllib.request, "urlopen", fail_if_called)
    prompt, note = ZITPromptOverrideSwitchNode._generate_with_zit_app(
        generator_url="http://127.0.0.1:9669",
        wardrobe_level=WARDROBE_LEVELS[0],
        generator_brief="   ",
        generator_model="hermes3:8b",
        generator_timeout=30,
    )
    assert prompt == ""
    assert "brief is empty" in note

    fallback_prompt, telemetry = ZITPromptOverrideSwitchNode().select_prompt(
        prompt_source=GENERATOR_SOURCE_LABEL,
        custom_prompt="",
        auto_prepend_trigger=True,
        auto_prompt="auto fallback",
        trigger_word="vespera",
        extra_trigger_tags="",
        auto_append_extra_triggers=True,
        generator_brief="   ",
    )
    assert fallback_prompt == "vespera, auto fallback"
    assert "GENERATOR FALLBACK -> AUTO" in telemetry


def test_wardrobe_level_maps_to_app_mode(monkeypatch) -> None:
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"prompt": "generated prompt"}'

    def fake_urlopen(req, timeout=0):
        captured["url"] = req.full_url
        captured["payload"] = req.data.decode("utf-8")
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(mod.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(ZITPromptOverrideSwitchNode, "_purge_ollama_vram", staticmethod(lambda model: None))

    prompt, note = ZITPromptOverrideSwitchNode._generate_with_zit_app(
        generator_url="http://127.0.0.1:9669/",
        wardrobe_level=WARDROBE_LEVELS[1],
        generator_brief="a brief",
        generator_model="hermes3:8b",
        generator_timeout=45,
    )

    assert prompt == "generated prompt"
    assert "HTTP (nsfw/hermes3:8b)" in note
    assert captured["url"] == "http://127.0.0.1:9669/api/generate"
    assert captured["timeout"] == 45
    assert '"mode": "nsfw"' in captured["payload"]
    assert '"triggers": ""' in captured["payload"]
    assert '"position": "start"' in captured["payload"]


def test_generator_script_resolution_from_installed_comfy_layout(monkeypatch, tmp_path) -> None:
    comfy_root = tmp_path / "ComfyUI"
    installed = comfy_root / "custom_nodes" / "ComfyUI-Vespera-ZIT"
    installed.mkdir(parents=True)
    generator = tmp_path / "ZIT_prompt_generator" / "prompt_generator_app.py"
    generator.parent.mkdir(parents=True)
    generator.write_text("# stub", encoding="utf-8")

    monkeypatch.delenv("ZIT_PROMPT_GENERATOR_SCRIPT", raising=False)
    monkeypatch.delenv("ZIT_PROMPT_GENERATOR_DIR", raising=False)
    monkeypatch.setattr(mod, "REPO_ROOT", installed)

    assert ZITPromptOverrideSwitchNode._resolve_generator_script() == generator


def test_trigger_and_extra_tags_ignore_substring_matches(monkeypatch) -> None:
    monkeypatch.setattr(
        ZITPromptOverrideSwitchNode,
        "_generate_with_zit_app",
        staticmethod(lambda **kwargs: ("dreamy neon loft with creamy lighting and ceramic tiles", "mock")),
    )

    node = ZITPromptOverrideSwitchNode()
    prompt, _ = node.select_prompt(
        prompt_source=GENERATOR_SOURCE_LABEL,
        custom_prompt="brief",
        auto_prepend_trigger=True,
        trigger_word="amy",
        extra_trigger_tags="red, tailored",
        auto_append_extra_triggers=True,
        starter_vault_mode=STARTER_VAULT_MODES[3],
    )
    assert prompt == "amy, dreamy neon loft with creamy lighting and ceramic tiles, red, tailored"

    # Standalone token match still avoids duplicate prepending.
    prompt_existing, _ = node.select_prompt(
        prompt_source="✍️ Force Custom Prompt",
        custom_prompt="Amy, sitting by a window",
        auto_prepend_trigger=True,
        trigger_word="amy",
    )
    assert prompt_existing == "Amy, sitting by a window"
