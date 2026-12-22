"""
Public Workflow Graph & Recipe Integrity Tests (`v2.0.0`).
Validates all tracked ComfyUI GUI workflows and recipe/API templates for
structural graph integrity, node layout presence, and zero hardcoded local paths.
"""

import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HARDCODED_PAT = re.compile(r"([dD]:[/\\]{1,2}AI|[cC]:[/\\]{1,2}Users[/\\]{1,2}boben)", re.IGNORECASE)

EXPECTED_PUBLIC_WORKFLOWS = {
    "workflows/01_Solo_Minimal.json",
    "workflows/02_Solo_HyperStudio.json",
    "workflows/03_Solo_CosplayPro.json",
    "workflows/04_Dataset_Generator_Phase1.json",
    "workflows/05_Dataset_Template_Blank.json",
    "workflows/06_CosplayPro_Upscale_FaceDetailer.json",
    "workflows/07_Master_Phase_Canvas.json",
    "workflows/08_LoRA_StressTest_Lab.json",
    "workflows/09_Flux_Dataset_Generator.json",
    "workflows/10_SDXL_Illustrious_Dataset_Generator.json",
    "workflows/11_Chroma_Dataset_Generator.json",
}

PUBLIC_RECIPE_AND_TEMPLATE_FILES = [
    "data/phase2_3500_solo_recipe.json",
    "data/phase2_3500_cosplay_recipe.json",
    "data/cosplay_lora_recipes.json",
    "data/dataset_450_recipes.json",
    "data/tier_lora_recipes_phase1.json",
    "data/tier_lora_recipes_phase1_template.json",
    "data/phase1_api_prompt_template.json",
    "data/phase1_api_prompt_template_facedetailer.json",
]


def test_public_workflows_graph_integrity():
    on_disk_wfs = {f"workflows/{p.name}" for p in (ROOT / "workflows").glob("[0-9][0-9]_*.json")}
    assert on_disk_wfs == EXPECTED_PUBLIC_WORKFLOWS

    for rel in sorted(on_disk_wfs):
        p = ROOT / rel
        raw = p.read_text(encoding="utf-8")
        assert not HARDCODED_PAT.findall(raw), f"Hardcoded local path found in {rel}"

        graph = json.loads(raw)
        assert isinstance(graph, dict), f"{rel} must be a JSON object"
        assert isinstance(graph.get("nodes"), list) and len(graph["nodes"]) > 0, f"{rel} missing GUI nodes"
        assert isinstance(graph.get("links"), list), f"{rel} missing GUI links"

        node_ids = set()
        for node in graph["nodes"]:
            assert "id" in node and "type" in node, f"{rel} node missing id/type: {node}"
            assert "pos" in node and "size" in node, f"{rel} node {node.get('id')} missing layout pos/size"
            props = node.get("properties") or {}
            assert props.get("cnr_id") != "comfyui-workflow-encrypt", (
                f"{rel} node {node.get('id')} still has poisoned cnr_id=comfyui-workflow-encrypt"
            )
            node_ids.add(node["id"])

        for link in graph["links"]:
            assert isinstance(link, list) and len(link) >= 5, f"{rel} invalid link entry: {link}"
            origin_id = link[1]
            target_id = link[3]
            assert origin_id in node_ids, f"{rel} link {link[0]} references missing origin node {origin_id}"
            assert target_id in node_ids, f"{rel} link {link[0]} references missing target node {target_id}"


def test_example_workflows_mirror_integrity():
    ex_dir = ROOT / "example_workflows"
    assert ex_dir.is_dir(), "example_workflows/ directory missing"
    for rel in sorted(EXPECTED_PUBLIC_WORKFLOWS):
        src = ROOT / rel
        dst = ex_dir / src.name
        assert dst.is_file(), f"Missing mirrored template: example_workflows/{src.name}"
        assert os.stat(dst).st_nlink == 1, f"Hardlink detected on {dst}"
        assert json.loads(dst.read_text(encoding="utf-8")) == json.loads(src.read_text(encoding="utf-8"))


def test_public_recipes_and_api_templates_valid():
    for rel in PUBLIC_RECIPE_AND_TEMPLATE_FILES:
        p = ROOT / rel
        assert p.is_file(), f"Missing public recipe/template file: {rel}"
        raw = p.read_text(encoding="utf-8")
        assert not HARDCODED_PAT.findall(raw), f"Hardcoded local path found in {rel}"
        parsed = json.loads(raw)
        assert isinstance(parsed, dict) and len(parsed) > 0, f"{rel} parsed empty or non-dict"
