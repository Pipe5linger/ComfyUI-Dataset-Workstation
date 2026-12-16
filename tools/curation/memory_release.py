"""Guarded VRAM & Ollama memory release for local 12 GB workstation setups.

Refuses to unload while ComfyUI has active/pending queue items, JoyCaption is
running, or Visual QA is running. Otherwise calls ComfyUI /free, evicts any
loaded Ollama models via keep_alive=0, runs gc.collect(), and reports measured
before/after RAM and VRAM.
"""

from __future__ import annotations

import gc
import subprocess
import time
from typing import Dict, List, Optional

import httpx

try:
    import psutil
except ImportError:  # pragma: no cover - optional fallback
    psutil = None


class MemoryReleaseBusy(RuntimeError):
    """Raised when active GPU/pipeline work blocks safe memory release."""


def _round_gb(val: Optional[float]) -> Optional[float]:
    return round(float(val), 2) if isinstance(val, (int, float)) else None


def probe_system_memory() -> Dict[str, Optional[float]]:
    """Measure current system RAM and NVIDIA GPU VRAM in GB (graceful None if unavailable)."""
    ram_used_gb: Optional[float] = None
    ram_total_gb: Optional[float] = None
    if psutil is not None:
        try:
            vm = psutil.virtual_memory()
            ram_used_gb = _round_gb(vm.used / (1024 ** 3))
            ram_total_gb = _round_gb(vm.total / (1024 ** 3))
        except Exception:
            pass

    vram_used_gb: Optional[float] = None
    vram_total_gb: Optional[float] = None
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) >= 2:
                vram_used_gb = _round_gb(float(parts[0]) / 1024.0)
                vram_total_gb = _round_gb(float(parts[1]) / 1024.0)
    except Exception:
        pass

    return {
        "ram_used_gb": ram_used_gb,
        "ram_total_gb": ram_total_gb,
        "vram_used_gb": vram_used_gb,
        "vram_total_gb": vram_total_gb,
    }


def check_comfy_queue_busy(comfy_url: str, timeout: float = 3.0) -> Optional[bool]:
    """Return True if ComfyUI queue is busy, False if idle, None if offline/unreachable."""
    base = (comfy_url or "").rstrip("/")
    if not base:
        return None
    try:
        resp = httpx.get(f"{base}/queue", timeout=timeout)
        if resp.status_code != 200:
            return None
        payload = resp.json()
        if not isinstance(payload, dict):
            return None
        running = payload.get("queue_running") or []
        pending = payload.get("queue_pending") or []
        return bool(running or pending)
    except Exception:
        return None


def unload_ollama_models(ollama_url: str = "http://127.0.0.1:11434", timeout: float = 5.0) -> List[str]:
    """Evict all currently loaded Ollama models using keep_alive=0. Never raises if offline."""
    base = (ollama_url or "").rstrip("/")
    if not base:
        return []
    unloaded: List[str] = []
    try:
        ps_resp = httpx.get(f"{base}/api/ps", timeout=timeout)
        if ps_resp.status_code != 200:
            return []
        models = ps_resp.json().get("models") or []
        for entry in models:
            name = str(entry.get("name") or entry.get("model") or "").strip()
            if not name:
                continue
            try:
                evict = httpx.post(
                    f"{base}/api/generate",
                    json={"model": name, "keep_alive": 0},
                    timeout=timeout,
                )
                if evict.status_code == 200:
                    unloaded.append(name)
            except Exception:
                pass
    except Exception:
        return []
    return unloaded


def free_workstation_memory(
    comfy_url: str,
    ollama_url: str = "http://127.0.0.1:11434",
    caption_running: bool = False,
    qa_running: bool = False,
    settle_seconds: float = 1.5,
) -> dict:
    """Safely unload idle ComfyUI & Ollama VRAM and return measured before/after stats."""
    if caption_running:
        raise MemoryReleaseBusy("JoyCaption is currently running — wait for captioning to finish or cancel it first.")
    if qa_running:
        raise MemoryReleaseBusy("Visual QA is currently running — wait for QA to finish or cancel it first.")
    if check_comfy_queue_busy(comfy_url) is True:
        raise MemoryReleaseBusy("ComfyUI queue is busy — wait for active renders to finish before freeing VRAM.")

    before = probe_system_memory()

    comfy_status = "offline"
    base = (comfy_url or "").rstrip("/")
    if base:
        try:
            resp = httpx.post(
                f"{base}/free",
                json={"unload_models": True, "free_memory": True},
                timeout=5.0,
            )
            comfy_status = "freed" if resp.status_code == 200 else "error"
        except Exception:
            comfy_status = "offline"

    ollama_unloaded = unload_ollama_models(ollama_url)
    gc.collect()
    if settle_seconds > 0:
        time.sleep(settle_seconds)

    after = probe_system_memory()

    vram_freed = (
        round(before["vram_used_gb"] - after["vram_used_gb"], 2)
        if before["vram_used_gb"] is not None and after["vram_used_gb"] is not None
        else None
    )
    ram_freed = (
        round(before["ram_used_gb"] - after["ram_used_gb"], 2)
        if before["ram_used_gb"] is not None and after["ram_used_gb"] is not None
        else None
    )

    return {
        "ok": True,
        "comfyui": comfy_status,
        "ollama_unloaded": ollama_unloaded,
        "ram_before_gb": before["ram_used_gb"],
        "ram_after_gb": after["ram_used_gb"],
        "ram_total_gb": after["ram_total_gb"],
        "vram_before_gb": before["vram_used_gb"],
        "vram_after_gb": after["vram_used_gb"],
        "vram_total_gb": after["vram_total_gb"],
        "vram_freed_gb": vram_freed,
        "ram_freed_gb": ram_freed,
    }
