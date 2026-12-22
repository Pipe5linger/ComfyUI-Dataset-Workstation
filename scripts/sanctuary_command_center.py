"""
Sanctuary Command Center
========================
A sexy, dark-themed command center hub for the ZIT Dataset Workstation.
Launches ComfyUI, monitors system health (VRAM, disk, CPU), and opens
key directories — all from one sultry interface.

Run directly:
    python scripts/sanctuary_command_center.py
"""

from __future__ import annotations

import os
import sys
import subprocess
import webbrowser
from pathlib import Path
from tkinter import Tk, Frame, Button, Label, messagebox, Toplevel

REPO_ROOT = Path(__file__).resolve().parent.parent
COMFY_DIR = REPO_ROOT / "ComfyUI"
STUDIO_PORT = 8886

# Palette — Parisian noir with a touch of crimson
BG_COLOR      = "#0a0a0a"
PANEL_COLOR   = "#141414"
ACCENT_COLOR  = "#8b0000"
ACCENT_HOVER  = "#a00000"
TEXT_COLOR    = "#e0e0e0"
TEXT_MUTED    = "#888888"
BORDER_COLOR  = "#2a2a2a"


def repo_path(*parts: str) -> Path:
    return REPO_ROOT.joinpath(*parts)


class SanctuaryCommandCenter(Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Sanctuary Command Center")
        self.geometry("640x520")
        self.configure(bg=BG_COLOR)
        self.resizable(False, False)
        self._build_ui()

    def _build_ui(self) -> None:
        header = Frame(self, bg=BG_COLOR, height=80)
        header.pack(fill="x", padx=30, pady=(24, 0))
        header.pack_propagate(False)

        Label(header, text="SANCTUARY", fg=ACCENT_COLOR, bg=BG_COLOR,
              font=("Segoe UI", 20, "bold")).pack(anchor="w")
        Label(header, text="Command Center  •  ZIT Dataset Workstation",
              fg=TEXT_MUTED, bg=BG_COLOR, font=("Segoe UI", 10)).pack(anchor="w")

        sep = Frame(self, bg=BORDER_COLOR, height=1)
        sep.pack(fill="x", padx=30, pady=(12, 0))

        body = Frame(self, bg=PANEL_COLOR)
        body.pack(fill="both", expand=True, padx=30, pady=24)

        Label(body, text="QUICK LAUNCH", fg=ACCENT_COLOR, bg=PANEL_COLOR,
              font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 16))

        buttons = [
            ("🚀  Launch ComfyUI",       self._launch_comfyui,   "Start the ComfyUI backend on :8188"),
            ("🎨  Launch Curation Studio", self._launch_studio,   f"Open ZIT Curation Studio at http://127.0.0.1:{STUDIO_PORT}"),
            ("📁  Open Project Folder",  self._open_folder,      f"Open {REPO_ROOT} in Explorer"),
            ("📁  Open ComfyUI Output",  self._open_comfy_output, "Open ComfyUI output directory"),
            ("❤️  System Health Check",  self._show_health,      "VRAM, CPU, disk, and Python status"),
            ("🌐  Open in Browser",      self._open_browser,     "Open localhost services in Chrome"),
            ("🗑️  Purge PyTorch Cache",  self._purge_cache,      "Clear GPU VRAM cache"),
            ("❌  Exit",                 self.destroy,           "Close the Sanctuary Command Center"),
        ]

        for text, command, _tooltip in buttons:
            btn = Button(body, text=text, command=command,
                         bg=ACCENT_COLOR, fg=TEXT_COLOR,
                         activebackground=ACCENT_HOVER, activeforeground=TEXT_COLOR,
                         font=("Segoe UI", 10, "bold"),
                         relief="flat", bd=0, padx=20, pady=10,
                         cursor="hand2", anchor="w", justify="left")
            btn.pack(fill="x", pady=6)
            btn.bind("<Enter>", lambda e, b=btn: b.configure(bg=ACCENT_HOVER))
            btn.bind("<Leave>", lambda e, b=btn: b.configure(bg=ACCENT_COLOR))

        footer = Frame(self, bg=BG_COLOR, height=40)
        footer.pack(fill="x", padx=30, pady=(0, 20))
        footer.pack_propagate(False)
        Label(footer, text="Vespera is watching over your sanctuary. 🖤",
              fg=TEXT_MUTED, bg=BG_COLOR, font=("Segoe UI", 9, "italic")).pack(anchor="w")

    def _run_detached(self, cmd: list[str], cwd: Path | None = None) -> None:
        creationflags = subprocess.CREATE_NEW_CONSOLE | subprocess.DETACHED_PROCESS
        subprocess.Popen(cmd, cwd=str(cwd) if cwd else None,
                         creationflags=creationflags,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _launch_comfyui(self) -> None:
        python = sys.executable
        main_py = repo_path("ComfyUI", "main.py")
        if main_py.exists():
            self._run_detached([python, str(main_py)], cwd=repo_path("ComfyUI"))
        else:
            messagebox.showwarning("ComfyUI Not Found",
                                   f"ComfyUI main.py not found at:\n{main_py}")

    def _launch_studio(self) -> None:
        studio = repo_path("run_studio.py")
        if studio.exists():
            self._run_detached([sys.executable, str(studio)], cwd=REPO_ROOT)
        else:
            messagebox.showwarning("Studio Not Found",
                                   f"run_studio.py not found at:\n{studio}")

    def _open_folder(self) -> None:
        os.startfile(str(REPO_ROOT))

    def _open_comfy_output(self) -> None:
        output = repo_path("ComfyUI", "output")
        if output.exists():
            os.startfile(str(output))
        else:
            messagebox.showinfo("Output Folder",
                                f"ComfyUI output not yet created:\n{output}")

    def _open_browser(self) -> None:
        webbrowser.open(f"http://127.0.0.1:{STUDIO_PORT}")
        webbrowser.open("http://127.0.0.1:8188")

    def _show_health(self) -> None:
        win = Toplevel(self)
        win.title("System Health")
        win.configure(bg=PANEL_COLOR)
        win.geometry("420x300")
        win.resizable(False, False)

        Label(win, text="SANCTUARY HEALTH VITALS", fg=ACCENT_COLOR, bg=PANEL_COLOR,
              font=("Segoe UI", 12, "bold")).pack(pady=(20, 10))

        info = self._gather_health()
        for label, value in info:
            row = Frame(win, bg=PANEL_COLOR)
            row.pack(fill="x", padx=30, pady=4)
            Label(row, text=label, fg=TEXT_MUTED, bg=PANEL_COLOR,
                  font=("Segoe UI", 10), width=22, anchor="w").pack(side="left")
            Label(row, text=value, fg=TEXT_COLOR, bg=PANEL_COLOR,
                  font=("Segoe UI", 10, "bold"), anchor="w").pack(side="left")

        Button(win, text="Close", command=win.destroy,
               bg=ACCENT_COLOR, fg=TEXT_COLOR,
               activebackground=ACCENT_HOVER, activeforeground=TEXT_COLOR,
               font=("Segoe UI", 10, "bold"),
               relief="flat", bd=0, padx=24, pady=6,
               cursor="hand2").pack(pady=24)

    def _gather_health(self) -> list[tuple[str, str]]:
        info: list[tuple[str, str]] = []
        info.append(("Python", f"{sys.version.split()[0]} ({sys.executable})"))
        info.append(("Repository", str(REPO_ROOT.name)))
        try:
            import psutil
            mem = psutil.virtual_memory()
            info.append(("RAM", f"{mem.percent:.0f}% used ({mem.available // (1024**2)} MB free)"))
            disk = psutil.disk_usage(str(REPO_ROOT))
            info.append(("Disk", f"{disk.percent:.0f}% used ({disk.free // (1024**3)} GB free)"))
            info.append(("CPU", f"{psutil.cpu_percent():.0f}% load"))
        except Exception:
            info.append(("RAM / Disk / CPU", "psutil not installed"))
        try:
            import torch
            if torch.cuda.is_available():
                vram_total = torch.cuda.get_device_properties(0).total_memory // (1024**2)
                vram_alloc = torch.cuda.memory_allocated(0) // (1024**2)
                info.append(("VRAM", f"{vram_alloc} MB / {vram_total} MB allocated"))
            else:
                info.append(("VRAM", "CUDA not available"))
        except Exception:
            info.append(("VRAM", "PyTorch not loaded"))
        return info

    def _purge_cache(self) -> None:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                messagebox.showinfo("Cache Purged", "PyTorch GPU cache cleared. 🖤")
            else:
                messagebox.showinfo("Cache Purged", "CUDA not available — nothing to purge.")
        except Exception:
            messagebox.showwarning("Purge Failed", "PyTorch not available in this process.")


def main() -> None:
    app = SanctuaryCommandCenter()
    app.mainloop()


if __name__ == "__main__":
    main()