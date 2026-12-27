"""Calibration leaderboard statistical ranking & PNG contact-sheet exporter.

Provides:
1. Wilson score 95% lower bound (`wilson_lower_bound`) so small-N flukes don't
   outrank proven checkpoints.
2. Hybrid ranking (`hybrid_rank_score`) combining InsightFace BioSim with Wilson
   pass-rate confidence.
3. PIL contact-sheet generator (`build_contact_sheet`) for side-by-side visual
   comparison of calibration candidates.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from PIL import Image, ImageDraw, ImageOps

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from zit_path_safety import is_within, safe_base_name  # noqa: E402


def wilson_lower_bound(wins: int, total: int, z: float = 1.96) -> float:
    """Compute the Wilson score confidence interval lower bound in [0.0, 1.0]."""
    if total <= 0:
        return 0.0
    clamped = max(0, min(int(wins), int(total)))
    n = float(total)
    p = clamped / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = p + z2 / (2.0 * n)
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return max(0.0, (center - margin) / denom)


def hybrid_rank_score(wilson_score: float, mean_bio: Optional[float]) -> float:
    """Combine InsightFace mean BioSim (55%) with Wilson pass confidence (45%)."""
    if mean_bio is not None:
        return round(0.55 * float(mean_bio) + 0.45 * float(wilson_score), 4)
    return round(float(wilson_score), 4)


def build_contact_sheet(
    workspace_dir: Path,
    rows: Sequence[Dict[str, object]],
    max_candidates: int = 8,
    max_cols: int = 4,
    thumb_size: int = 384,
) -> Path:
    """Render a labelled PNG contact sheet for top calibration candidates."""
    ws_path = Path(workspace_dir).resolve()
    selected: List[tuple] = []
    for row in rows[:max_candidates]:
        files: List[Path] = []
        for f in (row.get("files") or []):
            try:
                safe_f = safe_base_name(str(f))
            except ValueError:
                continue
            cand = ws_path / safe_f
            if is_within(cand, ws_path):
                files.append(cand)
        existing = [p for p in files if p.exists() and p.is_file()][:max_cols]
        if existing:
            selected.append((row, existing))

    if not selected:
        raise ValueError("No calibration images available to export")

    cols = max(1, min(max_cols, max(len(imgs) for _, imgs in selected)))
    pad = 12
    header_h = 36
    footer_h = 22
    cell_w = thumb_size
    cell_h = thumb_size + footer_h
    band_h = header_h + cell_h + pad

    sheet_w = pad + cols * (cell_w + pad)
    sheet_h = pad + len(selected) * band_h
    sheet = Image.new("RGB", (sheet_w, sheet_h), (15, 17, 26))
    draw = ImageDraw.Draw(sheet)

    for idx, (row, imgs) in enumerate(selected, start=1):
        y0 = pad + (idx - 1) * band_h
        draw.rectangle((pad, y0, sheet_w - pad, y0 + header_h - 4), fill=(26, 30, 46))
        bio_val = row.get("mean_bio")
        bio_str = f"{float(bio_val):.4f}" if isinstance(bio_val, (int, float)) else "N/A"
        wilson_str = f"{float(row.get('wilson_score', 0.0)):.4f}"
        hybrid_str = f"{float(row.get('hybrid_score', 0.0)):.4f}"
        pass_pct = row.get("pass_pct", 0.0)
        passed = row.get("passed", 0)
        count = row.get("count", 0)
        header_txt = (
            f"#{idx} {row.get('label', 'Candidate')} | "
            f"Hybrid: {hybrid_str} | Wilson: {wilson_str} | "
            f"BioSim: {bio_str} | Pass: {pass_pct}% ({passed}/{count})"
        )
        draw.text((pad + 10, y0 + 10), header_txt, fill=(226, 232, 240))

        for col_idx, img_path in enumerate(imgs):
            x0 = pad + col_idx * (cell_w + pad)
            ty = y0 + header_h
            draw.rectangle((x0, ty, x0 + cell_w, ty + thumb_size), fill=(23, 26, 38))
            try:
                with Image.open(img_path) as im:
                    thumb = ImageOps.contain(im.convert("RGB"), (cell_w, thumb_size))
                    ox = x0 + (cell_w - thumb.width) // 2
                    oy = ty + (thumb_size - thumb.height) // 2
                    sheet.paste(thumb, (ox, oy))
            except Exception:
                draw.text((x0 + 10, ty + 10), "Unreadable", fill=(244, 63, 94))
            draw.text((x0 + 4, ty + thumb_size + 4), img_path.name[:44], fill=(148, 163, 184))

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = ws_path / f"calibration_contact_sheet_{ts}.png"
    sheet.save(out_path, format="PNG")
    return out_path
