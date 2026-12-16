"""Declarative appearance policy for training caption hygiene.

Allows character profiles to toggle per-trait handling ("omit" vs "describe")
for hair, makeup, glasses, jewelry, and nails without hand-maintaining regex.
"""

from __future__ import annotations

import re
from typing import Dict, Optional, Tuple

DEFAULT_APPEARANCE_POLICY: Dict[str, str] = {
    "hair": "omit",
    "makeup": "describe",
    "glasses": "describe",
    "jewelry": "describe",
    "nails": "omit",
}

TRAIT_STRIP_PATTERNS: Dict[str, Tuple[str, ...]] = {
    "hair": (
        r"\b(?:(?:jet[- ]black|dark|chestnut|brown|blonde|red|auburn|silver|wavy|curly|straight|shoulder[- ]length|long|short|voluminous|spiral|corkscrew|braided|ponytail|updo)\s+)*hair(?:style)?(?:\s+(?:parted|falling|cascading|pulled)[^,]*)?",
        r"\b(?:no\s+)?bangs\b",
        r"\b(?:fine\s+interwoven\s+)?(?:electric[- ])?indigo\s+highlights\b",
    ),
    "makeup": (
        r"\b(?:smoky\s+(?:black\s+)?)?eyeliner\b",
        r"\beyeshadow\b",
        r"\blipstick\b",
        r"\blip\s+gloss\b",
        r"\bmascara\b",
        r"\bblush\b",
        r"\bfoundation\b",
        r"\bcontour\b",
        r"\bmakeup\b",
        r"\bsmoky\s+eyes?\b",
        r"\bcosmetics?\b",
    ),
    "glasses": (
        r"\b(?:reading\s+|sun|wire[- ]rimmed\s+|round\s+|thick[- ]rimmed\s+)?glasses\b",
        r"\beyeglasses\b",
        r"\bspectacles\b",
        r"\bsunglasses\b",
    ),
    "jewelry": (
        r"\b(?:(?:gold|silver|diamond|pearl|delicate|chunky)\s+)*(?:necklace|earrings?|bracelet|ring|pendant|choker|anklet|jewelry|jewellery)\b",
    ),
    "nails": (
        r"\b(?:(?:manicured|painted|polished|glossy|matte|red|black|nude|natural|long|short|buffed|acrylic|french)\s+)*nails?\b",
        r"\bmanicure\b",
        r"\bnail\s+polish\b",
    ),
}


def resolve_policy(policy: Optional[Dict[str, str]]) -> Dict[str, str]:
    """Merge a partial policy dict onto DEFAULT_APPEARANCE_POLICY."""
    resolved = dict(DEFAULT_APPEARANCE_POLICY)
    if isinstance(policy, dict):
        for key, val in policy.items():
            if key in resolved and str(val).strip().lower() in ("omit", "describe"):
                resolved[key] = str(val).strip().lower()
    return resolved


def apply_appearance_policy(caption: str, policy: Optional[Dict[str, str]]) -> str:
    """Strip phrases for traits marked 'omit' in policy and normalize punctuation."""
    text = str(caption or "")
    if not text.strip():
        return ""
    resolved = resolve_policy(policy)
    for trait, mode in resolved.items():
        if mode != "omit":
            continue
        for pat in TRAIT_STRIP_PATTERNS.get(trait, ()):
            text = re.sub(pat, "", text, flags=re.IGNORECASE)

    text = re.sub(r",\s*,+", ",", text)
    text = re.sub(r"^\s*,\s*", "", text)
    text = re.sub(r"\s*,\s*$", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
