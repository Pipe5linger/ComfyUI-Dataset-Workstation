"""Pure-Python caption coverage & Phase 2 statistical budget analyzer.

Scans written captions across six variety axes (view, angle, lighting,
setting, outfit, expression) plus the ZIT Phase 2 hosiery/sheer <=10% budget.
Zero GPU, zero network, zero database dependencies.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Set

MODE_BUCKETS = "buckets"
MODE_VARIETY = "variety"
HOSIERY_CAP_PCT = 10.0


def _compile_keywords(*phrases: str) -> re.Pattern:
    """Compile keyword phrases into a word-boundary regex tolerant of spaces/hyphens/underscores."""
    parts: List[str] = []
    for phrase in phrases:
        tokens = [re.escape(p) for p in re.split(r"[\s\-_]+", phrase.lower().strip()) if p]
        if tokens:
            parts.append(r"[\s\-_]+".join(tokens))
    return re.compile(r"\b(?:" + "|".join(parts) + r")\b", re.IGNORECASE)


_HOSIERY_RX = _compile_keywords(
    "stockings",
    "tights",
    "pantyhose",
    "fishnets",
    "sheer",
    "thigh-high",
    "thigh highs",
    "garter",
)


@dataclass(frozen=True)
class BucketDef:
    id: str
    label: str
    rx: re.Pattern
    core: bool = False


@dataclass(frozen=True)
class AxisDef:
    id: str
    label: str
    mode: str
    buckets: Tuple[BucketDef, ...]
    want: int = 0
    hint: str = ""


def _b(bid: str, label: str, words: Sequence[str], core: bool = False) -> BucketDef:
    return BucketDef(id=bid, label=label, rx=_compile_keywords(*words), core=core)


AXES: Dict[str, AxisDef] = {
    "view": AxisDef(
        id="view",
        label="Camera view",
        mode=MODE_BUCKETS,
        hint="Which side of the subject the set shows",
        buckets=(
            _b("frontal", "frontal", ("front view", "frontal", "facing the camera", "facing camera", "facing forward", "looking at the camera", "looking at the viewer"), core=True),
            _b("three_quarter", "three-quarter", ("three quarter", "three quarters", "3/4 view", "3/4", "quarter view", "angled toward", "slightly turned", "head turned"), core=True),
            _b("profile", "profile", ("profile", "side view", "from the side", "side on", "looking to the side", "sideways"), core=True),
            _b("from_behind", "from behind", ("from behind", "back view", "rear view", "back to the camera", "seen from behind", "facing away", "over the shoulder", "over her shoulder", "over his shoulder")),
        ),
    ),
    "angle": AxisDef(
        id="angle",
        label="Camera height",
        mode=MODE_BUCKETS,
        hint="Eye level only narrows perspective generalization",
        buckets=(
            _b("eye_level", "eye level", ("eye level", "eye height", "straight on", "head on")),
            _b("low", "low angle", ("low angle", "from below", "looking up at", "worms eye", "upward angle")),
            _b("high", "high angle", ("high angle", "from above", "looking down at", "downward angle")),
            _b("overhead", "overhead", ("overhead", "top down", "birds eye", "directly above")),
        ),
    ),
    "lighting": AxisDef(
        id="lighting",
        label="Lighting",
        mode=MODE_BUCKETS,
        hint="A single light source bakes into the character trigger",
        buckets=(
            _b("daylight", "daylight", ("daylight", "natural light", "sunlight", "sunny", "bright day", "sunlit", "outdoor light"), core=True),
            _b("indoor", "indoor light", ("indoor lighting", "artificial light", "lamp", "lamplight", "ceiling light", "warm indoor", "candlelight"), core=True),
            _b("golden", "golden hour", ("golden hour", "sunset", "sunrise", "dusk", "warm light", "warm glow")),
            _b("studio", "studio light", ("studio lighting", "studio light", "softbox", "ring light", "flash", "strobe", "evenly lit")),
            _b("night", "night / low light", ("night", "nighttime", "at night", "dark", "dim", "low light", "moonlight", "neon", "shadowy")),
            _b("backlit", "backlit / rim", ("backlit", "back lit", "rim light", "rim lighting", "silhouette", "against the light")),
            _b("overcast", "soft / overcast", ("overcast", "cloudy", "diffused light", "soft light", "in the shade", "grey sky", "gray sky")),
        ),
    ),
    "setting": AxisDef(
        id="setting",
        label="Setting",
        mode=MODE_BUCKETS,
        hint="Where the subject is placed across the dataset",
        buckets=(
            _b("indoor", "indoor", ("indoors", "indoor", "inside", "room", "bedroom", "living room", "kitchen", "bathroom", "office", "interior", "hallway", "couch", "sofa", "bed"), core=True),
            _b("outdoor", "outdoor", ("outdoors", "outdoor", "outside", "garden", "park", "forest", "field", "mountain", "nature", "trees", "grass", "sky"), core=True),
            _b("urban", "urban / street", ("street", "city", "urban", "sidewalk", "alley", "building", "downtown", "rooftop", "cafe", "shop")),
            _b("studio_bg", "studio / plain backdrop", ("plain background", "white background", "grey background", "gray background", "black background", "studio backdrop", "seamless background", "neutral background")),
            _b("water", "beach / water", ("beach", "ocean", "sea", "pool", "poolside", "lake", "river", "shore", "sand")),
            _b("vehicle", "vehicle", ("car", "inside a car", "vehicle", "train", "bus", "motorcycle", "driver seat", "passenger seat")),
        ),
    ),
    "outfit": AxisDef(
        id="outfit",
        label="Outfit",
        mode=MODE_VARIETY,
        want=3,
        hint="One outfit across the set gets learned as part of the subject",
        buckets=(
            _b("casual", "casual", ("casual", "t-shirt", "tshirt", "tee", "jeans", "hoodie", "sweater", "sweatshirt", "shorts", "tank top", "blouse", "cardigan", "leggings")),
            _b("formal", "formal", ("formal", "suit", "blazer", "tuxedo", "gown", "evening dress", "cocktail dress", "shirt and tie", "necktie", "dress shirt")),
            _b("dress", "dress / skirt", ("dress", "skirt", "sundress", "minidress", "maxi dress")),
            _b("swim", "swimwear / lingerie", ("bikini", "swimsuit", "swimwear", "lingerie", "bra", "underwear", "panties", "bodysuit", "corset")),
            _b("sport", "sportswear", ("sportswear", "athletic", "gym", "workout", "yoga pants", "sports bra", "tracksuit", "jersey", "running shorts")),
            _b("outerwear", "outerwear", ("coat", "jacket", "trench coat", "parka", "raincoat", "scarf", "leather jacket", "puffer")),
            _b("uniform", "uniform / costume", ("uniform", "costume", "armor", "armour", "robe", "kimono", "cosplay", "apron", "scrubs")),
            _b("nude", "nude", ("nude", "naked", "topless", "undressed", "bare chest", "no clothes", "unclothed")),
        ),
    ),
    "expression": AxisDef(
        id="expression",
        label="Expression",
        mode=MODE_VARIETY,
        want=2,
        hint="A single expression trains a mask instead of a living face",
        buckets=(
            _b("neutral", "neutral", ("neutral expression", "blank expression", "expressionless", "calm expression", "relaxed expression")),
            _b("smile", "smiling", ("smiling", "smile", "grinning", "grin", "cheerful", "happy")),
            _b("laugh", "laughing", ("laughing", "laugh", "giggling", "beaming")),
            _b("serious", "serious", ("serious", "stern", "frowning", "frown", "intense expression", "determined", "smirk", "smirking")),
            _b("surprise", "surprised", ("surprised", "shocked", "wide eyed", "mouth open", "gasping", "astonished")),
            _b("pensive", "pensive / sad", ("pensive", "thoughtful", "sad", "melancholy", "wistful", "somber", "sombre", "crying")),
        ),
    ),
}


def scan_caption(text: str) -> Dict[str, Set[str]]:
    """Return {axis_id: set(bucket_ids)} matched in a single caption."""
    hits: Dict[str, Set[str]] = {aid: set() for aid in AXES}
    if not text:
        return hits
    for aid, axis in AXES.items():
        for bucket in axis.buckets:
            if bucket.rx.search(text):
                hits[aid].add(bucket.id)
    return hits


def _build_advice(
    total: int,
    captioned: int,
    uncaptioned: int,
    axes_out: List[dict],
    phase2_budget: dict,
) -> List[dict]:
    """Generate honest, actionable advice items from analyzed coverage."""
    if total == 0:
        return [{"tone": "info", "text": "No images in pool yet — variety readout appears once renders exist."}]
    if captioned == 0:
        return [{"tone": "info", "text": "No captions written yet — run JoyCaption or check .txt sidecars to measure variety."}]

    notes: List[dict] = []
    if uncaptioned > 0:
        notes.append({
            "tone": "info",
            "text": f"{uncaptioned} of {total} images have no caption yet — coverage below reflects only the {captioned} captioned images.",
        })

    if phase2_budget["hosiery_over_budget"]:
        notes.append({
            "tone": "warn",
            "text": (
                f"Phase 2 hosiery/sheer budget exceeded: {phase2_budget['hosiery_count']}/{captioned} "
                f"({phase2_budget['hosiery_pct']:.1f}% > {HOSIERY_CAP_PCT:.0f}% cap)."
            ),
        })

    if captioned < 5:
        notes.append({
            "tone": "info",
            "text": f"Only {captioned} captioned images — too small a sample to call axes missing yet.",
        })
        return notes

    for axis in axes_out:
        if axis["mode"] == MODE_BUCKETS:
            missing = axis["missing_core"]
            if missing:
                notes.append({
                    "tone": "warn",
                    "text": f"No {' or '.join(missing)} mentioned in captions ({axis['label'].lower()}).",
                })
            elif axis["present"] == 0:
                notes.append({
                    "tone": "info",
                    "text": f"{axis['label']}: no caption mentions this axis yet (unmeasured).",
                })
            elif axis["present"] == 1:
                only = next(b["label"] for b in axis["buckets"] if b["count"] > 0)
                notes.append({
                    "tone": "warn",
                    "text": f"{axis['label']}: every matching caption describes only '{only}' — {axis['hint'].lower()}.",
                })
        else:
            if axis["present"] == 0:
                notes.append({
                    "tone": "info",
                    "text": f"{axis['label']}: no caption mentions this axis yet (unmeasured).",
                })
            elif axis["present"] < axis["want"]:
                named = [b["label"] for b in axis["buckets"] if b["count"] > 0]
                notes.append({
                    "tone": "warn",
                    "text": (
                        f"Only {axis['present']} {axis['label'].lower()} type"
                        f"{'' if axis['present'] == 1 else 's'} across the set ({', '.join(named)}) — "
                        f"{axis['hint'].lower()}."
                    ),
                })

    thin = [
        (a["label"], b["label"])
        for a in axes_out
        for b in a["buckets"]
        if b["thin"]
    ]
    if thin:
        sample = ", ".join(f"{lbl} ({ax.lower()})" for ax, lbl in thin[:4])
        notes.append({
            "tone": "info",
            "text": f"Mentioned only once: {sample} — a single image is rarely enough to generalize.",
        })

    if not any(n["tone"] == "warn" for n in notes):
        notes.append({"tone": "info", "text": "Captions show healthy variety across measured axes."})

    notes.sort(key=lambda n: 0 if n["tone"] == "warn" else 1)
    return notes


def analyze_captions(items: Sequence[dict]) -> dict:
    """Analyze caption coverage & Phase 2 hosiery budget over [{'filename', 'caption'}, ...]."""
    pool = list(items or [])
    total = len(pool)
    captioned_items = [
        (str(it.get("filename") or ""), str(it.get("caption") or "").strip())
        for it in pool
        if str(it.get("caption") or "").strip()
    ]
    captioned = len(captioned_items)
    uncaptioned = total - captioned

    counts: Dict[str, Dict[str, int]] = {
        aid: {b.id: 0 for b in axis.buckets} for aid, axis in AXES.items()
    }
    members: Dict[str, Dict[str, List[str]]] = {
        aid: {b.id: [] for b in axis.buckets} for aid, axis in AXES.items()
    }
    hosiery_filenames: List[str] = []

    for fname, cap in captioned_items:
        hits = scan_caption(cap)
        for aid, bids in hits.items():
            for bid in bids:
                counts[aid][bid] += 1
                if fname:
                    members[aid][bid].append(fname)
        if _HOSIERY_RX.search(cap):
            if fname:
                hosiery_filenames.append(fname)

    axes_out: List[dict] = []
    for aid, axis in AXES.items():
        rows: List[dict] = []
        for b in axis.buckets:
            n = counts[aid][b.id]
            rows.append({
                "id": b.id,
                "label": b.label,
                "count": n,
                "core": b.core,
                "thin": (0 < n <= 1) and (captioned >= 8),
                "filenames": members[aid][b.id],
            })
        present = sum(1 for r in rows if r["count"] > 0)
        axes_out.append({
            "id": axis.id,
            "label": axis.label,
            "mode": axis.mode,
            "hint": axis.hint,
            "want": axis.want,
            "buckets": rows,
            "present": present,
            "missing_core": [r["label"] for r in rows if r["core"] and r["count"] == 0],
        })

    hosiery_count = len(hosiery_filenames)
    hosiery_pct = round((hosiery_count / captioned) * 100.0, 1) if captioned > 0 else 0.0
    phase2_budget = {
        "hosiery_count": hosiery_count,
        "hosiery_pct": hosiery_pct,
        "hosiery_cap_pct": HOSIERY_CAP_PCT,
        "hosiery_over_budget": (captioned >= 10) and (hosiery_pct > HOSIERY_CAP_PCT),
        "hosiery_filenames": hosiery_filenames,
    }

    advice = _build_advice(total, captioned, uncaptioned, axes_out, phase2_budget)
    return {
        "total": total,
        "captioned": captioned,
        "uncaptioned": uncaptioned,
        "axes": axes_out,
        "phase2_budget": phase2_budget,
        "advice": advice,
    }
