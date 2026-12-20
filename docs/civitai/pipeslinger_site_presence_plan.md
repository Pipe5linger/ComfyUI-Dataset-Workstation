# PipeSlinger — CivitAI Site Presence & Gallery Curation Plan

**Storefront:** `PipeSlinger` (`#21 Creators (Z-Image)` · 220 downloads · 11 likes · 4 followers · 4 badges · GitHub linked)
**Flagship Listing:** [`3087259` — Vespera Caligo — Original Photorealistic Character (ZIT)](https://civitai.com/models/3087259/vespera-caligo-original-photorealistic-character-zit)
**Status:** Drafted (Stages 1–3 complete — awaiting `push` / `commit` / `publish it` approval before any live site edits)

---

## 1. Upgraded `PipeSlinger` Profile Bio

**Issue caught in live bio:** `Creator of ComfyUI Dataset Workstation —an open-source, model-agnostic node...` has a spacing bug (`—an` instead of `— an` or clean punctuation) and buries the Z-Image-Turbo focus.

### Recommended Paste-Ready Bio (Plain-Text / CivitAI-Safe)

Creator of ComfyUI Dataset Workstation — an open-source, model-agnostic node suite for building clean, high-consistency LoRA datasets. Shipping original photorealistic character LoRAs trained for Z-Image-Turbo (ZIT), with transparent settings, honest showcase notes, and full creator credits on every release. Source & workflows on GitHub.

### Alternate Ultra-Short Bio (If character limit is tight)

Creator of ComfyUI Dataset Workstation — open-source dataset curation for LoRA training. Original photorealistic Z-Image-Turbo (ZIT) character LoRAs with verified settings & full credits. GitHub linked below.

---

## 2. Gallery Curation & Ordering Plan (`3087259` — Vespera Caligo)

### Recommended Gallery Order

1. **Image #1 (Cover — PG / SFW Close-Up Portrait):** Sharpest head-and-shoulders close-up portrait of Vespera. Strong face framing survives small CivitAI feed thumbnails, drives higher click-through rate (CTR), and remains visible on default `civitai.com` browse.
2. **Image #2 (Half-Body Natural Light / Studio):** Demonstrates olive skin micro-pores, 3B/3C corkscrew curls, and natural hourglass silhouette without heavy retouching.
3. **Image #3 (Full-Body Editorial Wardrobe):** Full-body street or outdoor outfit shot proving consistent proportions, anatomy, and wardrobe separation.
4. **Image #4 (Alternate Lighting / Evening Mood + Optional R/X Proof on `civitai.red`):** Rain-streaked cafe/tungsten-vs-blue evening scene to show lighting versatility. Keep R/X-rated proof strictly on `civitai.red`.

### Dual-Card Sync Checklist (`civitai.com` vs `civitai.red`)

| Surface | Current Live State | Action Needed Before / At Publish |
| :--- | :--- | :--- |
| **`civitai.red`** | Title updated, zero-Markdown description live, verified credits live. **Only 2 tags persisted** (`PHOTOREALISTIC`, `Z-IMAGE-TURBO`). | Add the **10 missing autocomplete tags**: `character`, `original character`, `woman`, `portrait`, `realistic`, `curly hair`, `olive skin`, `brunette`, `hazel eyes`, `hourglass` → click **Save**. |
| **`civitai.com`** | Pre-filled title + clean description waiting on Bobby. | Pick **Image #1 (PG close-up cover)** → verify all 12 tags are selected via autocomplete → click **Save**. |

---

## 3. Tag & Naming Standard (Current & Upcoming LoRAs)

### Title Format (Human-Readable, Zero Underscores)

`<Character Name> — Original Photorealistic Character (ZIT)`

- Current: `Vespera Caligo — Original Photorealistic Character (ZIT)`
- Upcoming: `Amy — Original Photorealistic Character (ZIT)` *(exact surname/subtitle optional once finalized)*
- Future style/helper LoRAs: `<Descriptor Name> — <Purpose> (ZIT)`

### Standard 12-Tag Stack (Core + Discovery)

- **Core (always include, 3–4 tags):** `character`, `photorealistic`, `z-image-turbo`, `original character`
- **Subject / Framing (3–4 tags):** `woman`, `portrait`, `realistic`, `hourglass` (or body-type tag matching the character)
- **Identity / Discovery (4 tags — customize per character):**
  - *Vespera:* `curly hair`, `olive skin`, `brunette`, `hazel eyes`
  - *Amy (placeholder template):* swap in Amy's exact verified hair color/texture, eye color, skin tone, and signature vibe tags from her training dataset.

> **CivitAI UI Note:** Always select each tag from the **autocomplete dropdown** and confirm the tag chip renders before saving—typing comma-separated tags in bulk can drop unrecognized tags (as happened on `civitai.red`).

---

## 4. Recommended Reddit Launch Angle (Draft — Real Reddit Markdown)

- **Primary Subreddit:** `r/StableDiffusion` (or `r/comfyui` for a dataset-pipeline-first angle)
- **Recommended Flair:** `Workflow Included` (on `r/comfyui`) or `Model Showcase` / `LoRA` (on `r/StableDiffusion`)
- **Anti-Spam Check:** No ALL CAPS clickbait, no filename underscores, lead with concrete training/settings numbers and the open-source workstation workflow.

### Title Options

- **Option A (`r/comfyui` — Builder Angle):** `Built an open-source ComfyUI dataset workstation and trained a 192 MB Z-Image-Turbo character LoRA (settings + prompt notes included)`
- **Option B (`r/StableDiffusion` — Showcase Angle):** `Vespera Caligo — Original photorealistic character LoRA for Z-Image-Turbo (8 steps, CFG 1.0, train_text_encoder: false notes)`

### Body Draft (Reddit Markdown)

### What I Built
I released **Vespera Caligo**, an original photorealistic character LoRA trained for **Z-Image-Turbo (ZIT)** using my open-source **ComfyUI-Dataset-Workstation** pipeline.

### Key Specs
- **Checkpoint:** `Vespera_ZIT_v3.safetensors` (`192.15 MB`, `bf16`)
- **Training:** `3,000` steps / `12` epochs (`train_text_encoder: false`)
- **Inference:** `8` steps · `CFG 1.0` · `euler` / `simple` · LoRA strength `1.0`
- **Trigger word:** `vespera`

### Practical Takeaway (`train_text_encoder: false`)
Because the text encoder wasn't fine-tuned, `vespera` carries the identity in the diffusion weights. Short, natural-language scene descriptions work best—and on wide full-body shots, lightly reinforcing key traits (olive skin, hazel-green almond eyes, jet-black spiral curls) keeps likeness locked.

### Links & Credits
- **CivitAI:** [Vespera Caligo — Original Photorealistic Character (ZIT)](https://civitai.com/models/3087259/vespera-caligo-original-photorealistic-character-zit)
- **Credits:** Full attribution for all third-party ZIT helper LoRAs used in dataset curation is listed directly on the CivitAI page.

Happy to share workflow details or answer questions about ZIT character dataset curation.

---

## 5. Critic Pre-Flight Checklist

- [x] **CivitAI Formatting Gate:** Zero raw Markdown in the profile bio and listing description (`vespera_caligo_listing.md`).
- [x] **Reddit Formatting Gate:** Valid Markdown (`###`, `**`, `-`, backticks, `[label](url)`).
- [x] **Attribution Gate:** Creator credits preserved from `vespera_caligo_listing.md`; unverified profile (`crypswolf69`) remains unlinked.
- [x] **Accuracy Gate:** `3,000` steps, `12` epochs, `192.15 MB`, `8` steps, `CFG 1.0`, `euler`/`simple`, `train_text_encoder: false` all match `vespera_caligo_listing.md`.
- [x] **CTR / Community Gate:** PG head-and-shoulders cover image plan set for `civitai.com`, readable no-underscore titles, 12 autocomplete tags documented.
- [x] **Honesty Gate:** Original character (OC) disclaimer and FaceDetailer note included; zero unverified claims.
