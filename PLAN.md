# Screenshot Organizer — Feasibility & Plan

**Goal:** Automatically sort 1,000–10,000 Android screenshots into
`Duolingo / Anime / Mobile Legends / Memes / Others`, on a Windows PC, offline,
without touching originals until you're happy with the result.

**Verdict: Yes, doable — no custom model training needed.**

---

## 1. How it would work (end-to-end)

```
Phone (Android)                         PC
DCIM/Screenshots  --USB copy-->  input_screenshots/   (your copy, untouched)
                                        |
                                        v
                                 organizer (this program)
                                 1. dedupe exact duplicates (hash)
                                 2. classify each image (CLIP + OCR)
                                 3. confidence check
                                        |
                    +-------------------+--------------------+
                    v                   v                    v
              sorted/Duolingo     sorted/Anime ...    sorted/_Review/
              sorted/Mobile Legends, sorted/Memes, sorted/Others/
                                        |
                                        v
                                 report.csv  (every file, label, confidence, scores)
```

You then skim `_Review/` (the uncertain ones), fix the rules/thresholds if
needed, and only then delete the originals yourself.

## 2. Classification method — hybrid, offline

### a) CLIP zero-shot image classification (main engine)
- Uses a pre-trained model (OpenAI CLIP ViT-B/32 via `transformers`/`open-clip`).
  Compares the image to text descriptions for each category — no training data
  from you required.
- Each category gets several prompt variants, e.g.:
  - Duolingo: `"a screenshot of the Duolingo app lesson"`, `"green owl mascot language app screen"`
  - Anime: `"anime screenshot, Japanese animated cartoon character"`, `"2D anime art illustration"`
  - Mobile Legends: `"Mobile Legends Bang Bang MOBA gameplay screenshot with minimap"`, `"mobile MOBA game battle screen"`
  - Memes: `"an internet meme image with funny caption text"`, `"funny meme picture"`
  - Others: handled as *low-confidence fallback* (see §3), not a prompt — "others" isn't a visual class.
- First run downloads the model (~600 MB, one-time, needs internet once); after
  that it's fully offline and free. Runs on CPU (no GPU needed).

### b) OCR keyword boost (secondary signal)
- `rapidocr-onnxruntime` (pip-installable, no separate Tesseract binary on Windows).
- Bonus points when extracted text contains category keywords:
  - Duolingo: `duolingo`, streak, XP, lingots, lesson vocabulary
  - MLBB: `victory/defeat`, `MVP`, lord/turtle, hero names, `Mobile Legends`
  - Memes: typical caption patterns (weak signal, used gently)
- Helps where CLIP is borderline, e.g. an MLBB results screen vs. a generic game screen.

### c) Confidence gate → Review folder
- `confidence = top category score`, `margin = top1 − top2`.
- High confidence → category folder. Low confidence / small margin → `_Review/`
  with predicted label + scores in `report.csv`, so nothing is silently misfiled.
- Thresholds live in `config.yaml` and can be tuned after a test run.

## 3. Expected accuracy (honest estimate)

| Category | Expected | Why |
|---|---|---|
| Duolingo | ~95% | Very distinctive UI/mascot/colors |
| Mobile Legends | ~90% | Distinctive gameplay/results screens; OCR helps |
| Anime | ~85% | Style is clear, but anime memes blur into Memes |
| Memes | ~75–85% | "Meme" is a format/intent, not a look — hardest class |
| Others | n/a | Fallback by threshold; lands in `_Review/` when unsure |

One definition to lock before building: **an anime image used as a meme
(captioned macro) → Memes or Anime?** Recommendation: if it has meme caption
format, it goes to Memes (OCR/CLIP caption prompt wins); plain anime
frames/posters go to Anime. Easy to flip in config.

## 4. Program shape (MVP)

```
ringo_organizer/
  PLAN.md            <- this file
  README.md
  requirements.txt   # torch (CPU), transformers or open-clip, rapidocr, Pillow, pyyaml, tqdm
  config.yaml        # categories, CLIP prompts, OCR keywords, thresholds
  organize.py        # CLI entry: python organize.py <input_dir> [--move] [--dry-run]
  classifier.py      # CLIP scoring + OCR fusion + confidence gate
  report.csv         # generated: file, predicted, confidence, scores, ocr_preview
  sorted/            # generated output (copies)
    Duolingo/  Anime/  Mobile Legends/  Memes/  Others/  _Review/
```

Key behaviors:
- **Copy by default**, originals untouched. `--move` and `--dry-run` flags later.
- **Resume/cache:** results cached in a local DB/JSON keyed by file hash —
  re-runs skip done files; a 10k run that stops halfway doesn't start over.
- **Progress bar** (tqdm). CPU estimate: ~0.1–0.3 s/image → 10k images ≈ 15–45 min.
- Skips non-images, handles corrupt files by logging them to the report.
- Exact-duplicate screenshots can optionally go to `_Duplicates/`.

## 5. Build phases

| Phase | What | Output |
|---|---|---|
| 0. Sample test | You drop ~100 mixed screenshots in a test folder; run a throwaway classification to sanity-check prompts/categories | Accuracy spot-check before committing |
| 1. MVP | CLIP-only CLI, copy mode, `_Review/` gate, `report.csv`, progress + cache | Working organizer |
| 2. OCR fusion | Add RapidOCR keyword boost + tuned thresholds | Better MLBB/Duolingo borderline cases |
| 3. Evaluate & tune | You label a small sample (~20–50/class) from `_Review/`; adjust prompts/thresholds; measure accuracy | `eval` summary, tuned `config.yaml` |
| 4. Optional polish | GUI/folder-picker, `adb pull` one-click import from phone, duplicate finder, date subfolders | Only if wanted |

## 6. Risks & mitigations

| Risk | Mitigation |
|---|---|
| Large first-time install (PyTorch CPU ~200 MB, model ~600 MB) | One-time; pinned in `requirements.txt`; documented in README |
| Memes vs Anime overlap is subjective | Locked definition (§3) + `_Review/` + config-tunable priority |
| "Others" has no visual identity | Confidence threshold → `Others`/`_Review`, never forced |
| Misclassification → data loss | Copy-not-move default, dry-run mode, originals untouched |
| Slow on 10k images | Batching, caching/resume, skip-already-done |

## 7. Alternatives considered (and why rejected)

- **Cloud vision API (GPT/Gemini):** best raw accuracy, but per-image cost at
  10k scale + uploads your screenshots. Rejected per offline choice; can be a
  Phase-4 fallback for `_Review/` only if you ever want it.
- **Train your own classifier:** needs hundreds of labeled images/class and
  retraining — overkill when zero-shot CLIP already fits these categories.
- **Filename/EXIF heuristics:** Android screenshot names are just timestamps — no signal.
- **On-phone app:** limited models, slower, harder to review/correct. PC copy wins.

## 8. What I need from you to start

1. Approval of the Memes-vs-Anime rule in §3 (or your preferred rule).
2. A test folder: copy ~100 screenshots (mixed categories) to e.g.
   `C:\Users\Admiin\Documents\projects\ringo_organizer\test_input\`
   — or I build Phase 1 first and you test with the real folder.
3. Confirm: category names exactly as `Duolingo, Anime, Mobile Legends, Memes, Others`?

---

# V3 — more categories + few-shot personalization (built)

Status: implemented and shipped (few-shot model V7, 10 categories with
Games/Films added in V5; `train_fewshot.py` only saves a head that beats
zero-shot on held-out folds). The proposal below is kept as the record of
the design rationale.

**Question:** will (1) adding app categories (YouTube, FB, …) and
(2) few-shot personalization improve accuracy? **Yes — they fix different
error classes, and they compound.** Evidence from the real runs:

- `Others` is the largest residual bucket (732 filed in v2) and is
  heterogeneous: random samples contained a Java code snippet, a Google
  Docs school form, a TikTok profile page, YouTube Studio/channel pages,
  a Facebook group page, a browser SIM-registration page.
- A Mobile Legends **"Social / In-Game Friends"** screen sits in Others —
  MLBB's non-gameplay screens (profile, friends, hero select) don't match
  the gameplay prompts. Only examples teach those.
- V1's Duolingo folder was polluted with school/education screenshots —
  exactly the kind of personal boundary ("school docs ≠ Duolingo") that
  ~35 labeled examples per class draws sharply.

## Proposed taxonomy (9 + residual)

Keep: `Duolingo, Anime, Mobile Legends, Memes` ·
Add: `YouTube, Facebook, TikTok, School/Code` · Keep residual `Others`
(browser pages, settings, chats, photos, misc). Every new category must
clear a minimum-size bar (≳2% of library ≈ 50 files) or it folds back
into Others — each category costs labels and adds a confusion surface.

**Precedence rule needed (container vs content)** — decide once, then
label consistently. Proposed default: *if app chrome/UI dominates the
frame → app category; if content fills the frame (video/photo/meme
macro) → content category.* Examples: YouTube channel page → YouTube;
YouTube Shorts with full-screen anime scene → Anime; FB post containing
a meme image → Memes if the meme fills the post, Facebook if it's mostly
feed UI. Few-shot labels encode the user's actual calls on borderline
cases; inconsistent labels cap the ceiling no matter the model.

## Why each helps

1. **App categories (cheap, do first):** app UIs are the most visually
   distinctive classes in the library (YouTube red/white layout, FB
   header, TikTok profile grid vs. code logos). Zero-shot prompts for
   these should be strong (~90% on pure app screens). Bigger win is
   indirect: app screenshots stop leaking into Anime/Memes/Duolingo via
   embedded avatars/thumbnails, and Others' prompts stop competing with
   everything.
2. **Few-shot personalization (biggest gain, needs labels):** a linear
   probe / prototype classifier on CLIP embeddings, trained on ~25–45
   labeled screenshots per category. Typical gain on a personal library:
   **+10–20 points** on subjective/small classes (Memes format, MLBB
   non-gameplay screens, Duolingo-vs-school-docs boundary). Diminishing
   returns past ~50/class.

## Phases

| # | Phase | Effort | Output |
|---|---|---|---|
| A | **Embedding cache**: one CLIP pass storing 512-d image embeddings (+ existing OCR cache) keyed by file hash. After this, prompt/category/threshold experiments recompute scores in seconds — no more 58-min re-runs. | ~30–40 min compute, once (~5 MB storage) | `embeddings.npz` |
| B | **Taxonomy + zero-shot v3 prompts** for YouTube/Facebook/TikTok/School-Code; evaluate prompt-only scores from cached embeddings | 1 session | v3 zero-shot predictions |
| C | **Labeling**: script mines a stratified candidate pool (all of `_Review`, low-confidence files, randoms per predicted folder, oversampled Others) into `label_pool/`; user drags ~25–45/class into `labeled/<Category>/` | ~20–40 min user time | labeled set (~250–400 imgs) |
| D | **Train + honest evaluation**: prototypes / kNN / logistic regression on embeddings; stratified 80/20 CV ×3 seeds comparing zero-shot vs few-shot vs blend; per-class precision/recall report. Adopt fusion only if it wins held-out. | 1 session | eval report, chosen model + blend weight |
| E | **Apply**: re-decide all 2,405 from cached embeddings+OCR (minutes), write `sorted_v3/`, spot-check transition groups like v2 | ~5 min compute | `sorted_v3/` |

## Risks / mitigations

- **Label bias** if user only labels mistakes → stratified randoms included.
- **Inconsistent labels** on container-vs-content cases → rule above +
  label the ambiguous types deliberately, not accidentally.
- **Category creep** → minimum-size bar; Messenger/chats fold into
  Facebook or Others unless volume says otherwise.
- **Overclaiming gains** → Phase D gates adoption on held-out numbers,
  not vibes; spot-check transitions after Phase E like we did for v2.

**Open decisions:** (1) taxonomy above OK? (2) labels/class: 25 (faster)
or 40 (better)? (3) container-vs-content precedence default as proposed?
