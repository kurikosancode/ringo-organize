# Ringo Organizer

Sorts thousands of Android screenshots (and videos) into category
folders — Duolingo, Anime, Games, Films, Memes, YouTube, Facebook,
TikTok, School/Code, Others — on your PC or phone, offline and free,
originals untouched by default. See `PLAN.md` for the full design and
**`USER_GUIDE.md`** for step-by-step usage of both apps.

## Setup (one time)

Requires Python 3.10+. First run downloads the CLIP model (~600 MB,
needs internet once); after that everything works offline.

```powershell
python -m pip install -r requirements.txt
# Optional OCR keyword boost:
python -m pip install rapidocr-onnxruntime
```

**Linux:** the same commands with `python3` (plus `python3-tk` for the
GUIs, and `ffmpeg` for video frame extraction). The `.bat` launchers
below are Windows-only — on Linux run e.g. `python3 app_gui.py`,
`python3 labeler_gui.py`, or `python3 organize.py <folder>` directly.
Use a Python 3.10–3.12 venv for the torch wheels.

## Unified desktop app (recommended)

Double-click **`Ringo Organizer.bat`** on the Desktop — one
window, three tabs: **Classify** (embed + classify future folders
with the trained model), **Train** (swipe labeling into `labeled/`,
then retrain), and **Review** (manually organize `_Review` in place).

## GUI (easiest)

Double-click **`Ringo Organizer.bat`** on the Desktop
(or run `python app_gui.py`). In the **Classify** tab, pick your
screenshots folder and output, press **Classify Folder**, and watch
the log + progress bar. The old standalone `gui.py` (zero-shot sorter)
is retired — zero-shot batch runs are still available via the
`organize.py` CLI below. GUI work runs as cancellable subprocesses,
so **Cancel** stops a run cleanly.

## V3: few-shot personalization (categories + your labels)

Taxonomy (10): Duolingo, Anime, **Games** (Mobile Legends + other games),
**Films**, Memes, YouTube, Facebook, TikTok, School/Code, Others.
Precedence: app UI dominates → app category; content fills the frame →
content category.

```powershell
python make_label_set.py                      # mine label_pool/ (611 candidates)
# COPY ~25 true examples per category into labeled/<Category>/
# (see label_pool/LABELING_INSTRUCTIONS.txt; skip ones you can't decide)
python embeddings.py labeled -o embeddings_cache.npz   # backfill embeddings
python train_fewshot.py                       # honest CV: zero-shot vs few-shot vs blend
python classify_v3.py                         # apply winner to library -> sorted_v3/ (minutes, from cache)
```

`embeddings.py <folder>` caches CLIP embeddings by file hash — after the
one-time pass, prompt/category/threshold changes no longer need a
58-minute model re-run. `train_fewshot.py` only saves a model if it
beats zero-shot prompting on held-out folds of your labels.

**Images that fit no category:** skip them in labeling (only clear
examples train the model; never force junk into Others). **Trash:**
copy files you don't care about into `labeled\_Trash\` instead — it's a
delete list, not a trained class; `classify_v3.py` routes matches to
`sorted_v3\_Trash\` for bulk deletion review (nothing is ever deleted
for you). `python find_near_duplicates.py sorted_v2` writes
`near_duplicates.csv` (embedding-similar burst/repeat groups) so you can
prune redundant copies the same way.

## Labeler GUI (swipe-style, easiest labeling)

Double-click **`Ringo Labeler.bat`** on the Desktop (or
`python labeler_gui.py --queue memes` / `--queue all`). One big image
at a time; tap a category button or press its number key
(1 Duolingo · 2 Anime · 3 MLBB · 4 Memes · 5 YouTube · 6 Facebook ·
7 TikTok · 8 School · 9 Others · 0 Skip · T Trash · U Undo · Q Quit).
Choices copy into `labeled/<Category>/` and progress auto-saves
(`labeler_progress.json`) so you can close and resume anytime.

## GUI for future folders (classify new screenshots)

Double-click **`Ringo Classify New.bat`** on the Desktop. Pick the new
folder (copied from your phone) and an output folder, keep the trained
model (`fewshot_model_v7.npz`), press **Classify Folder**. It embeds
only new images (cached afterward), applies the trained model, and
shows live progress + log. Originals are copied, never moved/deleted.
Use **Open Output** / **Open Report** to review results. For an
adversarial check, enable **Dry run** first.

## CLI usage

1. Connect your Android phone, copy the screenshots folder to your PC, e.g.
   `DCIM/Screenshots` → `C:\Users\Admiin\Pictures\Screenshots` (a copy you can delete later).
2. Trial run on the first 20 images:

   ```powershell
   python organize.py C:\Users\Admiin\Pictures\Screenshots --limit 20
   ```

3. Full run (copies into `sorted\` next to where you run it):

   ```powershell
   python organize.py C:\Users\Admiin\Pictures\Screenshots
   ```

Output:

```
sorted/
  Duolingo/  Anime/  Games/  Films/  Memes/  YouTube/  Facebook/
  TikTok/  "School and Code"/  Others/
  _Review/            <- unsure images, skim these and move misfiles by hand
  report.csv          <- every file: predicted label, confidence, scores, reason
  .organizer_cache.json
```

Skim `_Review/`, spot-check `report.csv`, then delete your copied source
folder yourself. Originals on the phone are never touched by this tool.

## Handy options

| Flag | Effect |
|---|---|
| `--limit N` | Process only the first N images (quick trial) |
| `--dry-run` | Classify + report, copy/move nothing |
| `--move` | Move instead of copy (only once you trust it) |
| `--ocr` | Add OCR keyword boost (needs `rapidocr-onnxruntime`) |
| `-o DIR` | Output folder (default `./sorted`) |
| `--no-cache` | Re-run the model instead of reusing cached scores |
| `--backend mock` | Filename-hint classifier for tests/demo (no model needed) |

## Tuning

Edit `config.yaml` — categories, CLIP prompts, OCR keywords, and the
confidence thresholds (`review_threshold`, `review_margin`) that decide
what lands in `_Review/`. Re-running after a threshold/keyword change
reuses cached CLIP scores, so it's fast.

**Memes vs Anime rule (current):** a captioned meme macro goes to Memes;
a plain anime frame/poster goes to Anime. If you'd rather have all
anime-style images in Anime, remove the meme-caption prompts' precedence
by editing the Memes prompts/keywords in `config.yaml`.

## Run the tests (no model download needed)

```powershell
python -m pytest tests -q
# or, without pytest:
python tests/test_organizer.py
```

## Notes / limitations

- **V2 tuning** (from analyzing a real 2,405-file run): prompts are
  specific per category (Duolingo = owl/lesson-path UI only, Memes =
  caption-format descriptions, Others enumerates app-screenshot types);
  CLIP probabilities are temperature-calibrated (`softmax_temperature`
  in `config.yaml`, calibrated so ~20–25% of borderline files honestly
  land in `_Review/` instead of being confidently misfiled); with
  `--ocr`, keyword bonuses plus top/bottom meme-caption position
  detection help MLBB/Duolingo/meme-macro cases. Changing prompts,
  model, or temperature invalidates the cache automatically.
- Expected accuracy: Duolingo ~95%, Mobile Legends ~90%, Anime ~85%,
  Memes ~75–85%. The `_Review/` folder + `report.csv` exist precisely so
  mistakes are visible, not silent.
- **Few-shot personalization is built** (V7 model shipped): label
  ~25–45 screenshots/category and `train_fewshot.py` trains a small head
  on CLIP embeddings (learns *your* screens), adopted only if it beats
  zero-shot on held-out folds. See `PLAN.md`.
- Speed on CPU: roughly 0.1–0.3 s/image → 10,000 images ≈ 15–45 min.
  Progress is shown, and the cache lets an interrupted run resume.
- Exact-duplicate screenshots are reported as `duplicate` and only the
  first copy is filed.
