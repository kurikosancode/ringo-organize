# Ringo Sorter + Drive Manager — User Guide

Two companion desktop apps (Linux Mint / Windows, offline-first):

- **Ringo Sorter** (`~/projects/ringo-organize`) — sorts phone screenshots/videos/files on your
  PC with CLIP AI into category folders, lets you review/search/retrain, and uploads to Drive.
- **Drive Manager** (`~/projects/drive-manager`) — plans and executes Drive cleanup
  (audit → dry-run plan → execute → undo), routes uploads to accounts/folders, and
  renames/sorts files already on Drive.

```text
Phone ──copy folder──▶ Ringo Classify ──▶ sorted output (local)
                          │                     │
                          ├─▶ Review / Search   └─▶ Upload (Drive Manager bridge)
                          │                               │
                          └─▶ Labeler → Train (new model) └─▶ Drive: Ringo/<Category>/…
Drive ──▶ Drive Manager: audit → plan → preview → execute → undo (if needed)
```

---

## Where do I do what? (quick matrix)

| I want to… | Go to |
|---|---|
| Sort a new phone folder (screenshots) | **Ringo → Classify tab** |
| Sort videos / other files too | **Ringo → Classify** (Include videos / Include other files) |
| Try sorting without copying anything | **Ringo → Classify → Dry run** |
| Fix unsure/wrong classifications | **Ringo → Review tab** |
| Audit the worst files inside a category | **Ringo → Review → Worst in Category** |
| Find near-duplicate bursts | **Ringo → Review → Near Duplicates** mode |
| Put a file in a folder that has no category | **Ringo → Review → ＋ New Folder…** |
| Find files by meaning / OCR text / filename | **Ringo → Search tab** |
| Label examples to improve the model | **Labeler** (standalone, or via Train workflow below) |
| Retrain the model | **Ringo → Train tab** |
| Upload the sorted folder to Drive | **Ringo → Classify → Upload to Drive Now** (or tick upload-after-classify) |
| Upload a folder *as-is* (no sorting) | **Ringo → Classify → Upload unsorted instead** + destination, or **Drive Manager → Routing → Local PC upload** |
| Check Drive already has everything | **Ringo → Identify → ✓ Check Integrity** |
| Rename files already on Drive to the pattern | **Ringo → ✎ Rename Drive Files** or **Drive Manager → Drive tab** sort |
| See what's using Drive storage / folder sizes | **Drive Manager → Drive tab** (directory tree) + quota header |
| Clean up Drive (dupes, junk, loose files…) | **Drive Manager → Plan & Execute tab** |
| Reorganize an existing Drive folder (rename / by-year) | **Drive Manager → Drive tab → Generate/Execute Sort Plan** |
| Undo a Drive Manager run | **Drive Manager → Undo tab**, or the `logs/` undo command in the run output |
| Decide which account/folder uploads go to | **Drive Manager → Routing tab** (`routing.yaml` rules/overrides) |
| Change storage limits / upload defaults | `~/projects/drive-manager/routing.yaml` → `upload_options:` |
| Clean old sorted output off this PC | **Ringo → Classify → Clean Output…** |

---

# Part 1 — Ringo Sorter

## Launching

- Desktop shortcut **Ringo Sorter** (Linux) / `app_gui.py` (`python3 app_gui.py`).
- Always run it with the project venv so dependencies are found:
  `~/projects/ringo-organize/.venv/bin/python app_gui.py`
- First real classification downloads the CLIP model (~600 MB, once); after that it is fully offline.
- **☾ Dark / ☀ Light** button (top right) toggles theme; light is the default. Settings dialog also has the toggle.

## Classify tab (the main workflow)

**Fields**

| Field | Meaning |
|---|---|
| New screenshots folder | Your PC copy of the phone folder (recursive — subfolders included) |
| Sorted output folder | Where category folders are created (default `sorted_future/`) |
| Trained model | Few-shot model `.npz` (default `fewshot_model_v7.npz`) |

**Options**

- **Dry run** — classify + report only; copies nothing (videos aren't transcoded either).
- **Include videos** — 3 frames per video (10/50/90%), majority vote → one category folder; frames kept in `_frames/` for audit.
- **Include other files** — audio/documents/archives/code/installers sorted by type into `03_Audio_Music`, `04_Documents_PDFs`, `07_Archives`, `08_Code_Data`, `05_Spreadsheets`, `06_Presentations`, `09_Installers`, `10_Other_Unsorted`.
- **Upload to Google Drive after classifying** — runs Drive Manager's bridge right after sorting.
- **☁ Upload Output to Drive Now** — uploads an already-sorted folder without re-classifying (shows local size first; the bridge prints the exact `STORAGE_NOTICE` per account during the run).
- **Drive Manager account** — *(routing rules)* uses `routing.yaml` per category, or force the whole run to one account.
- **Video compression** — Drive-only transcoding at upload (local originals stay untouched):
  Smallest (CRF 28, ≤720p) · Balanced (CRF 23, ≤1080p) · High quality (CRF 18, original size).
  Audio is always copied untouched. Encoder: **Auto** (NVENC → VAAPI → CPU x264), **GPU**, or **CPU**.
  Only videos >10 MB are transcoded; results are cached under `drive-manager/compressed_cache/`.
- **Drive file names** — how files are named on Drive: Original name · Date + name · **Category + date + name** (default, e.g. `Anime_2026-07-24_Screenshot_….jpg`) · Sequential (`Anime_001_…`). Dates come from filename → EXIF/video metadata → file mtime, in that order.
- **✓ Check Integrity** — read-only local-vs-Drive comparison (expected/present/missing/mismatch/extras per folder) using your current account/pattern/filter settings.
- **✎ Rename Drive Files** — renames *already-uploaded* files to the selected pattern (metadata only, no re-upload; logged for reversal).
- **Upload categories** — uncheck to skip a category (or Type folders) entirely for this run.
- **Skip extensions / Skip in category** — e.g. `.mp4` globally, or `Anime:.mp4` to skip videos in Anime only (`;` separates category entries).
- **By year / By month** — adds `YYYY[/MM]` levels under each Drive category folder.
- **Max run GB** — aborts the run if it would upload more than this (post-compression). The 90% quota guard (per-account limits in `routing.yaml`) always applies.
- **Upload unsorted instead** — bypasses sorting entirely: uploads the *input* folder as-is, tree preserved, to **Drive destination** (blank = `Imports/<folder name>`). Untick Upload-to-Drive and this does nothing.
- **Limit images** — first N images only (quick trials).
- **Clean Output…** — deletes the output folder's contents (shows count/size first, keeps `report.csv` + `review_decisions.csv`). Never touches your input folder.

## Review tab

Three modes (segmented control):

- **Review Queue** — files the model was unsure about (`_Review/`), with hint line (top pick, runner-up, reason).
- **Worst in Category** — lowest-confidence files already filed in the chosen category (pick 🡒 combo), for auditing misfiles.
- **Near Duplicates** — embedding groups (cosine ≥ 0.95) over the current output; needs cached embeddings for these files (`embeddings.py <output>`), otherwise it explains the zero.

| Key | Action |
|---|---|
| 1–9 | Assign to that category (8 = School, 9 = Films) |
| V | Video Diary |
| O | Others |
| T | Trash (moves to `_Trash/` — nothing is deleted here) |
| Enter | Accept the model's prediction |
| L | Leave it and move on |
| U | Undo last move |
| Q | Quit & save (`report.csv` updated, decisions logged) |

Videos show as a 3-frame filmstrip. **＋ New Folder…** creates any custom folder (persisted via `.review_folders.json` + auto-discovered folders) and files the current item there — custom folders upload to `Share/<folder name>` on Drive (name-matched ones like BES/Camera merge into their existing Share subfolders; `_Trash` never uploads). **Manage Folders…** renames/removes/re-pins them.

## Search tab

Searches the newest sorted output. **Semantic** = CLIP text-to-image by meaning (uses `embeddings_cache.npz`; files without cached embeddings are skipped). **OCR text** and **Filename** search `report.csv` (OCR preview included). Double-click a result (or *Open Selected*) opens the file. Semantic indexing hashes the output folder first — progress shows in the status line.

## Train tab + Labeler (improving the model)

1. Run the standalone labeler: `python3 labeler_gui.py --queue uncertain`
   (queues: `uncertain` = lowest-margin first, `review`, `sample`, `memes`, `all`).
   Keys: `1–9` categories (8 = School/Code, 9 = Others), `F` Films, `0` Skip, `T` Trash, `U` Undo, `Q` Quit. Progress auto-saves.
2. Back in Ringo's **Train** tab, a 💡 banner appears once ≥25 labels are newer than the last model.
3. **▶ Train Model** embeds new labels, retrains (Others excluded from the head), and only saves the new model if it beats zero-shot on held-out folds — check the validation table in the log. Optionally also classify a folder with the new model.

## Settings (⚙)

Default trained-model path for the Classify tab, and the light/dark toggle.

## CLI quick reference (Ringo)

```bash
.venv/bin/python organize.py <input> [-o OUT] [--dry-run] [--move] [--limit N] [--ocr] [--backend mock]
.venv/bin/python embeddings.py <folder> -o embeddings_cache.npz   # backfill embeddings (search/dupes/train)
.venv/bin/python classify_videos.py --input <folder> -o <output> [--dry-run]
.venv/bin/python classify_files.py --input <folder> -o <output> [--dry-run]
.venv/bin/python find_near_duplicates.py <sorted-folder>
.venv/bin/python make_label_set.py        # mine a labeling pool from the last run
.venv/bin/python labeler_gui.py --queue uncertain
.venv/bin/python tests/test_*.py          # or: .venv/bin/python -m unittest discover -s tests
```

## Android app (`android/`)

On-device sorting with the same model (Int8 ONNX CLIP tower + V7 blend): pick input/output
folders (SAF), Scan, Classify All — copies land in `RingoSorted/<Category>/` with a `report.csv`;
originals untouched. It uses the 10 image categories only (no Video Diary/type folders/compression).

## Troubleshooting (Ringo)

- **Review tab empty after sorting?** Reopen the app or switch tabs — it reloads when `report.csv` changes.
- **Near Duplicates / Semantic search finds 0?** Those files need embeddings: run `embeddings.py <sorted-folder>`.
- **“Drive Manager not found”** — it must be at `~/projects/drive-manager` or set `DRIVE_MANAGER_DIR`.
- **Upload refused (storage)?** The run would exceed the 90% quota guard (or your Max run GB / per-account limit in `routing.yaml`). Free space or raise the limit.
- **Tkinter missing (Linux)?** `sudo apt install python3-tk` (and use the venv python for everything else).

---

# Part 2 — Drive Manager

## Launching

- Desktop shortcut **Drive Manager**, or from `~/projects/drive-manager`:
  `~/projects/ringo-organize/.venv/bin/python drive_manager_gui.py`
  (its launcher script uses its own `.venv` if present, else system `python3`).
- Header: pick **Account**, see quota (email/usage/last-audit), **Refresh quota**, **Run audit (read-only)** (writes `reports/<account>/inventory_*.csv`), **Audit ALL accounts**.

## Tabs

### Plan & Execute — Drive cleanup plans
Pick a plan type (Venv/junk purge, Duplicate projects, Exact duplicates, Loose root files by type, Topic organizing, New top-level folders, Shared-folder shortcuts, Empty-folder sweep) → **Generate dry-run plan** → preview in the tree → **Execute selected plan…** (re-verifies live, confirm dialog). Execute writes an undo log; **Undo tab** reverses a run (trash is recoverable ~30 days). Cross-account routing plans have their own generate/execute buttons here.

### Ringo tab
One-flow bridge between the apps: **Run Ringo organizer**, **Organize + generate upload plan**, **Generate upload plan**, and execute a bridge plan — all honoring `routing.yaml` destinations and your account override. (Most people just upload from Ringo's Classify tab instead.)

### Routing tab
- Routing table + override form (**Add / update override**, delete): per-folder destinations (account + target folder + action) that win over rules.
- **Local PC -> cloud upload**: Add folder… / Add files… → Generate local upload plan → Execute. Preserves your folder tree under each destination; unmatched folders become review rows until you assign them an override (or pick a destination in Ringo's unsorted mode).

### Undo tab
Pick an apply log → **Undo selected run…** restores trashed items and moves moved files back.

### Drive tab — see and tidy what's actually on Drive
- **Directory tree** (from the latest audit inventory): top folders with file counts/sizes, second level expandable; loose root files grouped under `(root files)`. **Refresh Directory** reloads the newest inventory. Double-click a folder to use it as the sort root.
- **Rename/Sort**: Folder + Pattern (Category + date + name / Date + name / Original / Sequential) + By year/month → **Generate Sort Plan** (dry-run CSV) → **Execute Sort Plan…** — metadata-only rename/move with an undo log. Re-running is idempotent.
- **Shared-with-me folders:** tick **Include shared (Editor only)** to include other-owned files in a sort plan; execute capability-checks every file and skips Viewer-only ones (renaming originals affects the owner — the safe alternative is the *Shared-folder shortcuts* plan type, which mirrors shared folders as shortcuts in your own drive). Uploads into a shared folder work the same way: name it as the destination (Ringo unsorted destination or DM Local upload) — the bridge preflights write permission and refuses Viewer-only targets before uploading anything.

### Share map — where everything is (after the Dec 2026 cleanup)

Final top-level structure of the **arnocodev `Share` folder** (file counts from the latest audit):

| Folder | Files | What's in it |
|---|---|---|
| `Codes/` | 13,371 | Cylab, Stuff, Coding_Projects, LeetCode Progress, Cybersecurity (folded in). Duplicate deps inside projects are intentional — excluded from dedupe |
| `_Duplicates_ToReview/` | 3,344 | Exact + visually-identical duplicate extras quarantined during cleanup (Editor can't trash others' files) — **delete these from the owner account (main) when ready** |
| `Memes/` | 3,111 | Meme images/videos (incl. former `Funny/`), loose files grouped by year, similar-scene bursts in `<date> - Memes (N files)` group folders |
| `Anime/` | 2,558 | Anime screenshots/art (incl. Anime Reference, Anime SS kept as-is), loose screenshots grouped by year |
| `Games/` | 1,981 | Games incl. Osu, Mobile Legends (renamed from Ml), MMR Squad; loose screenshots grouped by year |
| `_Duplicates_ToReview (Phase1-2)/` | 1,800 | Earlier quarantine batch (Phase 1/2 extras), same deal — **delete from the owner account (main) when ready** |
| `School/` | 1,614 | BulSU, BES, BES Projects, School, Laco, CP, Japanese, Laco Project, Print; loose top-level docs grouped by year |
| `Files_by_Type/` | 1,077 | Type folders lifted from Unsorted (audio/docs/sheets/slides/code/archives/installers) |
| `Edit/` | 924 | Archive (Old Edits), Assets (PS CC 2019, music/SFX), Projects (Edits/Edit Files), Captures, Icons, Thumbnail Ideas, ScreenRecord Low; loose base files grouped by year |
| `Social/` | 703 | YouTube / Facebook / TikTok / Messenger screenshots, loose files grouped by year per app |
| `Memories/` | 673 | Camera, Travel, SoundRecorder, Remini, Trips, Food, Scenery, Kuya; `Memories/Camera` loose photos grouped by year |
| `Old/` | 627 | Camera, Standard Recordings, My Pictures, Old Random; loose base files and `Old/Camera` grouped by year |
| `Unsorted/` | 394 | **Only `Ringo/_Review/` remains** — unsorted review files awaiting manual sorting in Ringo |
| `Gym Progress/` | 321 | Loose files grouped by year |
| `Personal/` | 226 | Ringo Others + Gina/really-random customs; loose base files grouped by year |
| `Films/` | 177 | Live-action film/TV stills & clips (new), grouped by year |
| `Duolingo/` | 115 | Duolingo screenshots (new), grouped by year |
| `Moral Manual/` | 113 | Thumbnails (merged), Edit, Assets; loose base files grouped by year |
| `Phone Stuff/` | 113 | compressed vids + phone customs; loose base files grouped by year |
| `Projects/` | 107 | TLE, MAPEH, Theo Images, Project, Laco Projects; loose base files grouped by year |
| `Life Journal/` | 83 | Video diary + Important vids; loose base files grouped by year |
| `Life Yearly Progress/` | 39 | 2025/2026 progress |
| `Drawings/` | 30 | Drawing customs merged in; loose drawings grouped by year |
| `Apk/` | 26 | Installers incl. Other Apps; loose base files grouped by year |
| `Schedule/` | 25 | Schedules + Yearly Plan; loose base files grouped by year |
| `2026/` | 1 |  |

Reports for every executed phase live in `drive-manager/reports/` (plan CSVs) and
`drive-manager/logs/` (undo JSONLs: `drive_simplify_*.jsonl`, `rename_ringo_*.jsonl`),
plus a `drive_organize_<date>.md` copy in the Drive `Share/` root. This guide is also
kept in the Share root itself as `Share/USER_GUIDE.md` (refreshed after each phase).

### Visual duplicates & grouping (Dec 26)

- **Whole-Share visual scan** (`drive-manager/src/visual_dupes.py`, reports
  `visual_share_2026-12-26*`): 16,548 image/video thumbnails hashed (pHash/dHash/color).
  **Visually identical** extras required phash ≤4 **and** a pixel check (mean abs diff ≤3 at
  128px, ≤3% strongly-changed pixels) — this rejects meme-caption variants and burst frames
  that share a hash. 2,520 extras (~1.6 GB) were trashed, or quarantined to
  `_Duplicates_ToReview/` when arnocodev (Editor) could not delete the owner's file.
- **Similar scenes** (burst shots, near-identical frames, sequential-name bursts) were never
  deleted — 2,724 files were grouped into 363 `<date> - <label> (N files)` subfolders inside
  their existing parent folder. Very large template clusters (>20 files, e.g. static game
  frames) are report-only in the visual clusters CSV.
- **Pass 2 (borderline identical):** member-to-member pairs with a relaxed pixel gate
  (MAD ≤6 when ≤1% of pixels differ, plus same-name-core matching) caught re-saved/
  re-uploaded copies pass 1 spared — 904 more extras trashed/quarantined. `Games/Osu/`
  skin internals are excluded (animation frames/assets repeat per skin by design), as
  is `Codes/`. One poster-identical video pair kept on purpose: “Intro with sfx clip”
  vs “Intro without sfx clip” differ in audio, not frames.
- **By-year grouping — where loose files went:** loose base files from `Memes/`, `Anime/`,
  `Games/`, `Social/*`, `Films/`, `Duolingo/`, `Old/Camera/`, `Memories/Camera/`,
  `Drawings/`, `Personal/`, `Projects/`, `Phone Stuff/`, `Life Journal/`,
  `Moral Manual/`, `Old/`, `Edit/`, `Apk/`, `Schedule/`, loose `School/` docs, and
  `Gym Progress/` were moved into `<folder>/<year>/` (filename date first; Drive
  createdTime is Dec 2026 for most batch-uploaded files, so it is only a fallback).
  So each folder's base now shows only year subfolders, subject subfolders, and
  group folders. **Intentionally still loose:** `Share/` root (this guide +
  `drive_organize` reports), `Anime/Anime SS/` (curated screenshots kept as a
  subject folder), institution folders under `School/`, `Games/Osu/` skin folders,
  and `Codes/`. Manual moves after Dec 26 can add loose files again; the table
  above always reflects the latest audit. Group folders and subject folders
  (Anime SS, Osu, institutions) were not split.
- **Empty folders:** on Dec 26, 92 empty folders (no file descendants — mostly shells
  left behind after moves/folds, e.g. old `Edit Files` / `BES Projects` / `Funny`
  source folders and BulSU course shells) were removed: 61 trashed, 31 other-owned
  ones moved into `_Duplicates_ToReview/` (Editor can't trash others' files) to be
  deleted with it from the main account. Kept on purpose: `Codes/` internals
  (mostly `.git/objects` directory structure) and quarantine subfolder shells.
- **Videos** were matched on poster frames + duration only (no frame sampling).
- Still manual: delete both `_Duplicates_ToReview/` folders from the owner (main) account when ready,
  and sort the remaining files in `Unsorted/Ringo/_Review/` in Ringo Sorter.

## Upload options & limits (`routing.yaml`)

Defaults live under `upload_options:` — both GUIs and the CLI read them; GUI/CLI flags win per run:

```yaml
upload_options:
  disabled_categories: []        # categories to skip entirely
  skip_extensions: []            # e.g. [.mp4] everywhere
  skip_category_extensions: {Anime: [.mp4]}
  by_year: false
  by_month: false
  storage_limit_pct: 90          # block runs projected past 90% of quota
  account_limits_pct: {Kurikooo: 85}
  max_run_gb: null               # per-run cap (null = none)
```

## Safety model (both apps)

- **Plans first:** every destructive Drive action starts as a dry-run CSV in `reports/` — read it before executing.
- **Execute = verify + confirm:** rows are re-checked live, then need `--execute --confirm` (GUI confirm dialog).
- **Undo logs:** every execute writes JSONL to `logs/`; Undo restores from it.
- **Local originals are never moved/deleted** by uploads; deletions on Drive go to Trash (~30 days).

## CLI quick reference (Drive Manager)

```bash
# from ~/projects/drive-manager (use Ringo's venv python if system python lacks deps)
python3 -m src.ringo_bridge plan --sorted-dir ../ringo-organize/sorted_future
python3 -m src.ringo_bridge upload --plan <csv>                 # verify only (dry-run)
python3 -m src.ringo_bridge upload --plan <csv> --execute --confirm --workers 4 --crf 28 --encoder auto
python3 -m src.ringo_bridge check  --sorted-dir <sorted> --target-account Kurikooo
python3 -m src.ringo_bridge rename --sorted-dir <sorted> --target-account Kurikooo --by-year
python3 -m src.local_upload --input <folder> --target-folder "Archive/2026" --target-account main
python3 -m src.drive_sort plan --inventory reports/<acct>/inventory_<d>.csv --account <acct> --root Ringo/Anime --by-year
python3 -m src.drive_sort execute --plan <csv> --execute --confirm
python3 -m src.undo --log logs/<run>.jsonl --execute --confirm
python3 -m unittest discover -s tests
```

## Where things live on disk

| Path | What |
|---|---|
| `ringo-organize/sorted_future/` (or your chosen output) | Local sorted mirror + `report.csv` + `_frames/` |
| `ringo-organize/embeddings_cache.npz` | CLIP embeddings by file hash (search/dupes/train) |
| `ringo-organize/labeled/<Category>/` | Your training labels (+ `_Trash/` delete-list) |
| `ringo-organize/fewshot_model_*.npz` | Trained models (V7 is current default) |
| `drive-manager/routing.yaml` | Rules, overrides, upload-option defaults |
| `drive-manager/reports/` | Plan CSVs + audit inventories |
| `drive-manager/logs/` | Execute/undo logs (ringo, rename, sort, apply) |
| `drive-manager/compressed_cache/` | Transcoded video cache for uploads |

## End-to-end examples

**Monthly phone dump:** copy DCIM/Screenshots → Ringo Classify (account = Kurikooo, upload ticked) → Review tab to fix `_Review` → Search if you need something later → uploads land in `Ringo/<Category>/` on Drive, videos compressed, names patterned. Clean the local output with **Clean Output…** when you're done (report kept).

**Archive a folder untouched:** Drive Manager → Routing → Local PC upload → Add folder… → assign destination override → generate → execute. Or from Ringo: Classify → tick *Upload unsorted instead*, set destination, tick upload.

**Tidy an existing Drive folder:** Drive Manager → audit if stale → Drive tab → Refresh Directory → double-click folder → pattern + By year → Generate Sort Plan → read the log → Execute Sort Plan. Wrong result? The sort log in `logs/` records old→new for reversal.
