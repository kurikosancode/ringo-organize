#!/usr/bin/env python3
"""Swipe-style labeling GUI for the screenshot organizer.

Shows ONE image at a time (large). Press a category button or key:
  1 Duolingo   2 Anime   3 Mobile Legends   4 Memes   5 YouTube
  6 Facebook   7 TikTok  8 School/Code      9 Others  0 Skip
  T = Trash    U = Undo  Q = Quit
Choices COPY the file into labeled/<Category>/ (originals untouched).
Progress is kept in labeler_progress.json so closing/reopening resumes.

Usage:
  python labeler_gui.py                 # all hard_pool + topup + pool files
  python labeler_gui.py --queue memes   # only Memes/Anime/Films hard files
  python labeler_gui.py --queue review  # V5 _Review files (Memes/TikTok first)
  python labeler_gui.py --queue empty   # only classes with <25 labels
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

try:
    import tkinter as tk
    from tkinter import messagebox, ttk
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"Tkinter unavailable: {exc}")

from PIL import Image, ImageDraw, ImageOps, ImageTk

from theme import FONT_MONO, apply_theme

PROJECT_DIR = Path(__file__).resolve().parent
UI_FONT = "Segoe UI" if sys.platform.startswith("win") else "DejaVu Sans"
LABELED_DIR = PROJECT_DIR / "labeled"
PROGRESS_FILE = PROJECT_DIR / "labeler_progress.json"
POOL_DIRS = ["hard_pool", "label_pool_topup", "label_pool"]

# (key, category label name in labeled/, display text)
# V5: Mobile Legends merged into Games (old MLBB labels are pooled into
# Games at train time); Films added for live-action stills.
# RULE (UI-wins): if TikTok/YouTube/FB UI is visible -> that app, even if
# the video content is code/anime. No app UI + full-frame scene -> content
# category (Anime / Memes / Films / Games).
ACTIONS = [
    ("1", "Duolingo", "1 Duolingo"),
    ("2", "Anime", "2 Anime"),
    ("3", "Games", "3 Games"),
    ("4", "Memes", "4 Memes"),
    ("5", "YouTube", "5 YouTube"),
    ("6", "Facebook", "6 Facebook"),
    ("7", "TikTok", "7 TikTok"),
    ("8", "School/Code", "8 School"),
    ("9", "Others", "9 Others"),
    ("f", "Films", "F Films"),
    ("0", None, "0 Skip"),
    ("t", "_Trash", "T Trash"),
]
FOLDER_FOR = {
    "Duolingo": "Duolingo",
    "Anime": "Anime",
    "Games": "Games",
    "Mobile Legends": "Mobile Legends",
    "Memes": "Memes",
    "YouTube": "YouTube",
    "Facebook": "Facebook",
    "TikTok": "TikTok",
    "School/Code": "School and Code",
    "Others": "Others",
    "Films": "Films",
    "_Trash": "_Trash",
}


def load_config():
    from organize import load_config as _load
    return _load(PROJECT_DIR / "config.yaml")


def labeled_counts() -> dict:
    counts = {}
    if LABELED_DIR.is_dir():
        for d in LABELED_DIR.iterdir():
            if d.is_dir():
                counts[d.name] = sum(1 for f in d.iterdir() if f.is_file())
    return counts


def is_labeled(path: Path) -> bool:
    """True if a file with this exact name already sits in any labeled/ folder."""
    if not LABELED_DIR.is_dir():
        return False
    return any((LABELED_DIR / sub / path.name).exists()
               for sub in LABELED_DIR.iterdir() if sub.is_dir())


def _parse_scores(text: str) -> dict:
    scores = {}
    for part in (text or "").split(";"):
        if ":" not in part:
            continue
        key, value = part.split(":", 1)
        try:
            scores[key.strip()] = float(value)
        except ValueError:
            continue
    return scores


def collect_review_queue(extensions, limit_focus: int | None = None):
    """Latest run's _Review files ordered for Memes/TikTok correction.

    Returns [(path, hint)] sorted with predicted Memes/TikTok files first,
    then files where either is a strong runner-up, then the rest. Files
    already present in labeled/ (same filename) are excluded. Uses the
    classification output with the newest report.csv.
    """
    from review_gui import latest_sorted_dir

    base = latest_sorted_dir(PROJECT_DIR)
    if base is None:
        return []
    report = base / "report.csv"
    if not report.is_file():
        return []
    rows = list(csv.DictReader(report.open(newline="", encoding="utf-8")))
    review_dir = base / "_Review"
    by_name = {}
    for path in review_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in extensions:
            by_name.setdefault(path.name, path)

    def priority(row):
        scores = _parse_scores(row.get("scores", ""))
        predicted = row.get("predicted", "")
        meme = scores.get("Memes", 0.0)
        tiktok = scores.get("TikTok", 0.0)
        if predicted in ("Memes", "TikTok"):
            return (0, -max(meme, tiktok), row["filename"])
        focus = max(meme, tiktok)
        if focus >= 0.15:
            return (1, -focus, row["filename"])
        return (2, -focus, row["filename"])

    picked = []
    for row in sorted((r for r in rows if r["folder"] == "_Review"), key=priority):
        path = by_name.get(row["filename"])
        if path is None or is_labeled(path):
            continue
        scores = _parse_scores(row.get("scores", ""))
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        top = ranked[0][0] if ranked else row.get("predicted", "?")
        runner = ranked[1] if len(ranked) > 1 else ("", 0.0)
        hint = (f"_Review · model={top} {row.get('confidence', '?')} "
                f"· runner={runner[0]} {runner[1]:.2f} "
                f"· Memes {scores.get('Memes', 0):.2f} · TikTok {scores.get('TikTok', 0):.2f}")
        picked.append((path, hint))
        if limit_focus is not None and len(picked) >= limit_focus:
            break
    return picked


def collect_sample_queue(extensions, source_dir: Path | None = None):
    """Balanced, confidence-prioritized samples from a classified output.

    Mirrors make_label_set.py without copying a pool folder: take every
    _Review file, the lowest-confidence files from each predicted folder,
    and a deterministic random sample from each folder. Already-labeled
    filenames are excluded by the caller/UI session.
    """
    from review_gui import latest_sorted_dir

    base = source_dir or latest_sorted_dir(PROJECT_DIR)
    if base is None:
        return []
    report = Path(base) / "report.csv"
    if not report.is_file():
        return []
    rows = list(csv.DictReader(report.open(newline="", encoding="utf-8")))
    by_name = {}
    for path in Path(base).rglob("*"):
        if path.is_file() and path.suffix.lower() in extensions:
            by_name.setdefault(path.name, path)

    import random as _random
    rng = _random.Random(42)
    chosen: dict[str, dict] = {}

    def add(selected):
        for row in selected:
            if row.get("filename"):
                chosen[row["filename"]] = row

    add([r for r in rows if r.get("folder") == "_Review"])
    others = [r for r in rows if r.get("folder") == "Others"]
    rng.shuffle(others)
    add(others[:180])
    folders = sorted({r.get("folder", "") for r in rows} - {"", "_Review", "Others", "_Trash"})
    for folder in folders:
        folder_rows = [r for r in rows if r.get("folder") == folder]
        lowest = sorted(folder_rows,
                        key=lambda r: float(r.get("confidence") or 1.0))[:25]
        add(lowest)
        shuffled = list(folder_rows)
        rng.shuffle(shuffled)
        add(shuffled[:25])

    picked = []
    for name in sorted(chosen):
        path = by_name.get(name)
        if path is None:
            continue
        row = chosen[name]
        hint = (f"sample · v46 folder={row.get('folder', '?')} "
                f"· predicted={row.get('predicted', '?')} "
                f"· conf={row.get('confidence', '?')}")
        picked.append((path, hint))
    return picked


def collect_uncertain_queue(extensions, limit_focus: int = 300,
                            source_dir: Path | None = None):
    """Latest run's files by ascending decision margin (most uncertain
    first) — labeling these teaches the model the most per example."""
    from review_gui import latest_sorted_dir

    base = Path(source_dir) if source_dir else latest_sorted_dir(PROJECT_DIR)
    if base is None:
        return []
    report = base / "report.csv"
    if not report.is_file():
        return []
    rows = list(csv.DictReader(report.open(newline="", encoding="utf-8")))
    by_name = {}
    for path in base.rglob("*"):
        if path.is_file() and path.suffix.lower() in extensions \
                and "_frames" not in path.parts:
            by_name.setdefault(path.name, path)

    def _num(row, key):
        try:
            return float(row.get(key) or 1.0)
        except ValueError:
            return 1.0

    ranked = sorted(
        (r for r in rows if r.get("filename")
         and r.get("folder") not in ("", "_Trash")),
        key=lambda r: (_num(r, "margin"), _num(r, "confidence")))
    picked, seen = [], set()
    for row in ranked:
        name = row["filename"]
        if name in seen:
            continue
        path = by_name.get(name)
        if path is None or is_labeled(path):
            continue
        seen.add(name)
        hint = (f"uncertain · {row.get('predicted', '?')} "
                f"margin={row.get('margin', '?')} "
                f"conf={row.get('confidence', '?')} · was {row.get('folder', '?')}")
        picked.append((path, hint))
        if len(picked) >= limit_focus:
            break
    return picked


def collect_queue(mode: str, extensions):
    """Ordered candidate files for the given queue mode.

    Returns [(path, hint)] where hint is a short string like the source
    subfolder ('Memes candidate' / 'YouTube__vs__TikTok') shown in the UI.
    Already-labeled files (same filename in labeled/) are excluded.
    """
    if mode == "review":
        return collect_review_queue(extensions)
    if mode == "sample":
        return collect_sample_queue(extensions)
    if mode == "uncertain":
        return collect_uncertain_queue(extensions)
    items = []
    seen_names = set()
    for pool_name in POOL_DIRS:
        pool = PROJECT_DIR / pool_name
        if not pool.is_dir():
            continue
        for path in sorted(pool.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in extensions:
                continue
            if path.name in seen_names or is_labeled(path):
                continue
            seen_names.add(path.name)
            hint = _hint_for(path, pool_name)
            items.append((path, hint))
    if mode == "all":
        return items
    if mode == "memes":
        return [it for it in items if "meme" in it[1].lower()
                or "anime" in it[1].lower()
                or "film" in it[1].lower()]
    if mode == "empty":
        pool = [it for it in items]
        return pool  # caller filters by counts at runtime via skip-empty logic
    return items


def _hint_for(path: Path, pool_name: str) -> str:
    rel = path.relative_to(PROJECT_DIR / pool_name)
    parts = rel.parts
    if pool_name == "hard_pool" and len(parts) > 1:
        raw = parts[0].replace("__vs__", " vs ").replace("_", " ")
        return f"hard: {raw} | v3: {path.name.split('__', 1)[0]}"
    if pool_name == "label_pool_topup" and len(parts) > 1:
        return f"maybe {parts[0]}"
    return pool_name


class LabelerApp:
    def __init__(self, root, queue: list, mode: str):
        self.root = root
        self._embedded = not isinstance(root, tk.Tk)
        if not self._embedded:
            root.title("Screenshot Labeler — look, tap a category, done")
            root.geometry("1000x760")
        self.queue = queue
        self.mode = mode
        self.index = 0
        self.done = {}  # filename -> chosen label (or None for skip)
        self.history = []  # (index, chosen_label) for undo
        self._photo = None
        self._load_progress()
        self._build_ui()
        self._show_current()

    # ------------------------------------------------------------- state
    def _load_progress(self):
        if PROGRESS_FILE.exists():
            try:
                data = json.loads(PROGRESS_FILE.read_text(encoding="utf-8"))
                self.done.update(data.get("done", {}))
            except (json.JSONDecodeError, OSError):
                pass
        # resume at first unlabeled item
        while self.index < len(self.queue) and \
                self.queue[self.index][0].name in self.done:
            self.index += 1

    def _save_progress(self):
        try:
            PROGRESS_FILE.write_text(
                json.dumps({"done": self.done}), encoding="utf-8")
        except OSError:
            pass

    # ---------------------------------------------------------------- UI
    def _rebuild_queue(self, mode: str):
        extensions = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
        try:
            config = load_config()
            extensions = {e.lower() for e in config.get(
                "image_extensions", [".png", ".jpg", ".jpeg"])}
        except Exception:
            pass
        self.mode = mode
        self.queue = [it for it in collect_queue(mode, extensions)
                      if it[0].name not in self.done]
        self.index = 0
        self.history = []
        self._show_current()

    def _build_ui(self):
        queue_bar = ttk.Frame(self.root, padding=(8, 8, 8, 0))
        queue_bar.pack(fill="x")
        ttk.Label(queue_bar, text="Queue:").pack(side="left", padx=4)
        self.queue_var = tk.StringVar(value=self.mode)
        ttk.Combobox(queue_bar, textvariable=self.queue_var, width=16,
                     state="readonly",
                     values=["review", "sample", "uncertain", "memes", "all",
                             "empty"]).pack(side="left", padx=4)
        ttk.Button(queue_bar, text="Rebuild Queue",
                   command=lambda: self._rebuild_queue(self.queue_var.get())).pack(side="left", padx=4)
        ttk.Label(queue_bar,
                  text="review = latest _Review · sample = balanced picks · uncertain = lowest margin first",
                  style="Muted.TLabel").pack(side="left", padx=6)

        top = ttk.Frame(self.root, padding=8)
        top.pack(fill="x")
        self.progress_var = tk.StringVar(value="")
        ttk.Label(top, textvariable=self.progress_var,
                  font=(UI_FONT, 11, "bold")).pack(side="left")
        self.counts_var = tk.StringVar(value="")
        ttk.Label(self.root, textvariable=self.counts_var,
                  style="Muted.TLabel").pack(fill="x", padx=8, pady=(0, 2))

        self.hint_var = tk.StringVar(value="")
        ttk.Label(self.root, textvariable=self.hint_var,
                  style="Muted.TLabel").pack(pady=(2, 0))

        self.canvas = tk.Canvas(self.root, bg="#111111", highlightthickness=1,
                                highlightbackground="#3a4150",
                                highlightcolor="#3a4150")
        self.canvas.pack(fill="both", expand=True, padx=8, pady=6)
        self.canvas.bind("<Configure>", lambda _e: self._render_image())

        self.filename_var = tk.StringVar(value="")
        ttk.Label(self.root, textvariable=self.filename_var,
                  font=FONT_MONO).pack()

        dock = ttk.Frame(self.root, style="Surface.TFrame", padding=8)
        dock.pack(fill="x", padx=8, pady=(0, 4))
        grid = ttk.Frame(dock, padding=0)
        grid.pack(fill="x")
        for col in range(5):
            grid.columnconfigure(col, weight=1)
        for i, (key, cat, label) in enumerate(ACTIONS):
            r, c = divmod(i, 5)
            text = label if cat else label
            btn = ttk.Button(grid, text=text,
                             command=lambda k=key: self._choose(k))
            btn.grid(row=r, column=c, padx=4, pady=4, sticky="ew")
        util = ttk.Frame(dock, padding=(0, 0, 0, 0))
        util.pack(fill="x")
        ttk.Button(util, text="U Undo", command=self._undo).pack(side="left", padx=4)
        ttk.Button(util, text="Q Quit & Save", command=self._quit).pack(side="left", padx=4)
        ttk.Label(util, text="Keys: 1-9 · F Films · 0 skip · T trash · U undo · Q quit "
                             "| UI visible → app wins, even if content is code/anime",
                  style="Muted.TLabel").pack(side="right")

        for key, _cat, _label in ACTIONS:
            self.root.bind(key, lambda _e, k=key: self._choose(k))
        self.root.bind("u", lambda _e: self._undo())
        self.root.bind("U", lambda _e: self._undo())
        self.root.bind("q", lambda _e: self._quit())
        self.root.bind("Q", lambda _e: self._quit())
        self.root.bind("<Escape>", lambda _e: self._quit())
        self.root.focus_set()

    def _render_image(self):
        if self.index >= len(self.queue):
            # Redraw completion text centered now the canvas has real size.
            self._show_current()
            return
        path, _hint = self.queue[self.index]
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if w < 50 or h < 50:
            return
        try:
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((max(w - 16, 50), max(h - 16, 50)))
                self._photo = ImageTk.PhotoImage(im)
        except Exception:
            self._photo = None
            return
        self.canvas.delete("all")
        self.canvas.create_image(w // 2, h // 2, image=self._photo, anchor="center")

    def _refresh_counts(self):
        counts = labeled_counts()
        parts = []
        for _key, cat, _label in ACTIONS:
            if cat and cat != "_Trash":
                folder = FOLDER_FOR[cat]
                parts.append(f"{cat}: {counts.get(folder, 0)}")
        self.counts_var.set(" · ".join(parts))

    def _show_current(self):
        self._refresh_counts()
        total = len(self.queue)
        if self.index >= total:
            self.canvas.delete("all")
            self.progress_var.set("All done! 🎉")
            self.hint_var.set("Queue finished — close the window or press Q.")
            self.filename_var.set("")
            self.canvas.create_text(
                self.canvas.winfo_width() // 2 or 400,
                (self.canvas.winfo_height() // 2 or 300),
                text="Queue complete — nice work!\nSay 'done' in chat to retrain.",
                fill="white", font=(UI_FONT, 16), justify="center")
            self._save_progress()
            return
        path, hint = self.queue[self.index]
        done_n = sum(1 for p, _h in self.queue[:self.index]
                     if p.name in self.done)
        self.progress_var.set(
            f"{self.index + 1} / {total}  ({done_n} labeled this session)")
        folder_now = path.parent.name if path.parent.name else "?"
        source = "V5 _Review" if self.mode == "review" else f"v3 folder: {folder_now}"
        self.hint_var.set(f"hint: {hint}  ·  {source}")
        self.filename_var.set(path.name)
        self._render_image()

    # ------------------------------------------------------------ actions
    def _choose(self, key: str):
        if self.index >= len(self.queue):
            return
        path, _hint = self.queue[self.index]
        cat = next((c for k, c, _l in ACTIONS if k == key), None)
        if cat is None:  # Skip (key "0")
            self.done[path.name] = None
        else:
            folder = LABELED_DIR / FOLDER_FOR[cat]
            folder.mkdir(parents=True, exist_ok=True)
            dest = folder / path.name
            if not dest.exists():
                try:
                    shutil.copy2(path, dest)
                except OSError as exc:
                    messagebox.showwarning("Copy failed", str(exc))
                    return
            self.done[path.name] = cat
        self.history.append((self.index, cat))
        self.index += 1
        self._save_progress()
        self._show_current()

    def _undo(self):
        if not self.history:
            return
        idx, cat = self.history.pop()
        if cat:
            dest = LABELED_DIR / FOLDER_FOR[cat] / self.queue[idx][0].name
            try:
                if dest.exists():
                    dest.unlink()
            except OSError:
                pass
        self.done.pop(self.queue[idx][0].name, None)
        self.index = idx
        self._save_progress()
        self._show_current()

    def _quit(self):
        self._save_progress()
        if not self._embedded:
            self.root.destroy()


def build_sheet(queue: list, out: Path, title: str, per_row=4, thumb_w=360, thumb_h=620):
    """Contact sheet of queue items (for users who prefer browsing)."""
    if not queue:
        return
    rows = (len(queue) + per_row - 1) // per_row
    lh = 28
    sheet = Image.new("RGB", (per_row * thumb_w, lh + rows * thumb_h), (20, 20, 20))
    d = ImageDraw.Draw(sheet)
    d.text((8, 6), title, fill="white")
    for k, (path, hint) in enumerate(queue):
        r, c = divmod(k, per_row)
        x0, y0 = c * thumb_w, lh + r * thumb_h
        try:
            with Image.open(path) as im:
                im.thumbnail((thumb_w - 8, thumb_h - lh - 8))
                sheet.paste(im, (x0 + 4, y0 + lh))
        except Exception:
            pass
        d.text((x0 + 6, y0 + 4), f"{path.name} [{hint}]", fill="yellow")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--queue", choices=["all", "memes", "review", "sample",
                                            "uncertain", "empty"],
                        default="all", help="memes = Meme/Anime/Films hard files; "
                                           "review = latest _Review (Memes/TikTok first); "
                                           "sample = balanced confidence sample from latest run; "
                                           "empty = same as all (filter live)")
    parser.add_argument("--sheet", action="store_true",
                        help="Also write queue_sheet.jpg contact sheet and exit")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-gui", action="store_true",
                        help="Print queue summary only (for diagnostics)")
    args = parser.parse_args(argv)

    config = load_config()
    extensions = {e.lower() for e in config.get("image_extensions",
                                                 [".png", ".jpg", ".jpeg"])}
    queue = collect_queue(args.queue, extensions)
    if args.limit:
        queue = queue[:args.limit]
    print(f"queue: {len(queue)} unlabeled candidates")
    counts = labeled_counts()
    for _k, cat, _l in ACTIONS:
        if cat and cat != "_Trash":
            print(f"  labeled/{FOLDER_FOR[cat]}: {counts.get(FOLDER_FOR[cat], 0)}")

    if args.sheet:
        build_sheet(queue, PROJECT_DIR / "candidate_sheets" / "queue_sheet.jpg",
                    f"LABEL QUEUE ({len(queue)} files) - open individually or use the GUI")
        print("wrote candidate_sheets/queue_sheet.jpg")
    if args.no_gui:
        return 0
    if not queue:
        print("Nothing left to label — all candidates already labeled. 🎉")
        return 0

    root = tk.Tk()
    apply_theme(root, dark=False)
    LabelerApp(root, queue, args.queue)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
