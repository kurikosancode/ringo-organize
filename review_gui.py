#!/usr/bin/env python3
"""Review-cleanup GUI for uncertain screenshots.

Unlike labeler_gui.py (which copies files into labeled/ for training),
this tool organizes an already-sorted output folder in place:

- 1..9 / F assign the file currently in <output>/_Review to that category
- Enter accepts the model's predicted category
- O sends it to Others
- T sends it to _Trash (review/delete later; nothing is deleted here)
- L leaves it in _Review and moves to the next file
- U undoes the last actual move
- Q quits

Moves are recorded in <output>/review_decisions.csv and report.csv is
updated when the GUI closes. Original phone/PC source files outside the
chosen output folder are never touched.
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

try:
    import tkinter as tk
    from tkinter import messagebox, simpledialog, ttk
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"Tkinter unavailable: {exc}")

from PIL import Image, ImageOps, ImageTk

from theme import FONT_MONO, apply_theme, make_scrollable
from video_frames import VIDEO_EXTENSIONS

PROJECT_DIR = Path(__file__).resolve().parent
UI_FONT = "Segoe UI" if sys.platform.startswith("win") else "DejaVu Sans"

# key, category-folder, button label
ACTIONS = [
    ("1", "Duolingo", "1 Duolingo"),
    ("2", "Anime", "2 Anime"),
    ("3", "Games", "3 Games"),
    ("4", "Memes", "4 Memes"),
    ("5", "YouTube", "5 YouTube"),
    ("6", "Facebook", "6 Facebook"),
    ("7", "TikTok", "7 TikTok"),
    ("8", "School and Code", "8 School"),
    ("9", "Films", "9 Films"),
    ("v", "Video Diary", "V Video Diary"),
    ("o", "Others", "O Others"),
    ("t", "_Trash", "T Trash"),
]
FOLDER_TO_KEY = {folder: key for key, folder, _label in ACTIONS}
CATEGORY_BY_FOLDER = {folder: folder for _key, folder, _label in ACTIONS}
CATEGORY_BY_FOLDER["School and Code"] = "School/Code"


def parse_scores(text: str) -> dict:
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


def latest_sorted_dir(project_dir: Path = PROJECT_DIR) -> Path | None:
    """Most recently generated classification output.

    Prefer the folder whose ``report.csv`` was written most recently,
    using the version number only as a tie-breaker. This ensures a new
    ``sorted_future`` run is cleaned up instead of an older ``sorted_v7``.
    """
    candidates = []
    for path in project_dir.glob("sorted_*"):
        if not path.is_dir():
            continue
        report = path / "report.csv"
        if not report.is_file():
            continue
        suffix = path.name.removeprefix("sorted_v")
        version = int(suffix) if suffix.isdigit() else -1
        candidates.append((report.stat().st_mtime, version, path))
    if not candidates:
        return None
    return max(candidates)[2]


def load_review_items(output_dir: Path):
    """Return review rows joined to files that still exist in _Review."""
    report = output_dir / "report.csv"
    review_dir = output_dir / "_Review"
    if not report.is_file() or not review_dir.is_dir():
        return [], []
    with report.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    files_by_name = {}
    for path in review_dir.rglob("*"):
        if path.is_file():
            files_by_name.setdefault(path.name, path)

    items = []
    seen = set()
    for row in rows:
        if row.get("folder") != "_Review":
            continue
        path = files_by_name.get(row["filename"])
        if path is None or path.name in seen:
            continue
        seen.add(path.name)
        items.append((path, row))
    return items, rows


def worst_in_category_items(output_dir: Path, rows: list[dict],
                            category_folder: str, limit: int = 50):
    """Lowest-confidence files already filed in ``category_folder``.

    ``category_folder`` is a folder name (e.g. "School and Code"), matching
    the ``folder`` column written to report.csv. Returns (path, row) pairs
    sorted by confidence ascending — the most likely misfiles first.
    """
    scored = []
    seen = set()
    for row in rows:
        if row.get("folder") != category_folder:
            continue
        name = row.get("filename", "")
        if not name or name in seen:
            continue
        path = output_dir / category_folder / name
        if not path.is_file():
            continue
        seen.add(name)
        try:
            conf = float(row.get("confidence") or 1.0)
        except ValueError:
            conf = 1.0
        scored.append((conf, path, row))
    scored.sort(key=lambda item: item[0])
    return [(path, row) for _conf, path, row in scored[:limit]]


def destination_for(folder: Path, output_dir: Path, filename: str) -> Path:
    dest = output_dir / folder / filename
    if not dest.exists():
        return dest
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    counter = 1
    while True:
        candidate = output_dir / folder / f"{stem} ({counter}){suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


class ReviewApp:
    def __init__(self, root, output_dir: Path, items, rows):
        self.root = root
        self._embedded = not isinstance(root, tk.Tk)
        self.output_dir = output_dir
        self.all_items = items
        self.all_rows = rows
        self.rows = rows  # backward compatibility for tests
        self.row_by_name = {r["filename"]: r for r in rows}
        self.history = []  # (path, dest, row, previous_values)
        self.decisions = []
        self._photo = None
        self._filmstrip_photos = []
        self.mode = "review"  # "review" | "worst" | "dupes"
        self.custom_folders = self._discover_folders()

        if not self._embedded:
            # geometry/minsize only exist on a top-level window; when
            # embedded in the unified app root is a Frame and calling
            # them raised AttributeError, breaking the Review tab.
            self.root.title(f"Review Cleanup — {output_dir.name}")
            self.root.geometry("1100x850")
            self.root.minsize(900, 700)
        self._build_ui()
        self._rebuild_queue()
        self._show_current()

    def _build_ui(self):
        # Scrollable content: at small window heights the action dock
        # used to clip off the bottom with no way to reach it.
        parent = make_scrollable(self.root, padding=0)
        # Top bar with mode selector
        top = ttk.Frame(parent, padding=8)
        top.pack(fill="x")
        
        self.mode_var = tk.StringVar(value="review")
        mode_frame = ttk.Frame(top)
        mode_frame.pack(side="left", padx=4)
        self._mode_btns = {
            "review": ttk.Button(mode_frame, text="Review Queue",
                                 style="SegmentSelected.TButton",
                                 command=lambda: self._set_mode("review")),
            "worst": ttk.Button(mode_frame, text="Worst in Category",
                                style="Segment.TButton",
                                command=lambda: self._set_mode("worst")),
            "dupes": ttk.Button(mode_frame, text="Near Duplicates",
                                style="Segment.TButton",
                                command=lambda: self._set_mode("dupes")),
        }
        for btn in self._mode_btns.values():
            btn.pack(side="left", padx=2)
        
        self.category_var = tk.StringVar(value="TikTok")
        self.category_combo = ttk.Combobox(mode_frame, textvariable=self.category_var,
                                           width=15, state="readonly",
                                           values=["TikTok", "Anime", "Games", "Memes", "YouTube", 
                                                  "Facebook", "Duolingo", "Films", "Video Diary",
                                                   "School and Code", "Others"])
        self.category_combo.pack(side="left", padx=8)
        self.category_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_category_change())
        
        # Progress/remaining on their own row so the mode row never clips.
        stats = ttk.Frame(parent)
        stats.pack(fill="x", padx=8)
        self.progress_var = tk.StringVar()
        ttk.Label(stats, textvariable=self.progress_var,
                  font=(UI_FONT, 11, "bold")).pack(side="right", padx=4)
        self.remaining_var = tk.StringVar()
        ttk.Label(stats, textvariable=self.remaining_var).pack(side="right", padx=4)

        self.hint_var = tk.StringVar()
        ttk.Label(parent, textvariable=self.hint_var,
                  style="Muted.TLabel").pack(pady=(2, 0))

        self.canvas = tk.Canvas(parent, bg="#111111", height=320,
                                highlightthickness=1,
                                highlightbackground="#3a4150",
                                highlightcolor="#3a4150")
        self.canvas.pack(fill="both", expand=True, padx=8, pady=6)
        self.canvas.bind("<Configure>", lambda _e: self._render_image())

        self.filename_var = tk.StringVar()
        ttk.Label(parent, textvariable=self.filename_var,
                  font=FONT_MONO).pack()

        # Action dock (surface card pinned under the canvas)
        dock = ttk.Frame(parent, style="Surface.TFrame", padding=8)
        dock.pack(fill="x", padx=8, pady=(0, 4))
        grid = ttk.Frame(dock, padding=0)
        grid.pack(fill="x")
        for col in range(4):
            grid.columnconfigure(col, weight=1)
        for i, (key, _folder, label) in enumerate(ACTIONS):
            r, c = divmod(i, 4)
            ttk.Button(grid, text=label,
                       command=lambda k=key: self._choose(k)).grid(
                           row=r, column=c, padx=4, pady=4, sticky="ew")

        # Custom folders (persisted + discovered in the output folder):
        # destinations outside the model's taxonomy, for manual filing.
        self._custom_row = ttk.Frame(dock, padding=(0, 0, 0, 0))
        self._custom_row.pack(fill="x")
        for name in self.custom_folders:
            self._add_custom_button(name)

        util = ttk.Frame(dock, padding=(0, 0, 0, 0))
        util.pack(fill="x")
        ttk.Button(util, text="＋ New Folder…",
                   command=self._new_folder).pack(side="left", padx=4)
        ttk.Button(util, text="Manage Folders…",
                   command=self._manage_folders).pack(side="left", padx=4)
        ttk.Button(util, text="Enter Accept Model Guess",
                   command=self._accept_model).pack(side="left", padx=4)
        ttk.Button(util, text="L Leave in Review",
                   command=self._leave).pack(side="left", padx=4)
        ttk.Button(util, text="U Undo", command=self._undo).pack(side="left", padx=4)
        ttk.Button(util, text="Q Quit & Save", command=self._quit).pack(side="left", padx=4)

        ttk.Label(
            parent,
            text=("This only reorganizes copies inside the selected sorted folder. "
                  "Trash means move to _Trash for later deletion — nothing is deleted here."),
            style="Muted.TLabel",
        ).pack(padx=8, pady=(0, 6))

        for key, _folder, _label in ACTIONS:
            self.root.bind(key, lambda _e, k=key: self._choose(k))
            self.root.bind(key.upper(), lambda _e, k=key: self._choose(k))
        self.root.bind("<Return>", lambda _e: self._accept_model())
        self.root.bind("l", lambda _e: self._leave())
        self.root.bind("L", lambda _e: self._leave())
        self.root.bind("u", lambda _e: self._undo())
        self.root.bind("U", lambda _e: self._undo())
        self.root.bind("q", lambda _e: self._quit())
        self.root.bind("Q", lambda _e: self._quit())
        self.root.bind("<Escape>", lambda _e: self._quit())
        self.root.focus_set()

    # ---------------------------------------------------- custom folders
    def _custom_folders_path(self) -> Path:
        # Project-level prefs (survives Clean Output, which wipes the
        # sorted folder); the legacy output-local file is still read.
        return PROJECT_DIR / ".review_folders.json"

    def _load_custom_prefs(self):
        """(custom list, hidden set) from project prefs + legacy output file."""
        custom: list[str] = []
        hidden: set[str] = set()
        for path in (self._custom_folders_path(),
                     self.output_dir / ".review_folders.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(data, dict):
                names = data.get("custom") or []
                hidden.update(str(x) for x in (data.get("hidden") or []))
            elif isinstance(data, list):
                names = data
            else:
                continue
            for name in names:
                if isinstance(name, str) and name and name not in custom:
                    custom.append(name)
        return custom, hidden

    def _discover_folders(self) -> list[str]:
        """Folders usable as manual destinations beyond the model taxonomy.

        Union of persisted custom folders and any extra top-level
        folders already inside the output (e.g. type folders from
        classify_files.py or Video Diary from videos), minus hidden.
        """
        known = {folder for _k, folder, _l in ACTIONS} | {"_Review", "_frames"}
        persisted, self._hidden_folders = self._load_custom_prefs()
        found: list[str] = []
        for name in persisted:
            if name not in known and name not in self._hidden_folders \
                    and name not in found:
                found.append(name)
        if self.output_dir.is_dir():
            for child in sorted(self.output_dir.iterdir()):
                if child.is_dir() and child.name not in known \
                        and child.name not in self._hidden_folders \
                        and not child.name.startswith(".") \
                        and child.name not in found:
                    found.append(child.name)
        return found

    def _save_custom_folders(self):
        try:
            self._custom_folders_path().write_text(
                json.dumps({"custom": self.custom_folders,
                            "hidden": sorted(
                                getattr(self, "_hidden_folders", set()))},
                           indent=2), encoding="utf-8")
        except OSError:
            pass  # buttons still work this session; persistence is best-effort

    def _add_custom_button(self, name: str):
        # Wrapping 4-column grid (created lazily on first custom folder):
        # many folders wrap onto more rows instead of clipping off the
        # right edge of the dock.
        if not hasattr(self, "_custom_grid"):
            ttk.Label(self._custom_row, text="More folders:").pack(
                anchor="w", padx=4, pady=(4, 1))
            grid = ttk.Frame(self._custom_row, padding=0)
            grid.pack(fill="x", padx=4, pady=(0, 4))
            for c in range(4):
                grid.columnconfigure(c, weight=1)
            self._custom_grid = grid
            self._custom_count = 0
        r, c = divmod(self._custom_count, 4)
        self._custom_count += 1
        ttk.Button(self._custom_grid, text=name,
                   command=lambda n=name: self._choose_custom(n)).grid(
                       row=r, column=c, padx=4, pady=2, sticky="ew")

    def _choose_custom(self, folder: str):
        if self.index < len(self.items):
            self._move_current(folder, folder)

    def _rebuild_custom_buttons(self):
        for child in list(self._custom_row.winfo_children()):
            child.destroy()
        for attr in ("_custom_grid", "_custom_count"):
            if hasattr(self, attr):
                delattr(self, attr)
        for name in self.custom_folders:
            self._add_custom_button(name)

    def _manage_folders(self):
        """Add / rename / remove custom destination folders.

        Rename also renames the folder inside this output (and updates
        report rows in memory, saved on quit). Remove only hides the
        button — files/folders on disk are untouched.
        """
        dlg = tk.Toplevel(self.root)
        dlg.title("Manage custom folders")
        dlg.geometry("540x430")
        try:
            dlg.transient(self.root.winfo_toplevel())
        except Exception:
            pass
        frame = ttk.Frame(dlg, padding=12)
        frame.pack(fill="both", expand=True)
        ttk.Label(
            frame,
            text="Destination buttons in Review. Rename renames the folder "
                 "in this output too; Remove only hides the button.",
            style="Muted.TLabel", wraplength=480, justify="left").pack(
                     anchor="w", pady=(0, 8))
        listbox = tk.Listbox(frame, height=12)
        listbox.pack(fill="both", expand=True)

        def refresh():
            listbox.delete(0, "end")
            for name in self.custom_folders:
                listbox.insert("end", name)

        def selected_name():
            sel = listbox.curselection()
            return self.custom_folders[sel[0]] if sel else None

        def do_rename():
            old = selected_name()
            if not old:
                return
            new = simpledialog.askstring(
                "Rename folder", "New folder name:", initialvalue=old,
                parent=dlg)
            if not new:
                return
            new = Path(new.strip()).name.strip()
            if not new or new == old or new.startswith("."):
                return
            old_path = self.output_dir / old
            new_path = self.output_dir / new
            if new_path.exists():
                messagebox.showerror("Drive Manager",
                                     f"Folder already exists: {new}",
                                     parent=dlg)
                return
            if old_path.is_dir():
                try:
                    shutil.move(str(old_path), str(new_path))
                except OSError as exc:
                    messagebox.showerror("Drive Manager",
                                         f"Rename failed: {exc}", parent=dlg)
                    return
            idx = self.custom_folders.index(old)
            self.custom_folders[idx] = new
            if new in self._hidden_folders:
                self._hidden_folders.discard(new)
            for row in self.rows:
                if row.get("folder") == old:
                    row["folder"] = new
                    dest = str(row.get("destination") or "")
                    dest = dest.replace(f"/{old}/", f"/{new}/") \
                        .replace(f"\\{old}\\", f"\\{new}\\")
                    row["destination"] = dest
            self._save_custom_folders()
            self._rebuild_custom_buttons()
            refresh()
            if new in self.custom_folders:
                listbox.selection_set(self.custom_folders.index(new))

        def do_remove():
            name = selected_name()
            if not name:
                return
            self.custom_folders.remove(name)
            self._hidden_folders.add(name)
            self._save_custom_folders()
            self._rebuild_custom_buttons()
            refresh()

        def do_add():
            new = simpledialog.askstring(
                "New folder", "Folder name (created in this output):",
                parent=dlg)
            if not new:
                return
            new = Path(new.strip()).name.strip()
            if not new or new.startswith("."):
                return
            (self.output_dir / new).mkdir(parents=True, exist_ok=True)
            self._hidden_folders.discard(new)
            if new not in self.custom_folders:
                self.custom_folders.append(new)
            self._save_custom_folders()
            self._rebuild_custom_buttons()
            refresh()

        btns = ttk.Frame(frame)
        btns.pack(fill="x", pady=(8, 0))
        ttk.Button(btns, text="Rename…", command=do_rename).pack(side="left", padx=4)
        ttk.Button(btns, text="Remove from list", command=do_remove).pack(
            side="left", padx=4)
        ttk.Button(btns, text="Add folder…", command=do_add).pack(side="left", padx=4)
        ttk.Button(btns, text="Close", command=dlg.destroy,
                   style="Accent.TButton").pack(side="right", padx=4)
        refresh()

    def _new_folder(self):
        name = simpledialog.askstring(
            "New folder",
            "Folder name (created in the sorted output, current file goes there):",
            parent=self.root)
        if not name:
            return
        name = Path(name.strip()).name.strip()
        if not name or name.startswith("."):
            return
        (self.output_dir / name).mkdir(parents=True, exist_ok=True)
        if name not in self.custom_folders:
            if not hasattr(self, "_custom_row"):
                return
            self.custom_folders.append(name)
            self._save_custom_folders()
            self._add_custom_button(name)
        if self.index < len(self.items):
            self._move_current(name, name)

    def _rebuild_queue(self):
        """Rebuild the current queue based on mode."""
        if self.mode == "review":
            self.items = self.all_items
            self.remaining_var.set(f"{len(self.items)} in _Review")
        elif self.mode == "dupes":
            self.items = self._near_duplicate_items()
            if self.items:
                self.remaining_var.set(
                    f"{len(self.items)} files in near-duplicate groups")
            else:
                self.remaining_var.set(
                    "No near-duplicates found (files need cached embeddings "
                    "— run embeddings.py on this folder first)")
        else:  # worst mode: audit files already filed in the chosen category
            cat = self.category_var.get()
            self.items = worst_in_category_items(self.output_dir, self.rows, cat)
            self.remaining_var.set(f"{len(self.items)} worst {cat}")
        self.index = 0

    def _near_duplicate_items(self):
        """Files in embedding near-duplicate groups (cosine >= 0.95).

        Uses the shared embeddings cache (hash-keyed); files without a
        cached embedding are skipped. Computes hashes for report files
        that exist in this output — a few seconds on a full library.
        """
        try:
            import numpy as np
            from embeddings import load_cache
            from find_near_duplicates import cluster_near_duplicates
            from organize import file_hash
            from train_fewshot import normalize_rows
        except Exception:
            return []
        cache = load_cache(PROJECT_DIR / "embeddings_cache.npz")
        if not cache:
            return []
        paths, rows, vecs, seen = [], [], [], set()
        for row in self.rows:
            dest = Path(row.get("destination") or "")
            candidates = [dest, self.output_dir / row.get("folder", "")
                          / row.get("filename", "")]
            path = next((c for c in candidates if c.is_file()), None)
            if path is None or path.name in seen or "_frames" in path.parts:
                continue
            try:
                digest = file_hash(path)
            except OSError:
                continue
            if digest in cache:
                seen.add(path.name)
                paths.append(path)
                rows.append(row)
                vecs.append(cache[digest])
        if len(vecs) < 2:
            return []
        x = normalize_rows(np.array(vecs, dtype=np.float64))
        groups, _pairs = cluster_near_duplicates(x, 0.95)
        return [(paths[i], rows[i]) for group in groups for i in group]

    def _set_mode(self, mode: str):
        self.mode_var.set(mode)
        self._on_mode_change()

    def _on_mode_change(self):
        self.mode = self.mode_var.get()
        for name, btn in getattr(self, "_mode_btns", {}).items():
            btn.configure(style="SegmentSelected.TButton" if name == self.mode
                          else "Segment.TButton")
        self.category_combo.config(state="readonly" if self.mode == "worst" else "disabled")
        self._rebuild_queue()
        self._show_current()

    def _on_category_change(self):
        if self.mode == "worst":
            self._rebuild_queue()
            self._show_current()

    def _video_frame_files(self, path: Path) -> list[Path]:
        """Preview frames for a video: cached _frames/<stem>/ from
        classification, extracted on demand (same convention) if absent."""
        frames_dir = self.output_dir / "_frames" / path.stem
        frames = sorted(frames_dir.glob("*.jpg")) if frames_dir.is_dir() else []
        if not frames:
            try:
                from video_frames import extract_frames
                frames = extract_frames(path, frames_dir)
            except Exception:
                frames = []
        return frames[:3]

    def _render_video_strip(self, path: Path, w: int, h: int):
        frames = self._video_frame_files(path)
        self.canvas.delete("all")
        if not frames:
            self._filmstrip_photos = []
            self.canvas.create_text(
                w // 2, h // 2, fill="white", font=(UI_FONT, 14),
                justify="center",
                text="▶ video — no preview frames available")
            return
        thumbs = []
        for frame_path in frames:
            try:
                with Image.open(frame_path) as im:
                    thumbs.append(ImageOps.exif_transpose(im).convert("RGB").copy())
            except Exception:
                continue
        if not thumbs:
            self._filmstrip_photos = []
            return
        tile_h = max(h - 24, 50)
        sized = []
        for im in thumbs:
            im.thumbnail((100000, tile_h))
            sized.append(im)
        total_w = sum(im.width for im in sized) + 12 * (len(sized) - 1)
        if total_w > w - 24 and total_w > 0:
            scale = (w - 24) / total_w
            sized = [im.resize((max(int(im.width * scale), 1),
                                max(int(im.height * scale), 1)))
                     for im in sized]
            total_w = sum(im.width for im in sized) + 12 * (len(sized) - 1)
        self._filmstrip_photos = [ImageTk.PhotoImage(im) for im in sized]
        x = (w - total_w) // 2
        for photo, im in zip(self._filmstrip_photos, sized):
            self.canvas.create_image(x + im.width // 2, h // 2, image=photo,
                                     anchor="center")
            x += im.width + 12

    def _render_image(self):
        if self.index >= len(self.items):
            # Queue finished/empty: redraw the completion text now that
            # the canvas has its real size (it is centered on width).
            self._show_current()
            return
        path, _row = self.items[self.index]
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if w < 50 or h < 50 or not path.exists():
            return
        if path.suffix.lower() in VIDEO_EXTENSIONS:
            self._render_video_strip(path, w, h)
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

    def _show_current(self):
        total = len(self.items)
        mode_label = {"review": "Review Queue", "dupes": "Near Duplicates"}.get(
            self.mode, f"Worst {self.category_var.get()}")
        self.remaining_var.set(f"{max(total - self.index, 0)} left in {mode_label}")
        if self.index >= total:
            self.canvas.delete("all")
            self.progress_var.set(f"{mode_label} complete")
            self.hint_var.set("Press Q to save and close.")
            self.filename_var.set("")
            w = max(self.canvas.winfo_width() // 2, 1)
            h = max(self.canvas.winfo_height() // 2, 1)
            self.canvas.create_text(
                w, h,
                text=f"All {mode_label.lower()} handled.\nPress Q to save.",
                fill="white", font=(UI_FONT, 16), justify="center")
            return

        path, row = self.items[self.index]
        scores = parse_scores(row.get("scores", ""))
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        top = ranked[0] if ranked else (row.get("predicted", "?"), 0.0)
        runner = ranked[1] if len(ranked) > 1 else ("", 0.0)
        self.progress_var.set(f"{self.index + 1} / {total} ({mode_label})")
        self.hint_var.set(
            f"model: {top[0]} {top[1]:.2f} · runner: {runner[0]} {runner[1]:.2f}"
            f" · reason: {row.get('reason', '')} · Enter accepts {top[0]}")
        self.filename_var.set(path.name)
        self._render_image()

    def _move_current(self, folder: str, category: str):
        path, row = self.items[self.index]
        if not path.exists():
            self.index += 1
            self._show_current()
            return
        dest_dir = self.output_dir / folder
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = destination_for(folder, self.output_dir, path.name)
        previous = {
            "predicted": row.get("predicted", ""),
            "folder": row.get("folder", ""),
            "confidence": row.get("confidence", ""),
            "margin": row.get("margin", ""),
            "reason": row.get("reason", ""),
            "status": row.get("status", ""),
            "destination": row.get("destination", ""),
        }
        try:
            shutil.move(str(path), str(dest))
        except OSError as exc:
            messagebox.showwarning("Move failed", str(exc))
            return

        self.history.append((path, dest, row, previous))
        row["predicted"] = category
        row["folder"] = folder
        row["reason"] = "manual review cleanup"
        row["status"] = "moved_to_trash" if folder == "_Trash" else "moved"
        row["destination"] = str(dest)
        self.decisions.append({
            "filename": path.name,
            "from_folder": previous["folder"] or path.parent.name,
            "to_folder": folder,
            "category": category,
            "previous_predicted": previous["predicted"],
            "confidence": previous["confidence"],
            "margin": previous["margin"],
            "destination": str(dest),
        })
        self.index += 1
        self._show_current()

    def _choose(self, key: str):
        key = key.lower()
        match = next(((folder, label) for k, folder, label in ACTIONS if k == key), None)
        if match is None or self.index >= len(self.items):
            return
        folder, _label = match
        category = CATEGORY_BY_FOLDER[folder]
        self._move_current(folder, category)

    def _accept_model(self):
        if self.index >= len(self.items):
            return
        _path, row = self.items[self.index]
        predicted = row.get("predicted", "")
        folder = None
        for _key, candidate, _label in ACTIONS:
            if CATEGORY_BY_FOLDER[candidate] == predicted:
                folder = candidate
                break
        if folder is None:
            folder = "Others"
            predicted = "Others"
        self._move_current(folder, predicted)

    def _leave(self):
        if self.index < len(self.items):
            self.index += 1
        self._show_current()

    def _undo(self):
        if not self.history:
            return
        path, dest, row, previous = self.history.pop()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                # If the original name became free, restore it exactly.
                target = path if not path.exists() else destination_for(
                    path.parent.name, self.output_dir, path.name)
                shutil.move(str(dest), str(target))
                if target != path:
                    # Keep item pointing at the restored copy.
                    self.items[self.index - 1] = (target, row) if self.index else (target, row)
                    path = target
        except OSError as exc:
            messagebox.showwarning("Undo failed", str(exc))
            return
        row.update(previous)
        # Remove the matching decision record (last matching filename).
        for i in range(len(self.decisions) - 1, -1, -1):
            if self.decisions[i]["filename"] == path.name:
                del self.decisions[i]
                break
        self.index = max(self.index - 1, 0)
        self._show_current()

    def _save(self):
        if self.decisions:
            decisions_path = self.output_dir / "review_decisions.csv"
            exists = decisions_path.exists()
            with decisions_path.open("a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(self.decisions[0].keys()))
                if not exists:
                    writer.writeheader()
                writer.writerows(self.decisions)
        report = self.output_dir / "report.csv"
        if self.rows:
            fields = list(self.rows[0].keys())
            with report.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=fields)
                writer.writeheader()
                writer.writerows(self.rows)

    def _quit(self):
        self._save()
        if not self._embedded:
            self.root.destroy()


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=None,
                        help="Sorted folder to clean (default: newest sorted_vN)")
    parser.add_argument("--no-gui", action="store_true",
                        help="Print queue summary only")
    args = parser.parse_args(argv)

    output_dir = Path(args.output) if args.output else latest_sorted_dir()
    if output_dir is None or not output_dir.is_dir():
        print("error: no sorted_vN output folder found", file=sys.stderr)
        return 2
    items, rows = load_review_items(output_dir)
    print(f"output: {output_dir}")
    print(f"review queue: {len(items)} files")
    if args.no_gui:
        return 0
    if not items:
        print("No files remain in _Review. Nothing to organize.")
        return 0

    root = tk.Tk()
    apply_theme(root, dark=False)
    ReviewApp(root, output_dir, items, rows)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
