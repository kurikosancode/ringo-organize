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

from theme import FONT_MONO, apply_theme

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
        self.mode = "review"  # "review" or "worst"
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
        # Top bar with mode selector
        top = ttk.Frame(self.root, padding=8)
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
        
        self.progress_var = tk.StringVar()
        ttk.Label(top, textvariable=self.progress_var,
                  font=(UI_FONT, 11, "bold")).pack(side="right", padx=4)
        self.remaining_var = tk.StringVar()
        ttk.Label(top, textvariable=self.remaining_var).pack(side="right", padx=4)

        self.hint_var = tk.StringVar()
        ttk.Label(self.root, textvariable=self.hint_var,
                  style="Muted.TLabel").pack(pady=(2, 0))

        self.canvas = tk.Canvas(self.root, bg="#111111", highlightthickness=1,
                                highlightbackground="#3a4150",
                                highlightcolor="#3a4150")
        self.canvas.pack(fill="both", expand=True, padx=8, pady=6)
        self.canvas.bind("<Configure>", lambda _e: self._render_image())

        self.filename_var = tk.StringVar()
        ttk.Label(self.root, textvariable=self.filename_var,
                  font=FONT_MONO).pack()

        # Action dock (surface card pinned under the canvas)
        dock = ttk.Frame(self.root, style="Surface.TFrame", padding=8)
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
        if self.custom_folders:
            ttk.Label(self._custom_row, text="More folders:").pack(side="left", padx=4)
            for name in self.custom_folders:
                self._add_custom_button(name)

        util = ttk.Frame(dock, padding=(0, 0, 0, 0))
        util.pack(fill="x")
        ttk.Button(util, text="＋ New Folder…",
                   command=self._new_folder).pack(side="left", padx=4)
        ttk.Button(util, text="Enter Accept Model Guess",
                   command=self._accept_model).pack(side="left", padx=4)
        ttk.Button(util, text="L Leave in Review",
                   command=self._leave).pack(side="left", padx=4)
        ttk.Button(util, text="U Undo", command=self._undo).pack(side="left", padx=4)
        ttk.Button(util, text="Q Quit & Save", command=self._quit).pack(side="left", padx=4)

        ttk.Label(
            self.root,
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
        return self.output_dir / ".review_folders.json"

    def _discover_folders(self) -> list[str]:
        """Folders usable as manual destinations beyond the model taxonomy.

        Union of folders persisted from earlier sessions and any extra
        top-level folders already inside the output (e.g. type folders
        from classify_files.py or Video Diary from videos).
        """
        known = {folder for _k, folder, _l in ACTIONS} | {"_Review", "_frames"}
        found: list[str] = []
        try:
            persisted = json.loads(self._custom_folders_path().read_text(
                encoding="utf-8"))
            if isinstance(persisted, list):
                for name in persisted:
                    if isinstance(name, str) and name and name not in known \
                            and name not in found:
                        found.append(name)
        except (OSError, ValueError):
            pass
        if self.output_dir.is_dir():
            for child in sorted(self.output_dir.iterdir()):
                if child.is_dir() and child.name not in known \
                        and not child.name.startswith(".") \
                        and child.name not in found:
                    found.append(child.name)
        return found

    def _save_custom_folders(self):
        try:
            self._custom_folders_path().write_text(
                json.dumps(self.custom_folders, indent=2), encoding="utf-8")
        except OSError:
            pass  # buttons still work this session; persistence is best-effort

    def _add_custom_button(self, name: str):
        ttk.Button(self._custom_row, text=name,
                   command=lambda n=name: self._choose_custom(n)).pack(
                       side="left", padx=4, pady=2)

    def _choose_custom(self, folder: str):
        if self.index < len(self.items):
            self._move_current(folder, folder)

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
            if len(self.custom_folders) == 1:
                ttk.Label(self._custom_row, text="More folders:").pack(
                    side="left", padx=4)
            self._add_custom_button(name)
        if self.index < len(self.items):
            self._move_current(name, name)

    def _rebuild_queue(self):
        """Rebuild the current queue based on mode."""
        if self.mode == "review":
            self.items = self.all_items
            self.remaining_var.set(f"{len(self.items)} in _Review")
        else:  # worst mode: audit files already filed in the chosen category
            cat = self.category_var.get()
            self.items = worst_in_category_items(self.output_dir, self.rows, cat)
            self.remaining_var.set(f"{len(self.items)} worst {cat}")
        self.index = 0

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
        mode_label = "Review Queue" if self.mode == "review" else f"Worst {self.category_var.get()}"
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
