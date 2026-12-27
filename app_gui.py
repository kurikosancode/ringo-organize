#!/usr/bin/env python3
"""Unified Ringo Sorter desktop app.

Tabs:
  Classify  - embed + classify a new folder with the trained model (images + video)
  Train     - swipe-label queue + retrain model from labeled/
  Review    - worst-in-category viewer + _Review cleanup + settings
  Drive Review - per-file assignment of downloaded Drive files to Share folders
"""

from __future__ import annotations

import argparse
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from drive_review_gui import DriveReviewApp
from future_gui import FutureOrganizerApp
from labeler_gui import LabelerApp, collect_review_queue, load_config
from review_gui import ReviewApp, latest_sorted_dir, load_review_items
from search_gui import SearchApp
from settings_gui import SettingsDialog
from theme import apply_theme
from train_gui import TrainApp

PROJECT_DIR = Path(__file__).resolve().parent

TAB_LABELS = {
    "classify": "Classify",
    "train": "Train",
    "review": "Review",
    "drive": "Drive Review",
    "search": "Search",
}


class UnifiedApp:
    """Unified app with 3 tabs: Classify | Train | Review."""

    def __init__(self, root: tk.Tk, start_tab: str = "classify"):
        self.root = root
        self.root.title("Ringo Sorter")
        self.root.geometry("1100x1050")
        self.root.minsize(950, 600)

        # Theme (light by default; toggle in header or Settings)
        self._theme = tk.StringVar(value="light")
        self._apply_theme()

        # Header: title, segmented tab control, theme/settings/about.
        # Panels are stacked frames; segmented buttons raise the active one.
        header = ttk.Frame(root, padding=(14, 12, 14, 4))
        header.pack(fill="x")
        try:
            from PIL import Image as _PILImage, ImageTk as _ImageTk
            _logo = _PILImage.open(Path(__file__).resolve().parent
                                   / "assets" / "logo.png")
            _logo.thumbnail((34, 34))
            self._logo_photo = _ImageTk.PhotoImage(_logo)
            ttk.Label(header, image=self._logo_photo).pack(
                side="left", padx=(0, 8))
            self.root.iconphoto(True, self._logo_photo)
        except Exception:
            pass  # logo is decorative; text title still shows
        ttk.Label(header, text="Ringo Sorter",
                  style="Title.TLabel").pack(side="left")
        seg = ttk.Frame(header)
        seg.pack(side="left", padx=(18, 0))
        self._segment_btns = {}
        for key, label in TAB_LABELS.items():
            btn = ttk.Button(seg, text=label, style="Segment.TButton",
                             command=lambda k=key: self._select_tab(k))
            btn.pack(side="left", padx=2)
            self._segment_btns[key] = btn
        self._theme_btn = ttk.Button(header, text="☾ Dark",
                                     command=self._toggle_theme)
        self._theme_btn.pack(side="right", padx=(4, 0))
        ttk.Button(header, text="About", command=self._show_about).pack(
            side="right", padx=2)
        ttk.Button(header, text="⚙ Settings",
                   command=self._open_settings).pack(side="right", padx=2)

        content = ttk.Frame(root)
        content.pack(fill="both", expand=True, padx=12, pady=(4, 12))
        content.grid_rowconfigure(0, weight=1)
        content.columnconfigure(0, weight=1)

        self.frames = {}

        # --- Classify tab ---
        classify_frame = ttk.Frame(content)
        classify_frame.grid(row=0, column=0, sticky="nsew")
        classify_frame.columnconfigure(0, weight=1)
        classify_frame.rowconfigure(0, weight=1)
        self.classify_app = FutureOrganizerApp(classify_frame)
        self.frames["classify"] = classify_frame

        # --- Train tab ---
        train_frame = ttk.Frame(content)
        train_frame.grid(row=0, column=0, sticky="nsew")
        train_frame.columnconfigure(0, weight=1)
        train_frame.rowconfigure(0, weight=1)
        self.train_app = TrainApp(train_frame)
        self.frames["train"] = train_frame

        # --- Review tab ---
        review_frame = ttk.Frame(content)
        review_frame.grid(row=0, column=0, sticky="nsew")
        review_frame.columnconfigure(0, weight=1)
        review_frame.rowconfigure(1, weight=1)
        self.review_app = None
        self.review_status = tk.StringVar()
        ttk.Label(
            review_frame,
            textvariable=self.review_status,
            style="Muted.TLabel",
        ).grid(row=0, column=0, sticky="w", padx=8, pady=(8, 4))
        self.review_placeholder = ttk.Frame(review_frame)
        self.review_placeholder.grid(row=1, column=0, sticky="nsew")
        self.frames["review"] = review_frame

        # --- Drive Review tab ---
        drive_frame = ttk.Frame(content)
        drive_frame.grid(row=0, column=0, sticky="nsew")
        drive_frame.columnconfigure(0, weight=1)
        drive_frame.rowconfigure(0, weight=1)
        self.drive_review_app = DriveReviewApp(drive_frame)
        self.frames["drive"] = drive_frame

        # --- Search tab ---
        search_frame = ttk.Frame(content)
        search_frame.grid(row=0, column=0, sticky="nsew")
        search_frame.columnconfigure(0, weight=1)
        search_frame.rowconfigure(0, weight=1)
        self.search_app = SearchApp(search_frame)
        self.frames["search"] = search_frame

        # (output_dir, report.csv mtime) of the Review tab's current
        # contents, or None when nothing has been loaded yet. The tab is
        # reloaded when this key changes (e.g. after a Classify run), so
        # peeking at Review before sorting no longer poisons the session.
        self._review_loaded_key = None
        self._current_tab = start_tab if start_tab in TAB_LABELS else "classify"
        self.frames[self._current_tab].tkraise()
        self._sync_segmented()
        self._check_review_reload()

    def _apply_theme(self):
        apply_theme(self.root, dark=(self._theme.get() == "dark"))
        if hasattr(self, "_theme_btn"):
            self._theme_btn.configure(
                text="☀ Light" if self._theme.get() == "dark" else "☾ Dark")

    def _toggle_theme(self):
        self._theme.set("light" if self._theme.get() == "dark" else "dark")
        self._apply_theme()

    def _select_tab(self, key: str):
        self._current_tab = key
        self.frames[key].tkraise()
        self._sync_segmented()
        self._check_review_reload()

    def _sync_segmented(self):
        if not hasattr(self, "_segment_btns"):
            return
        for key, btn in self._segment_btns.items():
            style = ("SegmentSelected.TButton"
                     if key == getattr(self, "_current_tab", None)
                     else "Segment.TButton")
            btn.configure(style=style)

    def _open_settings(self):
        SettingsDialog(self.root, self)

    def _show_about(self):
        messagebox.showinfo(
            "About Ringo",
            "Ringo Sorter v0.7\n\n"
            "Classify | Train | Review | Drive Review | Search\n\n"
            "Built with Python, Tkinter, CLIP, and ONNX Runtime.",
        )

    def _review_key(self):
        """Identity of the newest classification output, for reload checks."""
        output_dir = latest_sorted_dir()
        if output_dir is None:
            return None
        try:
            mtime = (output_dir / "report.csv").stat().st_mtime
        except OSError:
            return None
        return (str(output_dir), mtime)

    def _check_review_reload(self):
        if getattr(self, "_current_tab", None) != "review":
            return
        # (Re)load only when the newest output changed since last load, so
        # a Classify run mid-session shows up without discarding manual
        # review moves already made against the current report.
        if self._review_key() != self._review_loaded_key:
            self._load_review_tab()

    def _load_review_tab(self):
        for child in list(self.review_placeholder.winfo_children()):
            child.destroy()
        self.review_app = None
        output_dir = latest_sorted_dir()
        if output_dir is None:
            self._review_loaded_key = None
            self.review_status.set("No sorted output folder found yet. Run Classify first.")
            return
        try:
            mtime = (output_dir / "report.csv").stat().st_mtime
        except OSError:
            mtime = None
        self._review_loaded_key = (str(output_dir), mtime)
        items, rows = load_review_items(output_dir)
        self.review_status.set(
            f"{output_dir.name}: {len(items)} files in _Review. "
            "Moves happen in place; Trash is moved later for deletion."
        )
        if not items and not rows:
            ttk.Label(
                self.review_placeholder,
                text="No files remain in _Review.",
            ).pack(padx=12, pady=12)
            return
        if not items:
            # _Review is empty but filed folders exist: still open the tab
            # so "Worst in Category" mode can audit them.
            self.review_status.set(
                f"{output_dir.name}: _Review is empty — "
                "switch to Worst in Category mode to audit filed folders."
            )
        self.review_app = ReviewApp(
            self.review_placeholder, output_dir, items, rows
        )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tab", choices=list(TAB_LABELS), default="classify",
                        help="Tab to open initially")
    args = parser.parse_args(argv)

    root = tk.Tk()
    UnifiedApp(root, start_tab=args.tab)
    root.focus_set()
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
