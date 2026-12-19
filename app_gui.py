#!/usr/bin/env python3
"""Unified Ringo Screenshot Organizer desktop app.

Tabs:
  Classify  - embed + classify a new folder with the trained model (images + video)
  Train     - swipe-label queue + retrain model from labeled/
  Review    - worst-in-category viewer + _Review cleanup + settings
"""

from __future__ import annotations

import argparse
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from future_gui import FutureOrganizerApp
from labeler_gui import LabelerApp, collect_review_queue, load_config
from review_gui import ReviewApp, latest_sorted_dir, load_review_items
from settings_gui import SettingsDialog
from train_gui import TrainApp

PROJECT_DIR = Path(__file__).resolve().parent

TAB_LABELS = {
    "classify": "Classify",
    "train": "Train",
    "review": "Review",
}


class UnifiedApp:
    """Unified app with 3 tabs: Classify | Train | Review."""

    def __init__(self, root: tk.Tk, start_tab: str = "classify"):
        self.root = root
        self.root.title("Ringo Screenshot Organizer")
        self.root.geometry("1100x850")
        self.root.minsize(950, 720)

        # Theme
        self._theme = tk.StringVar(value="dark")
        self._apply_theme()

        notebook = ttk.Notebook(root)
        notebook.pack(fill="both", expand=True)

        self.frames = {}

        # --- Classify tab ---
        classify_frame = ttk.Frame(notebook)
        notebook.add(classify_frame, text=TAB_LABELS["classify"])
        classify_frame.columnconfigure(0, weight=1)
        classify_frame.rowconfigure(0, weight=1)
        self.classify_app = FutureOrganizerApp(classify_frame)
        self.frames["classify"] = classify_frame

        # --- Train tab ---
        train_frame = ttk.Frame(notebook)
        notebook.add(train_frame, text=TAB_LABELS["train"])
        train_frame.columnconfigure(0, weight=1)
        train_frame.rowconfigure(0, weight=1)
        self.train_app = TrainApp(train_frame)
        self.frames["train"] = train_frame

        # --- Review tab ---
        review_frame = ttk.Frame(notebook)
        notebook.add(review_frame, text=TAB_LABELS["review"])
        review_frame.columnconfigure(0, weight=1)
        review_frame.rowconfigure(1, weight=1)
        self.review_app = None
        self.review_status = tk.StringVar()
        ttk.Label(
            review_frame,
            textvariable=self.review_status,
            foreground="#444444",
        ).grid(row=0, column=0, sticky="w", padx=8, pady=(8, 4))
        self.review_placeholder = ttk.Frame(review_frame)
        self.review_placeholder.grid(row=1, column=0, sticky="nsew")
        self.frames["review"] = review_frame

        self.notebook = notebook
        self._review_loaded = False
        notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)
        if start_tab in TAB_LABELS:
            notebook.select(self.frames[start_tab])
        self._on_tab_changed()

        # Menu bar
        self._build_menu()

    def _apply_theme(self):
        style = ttk.Style()
        if self._theme.get() == "dark":
            style.theme_use("clam")
            style.configure(".", background="#1e1e1e", foreground="#e0e0e0")
            style.configure("TFrame", background="#1e1e1e")
            style.configure("TLabel", background="#1e1e1e", foreground="#e0e0e0")
            style.configure("TButton", background="#333333", foreground="#e0e0e0")
            style.map("TButton", background=[("active", "#444444")])
            style.configure("TEntry", fieldbackground="#2a2a2a", foreground="#e0e0e0")
            style.configure("TCombobox", fieldbackground="#2a2a2a", foreground="#e0e0e0")
            style.configure("TNotebook", background="#1e1e1e", borderwidth=0)
            style.configure("TNotebook.Tab", background="#2a2a2a", foreground="#e0e0e0", padding=[12, 6])
            style.map("TNotebook.Tab", background=[("selected", "#333333")], foreground=[("selected", "#ffffff")])
            style.configure("TProgressbar", background="#4caf50", troughcolor="#2a2a2a")
            style.configure("TLabelframe", background="#1e1e1e", foreground="#e0e0e0")
            style.configure("TLabelframe.Label", background="#1e1e1e", foreground="#e0e0e0")
        else:
            style.theme_use("default")

    def _toggle_theme(self):
        self._theme.set("light" if self._theme.get() == "dark" else "dark")
        self._apply_theme()

    def _build_menu(self):
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)

        # File menu
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="Settings...", command=self._open_settings)
        file_menu.add_separator()
        file_menu.add_command(label="Quit", command=self.root.quit)

        # View menu
        view_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="View", menu=view_menu)
        view_menu.add_checkbutton(
            label="Dark Mode",
            variable=self._theme,
            onvalue="dark",
            offvalue="light",
            command=self._toggle_theme,
        )

        # Help menu
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="About", command=self._show_about)

    def _open_settings(self):
        SettingsDialog(self.root, self)

    def _show_about(self):
        messagebox.showinfo(
            "About Ringo",
            "Ringo Screenshot Organizer v0.7\n\n"
            "Classify | Train | Review\n\n"
            "Built with Python, Tkinter, CLIP, and ONNX Runtime.",
        )

    def _on_tab_changed(self, _event=None):
        try:
            selected = self.notebook.select()
        except tk.TclError:
            return
        if selected == str(self.frames.get("review")) and not self._review_loaded:
            self._load_review_tab()

    def _load_review_tab(self):
        self._review_loaded = True
        output_dir = latest_sorted_dir()
        if output_dir is None:
            self.review_status.set("No sorted output folder found yet. Run Classify first.")
            return
        items, rows = load_review_items(output_dir)
        self.review_status.set(
            f"{output_dir.name}: {len(items)} files in _Review. "
            "Moves happen in place; Trash is moved later for deletion."
        )
        if not items:
            ttk.Label(
                self.review_placeholder,
                text="No files remain in _Review.",
            ).pack(padx=12, pady=12)
            return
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
