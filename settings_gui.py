#!/usr/bin/env python3
"""Settings dialog for the unified Ringo app.

Edits the Classify tab's model path and toggles dark mode. Intentionally
small for Phase 0; Drive/video settings will be added in later phases.
"""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

PROJECT_DIR = Path(__file__).resolve().parent


class SettingsDialog(tk.Toplevel):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.parent = parent
        self.app = app
        self.title("Settings")
        self.geometry("520x260")
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()

        frame = ttk.Frame(self, padding=14)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text="Default trained model").grid(
            row=0, column=0, sticky="w", padx=6, pady=6)
        self.model_var = tk.StringVar(
            value=getattr(app.classify_app, "model_var", tk.StringVar()).get()
            if hasattr(app, "classify_app") else "")
        ttk.Entry(frame, textvariable=self.model_var).grid(
            row=0, column=1, sticky="ew", padx=6, pady=6)
        ttk.Button(frame, text="Browse…", command=self._browse_model).grid(
            row=0, column=2, padx=6, pady=6)

        self.dark_var = tk.BooleanVar(value=app._theme.get() == "dark")
        ttk.Checkbutton(
            frame,
            text="Dark mode",
            variable=self.dark_var,
            command=self._apply_dark,
        ).grid(row=1, column=0, columnspan=3, sticky="w", padx=6, pady=6)

        ttk.Label(
            frame,
            text="Drive and video settings arrive in Phase 1.",
            style="Muted.TLabel",
        ).grid(row=2, column=0, columnspan=3, sticky="w", padx=6, pady=6)

        buttons = ttk.Frame(frame)
        buttons.grid(row=3, column=0, columnspan=3, sticky="e", pady=(10, 0))
        ttk.Button(buttons, text="OK", command=self._ok, style="Accent.TButton").pack(side="left", padx=4)
        ttk.Button(buttons, text="Cancel", command=self.destroy).pack(side="left", padx=4)

    def _browse_model(self):
        chosen = filedialog.askopenfilename(
            parent=self,
            filetypes=[("Model files", "*.npz"), ("All files", "*.*")],
        )
        if chosen:
            self.model_var.set(chosen)

    def _apply_dark(self):
        self.app._theme.set("dark" if self.dark_var.get() else "light")
        self.app._apply_theme()

    def _ok(self):
        model = self.model_var.get().strip()
        if model and hasattr(self.app, "classify_app"):
            self.app.classify_app.model_var.set(model)
        self._apply_dark()
        self.destroy()
