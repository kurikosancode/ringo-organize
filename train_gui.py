#!/usr/bin/env python3
"""Train-tab panel: embed new labels, retrain, and optionally classify.

Runs the existing CLIs as cancellable subprocesses:
  embeddings.py labeled -> embeddings_cache.npz
  train_fewshot.py --exclude-others --out <model>
  classify_v3.py (optional; only if "also classify" is checked)
"""

from __future__ import annotations

import os
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from desktop_utils import open_path
from theme import CONSOLE_BG, CONSOLE_FG, FONT_MONO, labeled_entry, make_scrollable

PROJECT_DIR = Path(__file__).resolve().parent
EMBEDDINGS_PY = PROJECT_DIR / "embeddings.py"
TRAIN_PY = PROJECT_DIR / "train_fewshot.py"
CLASSIFY_PY = PROJECT_DIR / "classify_v3.py"
EMBEDDINGS_CACHE = PROJECT_DIR / "embeddings_cache.npz"
LABELED_DIR = PROJECT_DIR / "labeled"
TRASH_DIR = LABELED_DIR / "_Trash"

PROGRESS_RE = re.compile(r"Embedding:\s+\d+%.*?(\d+)\s*/\s*(\d+)", re.DOTALL)
COUNT_RE = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s*$")


def newest_model_mtime() -> float:
    mtimes = []
    for path in PROJECT_DIR.glob("fewshot_model*.npz"):
        try:
            mtimes.append(path.stat().st_mtime)
        except OSError:
            pass
    return max(mtimes) if mtimes else 0.0


def count_labels_since(since_ts: float) -> int:
    """Labeled files (excluding _Trash) newer than the given timestamp."""
    if not LABELED_DIR.is_dir():
        return 0
    count = 0
    for sub in LABELED_DIR.iterdir():
        if sub.is_dir() and sub.name != "_Trash":
            for f in sub.iterdir():
                if f.is_file():
                    try:
                        if f.stat().st_mtime > since_ts:
                            count += 1
                    except OSError:
                        pass
    return count


def default_model_path(now: datetime | None = None) -> Path:
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    return PROJECT_DIR / f"fewshot_model_{stamp}.npz"


def build_train_steps(model_path: str, classify_input: str = "",
                      classify_output: str = "") -> list[list[str]]:
    """Embed labels -> train -> optionally classify (pure/testable)."""
    steps = [[sys.executable, str(EMBEDDINGS_PY), str(LABELED_DIR),
              "-o", str(EMBEDDINGS_CACHE)]]
    steps.append([sys.executable, str(TRAIN_PY),
                  "--out", str(model_path),
                  "--embeddings", str(EMBEDDINGS_CACHE),
                  "--exclude-others"])
    if classify_input and classify_output:
        steps.append([sys.executable, str(CLASSIFY_PY),
                      "--input", str(classify_input),
                      "-o", str(classify_output),
                      "--model", str(model_path),
                      "--embeddings", str(EMBEDDINGS_CACHE),
                      "--trash-dir", str(TRASH_DIR)])
    return steps


def parse_progress_line(line: str):
    m = PROGRESS_RE.search(line)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = COUNT_RE.match(line.strip())
    if m:
        return int(m.group(1)), int(m.group(2))
    return None


class TrainApp:
    def __init__(self, root):
        self.root = root
        self._embedded = not isinstance(root, tk.Tk)
        self._queue: queue.Queue = queue.Queue()
        self._proc: subprocess.Popen | None = None
        self._cancel_requested = False

        self.model_var = tk.StringVar(value=str(default_model_path()))
        self.classify_input_var = tk.StringVar()
        self.classify_output_var = tk.StringVar(
            value=str(PROJECT_DIR / "sorted_future"))
        self.do_classify_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(
            value="Ready. Label a queue first, then train a new model here.")
        self._build_widgets()
        self.root.after(100, self._poll_queue)

    def _build_widgets(self):
        frame = make_scrollable(self.root, padding=14)
        frame.columnconfigure(0, weight=1)

        next_row = labeled_entry(frame, 0, "New model file",
                                 self.model_var, self._browse_model)

        options = ttk.LabelFrame(frame, text="After training", padding=8)
        options.grid(row=next_row, column=0, sticky="ew", pady=(8, 4))
        next_row += 1
        ttk.Checkbutton(options, text="Also classify a folder with the new model",
                        variable=self.do_classify_var).pack(anchor="w", padx=4, pady=2)
        for field_text, var in (("Classify input:", self.classify_input_var),
                                ("Classify output:", self.classify_output_var)):
            ttk.Label(options, text=field_text,
                      style="Muted.TLabel").pack(anchor="w", padx=4, pady=(4, 1))
            row = ttk.Frame(options)
            row.pack(fill="x", padx=4, pady=(0, 2))
            ttk.Entry(row, textvariable=var).pack(
                side="left", fill="x", expand=True, padx=4)
            ttk.Button(row, text="Browse…",
                       command=lambda v=var: self._browse(v)).pack(
                           side="left", padx=4)

        buttons = ttk.Frame(frame, style="Surface.TFrame", padding=6)
        buttons.grid(row=next_row, column=0, sticky="ew", pady=(6, 2))
        next_row += 1
        self.run_btn = ttk.Button(buttons, text="▶  Train Model", command=self._start,
                                  style="Accent.TButton")
        self.run_btn.pack(side="left", padx=4)
        self.cancel_btn = ttk.Button(buttons, text="■  Cancel", command=self._cancel,
                                     state="disabled")
        self.cancel_btn.pack(side="left", padx=4)
        ttk.Button(buttons, text="Open Model Folder",
                   command=lambda: open_path(PROJECT_DIR)).pack(side="left", padx=4)

        self.progress = ttk.Progressbar(frame, mode="determinate", maximum=100)
        self.progress.grid(row=next_row, column=0, sticky="ew", pady=(7, 2))
        next_row += 1
        ttk.Label(frame, textvariable=self.status_var, wraplength=760).grid(
            row=next_row, column=0, sticky="w", padx=6, pady=3)
        next_row += 1

        fresh = count_labels_since(newest_model_mtime())
        if fresh >= 25:
            ttk.Label(frame,
                      text=f"💡 {fresh} labels added since the last model "
                           f"— retrain when ready.",
                      style="Accent.TLabel").grid(
                          row=next_row, column=0, sticky="w", padx=6, pady=2)
            next_row += 1

        ttk.Label(frame, text="Log (validation table appears here)").grid(
            row=next_row, column=0, sticky="w", padx=6, pady=(6, 2))
        next_row += 1
        self.log_text = tk.Text(frame, height=16, wrap="word", state="disabled",
                                bg=CONSOLE_BG, fg=CONSOLE_FG,
                                insertbackground=CONSOLE_FG, font=FONT_MONO,
                                highlightthickness=1, highlightcolor="#313844")
        self.log_text.grid(row=next_row, column=0, sticky="nsew", padx=6, pady=4)
        frame.rowconfigure(next_row, weight=1)
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=self.log_text.yview)
        scrollbar.grid(row=next_row, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=scrollbar.set)
        next_row += 1

        ttk.Label(
            frame,
            text="Others is excluded from the few-shot head (residual class). "
                 "The trainer only saves this model if it builds a valid dataset; "
                 "check macro-F1 in the log before using it.",
            style="Muted.TLabel",
        ).grid(row=next_row, column=0, sticky="w", padx=6, pady=2)

    def _browse(self, var: tk.StringVar):
        chosen = filedialog.askdirectory()
        if chosen:
            var.set(chosen)

    def _browse_model(self):
        chosen = filedialog.askopenfilename(
            filetypes=[("Model files", "*.npz"), ("All files", "*.*")])
        if chosen:
            self.model_var.set(chosen)

    def _log(self, message: str):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", message.rstrip() + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _start(self):
        model = Path(self.model_var.get().strip())
        if not model:
            messagebox.showwarning("Choose model file", "Please choose where to save the new model.")
            return
        classify_input = self.classify_input_var.get().strip()
        classify_output = self.classify_output_var.get().strip()
        if self.do_classify_var.get():
            if not classify_input or not Path(classify_input).is_dir():
                messagebox.showwarning("Choose classify input",
                                       "Pick the folder to classify after training, or uncheck that option.")
                return
            if not classify_output:
                messagebox.showwarning("Choose classify output", "Pick an output folder.")
                return
        else:
            classify_input = ""
            classify_output = ""

        steps = build_train_steps(str(model), classify_input, classify_output)
        self._cancel_requested = False
        self.run_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self.progress.configure(value=0, maximum=100)
        self.status_var.set("Running: embedding labels, training, then classifying…")
        self._log("Starting training…")
        threading.Thread(target=self._worker, args=(steps,), daemon=True).start()

    def _worker(self, steps):
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        for idx, cmd in enumerate(steps):
            if self._cancel_requested:
                self._queue.put(("done", 130))
                return
            stage = ["Embedding labels", "Training model", "Classifying folder"][min(idx, 2)]
            self._queue.put(("status", f"Running: {stage}…"))
            self._queue.put(("log", f"\n$ {' '.join(cmd)}"))
            try:
                self._proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace", bufsize=1,
                    cwd=str(PROJECT_DIR), env=env)
            except OSError as exc:
                self._queue.put(("log", f"error: could not start process: {exc}"))
                self._queue.put(("done", 1))
                return
            assert self._proc.stdout is not None
            for raw in self._proc.stdout:
                if self._cancel_requested and self._proc.poll() is None:
                    self._proc.terminate()
                line = raw.rstrip("\n").rstrip("\r")
                progress = parse_progress_line(line)
                if progress:
                    self._queue.put(("progress", progress))
                elif line.strip():
                    self._queue.put(("log", line))
            code = self._proc.wait()
            if code != 0:
                self._queue.put(("done", code))
                return
        self._queue.put(("log", "\nFinished. New model saved — use it in Classify New."))
        self._queue.put(("done", 0))

    def _cancel(self):
        self._cancel_requested = True
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
        self._log("Cancelling…")

    def _poll_queue(self):
        try:
            while True:
                kind, payload = self._queue.get_nowait()
                if kind == "log":
                    self._log(payload)
                elif kind == "status":
                    self.status_var.set(payload)
                elif kind == "progress":
                    done, total = payload
                    if total:
                        self.progress.configure(maximum=total, value=done)
                    self.status_var.set(f"Working… {done}/{total}")
                elif kind == "done":
                    self.run_btn.configure(state="normal")
                    self.cancel_btn.configure(state="disabled")
                    if payload == 0:
                        self.progress.configure(value=self.progress["maximum"])
                        self.status_var.set("Done. Check macro-F1 in the log, then use the new model in Classify New.")
                    else:
                        self.status_var.set(f"Stopped (exit code {payload}). See the log above.")
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)
