#!/usr/bin/env python3
"""Tkinter GUI for the Ringo Screenshot Organizer.

Launches organize.py as a subprocess (so runs can be cancelled and the
model never blocks the UI), streaming its log + PROGRESS lines into the
window. Double-click the desktop .bat to start.
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

PROJECT_DIR = Path(__file__).resolve().parent
ORGANIZE_PY = PROJECT_DIR / "organize.py"
CONFIG_YAML = PROJECT_DIR / "config.yaml"


def parse_progress(line: str):
    """Parse 'PROGRESS n/total' lines from organize.py; None if not progress."""
    parts = line.strip().split()
    if len(parts) == 2 and parts[0] == "PROGRESS" and "/" in parts[1]:
        try:
            done, total = parts[1].split("/", 1)
            return int(done), int(total)
        except ValueError:
            return None
    return None


def build_command(input_dir, output_dir, backend="clip", mode="copy",
                  ocr=False, dry_run=False, limit=0) -> list[str]:
    """CLI command matching the GUI options (pure function, unit-testable)."""
    cmd = [sys.executable, str(ORGANIZE_PY), str(input_dir),
           "-o", str(output_dir), "--backend", backend, "--no-progress"]
    if mode == "move":
        cmd.append("--move")
    if ocr:
        cmd.append("--ocr")
    if dry_run:
        cmd.append("--dry-run")
    if limit and int(limit) > 0:
        cmd += ["--limit", str(int(limit))]
    return cmd


class OrganizerApp:
    def __init__(self, root):
        self.root = root
        if isinstance(root, tk.Tk):
            root.title("Ringo Screenshot Organizer")
            root.geometry("740x600")
            root.minsize(640, 520)
        self._proc: subprocess.Popen | None = None
        self._queue: queue.Queue = queue.Queue()

        default_input = Path.home() / "Pictures" / "Screenshots"
        self.input_var = tk.StringVar(
            value=str(default_input) if default_input.is_dir() else "")
        self.output_var = tk.StringVar(value=str(PROJECT_DIR / "sorted"))
        self.backend_var = tk.StringVar(value="clip")
        self.mode_var = tk.StringVar(value="copy")
        self.ocr_var = tk.BooleanVar(value=True)
        self.dry_run_var = tk.BooleanVar(value=False)
        self.limit_var = tk.StringVar(value="0")
        self.status_var = tk.StringVar(value="Ready. Pick your screenshots folder and press Run.")

        self._build_widgets()
        self.root.after(100, self._poll_queue)

    # ------------------------------------------------------------------ UI
    def _build_widgets(self):
        pad = {"padx": 8, "pady": 4}
        frame = ttk.Frame(self.root, padding=12)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text="Screenshots folder (copied from your phone):").grid(
            row=0, column=0, columnspan=3, sticky="w", **pad)
        ttk.Entry(frame, textvariable=self.input_var).grid(
            row=1, column=0, columnspan=2, sticky="ew", **pad)
        ttk.Button(frame, text="Browse…",
                   command=lambda: self._browse(self.input_var, folder=True)).grid(
            row=1, column=2, sticky="e", **pad)

        ttk.Label(frame, text="Sorted output folder:").grid(
            row=2, column=0, columnspan=3, sticky="w", **pad)
        ttk.Entry(frame, textvariable=self.output_var).grid(
            row=3, column=0, columnspan=2, sticky="ew", **pad)
        ttk.Button(frame, text="Browse…",
                   command=lambda: self._browse(self.output_var, folder=True)).grid(
            row=3, column=2, sticky="e", **pad)

        options = ttk.LabelFrame(frame, text="Options", padding=8)
        options.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(8, 4))
        options.columnconfigure(3, weight=1)

        ttk.Label(options, text="Mode:").grid(row=0, column=0, sticky="w", padx=4, pady=2)
        ttk.Radiobutton(options, text="Copy (safe, recommended)",
                        variable=self.mode_var, value="copy").grid(
            row=0, column=1, sticky="w", padx=4, pady=2)
        ttk.Radiobutton(options, text="Move (removes originals)",
                        variable=self.mode_var, value="move").grid(
            row=0, column=2, sticky="w", padx=4, pady=2)

        ttk.Label(options, text="AI backend:").grid(row=1, column=0, sticky="w", padx=4, pady=2)
        ttk.Combobox(options, textvariable=self.backend_var, width=14,
                     state="readonly", values=["clip", "mock"]).grid(
            row=1, column=1, sticky="w", padx=4, pady=2)
        ttk.Label(options, text="clip = real offline AI · mock = filename demo only").grid(
            row=1, column=2, columnspan=2, sticky="w", padx=4, pady=2)

        ttk.Checkbutton(options, text="OCR keyword boost (--ocr)",
                        variable=self.ocr_var).grid(row=2, column=0, columnspan=2,
                                                    sticky="w", padx=4, pady=2)
        ttk.Checkbutton(options, text="Dry run (classify only, copy nothing)",
                        variable=self.dry_run_var).grid(row=2, column=2, columnspan=2,
                                                        sticky="w", padx=4, pady=2)

        ttk.Label(options, text="Limit (0 = all):").grid(row=3, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(options, textvariable=self.limit_var, width=10).grid(
            row=3, column=1, sticky="w", padx=4, pady=2)
        ttk.Label(options, text="First run downloads the AI model (~600 MB, once). "
                                "Unsure images go to _Review/.").grid(
            row=3, column=2, columnspan=2, sticky="w", padx=4, pady=2)

        buttons = ttk.Frame(frame)
        buttons.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(6, 2))
        self.run_btn = ttk.Button(buttons, text="▶  Run Organizer", command=self._start)
        self.run_btn.pack(side="left", padx=4)
        self.cancel_btn = ttk.Button(buttons, text="■  Cancel", command=self._cancel,
                                     state="disabled")
        self.cancel_btn.pack(side="left", padx=4)
        ttk.Button(buttons, text="Open Output Folder",
                   command=self._open_output).pack(side="left", padx=4)
        ttk.Button(buttons, text="Open report.csv",
                   command=self._open_report).pack(side="left", padx=4)
        ttk.Button(buttons, text="Edit config.yaml",
                   command=self._open_config).pack(side="left", padx=4)

        self.progress = ttk.Progressbar(frame, mode="determinate", maximum=100)
        self.progress.grid(row=6, column=0, columnspan=3, sticky="ew", pady=(6, 2))
        ttk.Label(frame, textvariable=self.status_var).grid(
            row=7, column=0, columnspan=3, sticky="w", **pad)

        ttk.Label(frame, text="Log:").grid(row=8, column=0, columnspan=3, sticky="w", **pad)
        self.log_text = tk.Text(frame, height=12, wrap="word", state="disabled")
        self.log_text.grid(row=9, column=0, columnspan=3, sticky="nsew", **pad)
        frame.rowconfigure(9, weight=1)
        scrollbar = ttk.Scrollbar(frame, orient="vertical",
                                  command=self.log_text.yview)
        scrollbar.grid(row=9, column=3, sticky="ns")
        self.log_text.configure(yscrollcommand=scrollbar.set)

    # ------------------------------------------------------------- actions
    def _browse(self, var: tk.StringVar, folder: bool = True):
        chosen = filedialog.askdirectory() if folder else filedialog.askopenfilename()
        if chosen:
            var.set(chosen)

    def _log(self, message: str):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", message + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _start(self):
        input_dir = self.input_var.get().strip()
        output_dir = self.output_var.get().strip()
        if not input_dir or not Path(input_dir).is_dir():
            messagebox.showwarning("No input folder",
                                   "Please choose an existing screenshots folder.")
            return
        if not output_dir:
            messagebox.showwarning("No output folder",
                                   "Please choose an output folder.")
            return
        try:
            limit = int(self.limit_var.get().strip() or "0")
            if limit < 0:
                raise ValueError
        except ValueError:
            messagebox.showwarning("Invalid limit", "Limit must be 0 (all) or a positive number.")
            return

        if self.mode_var.get() == "move" and not self.dry_run_var.get():
            if not messagebox.askokcancel(
                    "Move files?",
                    "Move mode REMOVES files from the input folder after sorting.\n"
                    "Originals on your PC copy are the only copy! Continue?"):
                return

        cmd = build_command(
            input_dir, output_dir, backend=self.backend_var.get(),
            mode=self.mode_var.get(), ocr=self.ocr_var.get(),
            dry_run=self.dry_run_var.get(), limit=limit)
        self._log("$ " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
        self.run_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self.progress.configure(value=0, maximum=100)
        self.status_var.set("Running… first run downloads the AI model, please wait.")
        worker = threading.Thread(target=self._run_worker, args=(cmd,), daemon=True)
        worker.start()

    def _run_worker(self, cmd: list[str]):
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        try:
            self._proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                cwd=str(PROJECT_DIR), env=env)
        except OSError as exc:
            self._queue.put(("log", f"error: could not start organizer: {exc}"))
            self._queue.put(("done", 1))
            return
        assert self._proc.stdout is not None
        for raw_line in self._proc.stdout:
            line = raw_line.rstrip("\n")
            progress = parse_progress(line)
            if progress:
                self._queue.put(("progress", progress))
            elif line.strip():
                self._queue.put(("log", line.rstrip("\r")))
        self._queue.put(("done", self._proc.wait()))

    def _cancel(self):
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            self._log("Cancelling…")

    def _poll_queue(self):
        try:
            while True:
                kind, payload = self._queue.get_nowait()
                if kind == "log":
                    self._log(payload)
                elif kind == "progress":
                    done, total = payload
                    if total:
                        self.progress.configure(maximum=total, value=done)
                    self.status_var.set(f"Running… {done}/{total} files")
                elif kind == "done":
                    self.run_btn.configure(state="normal")
                    self.cancel_btn.configure(state="disabled")
                    if payload == 0:
                        self.progress.configure(value=self.progress["maximum"])
                        self.status_var.set(
                            "Done. Check _Review/ and report.csv in the output folder.")
                        self._log("\nFinished successfully.")
                    else:
                        self.status_var.set(f"Stopped (exit code {payload}). See log above.")
                        self._log(f"\nStopped with exit code {payload}.")
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    def _open_output(self):
        target = Path(self.output_var.get().strip())
        target.mkdir(parents=True, exist_ok=True)
        os.startfile(target)  # Windows

    def _open_report(self):
        report = Path(self.output_var.get().strip()) / "report.csv"
        if report.exists():
            os.startfile(report)
        else:
            messagebox.showwarning("No report yet",
                                   "Run the organizer first — report.csv will appear here.")

    def _open_config(self):
        os.startfile(CONFIG_YAML)


def main() -> None:
    root = tk.Tk()
    OrganizerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
