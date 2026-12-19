#!/usr/bin/env python3
"""GUI for classifying future screenshot folders with the trained model.

Workflow:
1. Pick a source folder and an output folder.
2. Pick a saved few-shot model (V7 is the default);
3. The GUI embeds only files missing from embeddings_cache.npz, then
   applies that model with classify_v3.py.
4. It opens the destination folder/report when finished.

Originals are copied by default; this GUI does not move or delete them.
"""

from __future__ import annotations

import os
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

PROJECT_DIR = Path(__file__).resolve().parent
EMBEDDINGS_PY = PROJECT_DIR / "embeddings.py"
CLASSIFY_PY = PROJECT_DIR / "classify_v3.py"
EMBEDDINGS_CACHE = PROJECT_DIR / "embeddings_cache.npz"
TRASH_DIR = PROJECT_DIR / "labeled" / "_Trash"
DEFAULT_MODEL = PROJECT_DIR / "fewshot_model_v7.npz"

PROGRESS_RE = re.compile(r"Embedding:\s+\d+%.*?(\d+)\s*/\s*(\d+)", re.DOTALL)
COUNT_RE = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s*$")


def count_images(folder: Path, extensions: set[str]) -> int:
    if not folder.is_dir():
        return 0
    return sum(1 for p in folder.rglob("*")
               if p.is_file() and p.suffix.lower() in extensions)


def build_steps(input_dir: str, output_dir: str, model_path: str,
                ocr: bool = False, dry_run: bool = False,
                limit: int = 0, include_videos: bool = False,
                upload_drive: bool = False) -> list[list[str]]:
    """Return the subprocess commands for embed+classify (pure/testable)."""
    steps = [[
        sys.executable, str(EMBEDDINGS_PY), str(input_dir),
        "-o", str(EMBEDDINGS_CACHE),
    ]]
    if limit and int(limit) > 0:
        steps[0] += ["--limit", str(int(limit))]

    classify = [
        sys.executable, str(CLASSIFY_PY),
        "--input", str(input_dir),
        "-o", str(output_dir),
        "--model", str(model_path),
        "--embeddings", str(EMBEDDINGS_CACHE),
        "--trash-dir", str(TRASH_DIR),
    ]
    if ocr:
        # classify_v3 reads an existing OCR cache when present. Fresh OCR
        # extraction for arbitrary future folders is intentionally not
        # faked here; the argument is retained for UI clarity/future use.
        pass
    if dry_run:
        classify.append("--dry-run")
    steps.append(classify)
    if include_videos:
        video_step = [sys.executable, str(PROJECT_DIR / "classify_videos.py"),
                      "--input", str(input_dir), "-o", str(output_dir),
                      "--model", str(model_path),
                      "--embeddings", str(EMBEDDINGS_CACHE)]
        if dry_run:
            video_step.append("--dry-run")
        if limit and int(limit) > 0:
            video_step += ["--limit", str(int(limit))]
        steps.append(video_step)
    if upload_drive and not dry_run:
        steps.append([sys.executable, str(PROJECT_DIR / "drive_sync.py"),
                      "--folder", str(output_dir)])
    return steps


def parse_progress_line(line: str):
    """Parse tqdm Embedding lines or plain n/total lines."""
    m = PROGRESS_RE.search(line)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = COUNT_RE.match(line.strip())
    if m:
        return int(m.group(1)), int(m.group(2))
    return None


class FutureOrganizerApp:
    def __init__(self, root):
        self.root = root
        if isinstance(root, tk.Tk):
            root.title("Ringo — Classify New Screenshots")
            root.geometry("780x620")
            root.minsize(680, 560)

        self._queue: queue.Queue = queue.Queue()
        self._proc: subprocess.Popen | None = None
        self._cancel_requested = False

        self.input_var = tk.StringVar()
        self.output_var = tk.StringVar(value=str(PROJECT_DIR / "sorted_future"))
        self.model_var = tk.StringVar(value=str(DEFAULT_MODEL))
        self.dry_run_var = tk.BooleanVar(value=False)
        self.include_videos_var = tk.BooleanVar(value=True)
        self.upload_drive_var = tk.BooleanVar(value=False)
        self.drive_status_var = tk.StringVar(value="")
        self.limit_var = tk.StringVar(value="0")
        self.status_var = tk.StringVar(
            value="Ready. Choose a folder copied from your phone, then press Classify.")
        self.count_var = tk.StringVar(value="")

        self._build_widgets()
        self.root.after(100, self._poll_queue)

    def _build_widgets(self):
        frame = ttk.Frame(self.root, padding=14)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text="New screenshots folder").grid(
            row=0, column=0, sticky="w", padx=6, pady=5)
        ttk.Entry(frame, textvariable=self.input_var).grid(
            row=0, column=1, sticky="ew", padx=6, pady=5)
        ttk.Button(frame, text="Browse…", command=self._browse_input).grid(
            row=0, column=2, padx=6, pady=5)

        ttk.Label(frame, text="Sorted output folder").grid(
            row=1, column=0, sticky="w", padx=6, pady=5)
        ttk.Entry(frame, textvariable=self.output_var).grid(
            row=1, column=1, sticky="ew", padx=6, pady=5)
        ttk.Button(frame, text="Browse…", command=self._browse_output).grid(
            row=1, column=2, padx=6, pady=5)

        ttk.Label(frame, text="Trained model").grid(
            row=2, column=0, sticky="w", padx=6, pady=5)
        ttk.Entry(frame, textvariable=self.model_var).grid(
            row=2, column=1, sticky="ew", padx=6, pady=5)
        ttk.Button(frame, text="Browse…", command=self._browse_model).grid(
            row=2, column=2, padx=6, pady=5)

        options = ttk.LabelFrame(frame, text="Options", padding=8)
        options.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(8, 4))
        ttk.Checkbutton(options, text="Dry run (report only; do not copy)",
                        variable=self.dry_run_var).pack(anchor="w", padx=4, pady=2)
        ttk.Checkbutton(options, text="Include videos (3 frames each, majority vote)",
                        variable=self.include_videos_var).pack(anchor="w", padx=4, pady=2)
        drive_row = ttk.Frame(options)
        drive_row.pack(fill="x", padx=4, pady=2)
        ttk.Checkbutton(drive_row, text="Upload to Google Drive after classifying",
                        variable=self.upload_drive_var).pack(side="left", padx=4)
        self.drive_btn = ttk.Button(drive_row, text="☁ Upload Output to Drive Now",
                                    command=self._upload_drive_now)
        self.drive_btn.pack(side="left", padx=6)
        ttk.Button(drive_row, text="Connect Drive…",
                   command=self._connect_drive).pack(side="left", padx=4)
        ttk.Label(drive_row, textvariable=self.drive_status_var,
                  foreground="#666666").pack(side="left", padx=6)
        limit_row = ttk.Frame(options)
        limit_row.pack(anchor="w", padx=4, pady=2)
        ttk.Label(limit_row, text="Limit images (0 = all):").pack(side="left", padx=4)
        ttk.Entry(limit_row, textvariable=self.limit_var, width=10).pack(side="left", padx=4)

        ttk.Label(frame, textvariable=self.count_var).grid(
            row=4, column=0, columnspan=3, sticky="w", padx=6, pady=3)

        buttons = ttk.Frame(frame)
        buttons.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(6, 2))
        self.run_btn = ttk.Button(buttons, text="▶  Classify Folder", command=self._start)
        self.run_btn.pack(side="left", padx=4)
        self.cancel_btn = ttk.Button(buttons, text="■  Cancel", command=self._cancel,
                                     state="disabled")
        self.cancel_btn.pack(side="left", padx=4)
        ttk.Button(buttons, text="Open Output", command=self._open_output).pack(
            side="left", padx=4)
        ttk.Button(buttons, text="Open Report", command=self._open_report).pack(
            side="left", padx=4)

        self.progress = ttk.Progressbar(frame, mode="determinate", maximum=100)
        self.progress.grid(row=6, column=0, columnspan=3, sticky="ew", pady=(7, 2))
        ttk.Label(frame, textvariable=self.status_var, wraplength=720).grid(
            row=7, column=0, columnspan=3, sticky="w", padx=6, pady=3)

        ttk.Label(frame, text="Log").grid(
            row=8, column=0, columnspan=3, sticky="w", padx=6, pady=(6, 2))
        self.log_text = tk.Text(frame, height=13, wrap="word", state="disabled")
        self.log_text.grid(row=9, column=0, columnspan=3, sticky="nsew", padx=6, pady=4)
        frame.rowconfigure(9, weight=1)
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=self.log_text.yview)
        scrollbar.grid(row=9, column=3, sticky="ns")
        self.log_text.configure(yscrollcommand=scrollbar.set)

        ttk.Label(
            frame,
            text="Originals are never moved or deleted. New images are embedded once "
                 "and cached; repeats are much faster next time.",
            foreground="#666666",
        ).grid(row=10, column=0, columnspan=3, sticky="w", padx=6, pady=2)

        self.input_var.trace_add("write", lambda *_args: self._refresh_count())
        self._refresh_count()

    def _browse(self, var: tk.StringVar):
        chosen = filedialog.askdirectory()
        if chosen:
            var.set(chosen)

    def _browse_input(self):
        self._browse(self.input_var)

    def _browse_output(self):
        self._browse(self.output_var)

    def _browse_model(self):
        chosen = filedialog.askopenfilename(
            filetypes=[("Model files", "*.npz"), ("All files", "*.*")])
        if chosen:
            self.model_var.set(chosen)

    def _refresh_count(self):
        folder = Path(self.input_var.get().strip())
        if folder.is_dir():
            self.count_var.set(f"Images found: {count_images(folder, {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.gif'})}")
        else:
            self.count_var.set("")

    def _log(self, message: str):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", message.rstrip() + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _validate(self):
        input_dir = Path(self.input_var.get().strip())
        output_dir = Path(self.output_var.get().strip())
        model = Path(self.model_var.get().strip())
        if not self.input_var.get().strip() or not input_dir.is_dir():
            messagebox.showwarning("Choose input folder", "Please choose an existing screenshots folder.")
            return None
        if not output_dir:
            messagebox.showwarning("Choose output folder", "Please choose an output folder.")
            return None
        if not model.is_file():
            messagebox.showwarning("Choose trained model", "Please choose an existing .npz model file.")
            return None
        try:
            limit = int(self.limit_var.get().strip() or "0")
            if limit < 0:
                raise ValueError
        except ValueError:
            messagebox.showwarning("Invalid limit", "Limit must be 0 or a positive number.")
            return None
        return input_dir, output_dir, model, limit

    def _start(self):
        validated = self._validate()
        if validated is None:
            return
        input_dir, output_dir, model, limit = validated
        if input_dir.resolve() == output_dir.resolve():
            messagebox.showwarning("Different folders required", "Output cannot be the same as the input folder.")
            return

        steps = build_steps(str(input_dir), str(output_dir), str(model),
                            dry_run=self.dry_run_var.get(), limit=limit,
                            include_videos=self.include_videos_var.get(),
                            upload_drive=self.upload_drive_var.get())
        self._cancel_requested = False
        self.run_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self.progress.configure(value=0, maximum=100)
        self.status_var.set("Running: embedding new images, then classifying…")
        self._log("Starting future-folder classification…")
        threading.Thread(target=self._worker, args=(steps, output_dir), daemon=True).start()

    def _worker(self, steps, output_dir: Path):
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        for idx, cmd in enumerate(steps):
            if self._cancel_requested:
                self._queue.put(("done", 130))
                return
            stage = ("Embedding new images" if idx == 0 else
                     "Uploading to Drive" if "drive_sync" in " ".join(cmd) else
                     "Classifying videos" if "classify_videos" in " ".join(cmd) else
                     "Classifying")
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
        self._queue.put(("log", f"\nFinished. Output: {output_dir}"))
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
                        self.status_var.set("Done. Open the output folder or report.csv to review results.")
                    else:
                        self.status_var.set(f"Stopped (exit code {payload}). See the log above.")
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    def _drive_ready(self) -> bool:
        return (PROJECT_DIR / "credentials.json").exists() or \
            (PROJECT_DIR / "drive_token.json").exists()

    def _refresh_drive_status(self):
        self.drive_status_var.set(
            "Drive: connected" if (PROJECT_DIR / "drive_token.json").exists()
            else "Drive: not connected (use Connect Drive…)"
            if (PROJECT_DIR / "credentials.json").exists()
            else "Drive: needs credentials.json")

    def _connect_drive(self):
        if not (PROJECT_DIR / "credentials.json").exists():
            messagebox.showwarning(
                "Google credentials missing",
                "Create an OAuth Desktop-app client in Google Cloud Console, "
                "download the JSON, and save it as credentials.json in:\n"
                f"{PROJECT_DIR}\n\nThen click Connect Drive again.")
            return
        self._log("Opening browser for one-time Drive approval…")
        threading.Thread(target=self._drive_auth_worker, daemon=True).start()

    def _drive_auth_worker(self):
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        try:
            proc = subprocess.Popen(
                [sys.executable, str(PROJECT_DIR / "drive_sync.py"), "--auth"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                cwd=str(PROJECT_DIR), env=env)
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.rstrip("\n").rstrip("\r")
                if line.strip():
                    self._queue.put(("log", line))
            code = proc.wait()
            self._queue.put(("drive_done", code))
        except OSError as exc:
            self._queue.put(("log", f"error: could not start Drive auth: {exc}"))
            self._queue.put(("drive_done", 1))

    def _upload_drive_now(self):
        output = Path(self.output_var.get().strip())
        if not output.is_dir():
            messagebox.showwarning("No output folder", "Choose an existing sorted output folder first.")
            return
        if not self._drive_ready():
            self._connect_drive()
            return
        self._log(f"Uploading {output} to Google Drive (Ringo/<Category>/…)…")
        threading.Thread(target=self._drive_upload_worker, args=(output,), daemon=True).start()

    def _drive_upload_worker(self, output: Path):
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        try:
            proc = subprocess.Popen(
                [sys.executable, str(PROJECT_DIR / "drive_sync.py"), "--folder", str(output)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                cwd=str(PROJECT_DIR), env=env)
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.rstrip("\n").rstrip("\r")
                if line.strip():
                    self._queue.put(("log", line))
            code = proc.wait()
            self._queue.put(("drive_done", code))
        except OSError as exc:
            self._queue.put(("log", f"error: could not start Drive upload: {exc}"))
            self._queue.put(("drive_done", 1))

    def _open_output(self):
        target = Path(self.output_var.get().strip())
        if not target:
            return
        target.mkdir(parents=True, exist_ok=True)
        os.startfile(target)

    def _open_report(self):
        report = Path(self.output_var.get().strip()) / "report.csv"
        if report.exists():
            os.startfile(report)
        else:
            messagebox.showwarning("No report yet", "Run classification first; report.csv will appear in the output folder.")


def main() -> None:
    root = tk.Tk()
    FutureOrganizerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
