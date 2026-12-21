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

from desktop_utils import open_path
from theme import CONSOLE_BG, CONSOLE_FG, FONT_MONO, apply_theme, labeled_entry
from dm_bridge import (
    build_drive_manager_command,
    drive_manager_python,
    find_drive_manager_dir,
    load_drive_manager_accounts,
)

PROJECT_DIR = Path(__file__).resolve().parent
EMBEDDINGS_PY = PROJECT_DIR / "embeddings.py"
CLASSIFY_PY = PROJECT_DIR / "classify_v3.py"
EMBEDDINGS_CACHE = PROJECT_DIR / "embeddings_cache.npz"
TRASH_DIR = PROJECT_DIR / "labeled" / "_Trash"
DEFAULT_MODEL = PROJECT_DIR / "fewshot_model_v7.npz"

PROGRESS_RE = re.compile(r"Embedding:\s+\d+%.*?(\d+)\s*/\s*(\d+)", re.DOTALL)
COUNT_RE = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s*$")
# Drive Manager bridge lines: "UPLOAD_PROGRESS 12/2405" (per file),
# "progress 12/2405 (uploaded/completed ...)" and "verified 12/2405..."
UPLOAD_PROGRESS_RE = re.compile(r"UPLOAD_PROGRESS\s+(\d+)\s*/\s*(\d+)")
BRIDGE_PROGRESS_RE = re.compile(r"(?:progress|verified)\s+(\d+)\s*/\s*(\d+)")


def count_images(folder: Path, extensions: set[str]) -> int:
    if not folder.is_dir():
        return 0
    return sum(1 for p in folder.rglob("*")
               if p.is_file() and p.suffix.lower() in extensions)


def build_steps(input_dir: str, output_dir: str, model_path: str,
                ocr: bool = False, dry_run: bool = False,
                limit: int = 0, include_videos: bool = False,
                upload_drive: bool = False,
                target_account: str | None = None,
                include_files: bool = False) -> list[list[str]]:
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
    if include_files:
        files_step = [sys.executable, str(PROJECT_DIR / "classify_files.py"),
                      "--input", str(input_dir), "-o", str(output_dir)]
        if dry_run:
            files_step.append("--dry-run")
        if limit and int(limit) > 0:
            files_step += ["--limit", str(int(limit))]
        steps.append(files_step)
    if upload_drive and not dry_run:
        dm_cmd = build_drive_manager_command(Path(output_dir),
                                             target_account=target_account)
        if dm_cmd:
            steps.append(dm_cmd)
    return steps


def parse_progress_line(line: str):
    """Parse tqdm Embedding, Drive Manager bridge, or plain n/total lines."""
    for pattern in (UPLOAD_PROGRESS_RE, BRIDGE_PROGRESS_RE, PROGRESS_RE):
        m = pattern.search(line)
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
        self.include_files_var = tk.BooleanVar(value=True)
        self.upload_drive_var = tk.BooleanVar(value=False)
        self.dm_account_var = tk.StringVar(value="(routing rules)")
        self.drive_status_var = tk.StringVar(value="")
        self.limit_var = tk.StringVar(value="0")
        self.status_var = tk.StringVar(
            value="Ready. Choose a folder copied from your phone, then press Classify.")
        self.count_var = tk.StringVar(value="")

        self._build_widgets()
        self._refresh_dm_accounts()
        self._refresh_drive_status()
        self.root.after(100, self._poll_queue)

    def _build_widgets(self):
        frame = ttk.Frame(self.root, padding=14)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(0, weight=1)

        next_row = labeled_entry(frame, 0, "New screenshots folder",
                                 self.input_var, self._browse_input)
        next_row = labeled_entry(frame, next_row, "Sorted output folder",
                                 self.output_var, self._browse_output)
        next_row = labeled_entry(frame, next_row, "Trained model",
                                 self.model_var, self._browse_model)

        options = ttk.LabelFrame(frame, text="Options", padding=8)
        options.grid(row=next_row, column=0, sticky="ew", pady=(8, 4))
        next_row += 1
        ttk.Checkbutton(options, text="Dry run (report only; do not copy)",
                        variable=self.dry_run_var).pack(anchor="w", padx=4, pady=2)
        ttk.Checkbutton(options, text="Include videos (3 frames each, majority vote)",
                        variable=self.include_videos_var).pack(anchor="w", padx=4, pady=2)
        ttk.Checkbutton(options, text="Include other files (audio/documents/archives by type)",
                        variable=self.include_files_var).pack(anchor="w", padx=4, pady=2)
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
                  style="Muted.TLabel").pack(side="left", padx=6)
        dm_row = ttk.Frame(options)
        dm_row.pack(fill="x", padx=4, pady=2)
        ttk.Label(dm_row, text="Drive Manager account:").pack(side="left", padx=4)
        self.dm_account_combo = ttk.Combobox(
            dm_row, textvariable=self.dm_account_var, width=22, state="readonly",
            values=["(routing rules)"])
        self.dm_account_combo.pack(side="left", padx=4)
        self.dm_account_combo.bind(
            "<<ComboboxSelected>>", lambda _e: self._refresh_drive_status())
        ttk.Label(dm_row, text="specific account for uploads (all categories)",
                  style="Muted.TLabel").pack(side="left", padx=6)
        limit_row = ttk.Frame(options)
        limit_row.pack(anchor="w", padx=4, pady=2)
        ttk.Label(limit_row, text="Limit images (0 = all):").pack(side="left", padx=4)
        ttk.Entry(limit_row, textvariable=self.limit_var, width=10).pack(side="left", padx=4)

        ttk.Label(frame, textvariable=self.count_var).grid(
            row=next_row, column=0, sticky="w", padx=6, pady=3)
        next_row += 1

        buttons = ttk.Frame(frame, style="Surface.TFrame", padding=6)
        buttons.grid(row=next_row, column=0, sticky="ew", pady=(6, 2))
        next_row += 1
        self.run_btn = ttk.Button(buttons, text="▶  Classify Folder", command=self._start,
                                  style="Accent.TButton")
        self.run_btn.pack(side="left", padx=4)
        self.cancel_btn = ttk.Button(buttons, text="■  Cancel", command=self._cancel,
                                     state="disabled")
        self.cancel_btn.pack(side="left", padx=4)
        ttk.Button(buttons, text="Open Output", command=self._open_output).pack(
            side="left", padx=4)
        ttk.Button(buttons, text="Open Report", command=self._open_report).pack(
            side="left", padx=4)

        self.progress = ttk.Progressbar(frame, mode="determinate", maximum=100)
        self.progress.grid(row=next_row, column=0, sticky="ew", pady=(7, 2))
        next_row += 1
        ttk.Label(frame, textvariable=self.status_var, wraplength=720).grid(
            row=next_row, column=0, sticky="w", padx=6, pady=3)
        next_row += 1

        ttk.Label(frame, text="Log").grid(
            row=next_row, column=0, sticky="w", padx=6, pady=(6, 2))
        next_row += 1
        self.log_text = tk.Text(frame, height=13, wrap="word", state="disabled",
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
            text="Originals are never moved or deleted. New images are embedded once "
                 "and cached; repeats are much faster next time.",
            style="Muted.TLabel",
        ).grid(row=next_row, column=0, sticky="w", padx=6, pady=2)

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

        if self.upload_drive_var.get() and find_drive_manager_dir() is None:
            messagebox.showwarning(
                "Drive Manager not found",
                "Uploading after classifying needs Drive Manager next to this "
                "project (~/projects/drive-manager) or DRIVE_MANAGER_DIR set.")
            return
        steps = build_steps(str(input_dir), str(output_dir), str(model),
                            dry_run=self.dry_run_var.get(), limit=limit,
                            include_videos=self.include_videos_var.get(),
                            include_files=self.include_files_var.get(),
                            upload_drive=self.upload_drive_var.get(),
                            target_account=self._selected_dm_account())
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
                     "Uploading to Drive via Drive Manager"
                     if "ringo_bridge" in " ".join(cmd) else
                     "Classifying videos" if "classify_videos" in " ".join(cmd) else
                     "Sorting other files by type" if "classify_files" in " ".join(cmd) else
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
                    self.drive_btn.configure(state="normal")
                    self.cancel_btn.configure(state="disabled")
                    self._refresh_drive_status()
                    if payload == 0:
                        self.progress.configure(value=self.progress["maximum"])
                        self.status_var.set("Done. Open the output folder or report.csv to review results.")
                    else:
                        self.status_var.set(f"Stopped (exit code {payload}). See the log above.")
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    # ----- Drive Manager bridge actions (replaces drive_sync.py) ----- #
    def _selected_dm_account(self):
        value = self.dm_account_var.get().strip()
        return None if value in ("", "(routing rules)") else value

    def _dm_accounts_data(self):
        dm_dir = find_drive_manager_dir()
        if dm_dir is None:
            return None, {}
        path = dm_dir / "accounts.yaml"
        if not path.exists():
            return dm_dir, {}
        try:
            import yaml
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            return dm_dir, dict(data.get("accounts") or {})
        except Exception:
            return dm_dir, {}

    def _refresh_dm_accounts(self):
        dm_dir = find_drive_manager_dir()
        names = load_drive_manager_accounts(dm_dir) if dm_dir else []
        values = ["(routing rules)"] + names
        self.dm_account_combo.configure(values=values)
        if self.dm_account_var.get() not in values:
            self.dm_account_var.set("(routing rules)")

    @staticmethod
    def _token_exists(dm_dir, entry) -> bool:
        token = (entry or {}).get("token_path")
        if not token:
            return False
        path = Path(token)
        return (path if path.is_absolute() else dm_dir / path).exists()

    def _account_entry(self, accounts, name):
        if name in accounts:
            return accounts[name]
        for key, entry in accounts.items():
            if str(key).lower() == str(name).lower():
                return entry
        return None

    def _drive_ready(self) -> bool:
        dm_dir, accounts = self._dm_accounts_data()
        if dm_dir is None:
            return False
        selected = self._selected_dm_account()
        if selected:
            return self._token_exists(
                dm_dir, self._account_entry(accounts, selected))
        return any(self._token_exists(dm_dir, e) for e in accounts.values())

    def _refresh_drive_status(self):
        dm_dir, accounts = self._dm_accounts_data()
        if dm_dir is None:
            self.drive_status_var.set("Drive Manager: not found")
            return
        selected = self._selected_dm_account()
        if selected:
            entry = self._account_entry(accounts, selected)
            self.drive_status_var.set(
                f"Drive: {selected} connected" if self._token_exists(dm_dir, entry)
                else f"Drive: {selected} not authorized (Connect Drive…)")
        elif any(self._token_exists(dm_dir, e) for e in accounts.values()):
            self.drive_status_var.set("Drive: connected (routing rules)")
        else:
            self.drive_status_var.set("Drive: not authorized (Connect Drive…)")

    def _connect_drive(self):
        dm_dir = find_drive_manager_dir()
        if dm_dir is None:
            messagebox.showwarning(
                "Drive Manager not found",
                "Expected Drive Manager next to this project "
                "(~/projects/drive-manager) or set DRIVE_MANAGER_DIR.\n\n"
                "Authorization happens there: pick the account and Run audit.")
            return
        gui_py = dm_dir / "drive_manager_gui.py"
        try:
            subprocess.Popen(
                [drive_manager_python(dm_dir), str(gui_py)],
                cwd=str(dm_dir), start_new_session=True)
        except OSError as exc:
            messagebox.showerror("Could not open Drive Manager", str(exc))
            return
        self._log(f"Opened Drive Manager ({dm_dir}). Pick the account and "
                  "run its audit once to authorize.")
        messagebox.showinfo(
            "Connect Drive",
            "Drive Manager opened. Pick your account there and click "
            "\"Run audit\" once to approve access in the browser.")

    def _upload_drive_now(self):
        if self._proc and self._proc.poll() is None:
            messagebox.showwarning("Busy", "Another operation is still running.")
            return
        output = Path(self.output_var.get().strip())
        if not output.is_dir():
            messagebox.showwarning("No output folder", "Choose an existing sorted output folder first.")
            return
        dm_dir = find_drive_manager_dir()
        if dm_dir is None:
            messagebox.showwarning(
                "Drive Manager not found",
                "Expected Drive Manager next to this project "
                "(~/projects/drive-manager) or set DRIVE_MANAGER_DIR.")
            return
        self._refresh_dm_accounts()
        account = self._selected_dm_account()
        total = sum(1 for p in output.rglob("*")
                    if p.is_file() and p.parent != output
                    and p.name != "report.csv"
                    and "_frames" not in p.parts
                    and "__pycache__" not in p.parts)
        if not total:
            messagebox.showwarning("No sorted files",
                                   "The sorted output folder has no category files yet.")
            return
        if not self._drive_ready():
            self._connect_drive()
            return
        if not messagebox.askyesno(
                "Save to Drive Manager?",
                f"Upload {total} sorted files via Drive Manager?\n\n"
                f"Sorted folder: {output}\n"
                f"Account: {account or '(from routing rules)'}\n\n"
                "Destinations come from Drive Manager's routing.yaml; "
                "already-uploaded files are skipped."):
            return
        self._cancel_requested = False
        self.run_btn.configure(state="disabled")
        self.drive_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self.status_var.set("Saving sorted files to Drive via Drive Manager...")
        self._log(f"Uploading {output} via Drive Manager "
                  f"(account: {account or 'routing rules'})…")
        threading.Thread(
            target=self._drive_upload_worker,
            args=(output, dm_dir, account), daemon=True).start()

    def _drive_upload_worker(self, output: Path, dm_dir: Path, target_account):
        cmd = build_drive_manager_command(output, dm_dir,
                                          target_account=target_account)
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                cwd=str(dm_dir), env=env)
            self._proc = proc
            assert proc.stdout is not None
            for raw in proc.stdout:
                if self._cancel_requested and proc.poll() is None:
                    proc.terminate()
                line = raw.rstrip("\n").rstrip("\r")
                if line.strip():
                    self._queue.put(("log", line))
            code = proc.wait()
            self._queue.put(("done", code))
        except OSError as exc:
            self._queue.put(("log", f"error: could not start Drive Manager upload: {exc}"))
            self._queue.put(("done", 1))

    def _open_output(self):
        target = Path(self.output_var.get().strip())
        if not target:
            return
        target.mkdir(parents=True, exist_ok=True)
        open_path(target)

    def _open_report(self):
        report = Path(self.output_var.get().strip()) / "report.csv"
        if report.exists():
            open_path(report)
        else:
            messagebox.showwarning("No report yet", "Run classification first; report.csv will appear in the output folder.")


def main() -> None:
    root = tk.Tk()
    apply_theme(root, dark=False)
    FutureOrganizerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
