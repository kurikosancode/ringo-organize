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
from theme import CONSOLE_BG, CONSOLE_FG, FONT_BOLD, FONT_MONO, apply_theme, human_bytes, labeled_entry, make_scrollable
from dm_bridge import (
    build_drive_manager_command,
    build_local_upload_command,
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

# Drive-only video compression presets: (crf, max_height) passed to the
# Drive Manager bridge at upload time; local originals stay untouched.
COMPRESSION_PRESETS = {
    "Smallest (recommended)": (28, 720),
    "Balanced": (23, 1080),
    "High quality": (18, 0),
}

# Uploaded Drive filename patterns (bridge --name-pattern values).
NAME_PATTERNS = {
    "Original name": "original",
    "Date + name": "date",
    "Category + date + name": "category-date",
    "Sequential": "sequential",
}


def name_pattern_key(label: str) -> str:
    return NAME_PATTERNS.get(label, "category-date")


UPLOAD_CATEGORIES = ["Duolingo", "Anime", "Games", "Films", "Memes",
                     "YouTube", "Facebook", "TikTok", "School and Code",
                     "Others", "Video Diary"]
TYPE_CATEGORIES = ["03_Audio_Music", "08_Code_Data", "05_Spreadsheets",
                   "06_Presentations", "04_Documents_PDFs", "07_Archives",
                   "09_Installers", "10_Other_Unsorted"]


def build_upload_options(disabled_categories, skip_ext_text,
                         skip_cat_text, by_year, by_month,
                         max_run_gb_text) -> dict:
    """GUI upload-filter controls -> bridge upload_options dict."""
    skip_ext = [e.strip().lower() if e.strip().startswith(".") else "." + e.strip().lower()
                for e in str(skip_ext_text or "").split(",") if e.strip()]
    skip_cat: dict[str, list[str]] = {}
    for part in str(skip_cat_text or "").split(";"):
        part = part.strip()
        if ":" not in part:
            continue
        cat, exts = part.split(":", 1)
        for e in exts.split(","):
            e = e.strip()
            if e:
                skip_cat.setdefault(cat.strip(), []).append(
                    e.lower() if e.startswith(".") else "." + e.lower())
    try:
        max_gb = float(str(max_run_gb_text or "").strip() or 0)
    except ValueError:
        max_gb = 0
    return {
        "disabled_categories": list(disabled_categories or []),
        "skip_extensions": skip_ext,
        "skip_category_extensions": skip_cat,
        "by_year": bool(by_year),
        "by_month": bool(by_month),
        "max_run_gb": max_gb if max_gb > 0 else None,
    }


def upload_option_flags(opts: dict | None) -> list[str]:
    """Bridge CLI flags for an upload-options dict (check/rename workers)."""
    if not opts:
        return []
    flags: list[str] = []
    for c in opts.get("disabled_categories") or []:
        flags += ["--disable-category", str(c)]
    for e in opts.get("skip_extensions") or []:
        flags += ["--skip-ext", str(e)]
    for cat, exts in (opts.get("skip_category_extensions") or {}).items():
        for e in exts or []:
            flags += ["--skip-cat-ext", f"{cat}:{e}"]
    if opts.get("by_year"):
        flags.append("--by-year")
    if opts.get("by_month"):
        flags.append("--by-month")
    if opts.get("max_run_gb"):
        flags += ["--max-run-gb", str(opts["max_run_gb"])]
    if opts.get("storage_limit_pct"):
        flags += ["--storage-limit-pct", str(opts["storage_limit_pct"])]
    if opts.get("unrouted_target_prefix"):
        flags += ["--unrouted-target-prefix", str(opts["unrouted_target_prefix"])]
    for acct, pct in (opts.get("account_limits_pct") or {}).items():
        flags += ["--account-limit-pct", f"{acct}:{pct}"]
    return flags


def compress_options(preset_label: str, encoder_label: str) -> dict:
    crf, max_height = COMPRESSION_PRESETS.get(
        preset_label, COMPRESSION_PRESETS["Smallest (recommended)"])
    enc = str(encoder_label or "Auto").split()[0].lower()
    if enc not in ("auto", "gpu", "cpu"):
        enc = "auto"
    return {"crf": crf, "max_height": max_height, "encoder": enc,
            "preset": "medium"}

PROGRESS_RE = re.compile(r"Embedding:\s+\d+%.*?(\d+)\s*/\s*(\d+)", re.DOTALL)
COUNT_RE = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s*$")
# Drive Manager bridge lines: "UPLOAD_PROGRESS 12/2405" (per file),
# "progress 12/2405 (uploaded/completed ...)" and "verified 12/2405..."
UPLOAD_PROGRESS_RE = re.compile(r"UPLOAD_PROGRESS\s+(\d+)\s*/\s*(\d+)")
BRIDGE_PROGRESS_RE = re.compile(r"(?:progress|verified)\s+(\d+)\s*/\s*(\d+)")


def folder_total_size(folder: Path) -> int:
    """Bytes of category files under a sorted output (for upload notices)."""
    total = 0
    for p in folder.rglob("*"):
        if p.is_file() and p.parent != folder \
                and p.name not in ("report.csv", "review_decisions.csv") \
                and "_frames" not in p.parts and "__pycache__" not in p.parts:
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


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
                include_files: bool = False,
                compress_preset: str = "Smallest (recommended)",
                encoder: str = "Auto",
                name_pattern: str = "Category + date + name",
                upload_options: dict | None = None,
                unsorted: bool = False,
                unsorted_destination: str = "") -> list[list[str]]:
    """Return the subprocess commands for embed+classify (pure/testable).

    Unsorted mode bypasses sorting entirely: a single Drive Manager
    local-upload command sends the input folder as-is (tree preserved)
    to the chosen Drive destination.
    """
    if unsorted and upload_drive:
        dest = unsorted_destination or f"Imports/{Path(input_dir).name}"
        cmd = build_local_upload_command(
            input_dir, target_account=target_account, target_folder=dest,
            upload_options=upload_options, dry_run=dry_run)
        return [cmd] if cmd else []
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
        dm_cmd = build_drive_manager_command(
            Path(output_dir), target_account=target_account,
            compress=compress_options(compress_preset, encoder),
            name_pattern=name_pattern_key(name_pattern),
            upload_options=upload_options)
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
        self.compress_preset_var = tk.StringVar(
            value="Smallest (recommended)")
        self.encoder_var = tk.StringVar(value="Auto")
        self.name_pattern_var = tk.StringVar(value="Category + date + name")
        self.unsorted_var = tk.BooleanVar(value=False)
        self.unsorted_dest_var = tk.StringVar(value="")
        self.skip_ext_var = tk.StringVar(value="")
        self.skip_cat_ext_var = tk.StringVar(value="")
        self.by_year_var = tk.BooleanVar(value=False)
        self.by_month_var = tk.BooleanVar(value=False)
        self.max_run_gb_var = tk.StringVar(value="0")
        self.category_vars: dict[str, tk.BooleanVar] = {}
        self.type_folders_var = tk.BooleanVar(value=True)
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
        frame = make_scrollable(self.root, padding=14)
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

        def _section(title):
            ttk.Label(options, text=title, font=FONT_BOLD).pack(
                anchor="w", padx=4, pady=(8, 2))
            ttk.Separator(options, orient="horizontal").pack(
                fill="x", padx=4, pady=(0, 4))

        _section("Sorting")
        ttk.Checkbutton(options, text="Dry run (report only; do not copy)",
                        variable=self.dry_run_var).pack(anchor="w", padx=4, pady=2)
        ttk.Checkbutton(options, text="Include videos (3 frames each, majority vote)",
                        variable=self.include_videos_var).pack(anchor="w", padx=4, pady=2)
        ttk.Checkbutton(options, text="Include other files (audio/documents/archives by type)",
                        variable=self.include_files_var).pack(anchor="w", padx=4, pady=2)
        limit_row = ttk.Frame(options)
        limit_row.pack(anchor="w", padx=4, pady=2)
        ttk.Label(limit_row, text="Limit images (0 = all):").pack(side="left", padx=4)
        ttk.Entry(limit_row, textvariable=self.limit_var, width=10).pack(side="left", padx=4)
        _section("Drive upload")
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
        _section("Compression & naming")
        compress_row = ttk.Frame(options)
        compress_row.pack(fill="x", padx=4, pady=2)
        ttk.Label(compress_row, text="Video compression:").pack(side="left", padx=4)
        ttk.Combobox(compress_row, textvariable=self.compress_preset_var,
                     width=24, state="readonly",
                     values=list(COMPRESSION_PRESETS)).pack(side="left", padx=4)
        ttk.Label(compress_row, text="Encoder:").pack(side="left", padx=4)
        ttk.Combobox(compress_row, textvariable=self.encoder_var,
                     width=9, state="readonly",
                     values=["Auto", "GPU", "CPU"]).pack(side="left", padx=4)
        ttk.Label(compress_row, text="videos >10 MB, Drive only",
                  style="Muted.TLabel").pack(side="left", padx=6)
        name_row = ttk.Frame(options)
        name_row.pack(fill="x", padx=4, pady=2)
        ttk.Label(name_row, text="Drive file names:").pack(side="left", padx=4)
        ttk.Combobox(name_row, textvariable=self.name_pattern_var,
                     width=24, state="readonly",
                     values=list(NAME_PATTERNS)).pack(side="left", padx=4)
        ttk.Button(name_row, text="✓ Check Integrity",
                   command=self._check_drive_integrity).pack(side="left", padx=6)
        ttk.Button(name_row, text="✎ Rename Drive Files",
                   command=self._rename_drive_files).pack(side="left", padx=4)
        _section("Filters & layout")
        ttk.Label(options, text="Upload categories:", style="Muted.TLabel").pack(
            anchor="w", padx=4, pady=(6, 1))
        cat_grid = ttk.Frame(options)
        cat_grid.pack(fill="x", padx=4)
        for i, cat_name in enumerate(UPLOAD_CATEGORIES):
            var = tk.BooleanVar(value=True)
            self.category_vars[cat_name] = var
            ttk.Checkbutton(cat_grid, text=cat_name, variable=var).grid(
                row=i // 6, column=i % 6, sticky="w", padx=4, pady=1)
        ttk.Checkbutton(cat_grid, text="Type folders",
                        variable=self.type_folders_var).grid(
                            row=(len(UPLOAD_CATEGORIES) + 5) // 6, column=0,
                            sticky="w", padx=4, pady=1)
        filter_row = ttk.Frame(options)
        filter_row.pack(fill="x", padx=4, pady=2)
        ttk.Label(filter_row, text="Skip extensions:").pack(side="left", padx=4)
        ttk.Entry(filter_row, textvariable=self.skip_ext_var,
                  width=14).pack(side="left", padx=2)
        ttk.Label(filter_row, text="Skip in category:").pack(side="left", padx=(8, 4))
        ttk.Entry(filter_row, textvariable=self.skip_cat_ext_var,
                  width=16).pack(side="left", padx=2)
        ttk.Label(filter_row, text="e.g. .mp4 · Anime:.mp4",
                  style="Muted.TLabel").pack(side="left", padx=6)
        layout_row = ttk.Frame(options)
        layout_row.pack(fill="x", padx=4, pady=2)
        ttk.Checkbutton(layout_row, text="By year",
                        variable=self.by_year_var).pack(side="left", padx=4)
        ttk.Checkbutton(layout_row, text="By month",
                        variable=self.by_month_var).pack(side="left", padx=4)
        ttk.Label(layout_row, text="Max run GB:").pack(side="left", padx=(8, 4))
        ttk.Entry(layout_row, textvariable=self.max_run_gb_var,
                  width=7).pack(side="left", padx=2)
        ttk.Label(layout_row, text="0 = none · 90% quota guard",
                  style="Muted.TLabel").pack(side="left", padx=6)
        unsorted_row = ttk.Frame(options)
        unsorted_row.pack(fill="x", padx=4, pady=2)
        ttk.Checkbutton(unsorted_row,
                        text="Upload unsorted instead (keep structure, skip sorting)",
                        variable=self.unsorted_var).pack(side="left", padx=4)
        ttk.Label(unsorted_row, text="Drive destination:").pack(side="left", padx=(8, 4))
        ttk.Entry(unsorted_row, textvariable=self.unsorted_dest_var,
                  width=24).pack(side="left", padx=2)
        ttk.Label(unsorted_row, text="blank = Imports/<folder>",
                  style="Muted.TLabel").pack(side="left", padx=6)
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
        ttk.Button(buttons, text="Clean Output…",
                   command=self._clean_output).pack(side="left", padx=4)

        self.progress = ttk.Progressbar(frame, mode="determinate", maximum=100)
        self.progress.grid(row=next_row, column=0, sticky="ew", pady=(7, 2))
        next_row += 1
        ttk.Label(frame, textvariable=self.status_var, wraplength=720).grid(
            row=next_row, column=0, sticky="w", padx=6, pady=3)
        next_row += 1

        ttk.Label(frame, text="Log").grid(
            row=next_row, column=0, sticky="w", padx=6, pady=(6, 2))
        next_row += 1
        self.log_text = tk.Text(frame, height=7, wrap="word", state="disabled",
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

    def _upload_options(self) -> dict:
        disabled = [name for name, var in self.category_vars.items()
                    if not var.get()]
        if not self.type_folders_var.get():
            disabled += TYPE_CATEGORIES
        opts = build_upload_options(
            disabled, self.skip_ext_var.get(), self.skip_cat_ext_var.get(),
            self.by_year_var.get(), self.by_month_var.get(),
            self.max_run_gb_var.get())
        # Custom Review folders upload to Share/<Custom> instead of
        # being dropped as review rows (explicit routing.yaml rules
        # for name-matches like BES/Camera still win in the bridge).
        opts["unrouted_target_prefix"] = "Share"
        return opts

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
        if not self.unsorted_var.get() and not model.is_file():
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
        if self.unsorted_var.get() and not self.upload_drive_var.get():
            messagebox.showwarning(
                "Unsorted mode uploads only",
                "Tick “Upload to Google Drive after classifying” to use "
                "unsorted upload (it skips sorting entirely).")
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
                            compress_preset=self.compress_preset_var.get(),
                            encoder=self.encoder_var.get(),
                            name_pattern=self.name_pattern_var.get(),
                            upload_options=self._upload_options(),
                            unsorted=self.unsorted_var.get(),
                            unsorted_destination=self.unsorted_dest_var.get().strip(),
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
            joined = " ".join(cmd)
            stage = ("Uploading unsorted folder via Drive Manager"
                     if "local_upload" in joined else
                     "Embedding new images" if idx == 0 else
                     "Uploading to Drive via Drive Manager"
                     if "ringo_bridge" in joined else
                     "Classifying videos" if "classify_videos" in joined else
                     "Sorting other files by type" if "classify_files" in joined else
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
                elif kind == "clean_done":
                    self.run_btn.configure(state="normal")
                    self.drive_btn.configure(state="normal")
                    self.cancel_btn.configure(state="disabled")
                    count, total_bytes = payload
                    self.status_var.set(
                        f"Cleaned {count} files ({human_bytes(total_bytes)}) "
                        f"from the output folder; report kept.")
                    self._refresh_count()
                elif kind == "rename_done":
                    self.run_btn.configure(state="normal")
                    self.drive_btn.configure(state="normal")
                    self.cancel_btn.configure(state="disabled")
                    self._refresh_drive_status()
                    if payload == 0:
                        self.status_var.set(
                            "Drive files renamed to the selected pattern.")
                    elif payload == 1:
                        self.status_var.set(
                            "Rename finished with missing/errors — see log.")
                    else:
                        self.status_var.set(
                            f"Rename stopped (exit code {payload}). See log.")
                elif kind == "check_done":
                    self.run_btn.configure(state="normal")
                    self.drive_btn.configure(state="normal")
                    self.cancel_btn.configure(state="disabled")
                    self._refresh_drive_status()
                    if payload == 0:
                        self.status_var.set(
                            "Integrity OK — every expected file is on Drive.")
                    elif payload == 1:
                        self.status_var.set(
                            "Integrity issues found — see INTEGRITY lines in the log.")
                    else:
                        self.status_var.set(
                            f"Integrity check stopped (exit code {payload}). See log.")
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

    def _clean_output(self):
        """Delete sorted-output contents (keeps report.csv audit files)."""
        output = Path(self.output_var.get().strip())
        if not output.is_dir():
            messagebox.showwarning("No output folder",
                                   "Choose an existing sorted output folder first.")
            return
        input_dir = Path(self.input_var.get().strip())
        try:
            same = input_dir.is_dir() and output.resolve() == input_dir.resolve()
        except OSError:
            same = False
        if same or output.resolve() == PROJECT_DIR.resolve():
            messagebox.showwarning("Unsafe folder",
                                   "Refusing to clean the project or input folder.")
            return
        keep = {"report.csv", "review_decisions.csv", ".review_folders.json"}
        files = [p for p in output.rglob("*") if p.is_file()
                 and not (p.parent == output and p.name in keep)]
        if not files:
            messagebox.showinfo("Clean Output", "Nothing to clean — output is already empty.")
            return
        total_bytes = folder_total_size(output)
        # folder_total_size excludes report files already; recount all deletable
        total_all = 0
        for p in files:
            try:
                total_all += p.stat().st_size
            except OSError:
                pass
        if not messagebox.askyesno(
                "Clean output folder?",
                f"Delete {len(files)} files ({human_bytes(total_all)}) "
                f"inside:\n{output}\n\n"
                "Category folders and _frames are removed. "
                "report.csv + review_decisions.csv are kept for audit. "
                "Your input folder is untouched."):
            return
        self._cancel_requested = False
        self.run_btn.configure(state="disabled")
        self.drive_btn.configure(state="disabled")
        self.cancel_btn.configure(state="disabled")
        self.status_var.set("Cleaning output folder...")
        threading.Thread(target=self._clean_worker, args=(output,),
                         daemon=True).start()

    def _clean_worker(self, output: Path):
        import shutil as _shutil
        keep = {"report.csv", "review_decisions.csv", ".review_folders.json"}
        count = total = 0
        try:
            for child in list(output.iterdir()):
                if child.is_file() and child.name in keep:
                    continue
                if child.is_dir():
                    for p in child.rglob("*"):
                        if p.is_file():
                            count += 1
                            try:
                                total += p.stat().st_size
                            except OSError:
                                pass
                    _shutil.rmtree(child, ignore_errors=True)
                elif child.is_file():
                    try:
                        total += child.stat().st_size
                    except OSError:
                        pass
                    count += 1
                    try:
                        child.unlink()
                    except OSError:
                        pass
            self._queue.put(("clean_done", (count, total)))
        except Exception as exc:
            self._queue.put(("log", f"error cleaning output: {exc}"))
            self._queue.put(("clean_done", (count, total)))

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
        local_bytes = folder_total_size(output)
        _standard = set(UPLOAD_CATEGORIES) | set(TYPE_CATEGORIES) \
            | {"_Review", "_Trash", "_frames"}
        _custom_files = sum(
            1 for child in output.iterdir()
            if child.is_dir() and child.name not in _standard
            for _p in child.rglob("*") if _p.is_file()) \
            if output.is_dir() else 0
        _custom_line = (f"Custom folders: {_custom_files} file(s) will upload "
                        f"to Share/<folder> (name-matched ones merge into "
                        f"existing Share folders).\n" if _custom_files else "")
        if not messagebox.askyesno(
                "Save to Drive Manager?",
                f"Upload {total} sorted files via Drive Manager?\n\n"
                f"Sorted folder: {output}\n"
                f"Account: {account or '(from routing rules)'}\n"
                f"Local size: ≈ {human_bytes(local_bytes)} "
                f"(Drive total may be less after skips, compression, "
                f"and already-uploaded files; the bridge prints an "
                f"exact STORAGE_NOTICE per account.)\n"
                f"{_custom_line}\n"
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
            args=(output, dm_dir, account, self.compress_preset_var.get(),
                  self.encoder_var.get(), self.name_pattern_var.get(),
                  self._upload_options()),
            daemon=True).start()

    def _check_drive_integrity(self):
        """Read-only local-vs-Drive comparison via the DM bridge `check`."""
        if self._proc and self._proc.poll() is None:
            messagebox.showwarning("Busy", "Another operation is still running.")
            return
        output = Path(self.output_var.get().strip())
        if not output.is_dir():
            messagebox.showwarning("No output folder",
                                   "Choose an existing sorted output folder first.")
            return
        dm_dir = find_drive_manager_dir()
        if dm_dir is None:
            messagebox.showwarning(
                "Drive Manager not found",
                "Expected Drive Manager next to this project "
                "(~/projects/drive-manager) or set DRIVE_MANAGER_DIR.")
            return
        account = self._selected_dm_account()
        if not self._drive_ready():
            self._connect_drive()
            return
        self._cancel_requested = False
        self.run_btn.configure(state="disabled")
        self.drive_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self.status_var.set("Checking Drive integrity (read-only)...")
        self._log(f"Checking integrity of {output} against Drive "
                  f"(account: {account or 'routing rules'})…")
        threading.Thread(
            target=self._check_worker,
            args=(output, dm_dir, account, self.compress_preset_var.get(),
                  self.encoder_var.get(), self.name_pattern_var.get(),
                  self._upload_options()),
            daemon=True).start()

    def _check_worker(self, output: Path, dm_dir: Path, target_account,
                      compress_preset, encoder, name_pattern,
                      upload_options=None):
        opts = compress_options(compress_preset, encoder)
        cmd = [drive_manager_python(dm_dir), "-m", "src.ringo_bridge",
               "check", "--sorted-dir", str(output),
               "--ringo-dir", str(PROJECT_DIR), "--config", "config.yaml",
               "--crf", str(opts["crf"]), "--max-height", str(opts["max_height"]),
               "--encoder", opts["encoder"], "--preset", opts["preset"],
               "--name-pattern", name_pattern_key(name_pattern)]
        cmd += upload_option_flags(upload_options)
        if target_account:
            cmd += ["--target-account", target_account]
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        self._queue.put(("log", f"\n$ {' '.join(cmd)}"))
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
            self._queue.put(("check_done", proc.wait()))
        except OSError as exc:
            self._queue.put(("log", f"error: could not start integrity check: {exc}"))
            self._queue.put(("check_done", 1))

    def _rename_drive_files(self):
        """Rename already-uploaded Drive files to the naming pattern.

        Metadata-only via the DM bridge `rename` command — no re-upload.
        Confirms first because names on Drive change (log keeps old->new).
        """
        if self._proc and self._proc.poll() is None:
            messagebox.showwarning("Busy", "Another operation is still running.")
            return
        output = Path(self.output_var.get().strip())
        if not output.is_dir():
            messagebox.showwarning("No output folder",
                                   "Choose an existing sorted output folder first.")
            return
        dm_dir = find_drive_manager_dir()
        if dm_dir is None:
            messagebox.showwarning(
                "Drive Manager not found",
                "Expected Drive Manager next to this project "
                "(~/projects/drive-manager) or set DRIVE_MANAGER_DIR.")
            return
        account = self._selected_dm_account()
        if not self._drive_ready():
            self._connect_drive()
            return
        if not messagebox.askyesno(
                "Rename Drive files?",
                f"Rename already-uploaded files in Drive to the "
                f"“{self.name_pattern_var.get()}” pattern?\n\n"
                f"Sorted folder: {output}\n"
                f"Account: {account or '(from routing rules)'}\n\n"
                "Metadata only — no re-upload. Old names are logged "
                "in Drive Manager's logs/ for reversal."):
            return
        self._cancel_requested = False
        self.run_btn.configure(state="disabled")
        self.drive_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self.status_var.set("Renaming Drive files (metadata only)...")
        self._log(f"Renaming Drive files for {output} "
                  f"(account: {account or 'routing rules'}, "
                  f"pattern: {self.name_pattern_var.get()})…")
        threading.Thread(
            target=self._rename_worker,
            args=(output, dm_dir, account, self.name_pattern_var.get(),
                  self._upload_options()),
            daemon=True).start()

    def _rename_worker(self, output: Path, dm_dir: Path, target_account,
                       name_pattern, upload_options=None):
        cmd = [drive_manager_python(dm_dir), "-m", "src.ringo_bridge",
               "rename", "--sorted-dir", str(output),
               "--ringo-dir", str(PROJECT_DIR), "--config", "config.yaml",
               "--log-dir", "logs",
               "--name-pattern", name_pattern_key(name_pattern)]
        if target_account:
            cmd += ["--target-account", target_account]
        cmd += upload_option_flags(upload_options)
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        self._queue.put(("log", f"\n$ {' '.join(cmd)}"))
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
                progress = parse_progress_line(line)
                if progress:
                    self._queue.put(("progress", progress))
                elif line.strip():
                    self._queue.put(("log", line))
            self._queue.put(("rename_done", proc.wait()))
        except OSError as exc:
            self._queue.put(("log", f"error: could not start rename: {exc}"))
            self._queue.put(("rename_done", 1))

    def _drive_upload_worker(self, output: Path, dm_dir: Path, target_account,
                             compress_preset="Smallest (recommended)",
                             encoder="Auto",
                             name_pattern="Category + date + name",
                             upload_options=None):
        cmd = build_drive_manager_command(
            output, dm_dir, target_account=target_account,
            compress=compress_options(compress_preset, encoder),
            name_pattern=name_pattern_key(name_pattern),
            upload_options=upload_options)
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
                progress = parse_progress_line(line)
                if progress:
                    self._queue.put(("progress", progress))
                elif line.strip():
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
