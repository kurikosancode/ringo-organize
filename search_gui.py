#!/usr/bin/env python3
"""Library search over the newest sorted output.

Modes:
- Semantic: CLIP text embedding vs the cached image embeddings
  (finds by meaning, e.g. "receipts", "anime with text").
- OCR text: substring match over report.csv (filename, predicted
  category, OCR preview).
- Filename: substring match on filenames.

Results are listed with their category folder; double-click (or Open)
opens the file with the desktop app. Originals are never modified.
"""

from __future__ import annotations

import csv
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from desktop_utils import open_path
from review_gui import latest_sorted_dir

PROJECT_DIR = Path(__file__).resolve().parent
SEARCH_MODES = ("Semantic", "OCR text", "Filename")


def _resolve(output_dir: Path, row: dict) -> Path | None:
    dest = Path(row.get("destination") or "")
    candidates = [dest, output_dir / row.get("folder", "")
                  / row.get("filename", "")]
    return next((c for c in candidates if c.is_file()), None)


def _text_results(query: str, mode: str, output_dir: Path) -> list[dict]:
    report = output_dir / "report.csv"
    if not report.is_file():
        raise RuntimeError(f"no report.csv in {output_dir.name}")
    q = query.lower()
    results = []
    with report.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            name = row.get("filename", "")
            if mode == "Filename":
                haystack = name.lower()
            else:  # OCR text mode searches metadata + OCR preview too
                haystack = (f"{name} {row.get('predicted', '')} "
                            f"{row.get('folder', '')} "
                            f"{row.get('ocr_preview', '')}").lower()
            if q not in haystack:
                continue
            path = _resolve(output_dir, row)
            if path is not None:
                results.append({"path": path, "name": name,
                                "folder": row.get("folder", ""),
                                "score": 1.0})
            if len(results) >= 200:
                break
    return results


def _semantic_results(query: str, output_dir: Path, status_cb=None) -> list[dict]:
    import numpy as np

    from classifier import ClipClassifier
    from embeddings import load_cache
    from organize import file_hash, load_config

    config = load_config(PROJECT_DIR / "config.yaml")
    extensions = {e.lower()
                  for e in config.get("image_extensions", [".png", ".jpg"])}
    emb_cache = load_cache(PROJECT_DIR / "embeddings_cache.npz")
    files = [p for p in output_dir.rglob("*")
             if p.is_file() and p.suffix.lower() in extensions
             and "_frames" not in p.parts]
    hits = []
    for i, path in enumerate(files, 1):
        if status_cb and i % 500 == 0:
            status_cb(f"Indexing {i}/{len(files)} files…")
        try:
            digest = file_hash(path)
        except OSError:
            continue
        emb = emb_cache.get(digest)
        if emb is not None:
            hits.append((path, emb))
    if not hits:
        raise RuntimeError(
            "No cached embeddings for this output — run "
            "embeddings.py on the sorted folder first.")
    if status_cb:
        status_cb("Loading CLIP text encoder…")
    clf = ClipClassifier(config)
    text_emb = np.array(clf.text_embeddings([query])[0], dtype=np.float64)
    scored = []
    for path, emb in hits:
        score = float(np.dot(np.array(emb, dtype=np.float64), text_emb))
        folder = path.parent.relative_to(output_dir).parts[0] \
            if path.parent != output_dir else ""
        scored.append((score, path, folder))
    scored.sort(key=lambda item: -item[0])
    return [{"path": path, "name": path.name, "folder": folder,
             "score": score} for score, path, folder in scored[:50]]


def collect_results(query: str, mode: str, status_cb=None) -> list[dict]:
    output_dir = latest_sorted_dir()
    if output_dir is None:
        raise RuntimeError("No sorted output folder found yet. Run Classify first.")
    if mode == "Semantic":
        return _semantic_results(query, output_dir, status_cb)
    return _text_results(query, mode, output_dir)


class SearchApp:
    def __init__(self, root):
        self.root = root
        self._queue: queue.Queue = queue.Queue()
        self._results: list[dict] = []
        self.query_var = tk.StringVar()
        self.mode_var = tk.StringVar(value="Semantic")
        self.status_var = tk.StringVar(
            value="Search the newest sorted output by meaning, OCR text, or filename.")
        self._build_widgets()
        self.root.after(100, self._poll_queue)

    def _build_widgets(self):
        frame = ttk.Frame(self.root, padding=14)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(0, weight=1)

        top = ttk.Frame(frame)
        top.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        top.columnconfigure(0, weight=1)
        entry = ttk.Entry(top, textvariable=self.query_var)
        entry.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        entry.bind("<Return>", lambda _e: self._search())
        ttk.Combobox(top, textvariable=self.mode_var, width=14,
                     state="readonly", values=list(SEARCH_MODES)).grid(
                         row=0, column=1, padx=4)
        self.search_btn = ttk.Button(top, text="Search", command=self._search,
                                     style="Accent.TButton")
        self.search_btn.grid(row=0, column=2, padx=(4, 0))

        ttk.Label(frame, textvariable=self.status_var,
                  style="Muted.TLabel").grid(
                      row=1, column=0, sticky="w", padx=2, pady=(0, 6))

        tree_frame = ttk.Frame(frame)
        tree_frame.grid(row=2, column=0, sticky="nsew")
        frame.rowconfigure(2, weight=1)
        self.tree = ttk.Treeview(tree_frame, columns=("file", "folder", "score"),
                                 show="headings", selectmode="browse")
        self.tree.heading("file", text="File")
        self.tree.heading("folder", text="Folder")
        self.tree.heading("score", text="Score")
        self.tree.column("file", width=520, anchor="w")
        self.tree.column("folder", width=180, anchor="w")
        self.tree.column("score", width=80, anchor="e")
        self.tree.pack(side="left", fill="both", expand=True)
        scrollbar = ttk.Scrollbar(tree_frame, orient="vertical",
                                  command=self.tree.yview)
        scrollbar.pack(side="right", fill="y")
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.bind("<Double-1>", lambda _e: self._open_selected())

        buttons = ttk.Frame(frame, style="Surface.TFrame", padding=6)
        buttons.grid(row=3, column=0, sticky="ew", pady=(6, 0))
        ttk.Button(buttons, text="Open Selected",
                   command=self._open_selected).pack(side="left", padx=4)
        ttk.Label(buttons, text="Double-click a result to open it.",
                  style="MutedSurface.TLabel").pack(side="left", padx=8)

    # ------------------------------------------------------------- actions
    def _search(self):
        query = self.query_var.get().strip()
        if not query:
            self.status_var.set("Type a search query first.")
            return
        mode = self.mode_var.get()
        self.search_btn.configure(state="disabled")
        self.status_var.set(f"Searching ({mode}) for “{query}”…")
        threading.Thread(target=self._worker, args=(query, mode),
                         daemon=True).start()

    def _worker(self, query, mode):
        try:
            results = collect_results(
                query, mode,
                status_cb=lambda m: self._queue.put(("status", m)))
            self._queue.put(("done", results))
        except Exception as exc:
            self._queue.put(("error", str(exc)))

    def _poll_queue(self):
        try:
            while True:
                kind, payload = self._queue.get_nowait()
                if kind == "status":
                    self.status_var.set(payload)
                elif kind == "done":
                    self._results = payload
                    for item in self.tree.get_children():
                        self.tree.delete(item)
                    for i, r in enumerate(self._results):
                        score = f"{r['score']:.3f}" if r.get("score") is not None else "-"
                        self.tree.insert("", "end", iid=str(i),
                                         values=(r["name"], r["folder"], score))
                    self.search_btn.configure(state="normal")
                    self.status_var.set(f"{len(self._results)} result(s).")
                elif kind == "error":
                    self.search_btn.configure(state="normal")
                    self.status_var.set(f"Error: {payload}")
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    def _open_selected(self):
        sel = self.tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        if 0 <= idx < len(self._results):
            open_path(self._results[idx]["path"])


def main() -> None:
    from theme import apply_theme
    root = tk.Tk()
    root.title("Ringo Organizer — Search")
    root.geometry("1000x700")
    apply_theme(root, dark=False)
    SearchApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
