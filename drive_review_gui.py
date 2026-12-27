#!/usr/bin/env python3
"""Drive Review tab: organize downloaded Drive files into their right
Share folders, per file, like the Review tab but for Drive originals.

Workflow:
  1. You download wrong-placed Drive files yourself (any structure —
     drop them in the inbox, default ~/Downloads/ShareReview/) and/or
     press "Download _Review from Drive" to pull the _Review queue
     (flat, with a file-ID manifest).
  2. Scan Inbox matches each local file back to its Drive original
     (manifest ID, else md5+size, else unique name+size).
    IMPORTANT: deleting/moving the Drive original yourself after
    downloading breaks the match on the next scan — the file then
    shows as NEW and will be UPLOADED to its destination (which is
    what you want in that case, just slower). Leave originals alone
    until Execute, and matched files move by ID with no re-upload.
  3. Per file: pick a destination Share folder (suggested from the
     filename/current location; existing Share tree + customs), or
     mark Trash / Keep. Decisions auto-save in the inbox.
  4. "Mark duplicate extras trash" clusters near-identical local
     images and marks all but the largest as Trash.
  5. Generate Plan writes drive_review_plan.csv (+ uploads CSV for
     unmatched new files). Execute runs Drive Manager's seeded
     metadata-move executor (moves/trashes by file ID on Drive —
     no re-upload) and uploads only unmatched files, each to its
     assigned folder. Undo logs land in Drive Manager's logs/.

Nothing on Drive changes until Execute (with confirmation).
Local inbox files are never moved or deleted by this tab.
"""

from __future__ import annotations

import csv
import hashlib
import json
import queue
import re
import subprocess
import sys
import threading
from pathlib import Path

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, simpledialog, ttk
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"Tkinter unavailable: {exc}")

from PIL import Image, ImageOps, ImageTk

from dm_bridge import drive_manager_python, find_drive_manager_dir
from theme import FONT_MONO, human_bytes, make_scrollable
from video_frames import VIDEO_EXTENSIONS

PROJECT_DIR = Path(__file__).resolve().parent
UI_FONT = "Segoe UI" if sys.platform.startswith("win") else "DejaVu Sans"

MANIFEST_NAME = "_drive_manifest.json"
DECISIONS_NAME = ".drive_review_decisions.json"
PLAN_NAME = "drive_review_plan.csv"
UPLOADS_NAME = "drive_review_uploads.csv"
SIDECAR_NAMES = {MANIFEST_NAME, DECISIONS_NAME, PLAN_NAME, UPLOADS_NAME}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".avif"}

# shared_analysis plan fields (Drive Manager) — duplicated here so the
# plan CSV is self-describing even without importing the DM package.
PLAN_FIELDS = ["action", "account_id", "file_id", "current_path",
               "current_name", "current_parent_path", "desired_name",
               "desired_parent_path", "keeper_path", "reason", "owner_email"]

DEFAULT_DESTINATIONS = [
    "Share/Anime", "Share/Memes", "Share/Games", "Share/School",
    "Share/Social/YouTube", "Share/Social/Facebook", "Share/Social/TikTok",
    "Share/Social/Messenger", "Share/Films", "Share/Duolingo",
    "Share/Memories", "Share/Memories/Camera", "Share/Personal",
    "Share/Life Journal", "Share/Phone Stuff", "Share/Edit",
    "Share/Files_by_Type", "Share/Old", "Share/Old/Camera",
    "Share/Projects", "Share/Drawings", "Share/Moral Manual",
    "Share/Gym Progress", "Share/Apk", "Share/Schedule", "Share/Codes",
    "Share/Unsorted/Ringo/_Review",
]

_PREFIX_DESTINATIONS = {
    "memes": "Share/Memes",
    "anime": "Share/Anime",
    "games": "Share/Games",
    "duolingo": "Share/Duolingo",
    "youtube": "Share/Social/YouTube",
    "facebook": "Share/Social/Facebook",
    "tiktok": "Share/Social/TikTok",
    "school": "Share/School",
    "film": "Share/Films",
    "films": "Share/Films",
    "movie": "Share/Films",
    "drawing": "Share/Drawings",
    "gym": "Share/Gym Progress",
}

_KEYWORD_DESTINATIONS = [
    ("gym", "Share/Gym Progress"),
    ("drawing", "Share/Drawings"),
    ("sketch", "Share/Drawings"),
    ("duolingo", "Share/Duolingo"),
]

# Review-style quick destinations: (key, destination, button label).
# Clicking one assigns that folder and advances — no scrolling a
# 300-item list. The full Share tree stays in the combobox below.
QUICK_ACTIONS = [
    ("1", "Share/Duolingo", "1 Duolingo"),
    ("2", "Share/Anime", "2 Anime"),
    ("3", "Share/Games", "3 Games"),
    ("4", "Share/Memes", "4 Memes"),
    ("5", "Share/Social/YouTube", "5 YouTube"),
    ("6", "Share/Social/Facebook", "6 Facebook"),
    ("7", "Share/Social/TikTok", "7 TikTok"),
    ("8", "Share/School", "8 School"),
    ("9", "Share/Films", "9 Films"),
    ("v", "Share/Life Journal", "V Life Journal"),
    ("o", "Share/Personal", "O Personal"),
    ("t", "_Trash", "T Trash"),
]
_QUICK_KEYS = {}
for _key, _dest, _label in QUICK_ACTIONS:
    _QUICK_KEYS[_dest] = _key

# Folder picker defaults that always appear first in the searchable
# list (short label -> destination). Everything else comes from the
# inventory tree at scan time, minus auto-group folders (see
# is_group_folder) — those are machine-made groupings, not labels.
_MORE_DEFAULTS = [
    ("Memories", "Share/Memories"),
    ("Camera", "Share/Memories/Camera"),
    ("Edit", "Share/Edit"),
    ("Files_by_Type", "Share/Files_by_Type"),
    ("Old", "Share/Old"),
    ("Projects", "Share/Projects"),
    ("Drawings", "Share/Drawings"),
    ("Moral Manual", "Share/Moral Manual"),
    ("Gym Progress", "Share/Gym Progress"),
    ("Phone Stuff", "Share/Phone Stuff"),
    ("Apk", "Share/Apk"),
    ("Schedule", "Share/Schedule"),
    ("Codes", "Share/Codes"),
    ("Messenger", "Share/Social/Messenger"),
    ("_Review", "Share/Unsorted/Ringo/_Review"),
]
_DEFAULT_FOLDER_DESTS = [dest for _label, dest in _MORE_DEFAULTS]


def short_label(dest: str) -> str:
    """Short label for a Share path: strip the Share/ prefix
    (e.g. Share/Social/YouTube -> Social/YouTube)."""
    dest = str(dest or "").strip("/")
    if dest.startswith("Share/"):
        return dest[len("Share/"):]
    return dest or "?"


def last_segment(dest: str) -> str:
    """Just the folder's own name (Share/Codes/Stuff -> Stuff)."""
    return str(dest or "").rstrip("/").split("/")[-1] or "?"


def is_group_folder(path: str) -> bool:
    """True for auto-made similar-scene group folders like
    ``Share/Memes/2026-12-23 - Memes (9 files)`` — machine groupings,
    not destination labels, so they stay out of the picker."""
    name = str(path or "").rstrip("/").split("/")[-1]
    return bool(re.search(r"\(\d+\s+files?\)\s*$", name, re.I))


def folder_labels(destinations: list[str]) -> dict[str, str]:
    """destination -> display label: just the last segment, unless
    two folders share that name, in which case show the path without
    the Share/ prefix to disambiguate (Codes/Stuff vs School/Stuff)."""
    counts: dict[str, int] = {}
    for dest in destinations:
        seg = last_segment(dest)
        counts[seg] = counts.get(seg, 0) + 1
    labels = {}
    for dest in destinations:
        seg = last_segment(dest)
        labels[dest] = short_label(dest) if counts.get(seg, 0) > 1 else seg
    return labels


def display_name(item: dict) -> str:
    """Just the filename (no path), for the header line."""
    return item.get("name") or Path(item.get("local_path") or "").name


# ------------------------------------------------------------------ pure helpers

def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def scan_inbox(folder: Path) -> list[dict]:
    """Every regular file under the inbox (recursive), with md5+size."""
    folder = Path(folder)
    items = []
    if not folder.is_dir():
        return items
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        if path.name in SIDECAR_NAMES or path.suffix == ".part":
            continue
        if ".drive_review_thumbs" in path.parts:
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        items.append({
            "local_path": str(path),
            "rel": path.relative_to(folder).as_posix(),
            "name": path.name, "size": size, "md5": file_md5(path),
            "drive_id": "", "drive_path": "", "match_kind": "new",
        })
    return items


def load_manifest_ids(inbox: Path) -> dict[str, str]:
    """rel-path -> Drive file_id from the downloader manifest."""
    path = Path(inbox) / MANIFEST_NAME
    out = {}
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return out
    for e in entries or []:
        rel = e.get("local_rel") or ""
        fid = e.get("file_id") or ""
        if rel and fid:
            out[rel] = fid
    return out


def latest_inventory_path() -> Path | None:
    dm_dir = find_drive_manager_dir()
    if dm_dir is None:
        return None
    folder = dm_dir / "reports" / "arnocodev"
    if not folder.is_dir():
        return None
    csvs = sorted(folder.glob("inventory_*.csv"), key=lambda p: p.stat().st_mtime)
    return csvs[-1] if csvs else None


def load_inventory_rows(path: Path | None) -> list[dict]:
    if path is None or not Path(path).is_file():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _dest_folder_id(dm_dir, account: str, dest: str, timeout=60) -> str:
    """Resolve a destination folder's Drive ID via a one-shot subprocess
    against Drive Manager (keeps this GUI dependency-light). Returns ''
    on any failure — callers treat '' as 'not found yet'."""
    try:
        code = (
            "import sys\n"
            "from src.auth import FULL_SCOPE, get_service_for_account\n"
            "from src.ringo_bridge import _find_path_ids_anywhere\n"
            f"svc = get_service_for_account({account!r}, scopes=[FULL_SCOPE],"
            " accounts_path='accounts.yaml', config_path='config.yaml')\n"
            f"ids = _find_path_ids_anywhere(svc, {dest!r})\n"
            "print(ids[-1] if ids else '')\n"
        )
        r = subprocess.run([drive_manager_python(dm_dir), "-c", code],
                           cwd=str(dm_dir), capture_output=True, text=True,
                           timeout=timeout)
        return (r.stdout or "").strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else ""
    except Exception:
        return ""


def _upload_single(dm_dir, account: str, local_path: str, dest: str,
                   name: str, timeout=300) -> bool:
    """Upload one local file to dest via drive_download's manifest mode.
    Used for files whose Drive original was deleted by the user."""
    import tempfile
    try:
        with tempfile.TemporaryDirectory() as td:
            man = Path(td) / "one.csv"
            with open(man, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=["local_path",
                                                   "destination_folder", "name"])
                w.writeheader()
                w.writerow({"local_path": str(local_path),
                            "destination_folder": dest, "name": name})
            r = subprocess.run(
                [drive_manager_python(dm_dir), "-m", "src.drive_download",
                 "upload-files", "--manifest", str(man),
                 "--account", account, "--workers", "1"],
                cwd=str(dm_dir), capture_output=True, text=True, timeout=timeout)
            return r.returncode == 0
    except Exception:
        return False


def match_items(items: list[dict], rows: list[dict],
                manifest_ids: dict[str, str]) -> list[dict]:
    """Attach Drive identity to inbox items (manifest > md5 > name+size)."""
    by_id = {}
    by_md5 = {}
    by_name_size = {}
    for r in rows:
        if (r.get("mimeType") or "") == "application/vnd.google-apps.folder":
            continue
        if r.get("id"):
            by_id[r["id"]] = r
        md5 = (r.get("md5Checksum") or "").lower()
        try:
            size = int(r.get("size_int") or 0)
        except (TypeError, ValueError):
            size = 0
        if md5 and size:
            by_md5.setdefault((md5, size), []).append(r)
        by_name_size.setdefault((r.get("name") or "", size), []).append(r)

    for item in items:
        item["drive_id"] = ""
        item["drive_path"] = ""
        item["match_kind"] = "new"
        fid = manifest_ids.get(item["rel"]) or ""
        row = by_id.get(fid) if fid else None
        kind = "manifest" if row else ""
        if row is None and item.get("md5"):
            cands = by_md5.get((item["md5"].lower(), item["size"]), [])
            if len(cands) == 1:
                row, kind = cands[0], "md5"
            elif len(cands) > 1:
                row, kind = cands[0], "md5-ambiguous"
        if row is None:
            cands = by_name_size.get((item["name"], item["size"]), [])
            if len(cands) == 1:
                row, kind = cands[0], "name+size"
        if row:
            item["drive_id"] = row.get("id") or ""
            item["drive_path"] = row.get("path") or ""
            item["match_kind"] = kind
    return items


def destinations_from_inventory(rows: list[dict],
                                custom: list[str] | None = None) -> list[str]:
    """Share destinations for the picker: defaults first, then real
    folders down to depth 3 below Share (Codes/Stuff, School/BulSU/DSA),
    excluding _Trash, quarantine folders, the stray Share/2026 folder,
    auto-made group folders (``(N files)``), and deep vendor internals
    (node_modules/.bin etc. would flood the search)."""
    found = []
    seen = set()
    for dest in DEFAULT_DESTINATIONS + _DEFAULT_FOLDER_DESTS:
        if dest not in seen and not is_group_folder(dest):
            seen.add(dest)
            found.append(dest)
    for r in rows:
        if (r.get("mimeType") or "") != "application/vnd.google-apps.folder":
            continue
        path = str(r.get("path") or "").lstrip("/")
        parts = path.split("/")
        if not path.startswith("Share/") or len(parts) < 2 or len(parts) > 4:
            continue
        if parts[1].startswith("_Duplicates") or parts[1] == "2026":
            continue
        if any(seg in ("node_modules", ".git", ".firebase", "__pycache__",
                       "dist", "build") for seg in parts):
            continue
        if dest_not_ok(path) or is_group_folder(path):
            continue
        if path not in seen:
            seen.add(path)
            found.append(path)
    for name in custom or []:
        dest = str(name or "").strip().strip("/")
        if dest and dest not in seen and not is_group_folder(dest):
            seen.add(dest)
            found.append(dest)
    return found


def dest_not_ok(path: str) -> bool:
    return path == "_Trash" or path.startswith("_Trash/")


def suggest_destination(item: dict) -> str:
    """Best-guess Share destination from filename prefix/keywords, else
    the matched Drive file's top folder, else Share/Personal."""
    name = item.get("name") or ""
    first = name.split("_")[0].split("-")[0].split(" ")[0].lower()
    if first in _PREFIX_DESTINATIONS:
        return _PREFIX_DESTINATIONS[first]
    low = name.lower()
    for keyword, dest in _KEYWORD_DESTINATIONS:
        if keyword in low:
            return dest
    drive_path = item.get("drive_path") or ""
    if drive_path.startswith("Share/") and not drive_path.startswith("Share/Unsorted/"):
        parts = drive_path.split("/")
        if len(parts) > 2:
            if parts[1] == "Social" and len(parts) > 3:
                return f"Share/Social/{parts[2]}"
            return f"Share/{parts[1]}"
    return "Share/Personal"


def _image_hashes(path: Path):
    """(dhash, ahash, mean_rgb) for an image file, or None.

    Mean colour matters: flat red and flat blue images share the
    all-zero grayscale hashes but are visually different.
    """
    try:
        rgb = Image.open(path).convert("RGB")
        img = rgb.convert("L")
    except Exception:
        return None
    small = img.resize((9, 8))
    gp = list(small.getdata())
    dhash = 0
    for y in range(8):
        row = gp[y * 9:(y + 1) * 9]
        for x in range(8):
            dhash = (dhash << 1) | (1 if row[x] > row[x + 1] else 0)
    a = list(img.resize((8, 8)).getdata())
    mean = sum(a) / len(a)
    ahash = 0
    for v in a:
        ahash = (ahash << 1) | (1 if v > mean else 0)
    thumb = rgb.resize((8, 8))
    pixels = list(thumb.getdata())
    mean_rgb = tuple(sum(p[c] for p in pixels) // len(pixels) for c in range(3))
    return dhash, ahash, mean_rgb


def mark_duplicate_extras(items: list[dict], decisions: dict) -> tuple[int, int]:
    """Cluster near-identical local images; mark all but the largest
    in each cluster as Trash in ``decisions`` (mutated). Returns
    (clusters, extras_marked)."""
    hashed = []
    for idx, item in enumerate(items):
        if Path(item["local_path"]).suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        h = _image_hashes(Path(item["local_path"]))
        if h:
            hashed.append((idx, h[0], h[1], h[2]))
    parent = list(range(len(hashed)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a in range(len(hashed)):
        for b in range(a + 1, len(hashed)):
            dh = bin(hashed[a][1] ^ hashed[b][1]).count("1")
            ah = bin(hashed[a][2] ^ hashed[b][2]).count("1")
            colour = sum(abs(hashed[a][3][c] - hashed[b][3][c]) for c in range(3))
            if dh <= 6 and ah <= 6 and colour <= 24:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra
    groups: dict[int, list[int]] = {}
    for pos, (idx, _d, _a, _c) in enumerate(hashed):
        groups.setdefault(find(pos), []).append(idx)
    clusters = extras = 0
    for members in groups.values():
        if len(members) < 2:
            continue
        clusters += 1
        keeper = max(members, key=lambda i: items[i]["size"])
        for i in members:
            if i == keeper:
                continue
            decisions[items[i]["rel"]] = {"action": "trash", "destination": ""}
            extras += 1
    return clusters, extras


def build_plan(items: list[dict], decisions: dict):
    """(move_rows, upload_entries, summary) from review decisions.

    Matched items become metadata move/trash rows (shared_analysis
    plan format, executed by file ID). Unmatched items assigned a
    destination become upload entries for drive_download upload-files.
    Unmatched items marked Trash are left alone locally (counted).
    """
    move_rows = []
    uploads = []
    summary = {"move": 0, "trash": 0, "upload": 0, "keep": 0,
               "undecided": 0, "local_trash_only": 0, "missing_dest": 0,
               "by_destination": {}}
    for item in items:
        dec = decisions.get(item["rel"]) or {}
        action = dec.get("action") or ""
        if not action:
            summary["undecided"] += 1
            continue
        if action == "keep":
            summary["keep"] += 1
            continue
        drive_path = item.get("drive_path") or ""
        drive_parent = "/".join(drive_path.split("/")[:-1])
        if action == "trash":
            if item.get("drive_id"):
                move_rows.append({
                    "action": "trash_file",
                    "account_id": "arnocodev",
                    "file_id": item["drive_id"],
                    "current_path": drive_path,
                    "current_name": Path(drive_path).name,
                    "current_parent_path": drive_parent,
                    "desired_name": Path(drive_path).name,
                    "desired_parent_path": drive_parent,
                    "keeper_path": "",
                    "reason": "marked trash in Drive Review",
                    "owner_email": "",
                })
                summary["trash"] += 1
            else:
                summary["local_trash_only"] += 1
            continue
        # action == move
        dest = str(dec.get("destination") or "").strip().strip("/")
        if not dest or dest_not_ok(dest):
            summary["missing_dest"] += 1
            continue
        summary["by_destination"][dest] = \
            summary["by_destination"].get(dest, 0) + 1
        if item.get("drive_id"):
            if dest == drive_parent and item["name"] == Path(drive_path).name:
                summary["keep"] += 1
                continue
            move_rows.append({
                "action": "move_file",
                "account_id": "arnocodev",
                "file_id": item["drive_id"],
                "current_path": drive_path,
                "current_name": Path(drive_path).name,
                "current_parent_path": drive_parent,
                "desired_name": item["name"],
                "desired_parent_path": dest,
                "keeper_path": "",
                "reason": "assigned in Drive Review",
                "owner_email": "",
            })
            summary["move"] += 1
        else:
            uploads.append({"local_path": item["local_path"],
                            "destination_folder": dest,
                            "name": item["name"]})
            summary["upload"] += 1
    return move_rows, uploads, summary


def write_plan_csvs(inbox: Path, move_rows: list[dict],
                    uploads: list[dict]) -> tuple[Path, Path]:
    inbox = Path(inbox)
    plan_path = inbox / PLAN_NAME
    with open(plan_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=PLAN_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(move_rows)
    uploads_path = inbox / UPLOADS_NAME
    with open(uploads_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["local_path",
                                           "destination_folder", "name"])
        w.writeheader()
        w.writerows(uploads)
    return plan_path, uploads_path


# ------------------------------------------------------------------ GUI

class DriveReviewApp:
    def __init__(self, root):
        self.root = root
        self._embedded = not isinstance(root, tk.Tk)
        if not self._embedded:
            root.title("Drive Review — organize downloaded Drive files")
            root.geometry("1100x850")
            root.minsize(900, 650)
        self._queue: queue.Queue = queue.Queue()
        self._proc = None
        self.items: list[dict] = []
        self.index = 0
        self.decisions: dict = {}
        self._history: list[str] = []
        self._photo = None
        self._custom_destinations: list[str] = []
        self._load_custom_destinations()

        self.inbox_var = tk.StringVar(
            value=str(Path.home() / "Downloads" / "ShareReview"))
        self.dest_var = tk.StringVar()
        self.status_var = tk.StringVar(
            value="Put your downloaded files in the inbox (or "
                  "download _Review), then Scan Inbox.")
        self.progress_var = tk.StringVar(value="")
        self.inventory_var = tk.StringVar(value="")

        self._build_ui()
        self.root.after(120, self._poll_queue)

    # ------------------------------------------------------------ UI
    def _build_ui(self):
        parent = make_scrollable(self.root, padding=0)
        parent.columnconfigure(0, weight=1)

        inbox_frame = ttk.LabelFrame(parent, text="Inbox folder", padding=8)
        inbox_frame.pack(fill="x", padx=8, pady=(8, 4))
        row = ttk.Frame(inbox_frame)
        row.pack(fill="x")
        ttk.Entry(row, textvariable=self.inbox_var).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Browse…", command=self._browse_inbox).pack(side="left", padx=4)
        btns = ttk.Frame(inbox_frame)
        btns.pack(fill="x", pady=(6, 0))
        ttk.Button(btns, text="⇓ Download _Review from Drive",
                   command=self._download_review).pack(side="left", padx=4)
        ttk.Button(btns, text="⟳ Scan Inbox", command=self._scan_async).pack(side="left", padx=4)
        ttk.Button(btns, text="Mark duplicate extras trash",
                   command=self._mark_dupes_async).pack(side="left", padx=4)
        ttk.Label(inbox_frame, textvariable=self.inventory_var,
                  style="Muted.TLabel").pack(anchor="w", padx=4, pady=(4, 0))

        stats = ttk.Frame(parent)
        stats.pack(fill="x", padx=8)
        ttk.Label(stats, textvariable=self.progress_var,
                  font=(UI_FONT, 11, "bold")).pack(side="right", padx=4)
        self.dupes_var = tk.StringVar(value="")
        ttk.Label(stats, textvariable=self.dupes_var,
                  style="Muted.TLabel").pack(side="left", padx=4)

        self.canvas = tk.Canvas(parent, bg="#111111", height=310,
                                highlightthickness=1, highlightbackground="#3a4150",
                                highlightcolor="#3a4150")
        self.canvas.pack(fill="both", expand=True, padx=8, pady=6)
        self.canvas.bind("<Configure>", lambda _e: self._render_current())

        self.filename_var = tk.StringVar()
        ttk.Label(parent, textvariable=self.filename_var,
                  font=FONT_MONO).pack()
        self.match_var = tk.StringVar()
        ttk.Label(parent, textvariable=self.match_var,
                  style="Muted.TLabel").pack(pady=(0, 2))

        # Review-style destination dock: quick category buttons assign
        # immediately (keys 1-9/V/O/T); "More folders" covers the rest
        # of the Share tree by short label; the combobox remains as a
        # typed fallback so nothing requires scrolling a huge list.
        quick_dock = ttk.Frame(parent, style="Surface.TFrame", padding=8)
        quick_dock.pack(fill="x", padx=8, pady=(0, 2))
        quick_grid = ttk.Frame(quick_dock, padding=0)
        quick_grid.pack(fill="x")
        for col in range(4):
            quick_grid.columnconfigure(col, weight=1)
        for i, (_key, _dest, label) in enumerate(QUICK_ACTIONS):
            r, c = divmod(i, 4)
            ttk.Button(quick_grid, text=label,
                       command=lambda d=_dest: self._assign_quick(d)).grid(
                           row=r, column=c, padx=4, pady=3, sticky="ew")

        # Searchable folder picker (replaces the More button grid):
        # type to filter by short label, click a result or press
        # Enter to assign. Labels are just the folder name (Stuff),
        # full path only when two folders share a name.
        pick_row = ttk.Frame(parent, padding=0)
        pick_row.pack(fill="x", padx=8, pady=(2, 0))
        ttk.Label(pick_row, text="Destination:").pack(side="left", padx=4)
        self.dest_search_var = tk.StringVar()
        search_entry = ttk.Entry(pick_row, textvariable=self.dest_search_var)
        search_entry.pack(side="left", fill="x", expand=True, padx=4)
        search_entry.bind("<KeyRelease>", lambda _e: self._refresh_folder_list())
        search_entry.bind("<Return>", lambda _e: self._apply_folder_search())
        ttk.Button(pick_row, text="＋ New…",
                   command=self._new_destination).pack(side="left", padx=4)
        self.dest_current_var = tk.StringVar(value="(no folder chosen)")
        self.folder_list = tk.Listbox(parent, height=5, exportselection=False,
                                      font=(UI_FONT, 10))
        self.folder_list.pack(fill="x", padx=8, pady=(2, 0))
        self.folder_list.bind("<<ListboxSelect>>",
                              lambda _e: self._select_folder_result())
        self.folder_list.bind("<Double-Button-1>",
                              lambda _e: self._apply_folder_search())
        self.folder_list.bind("<Return>", lambda _e: self._apply_folder_search())
        ttk.Label(parent, textvariable=self.dest_current_var,
                  style="Muted.TLabel").pack(anchor="w", padx=8, pady=(0, 4))
        self._folder_dests: list[str] = []
        self._folder_labels: dict[str, str] = {}
        self._dest_by_label: dict[str, str] = {}
        self._set_destinations(list(dict.fromkeys(
            DEFAULT_DESTINATIONS + _DEFAULT_FOLDER_DESTS)))

        dock = ttk.Frame(parent, style="Surface.TFrame", padding=8)
        dock.pack(fill="x", padx=8, pady=(0, 4))
        ttk.Button(dock, text="✓ Assign & Next", style="Accent.TButton",
                   command=lambda: self._decide("move")).pack(side="left", padx=4)
        ttk.Button(dock, text="🗑 Trash & Next",
                   command=lambda: self._decide("trash")).pack(side="left", padx=4)
        ttk.Button(dock, text="Keep / Skip",
                   command=lambda: self._decide("keep")).pack(side="left", padx=4)
        ttk.Button(dock, text="◀ Prev", command=self._prev).pack(side="left", padx=4)
        ttk.Button(dock, text="Next ▶", command=self._next).pack(side="left", padx=4)
        ttk.Button(dock, text="U Undo", command=self._undo).pack(side="left", padx=4)

        exec_dock = ttk.Frame(parent, style="Surface.TFrame", padding=8)
        exec_dock.pack(fill="x", padx=8, pady=(0, 4))
        ttk.Button(exec_dock, text="Generate Drive Plan",
                   command=self._generate_plan).pack(side="left", padx=4)
        ttk.Button(exec_dock, text="▶ Execute on Drive…",
                   style="Accent.TButton",
                   command=self._execute).pack(side="left", padx=4)
        ttk.Button(exec_dock, text="Open Inbox",
                   command=self._open_inbox).pack(side="left", padx=4)
        ttk.Label(exec_dock, textvariable=self.status_var,
                  style="Muted.TLabel").pack(side="left", padx=8)

        ttk.Label(
            parent,
            text=("Matched files are moved on Drive by file ID (no re-upload); "
                  "unmatched new files upload to their assigned folder. "
                  "Trash goes through Drive Manager's quarantine fallback "
                  "when the executing account can't delete the owner's file. "
                  "Nothing local is moved or deleted."),
            style="Muted.TLabel", wraplength=900,
        ).pack(padx=8, pady=(0, 4))
        self.log_text = tk.Text(parent, height=6, wrap="word", state="disabled",
                                bg="#1a1d24", fg="#cfd6e4",
                                insertbackground="#cfd6e4", font=FONT_MONO,
                                highlightthickness=1, highlightcolor="#313844")
        self.log_text.pack(fill="x", padx=8, pady=(0, 8))
        for key, _dest, _label in QUICK_ACTIONS:
            if key.lower() == "t":
                continue  # bound below as trash (nicer than move-to-_Trash)
            self.root.bind(key, lambda _e, k=key: self._quick_key(k))
            self.root.bind(key.upper(), lambda _e, k=key: self._quick_key(k))
        self.root.bind("<Return>", lambda _e: self._decide("move"))
        self.root.bind("t", lambda _e: self._decide("trash"))
        self.root.bind("T", lambda _e: self._decide("trash"))
        self.root.bind("u", lambda _e: self._undo())
        self.root.bind("U", lambda _e: self._undo())

    # ------------------------------------------------------------ helpers
    def _inbox(self) -> Path:
        return Path(self.inbox_var.get()).expanduser()

    def _decisions_path(self) -> Path:
        return self._inbox() / DECISIONS_NAME

    def _load_decisions(self):
        try:
            data = json.loads(self._decisions_path().read_text(encoding="utf-8"))
            self.decisions = data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            self.decisions = {}

    def _save_decisions(self):
        try:
            self._decisions_path().write_text(
                json.dumps(self.decisions, indent=1), encoding="utf-8")
        except OSError:
            pass

    def _custom_path(self) -> Path:
        return PROJECT_DIR / ".drive_review_folders.json"

    def _load_custom_destinations(self):
        try:
            data = json.loads(self._custom_path().read_text(encoding="utf-8"))
            self._custom_destinations = [str(x) for x in (data or [])]
        except (OSError, ValueError):
            self._custom_destinations = []

    def _save_custom_destinations(self):
        try:
            self._custom_path().write_text(
                json.dumps(self._custom_destinations, indent=1),
                encoding="utf-8")
        except OSError:
            pass

    def _log(self, line: str):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", line + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _poll_queue(self):
        try:
            while True:
                kind, payload = self._queue.get_nowait()
                if kind == "log":
                    self._log(payload)
                elif kind == "scan_done":
                    self._on_scan_done(payload)
                elif kind == "dupes_done":
                    count, clusters, decisions = payload
                    self.decisions = decisions
                    self._save_decisions()
                    self.dupes_var.set(
                        f"duplicate clusters: {clusters} · extras marked trash: {count}")
                    self.status_var.set(
                        f"Marked {count} duplicate extras as Trash "
                        f"({clusters} clusters). Review before executing.")
                    self._show_current()
                elif kind == "proc_done":
                    tag, rc = payload
                    self.status_var.set(f"{tag} finished (exit {rc}).")
                    if tag == "download _Review":
                        self._scan_async()
                    elif tag.startswith("execute"):
                        self.status_var.set(
                            f"Execute finished (exit {rc}). Re-run Scan "
                            "Inbox after a fresh Drive audit to verify.")
                elif kind == "error":
                    self.status_var.set(f"Error: {payload}")
                    self._log(f"ERROR: {payload}")
        except queue.Empty:
            pass
        self.root.after(120, self._poll_queue)

    def _run_streaming(self, argv, cwd, done_tag):
        def worker():
            try:
                proc = subprocess.Popen(
                    argv, cwd=str(cwd), stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, bufsize=1)
                self._proc = proc
                for line in proc.stdout:
                    self._queue.put(("log", line.rstrip()))
                rc = proc.wait()
            except Exception as exc:  # noqa: BLE001
                rc = -1
                self._queue.put(("error", f"{done_tag}: {exc}"))
            self._queue.put(("proc_done", (done_tag, rc)))

        threading.Thread(target=worker, daemon=True).start()

    # ------------------------------------------------------------ actions
    def _browse_inbox(self):
        chosen = filedialog.askdirectory(initialdir=self.inbox_var.get())
        if chosen:
            self.inbox_var.set(chosen)
            self._scan_async()

    def _open_inbox(self):
        from desktop_utils import open_path
        open_path(str(self._inbox()))

    def _assign_quick(self, dest: str):
        """Review-style button: assign this folder and advance.
        Trash marks the file for trash/quarantine on execute."""
        self.dest_var.set(dest)
        if dest == "_Trash":
            self._decide("trash")
        else:
            self._decide("move")

    def _quick_key(self, key: str):
        for k, dest, _label in QUICK_ACTIONS:
            if k.lower() == str(key).lower():
                self._assign_quick(dest)
                return

    # ------------------------------------------------------------ folder picker
    def _set_destinations(self, destinations: list[str]):
        """(Re)build the searchable folder list from a destination set."""
        self._folder_dests = [d for d in destinations
                              if not dest_not_ok(d) and not is_group_folder(d)]
        self._folder_labels = folder_labels(self._folder_dests)
        self._dest_by_label = {label: dest
                               for dest, label in self._folder_labels.items()}
        self._refresh_folder_list()

    def _add_destination(self, dest: str):
        norm = str(dest or "").strip().strip("/")
        if not norm or dest_not_ok(norm) or is_group_folder(norm):
            return
        if norm not in self._folder_dests:
            self._folder_dests.append(norm)
            self._folder_labels = folder_labels(self._folder_dests)
            self._dest_by_label = {label: d
                                   for d, label in self._folder_labels.items()}
            self._refresh_folder_list()

    def _refresh_folder_list(self):
        query = self.dest_search_var.get().strip().lower()
        self.folder_list.delete(0, "end")
        shown = 0
        for dest in self._folder_dests:
            label = self._folder_labels.get(dest, short_label(dest))
            haystack = f"{label} {short_label(dest)} {dest}".lower()
            if query and query not in haystack:
                continue
            self.folder_list.insert("end", label)
            shown += 1
            if shown >= 200:
                break
        if shown:
            self.folder_list.selection_set(0)

    def _selected_folder_dest(self) -> str:
        sel = self.folder_list.curselection()
        if not sel:
            return ""
        label = self.folder_list.get(sel[0])
        return self._dest_by_label.get(label, "")

    def _select_folder_result(self):
        dest = self._selected_folder_dest()
        if dest:
            self.dest_var.set(dest)
            self.dest_current_var.set(f"→ {short_label(dest)}")

    def _apply_folder_search(self):
        """Enter/click on a result: assign it and advance (move)."""
        dest = self._selected_folder_dest()
        if not dest:
            # typed a full path / short label exactly? resolve it.
            typed = self.dest_search_var.get().strip().strip("/")
            if typed.startswith("Share/"):
                dest = typed
            else:
                dest = self._dest_by_label.get(
                    typed, "") or self._dest_by_label.get(
                    f"Share/{typed}", "")
        if dest:
            self._assign_quick(dest)
        else:
            self.status_var.set(
                "No folder matches — click a result or use ＋ New….")

    def _sync_picker_for_current(self, dest: str):
        """Show the current file's destination in the picker (search
        cleared, entry selects it) without triggering a move."""
        self.dest_var.set(dest)
        label = self._folder_labels.get(dest)
        if label is None:
            self._add_destination(dest)
            label = self._folder_labels.get(dest, short_label(dest))
        self.dest_current_var.set(f"→ {short_label(dest)}")
        try:
            self.dest_search_var.set("")
        except Exception:
            pass
        self._refresh_folder_list()
        for i in range(self.folder_list.size()):
            if self.folder_list.get(i) == label:
                self.folder_list.selection_clear(0, "end")
                self.folder_list.selection_set(i)
                self.folder_list.activate(i)
                break

    def _new_destination(self):
        name = simpledialog.askstring(
            "New destination", "New Share folder path "
            "(e.g. Share/Memes/Funny or JustAName):", parent=self.root)
        if not name:
            return
        dest = name.strip().strip("/")
        if not dest.startswith("Share/"):
            dest = f"Share/{dest}"
        if dest not in self._custom_destinations:
            self._custom_destinations.append(dest)
            self._save_custom_destinations()
        self._add_destination(dest)
        self._sync_picker_for_current(dest)

    def _download_review(self):
        dm_dir = find_drive_manager_dir()
        inv = latest_inventory_path()
        if dm_dir is None or inv is None:
            self.status_var.set(
                "Drive Manager not found (~/projects/drive-manager) or no "
                "inventory in reports/arnocodev/. Run a Drive audit first.")
            return
        self._inbox().mkdir(parents=True, exist_ok=True)
        self.status_var.set("Downloading _Review from Drive…")
        self._run_streaming(
            [drive_manager_python(dm_dir), "-m", "src.drive_download",
             "download", "--inventory", str(inv),
             "--prefix", "Share/Unsorted/Ringo/_Review/",
             "--out", str(self._inbox()), "--subdir", "_Review",
             "--workers", "4"],
            dm_dir, "download _Review")

    def _scan_async(self):
        inbox = self._inbox()
        self._load_decisions()

        def worker():
            try:
                inv = latest_inventory_path()
                rows = load_inventory_rows(inv)
                items = scan_inbox(inbox)
                match_items(items, rows, load_manifest_ids(inbox))
                self._queue.put(("scan_done", (items, inv, rows)))
            except Exception as exc:  # noqa: BLE001
                self._queue.put(("error", f"scan failed: {exc}"))

        self.status_var.set("Scanning inbox…")
        threading.Thread(target=worker, daemon=True).start()

    def _on_scan_done(self, payload):
        items, inv, rows = payload
        self.items = items
        self.inventory_var.set(
            f"Drive inventory: {inv.name if inv else '(none found)'}" +
            (f" · matched by ID/md5/name, {sum(1 for i in items if i['drive_id'])}"
             f"/{len(items)} matched" if items else ""))
        dests = destinations_from_inventory(rows, self._custom_destinations)
        self._set_destinations(dests)
        # start at the first undecided file
        self.index = next(
            (i for i, it in enumerate(items)
             if it["rel"] not in self.decisions), 0)
        self._show_current()
        undecided = sum(1 for it in items if it["rel"] not in self.decisions)
        self.status_var.set(
            f"Scanned {len(items)} files ({undecided} undecided). "
            "Assign a destination per file, then Generate Drive Plan.")

    def _mark_dupes_async(self):
        if not self.items:
            self.status_var.set("Scan the inbox first.")
            return
        items_snapshot = list(self.items)
        decisions_snapshot = dict(self.decisions)

        def worker():
            try:
                clusters, extras = mark_duplicate_extras(
                    items_snapshot, decisions_snapshot)
                self._queue.put(("dupes_done",
                                 (extras, clusters, decisions_snapshot)))
            except Exception as exc:  # noqa: BLE001
                self._queue.put(("error", f"duplicate scan failed: {exc}"))

        self.dupes_var.set("scanning for duplicate images…")
        threading.Thread(target=worker, daemon=True).start()

    # ------------------------------------------------------------ queue navigation
    def _current(self):
        if 0 <= self.index < len(self.items):
            return self.items[self.index]
        return None

    def _show_current(self):
        item = self._current()
        if item is None:
            self.filename_var.set("No files loaded. Put downloads in the inbox and Scan.")
            self.match_var.set("")
            self.progress_var.set("")
            self.canvas.delete("all")
            return
        decided = sum(1 for it in self.items if it["rel"] in self.decisions)
        self.progress_var.set(f"{self.index + 1} / {len(self.items)} · "
                              f"decided {decided}")
        self.filename_var.set(f"{display_name(item)}  ({human_bytes(item['size'])})")
        if item.get("drive_path"):
            self.match_var.set(
                f"Drive: {Path(item['drive_path']).name}  "
                f"(matched by {item['match_kind']} — will MOVE on Drive)")
        else:
            self.match_var.set(
                "NEW — no Drive original matched (will UPLOAD as a new file)")
        dec = self.decisions.get(item["rel"]) or {}
        if dec.get("destination"):
            self._sync_picker_for_current(dec["destination"])
        else:
            self._sync_picker_for_current(suggest_destination(item))
        self._render_current()

    def _render_current(self):
        item = self._current()
        self.canvas.delete("all")
        if item is None:
            return
        w = max(self.canvas.winfo_width(), 200)
        h = max(self.canvas.winfo_height(), 150)
        path = Path(item["local_path"])
        img_path = path
        if path.suffix.lower() in VIDEO_EXTENSIONS:
            img_path = self._video_preview(item)
            if img_path is None:
                self.canvas.create_text(
                    w // 2, h // 2, fill="#cfd6e4", font=(UI_FONT, 13),
                    text=f"Video: {item['name']}\n(no preview available)")
                return
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception:
            self.canvas.create_text(
                w // 2, h // 2, fill="#cfd6e4", font=(UI_FONT, 13),
                text=f"No preview for {item['name']}")
            return
        img.thumbnail((w - 16, h - 16))
        self._photo = ImageTk.PhotoImage(img)
        self.canvas.create_image(w // 2, h // 2, image=self._photo)

    def _video_preview(self, item) -> Path | None:
        try:
            from video_frames import extract_frames
            cache_dir = (self._inbox() / ".drive_review_thumbs"
                         / (item.get("md5") or "video")[:12])
            cached = sorted(cache_dir.glob("*.jpg")) if cache_dir.is_dir() else []
            if cached:
                return cached[0]
            frames = extract_frames(Path(item["local_path"]), cache_dir)
            return frames[0] if frames else None
        except Exception:
            return None

    def _decide(self, action: str):
        item = self._current()
        if item is None:
            return
        dest = self.dest_var.get().strip().strip("/")
        self.decisions[item["rel"]] = {
            "action": action,
            "destination": dest if action == "move" else "",
        }
        self._history.append(item["rel"])
        self._save_decisions()
        # advance to next undecided (wrap once)
        nxt = None
        for step in range(1, len(self.items) + 1):
            cand = (self.index + step) % len(self.items)
            if self.items[cand]["rel"] not in self.decisions:
                nxt = cand
                break
        self.index = nxt if nxt is not None else min(
            self.index + 1, len(self.items) - 1)
        self._show_current()

    def _undo(self):
        while self._history:
            rel = self._history.pop()
            if rel in self.decisions:
                del self.decisions[rel]
                self._save_decisions()
                for i, it in enumerate(self.items):
                    if it["rel"] == rel:
                        self.index = i
                        break
                self._show_current()
                return

    def _prev(self):
        if self.items:
            self.index = max(0, self.index - 1)
            self._show_current()

    def _next(self):
        if self.items:
            self.index = min(len(self.items) - 1, self.index + 1)
            self._show_current()

    # ------------------------------------------------------------ plan + execute
    def _generate_plan(self):
        if not self.items:
            self.status_var.set("Scan the inbox first.")
            return None
        move_rows, uploads, summary = build_plan(self.items, self.decisions)
        plan_path, uploads_path = write_plan_csvs(
            self._inbox(), move_rows, uploads)
        self._log(f"plan: {len(move_rows)} Drive moves/trashes -> {plan_path}")
        self._log(f"uploads (unmatched new files): {len(uploads)} -> {uploads_path}")
        for dest, count in sorted(summary["by_destination"].items()):
            self._log(f"  {dest}: {count}")
        self.status_var.set(
            f"Plan ready: {summary['move']} moves, {summary['trash']} trashes, "
            f"{summary['upload']} uploads, {summary['keep']} kept, "
            f"{summary['undecided']} undecided"
            + (f", {summary['missing_dest']} missing destination"
               if summary["missing_dest"] else "") + ".")
        return plan_path, uploads_path, summary

    def _execute(self):
        generated = self._generate_plan()
        if generated is None:
            return
        plan_path, uploads_path, summary = generated
        if not summary["move"] and not summary["trash"] and not summary["upload"]:
            self.status_var.set("Nothing to execute yet — decide some files first.")
            return
        dm_dir = find_drive_manager_dir()
        inv = latest_inventory_path()
        if dm_dir is None or inv is None:
            self.status_var.set(
                "Drive Manager or its inventory not found; cannot execute.")
            return
        if not messagebox.askyesno(
                "Execute on Drive?",
                f"Moves: {summary['move']}\nTrashes: {summary['trash']}\n"
                f"Uploads (new files): {summary['upload']}\n\n"
                "Matched files are moved/trashed on Drive by file ID "
                "(undo log in Drive Manager logs/). Continue?",
                parent=self.root):
            return
        py = drive_manager_python(dm_dir)
        self.status_var.set("Executing on Drive… (watch the log)")

        def _drain(proc):
            for line in proc.stdout:
                self._queue.put(("log", line.rstrip()))

        def worker():
            # start_new_session detaches the child from this terminal/
            # process group: closing/minimizing the GUI (or its parent
            # shell exiting) must not SIGHUP-kill a half-finished run.
            # Completion is verified from the executor's JSONL undo log
            # written into Drive Manager logs/ (drive_simplify_*.jsonl
            # newer than just now) — a killed run writes no complete
            # log, so missing rows are reported, never silent.
            rc_all = 0
            expected = summary["move"] + summary["trash"]
            done_count = 0
            fail_msgs: list[str] = []
            try:
                if expected:
                    import time as _time
                    started = _time.time()
                    proc = subprocess.Popen(
                        [py, "-m", "src.shared_analysis", "execute",
                         "--plan", str(plan_path), "--inventory", str(inv),
                         "--execute", "--confirm", "--workers", "4"],
                        cwd=str(dm_dir), stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, bufsize=1,
                        start_new_session=True)
                    for line in proc.stdout:
                        line = line.rstrip()
                        self._queue.put(("log", line))
                        if line.startswith("progress "):
                            try:
                                done_count = int(line.split()[1].split("/")[0])
                            except Exception:
                                pass
                        elif "FAILED" in line or "resolution failed" in line:
                            fail_msgs.append(line)
                    rc_all = proc.wait()
                    # Verify from the JSONL undo log (authoritative):
                    # newest drive_simplify_*.jsonl modified after start.
                    import glob as _glob
                    logs = sorted(
                        _glob.glob(str(dm_dir / "logs" / "drive_simplify_*.jsonl")),
                        key=lambda p: Path(p).stat().st_mtime, reverse=True)
                    verified = 0
                    for lp in logs[:1]:
                        if Path(lp).stat().st_mtime >= started - 60:
                            try:
                                verified = sum(
                                    1 for ln in open(lp, encoding="utf-8")
                                    if ln.strip())
                            except OSError:
                                verified = 0
                    self._queue.put((
                        "log",
                        f"[verify] executor log entries={verified} "
                        f"expected={expected} progress={done_count} "
                        f"exit={rc_all}"))
                    if verified < expected:
                        self._queue.put((
                            "log",
                            f"[INCOMPLETE] only {verified}/{expected} "
                            "actions are in the undo log — the rest did "
                            "not finish. Re-run Execute (or run the same "
                            "plan CLI) to finish the remainder."))
                        rc_all = rc_all or 3
                if summary["upload"] and rc_all == 0:
                    proc = subprocess.Popen(
                        [py, "-m", "src.drive_download", "upload-files",
                         "--manifest", str(uploads_path), "--workers", "2"],
                        cwd=str(dm_dir), stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, bufsize=1,
                        start_new_session=True)
                    _drain(proc)
                    rc_all = proc.wait()
            except Exception as exc:  # noqa: BLE001
                rc_all = -1
                self._queue.put(("error", f"execute failed: {exc}"))
            if fail_msgs:
                self._queue.put(("log", f"[failures: {len(fail_msgs)}] "
                                        + " | ".join(fail_msgs[:3])))
            self._queue.put(("proc_done", ("execute", rc_all)))

        threading.Thread(target=worker, daemon=True).start()


def main() -> None:
    root = tk.Tk()
    DriveReviewApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
