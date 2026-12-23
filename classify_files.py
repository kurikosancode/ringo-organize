#!/usr/bin/env python3
"""Sort non-image/video files by type (Drive Manager style).

Images and videos are handled semantically by classify_v3.py /
classify_videos.py; everything else from a phone folder (audio,
documents, archives, code, installers, ...) has no visual content to
classify, so it is filed by extension into the same type folders the
Drive Manager uses (03_Audio_Music, 04_Documents_PDFs, ...). Copies
only — originals untouched — and appends rows to <output>/report.csv.

    python classify_files.py --input <folder> -o <output> [--dry-run]
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
import zipfile
from pathlib import Path

from organize import REPORT_FIELDS, file_hash, load_config, unique_destination
from video_frames import VIDEO_EXTENSIONS

# Extension -> type folder. Mirrors drive-manager/rules.yaml (type
# categories other than photos/videos, which Ringo handles itself).
TYPE_FOLDERS: dict[str, list[str]] = {
    "03_Audio_Music": [".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac",
                       ".aif", ".aiff"],
    "08_Code_Data": [".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".c",
                     ".cpp", ".h", ".cs", ".go", ".rs", ".rb", ".php",
                     ".sh", ".json", ".xml", ".yaml", ".yml", ".toml",
                     ".ini", ".css", ".html", ".htm", ".sql"],
    "05_Spreadsheets": [".xls", ".xlsx", ".csv", ".ods"],
    "06_Presentations": [".ppt", ".pptx", ".odp", ".key"],
    "04_Documents_PDFs": [".pdf", ".doc", ".docx", ".txt", ".rtf", ".odt",
                          ".epub", ".md", ".pages"],
    "07_Archives": [".zip", ".rar", ".7z", ".tar", ".gz", ".bz2", ".xz",
                    ".iso", ".tgz"],
    "09_Installers": [".exe", ".msi", ".dmg", ".pkg", ".deb", ".rpm",
                      ".apk", ".appimage"],
}
EXT_TO_FOLDER = {ext: folder for folder, exts in TYPE_FOLDERS.items()
                 for ext in exts}
OTHER_FOLDER = "10_Other_Unsorted"

# Google Takeout sidecars (not user documents) — never filed.
TAKEOUT_SIDECAR_NAMES = {"metadata.json", "edited_metadata.json",
                         "supplemental_metadata.json"}

LANGUAGE_BY_EXT = {
    ".py": "Python", ".js": "JavaScript", ".ts": "TypeScript",
    ".tsx": "React", ".jsx": "React", ".java": "Java", ".c": "C",
    ".cpp": "C++", ".h": "C/C++", ".cs": "C#", ".go": "Go",
    ".rs": "Rust", ".rb": "Ruby", ".php": "PHP", ".sh": "Shell",
    ".html": "HTML", ".htm": "HTML", ".css": "CSS", ".sql": "SQL",
    ".json": "Data", ".xml": "Data", ".yaml": "Data", ".yml": "Data",
    ".toml": "Data", ".ini": "Data",
}

# Fallback when config.yaml has no content_topics section.
DEFAULT_CONTENT_TOPICS = {
    "School": ["homework", "assignment", "lecture", "exam", "quiz",
               "thesis", "syllabus", "lesson plan", "reviewer",
               "activity sheet", "module", "midterm", "practicum", "internship"],
    "Work": ["resume", "curriculum vitae", "job application", "interview",
             "meeting minutes", "proposal", "contract", "cover letter",
             "job description"],
    "Finance": ["invoice", "receipt", "payment", "billing", "budget",
                "tax", "gcash", "maya", "bank statement", "loan",
                "payslip", "salary", "amortization"],
    "Personal": ["diary", "journal", "wish list", "wishlist", "bucket list",
                 "travel itinerary", "birthday", "wedding", "devotion"],
}


def extract_text(path: Path, limit: int = 20000) -> str:
    """Best-effort text for topic matching: PDF pages, docx/pptx XML,
    or raw text/code files. Returns '' when extraction isn't possible
    (filename keywords still apply)."""
    ext = path.suffix.lower()
    try:
        if ext == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError:
                from PyPDF2 import PdfReader  # type: ignore
            reader = PdfReader(str(path))
            parts = [(page.extract_text() or "") for page in reader.pages[:5]]
            return " ".join(parts)[:limit]
        if ext == ".docx":
            with zipfile.ZipFile(path) as z:
                xml = z.read("word/document.xml").decode("utf-8", "ignore")
            return re.sub(r"<[^>]+>", " ", xml)[:limit]
        if ext == ".pptx":
            parts = []
            with zipfile.ZipFile(path) as z:
                for name in sorted(z.namelist()):
                    if name.startswith("ppt/slides/slide") and name.endswith(".xml"):
                        parts.append(z.read(name).decode("utf-8", "ignore"))
            return re.sub(r"<[^>]+>", " ", " ".join(parts))[:limit]
        if ext in (".txt", ".md", ".csv") or ext in EXT_TO_FOLDER:
            return path.read_text(encoding="utf-8", errors="ignore")[:limit]
    except Exception:
        return ""
    return ""


def topic_for(path: Path, topics: dict) -> str | None:
    """Best content topic by keyword hits in filename + extracted text.

    Accepts a topic on >=2 total hits, or >=1 hit in the filename.
    """
    fname = path.name.lower()
    text = (fname + " " + extract_text(path).lower())
    best, best_score, best_fname_hit = None, 0, False
    for topic, keywords in (topics or {}).items():
        score, fname_hit = 0, False
        for kw in keywords or []:
            k = str(kw).lower()
            if not k:
                continue
            score += text.count(k)
            if k in fname:
                fname_hit = True
        if score > best_score:
            best, best_score, best_fname_hit = topic, score, fname_hit
    if best and (best_score >= 2 or best_fname_hit):
        return best
    return None


def type_folder_for(path: Path) -> str:
    return EXT_TO_FOLDER.get(path.suffix.lower(), OTHER_FOLDER)


def collect_other_files(input_dir: Path, skip_extensions: set[str]) -> list[Path]:
    """All files under input_dir except images/videos (handled elsewhere)."""
    return sorted(
        p for p in input_dir.rglob("*")
        if p.is_file() and not p.name.startswith(".")
        and p.name.lower() not in TAKEOUT_SIDECAR_NAMES
        and p.suffix.lower() not in skip_extensions
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, help="Folder containing files")
    parser.add_argument("-o", "--output", default="sorted_future")
    parser.add_argument("--config", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    script_dir = Path(__file__).resolve().parent
    config = load_config(Path(args.config) if args.config
                         else script_dir / "config.yaml")
    skip = {e.lower() for e in config.get("image_extensions", [".png", ".jpg"])}
    skip |= VIDEO_EXTENSIONS
    topics = config.get("content_topics") or DEFAULT_CONTENT_TOPICS

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    if not input_dir.is_dir():
        print(f"error: input folder not found: {input_dir}", file=sys.stderr)
        return 2

    files = collect_other_files(input_dir, skip)
    if args.limit:
        files = files[:args.limit]
    print(f"{len(files)} non-image/video files found")

    report_path = output_dir / "report.csv"
    existing_rows = []
    if report_path.is_file():
        with report_path.open(newline="", encoding="utf-8") as fh:
            existing_rows = list(csv.DictReader(fh))

    seen: set[str] = set()
    new_rows = []
    counts = {"copied": 0, "dry-run": 0, "duplicate": 0, "error": 0}
    for path in files:
        folder = type_folder_for(path)
        # Tier-2 subfolders: documents/presentations by content topic,
        # code by language. Unmatched files stay at the type root.
        subfolder = None
        if folder == "08_Code_Data":
            subfolder = LANGUAGE_BY_EXT.get(path.suffix.lower())
        elif folder in ("04_Documents_PDFs", "06_Presentations"):
            subfolder = topic_for(path, topics)
        rel_folder = f"{folder}/{subfolder}" if subfolder else folder
        try:
            digest = file_hash(path)
        except OSError as exc:
            counts["error"] += 1
            new_rows.append({
                "source_path": str(path), "filename": path.name,
                "predicted": "", "folder": "", "confidence": "", "margin": "",
                "reason": f"error: {exc}", "status": "error",
                "destination": "", "scores": "", "ocr_preview": "",
            })
            continue
        if digest in seen:
            counts["duplicate"] += 1
            new_rows.append({
                "source_path": str(path), "filename": path.name,
                "predicted": folder, "folder": folder, "confidence": "",
                "margin": "", "reason": "exact duplicate (same hash as an earlier file)",
                "status": "duplicate", "destination": "",
                "scores": "", "ocr_preview": "",
            })
            continue
        seen.add(digest)

        if args.dry_run:
            status, destination = "dry-run", ""
        else:
            dest_dir = output_dir / rel_folder
            dest_dir.mkdir(parents=True, exist_ok=True)
            destination = unique_destination(dest_dir, path.name)
            existing = dest_dir / path.name
            if existing.exists() and file_hash(existing) == digest:
                destination = existing  # already filed there; don't duplicate
            else:
                shutil.copy2(path, destination)
            status = "copied"
        counts[status] += 1
        tier2 = (f" topic={subfolder}" if subfolder and folder != "08_Code_Data"
                 else f" language={subfolder}" if subfolder else "")
        new_rows.append({
            "source_path": str(path),
            "filename": path.name,
            "predicted": subfolder or folder,
            "folder": rel_folder,
            "confidence": "1.000",
            "margin": "",
            "reason": f"file type by extension ({path.suffix.lower() or 'no ext'}){tier2} -> {rel_folder}",
            "status": status,
            "destination": str(destination),
            "scores": "",
            "ocr_preview": "",
        })
        print(f"  {path.name} -> {rel_folder}")

    output_dir.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=REPORT_FIELDS,
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(existing_rows + new_rows)
    print(f"\nDone. {len(new_rows)} files sorted by type "
          f"({counts}). Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
