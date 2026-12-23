#!/usr/bin/env python3
"""Sort Android screenshots into category folders (Duolingo / Anime /
Mobile Legends / Memes / Others) with an offline CLIP + OCR classifier.

Originals are copied by default and never touched. Uncertain images go to
``_Review/`` for a manual check. Every decision lands in ``report.csv``.

Examples:
    python organize.py C:\\path\\to\\Screenshots
    python organize.py input --output sorted --limit 20        # quick trial
    python organize.py input --dry-run                         # classify only
    python organize.py input --move                            # instead of copy
    python organize.py input --backend mock                    # tests / demo
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from classifier import ClipClassifier, MockClassifier, OptionalOcr, decide

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

REPORT_FIELDS = [
    "source_path", "filename", "predicted", "folder", "confidence",
    "margin", "reason", "status", "destination", "scores", "ocr_preview",
]


def prompts_fingerprint(config: dict) -> str:
    """Hash of everything that changes raw CLIP scores — prompts, model,
    and softmax temperature. Cached scores are only reused when these
    (and the backend) are unchanged."""
    payload = {
        "prompts": {cat: cfg.get("prompts", [])
                    for cat, cfg in config["categories"].items()},
        "model": config.get("model", ""),
        "temperature": config.get("softmax_temperature", 1.0),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def load_config(path: Path) -> dict:
    if yaml is None:
        raise RuntimeError("PyYAML is required: python -m pip install pyyaml")
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def file_hash(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


class Cache:
    """JSON cache keyed by file hash -> raw signals (CLIP scores + OCR text).

    Decisions are recomputed from raw signals on every run, so tuning
    config.yaml thresholds/keywords never requires re-running the model.
    """

    def __init__(self, path: Path, enabled: bool = True):
        self.path = path
        self.enabled = enabled
        self.data: dict = {}
        if enabled and path.exists():
            try:
                self.data = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self.data = {}

    def get(self, key: str):
        return self.data.get(key) if self.enabled else None

    def put(self, key: str, value: dict) -> None:
        if self.enabled:
            self.data[key] = value

    def save(self) -> None:
        if self.enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(self.data, indent=0), encoding="utf-8")


def unique_destination(dest_dir: Path, filename: str) -> Path:
    dest = dest_dir / filename
    if not dest.exists():
        return dest
    stem, suffix = Path(filename).stem, Path(filename).suffix
    counter = 1
    while True:
        candidate = dest_dir / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def collect_images(input_dir: Path, extensions: set[str]) -> list[Path]:
    return sorted(
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    )


def score_preview(scores: dict) -> str:
    return ";".join(f"{k}:{v:.2f}" for k, v in
                    sorted(scores.items(), key=lambda kv: -kv[1]))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", help="Folder containing screenshots "
                                     "(e.g. your copied DCIM/Screenshots)")
    parser.add_argument("-o", "--output", default="sorted",
                        help="Output folder (default: ./sorted)")
    parser.add_argument("--config", default=None,
                        help="Config file (default: config.yaml next to this script)")
    parser.add_argument("--backend", choices=["clip", "mock"], default="clip",
                        help="clip = real AI model; mock = filename-based, for tests/demo")
    parser.add_argument("--ocr", action="store_true",
                        help="Also run OCR keyword boost (needs rapidocr-onnxruntime)")
    parser.add_argument("--move", action="store_true",
                        help="Move files instead of copying (originals are removed)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Classify and report, but do not copy/move anything")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only process the first N images (quick trial)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--no-cache", action="store_true",
                        help="Ignore/rewrite the classification cache")
    parser.add_argument("--no-progress", action="store_true",
                        help="Suppress the progress bar; print 'PROGRESS n/total' "
                             "lines every 100 files instead (used by the GUI)")
    args = parser.parse_args(argv)

    input_dir = Path(args.input)
    if not input_dir.is_dir():
        print(f"error: input folder not found: {input_dir}", file=sys.stderr)
        return 2

    script_dir = Path(__file__).resolve().parent
    config = load_config(Path(args.config) if args.config
                         else script_dir / "config.yaml")
    extensions = {e.lower() for e in config.get("image_extensions", [".png", ".jpg"])}

    images = collect_images(input_dir, extensions)
    if args.limit:
        images = images[: args.limit]
    if not images:
        print(f"No images ({sorted(extensions)}) found under {input_dir}")
        return 0

    output_dir = Path(args.output)
    cache = Cache(output_dir / ".organizer_cache.json", enabled=not args.no_cache)
    ocr = OptionalOcr() if args.ocr else None
    if args.ocr and ocr is not None and not ocr.available:
        print("warning: --ocr requested but rapidocr-onnxruntime is not "
              "available; continuing with CLIP only.", file=sys.stderr)

    # --- Build classifier (CLIP model loads/downloads on first use) ---
    clip = None
    mock = None
    if args.backend == "clip":
        print(f"Loading CLIP model ({config.get('model', ClipClassifier.MODEL_NAME)})...")
        try:
            clip = ClipClassifier(config)
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    else:
        mock = MockClassifier(config)
        print("warning: --backend mock uses filename hints only (tests/demo).",
              file=sys.stderr)

    progress = None
    if not args.no_progress:
        try:
            from tqdm import tqdm
            progress = tqdm(total=len(images), desc="Sorting", unit="img")
        except ImportError:  # pragma: no cover
            progress = None

    prompts_hash = (prompts_fingerprint(config) if args.backend == "clip"
                    else "mock")
    seen_hashes: set[str] = set()
    rows: list[dict] = []
    counts = {"copied": 0, "moved": 0, "dry-run": 0, "duplicate": 0, "error": 0}

    # For CLIP we classify uncached images in batches; mock is per-file.
    pending: list[tuple[int, Path, str]] = []  # (index, path, hash)
    ocr_pending: list[tuple[int, Path, str]] = []  # cached CLIP, OCR not yet run
    results: list[dict | None] = [None] * len(images)

    def _safe_hash(p):
        try:
            return file_hash(p), None
        except OSError as exc:
            return None, str(exc)

    with ThreadPoolExecutor(max_workers=8) as pool:
        hashes = list(pool.map(_safe_hash, images))

    for idx, (path, (digest, hash_err)) in enumerate(zip(images, hashes)):
        if hash_err is not None:
            rows.append(_error_row(path, hash_err))
            counts["error"] += 1
            continue
        if digest in seen_hashes:
            results[idx] = {"duplicate": True, "hash": digest}
            continue
        seen_hashes.add(digest)
        cached = cache.get(digest)
        # Never reuse scores from a different backend or stale prompts
        # (e.g. a mock demo run into the same output folder).
        if cached is not None and (
                cached.get("backend") != args.backend
                or cached.get("prompts_hash") != prompts_hash):
            cached = None
        if cached is not None:
            results[idx] = {"signals": cached, "hash": digest, "cached": True}
            # CLIP scores are reusable, but OCR may not have run for this
            # file yet — backfill just the OCR signals, no model re-run.
            if args.ocr and "ocr_features" not in cached:
                ocr_pending.append((idx, path, digest))
        else:
            pending.append((idx, path, digest))

    if clip is not None and pending:
        from PIL import Image
        for batch_no, start in enumerate(
                range(0, len(pending), args.batch_size), start=1):
            batch = pending[start:start + args.batch_size]
            batch_images = []
            batch_ok = []
            for idx, path, digest in batch:
                try:
                    with Image.open(path) as im:
                        batch_images.append(im.convert("RGB").copy())
                    batch_ok.append((idx, path, digest))
                except Exception as exc:  # corrupt/unsupported image
                    results[idx] = {"error": str(exc)}
                    rows.append(_error_row(path, str(exc)))
                    counts["error"] += 1
            if batch_images:
                for (idx, path, digest), scores in zip(
                        batch_ok, clip.clip_scores_batch(batch_images)):
                    signals = {
                        "clip_scores": scores,
                        "ocr_text": "",
                        "backend": args.backend,
                        "prompts_hash": prompts_hash,
                    }
                    if ocr is not None and ocr.available:
                        signals["ocr_text"], signals["ocr_features"] = \
                            ocr.extract_features(path)
                    cache.put(digest, signals)
                    results[idx] = {"signals": signals, "hash": digest}
            if progress:
                progress.update(len(batch))
            # Periodically persist so an interrupted long run can resume
            # instead of losing every batch processed so far.
            if batch_no % 10 == 0:
                cache.save()

    if ocr is not None and ocr.available and ocr_pending:
        for idx, path, digest in ocr_pending:
            signals = results[idx]["signals"]
            signals["ocr_text"], signals["ocr_features"] = \
                ocr.extract_features(path)
            cache.put(digest, signals)

    if mock is not None:
        for idx, path, digest in pending:
            signals = {"clip_scores": mock.clip_scores_for_name(path.name),
                       "ocr_text": "", "ocr_features": {},
                       "backend": args.backend,
                       "prompts_hash": prompts_hash}
            cache.put(digest, signals)
            results[idx] = {"signals": signals, "hash": digest}
            if progress:
                progress.update(1)

    # --- Apply decisions, copy/move, build report rows ---
    for idx, path in enumerate(images):
        if progress is None and (idx + 1) % 100 == 0:
            print(f"PROGRESS {idx + 1}/{len(images)}", flush=True)
        result = results[idx]
        if result is None or "error" in result:
            continue  # error rows were already appended above
        if progress and args.backend == "clip" and result.get("cached"):
            progress.update(1)

        if result.get("duplicate"):
            counts["duplicate"] += 1
            rows.append({
                "source_path": str(path), "filename": path.name,
                "predicted": "", "folder": "", "confidence": "",
                "margin": "", "reason": "exact duplicate (same hash as an earlier file)",
                "status": "duplicate", "destination": "",
                "scores": "", "ocr_preview": "",
            })
            continue

        signals = result["signals"]
        decision = decide(signals["clip_scores"], signals.get("ocr_text", ""),
                          config, signals.get("ocr_features"))
        dest_dir = output_dir / decision.folder
        destination = unique_destination(dest_dir, path.name)

        if args.dry_run:
            status = "dry-run"
        elif args.move:
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(destination))
            status = "moved"
        else:
            dest_dir.mkdir(parents=True, exist_ok=True)
            existing = dest_dir / path.name
            if existing.exists() and file_hash(existing) == result["hash"]:
                destination = existing  # already sorted there; don't duplicate
            else:
                shutil.copy2(path, destination)
            status = "copied"
        counts[status] += 1

        rows.append({
            "source_path": str(path),
            "filename": path.name,
            "predicted": decision.label,
            "folder": decision.folder,
            "confidence": f"{decision.confidence:.3f}",
            "margin": f"{decision.margin:.3f}",
            "reason": decision.reason + (" (cached)" if result.get("cached") else ""),
            "status": status,
            "destination": "" if args.dry_run else str(destination),
            "scores": score_preview(decision.scores),
            "ocr_preview": " ".join(decision.ocr_text.split())[:120],
        })

    if progress:
        progress.close()
    cache.save()

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "report.csv"
    with open(report_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=REPORT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nDone. {len(rows)} files processed.")
    for key, value in counts.items():
        if value:
            print(f"  {key}: {value}")
    print(f"Folders: {output_dir}  (unsure images are in _Review/)")
    print(f"Report:  {report_path}")
    if not args.move and not args.dry_run:
        print("Originals untouched — check _Review/ and report.csv, then "
              "delete the source folder yourself when satisfied.")
    return 0


def _error_row(path: Path, message: str) -> dict:
    return {
        "source_path": str(path), "filename": path.name, "predicted": "",
        "folder": "", "confidence": "", "margin": "",
        "reason": f"error: {message}", "status": "error",
        "destination": "", "scores": "", "ocr_preview": "",
    }


if __name__ == "__main__":
    raise SystemExit(main())
