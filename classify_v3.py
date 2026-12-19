#!/usr/bin/env python3
"""Apply the trained few-shot model (+ zero-shot blend + OCR) to the
full library using cached embeddings — minutes, not another model pass.

    python classify_v3.py                      # sorted_v2 -> sorted_v3
    python classify_v3.py --input <folder> -o sorted_v3
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from classifier import ClipClassifier, decide
from embeddings import load_cache
from organize import (REPORT_FIELDS, _error_row, collect_images, file_hash,
                      load_config, score_preview, unique_destination)
from train_fewshot import CENTROID_TEMP, knn_probs, normalize_rows, softmax


def collect_trash_hashes(trash_dir: Path, extensions: set[str]) -> set[str]:
    """Hashes of user-marked trash files (labeled/_Trash/).

    Trash is a delete list, not a trained category: matching images are
    routed to ``_Trash/`` in the output for bulk review/deletion.
    """
    hashes: set[str] = set()
    if trash_dir.is_dir():
        for path in collect_images(trash_dir, extensions):
            try:
                hashes.add(file_hash(path))
            except OSError:
                continue
    return hashes


def align_model_probs(probs: np.ndarray, model_classes: list[str],
                      target_classes: list[str]) -> np.ndarray:
    """Reorder probability columns from saved-model order to config order.

    Classes absent from the trained head (for example Others when it is
    excluded) receive zero few-shot probability and retain their
    zero-shot component in the final blend.
    """
    out = np.zeros((len(probs), len(target_classes)))
    for target_idx, cat in enumerate(target_classes):
        if cat in model_classes:
            out[:, target_idx] = probs[:, model_classes.index(cat)]
    return out


def fewshot_probs(x: np.ndarray, model: dict, class_names: list[str]) -> np.ndarray:
    """Few-shot probs over model['classes'] for embedding matrix x."""
    method = str(model["method"])
    n_classes = len(model["classes"])
    if method == "centroid":
        centroids = model["centroids"]
        return softmax((x @ centroids.T) / CENTROID_TEMP)
    if method == "knn5":
        train_y = model["train_y"]
        return knn_probs(model["train_x"].astype(np.float64), train_y,
                         x, n_classes)
    if method == "logreg":
        logits = x @ model["lr_coef"].T + model["lr_intercept"]
        if logits.ndim == 1:
            logits = np.stack([-logits, logits], axis=1)
        probs = softmax(logits)
        out = np.zeros((len(x), n_classes))
        for j, cls in enumerate(model["lr_classes"]):
            out[:, int(cls)] = probs[:, j]
        return out
    raise RuntimeError(f"unknown few-shot method: {method}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", default="sorted_v2",
                        help="Folder containing the images (default: sorted_v2)")
    parser.add_argument("-o", "--output", default="sorted_v3")
    parser.add_argument("--model", default="fewshot_model.npz")
    parser.add_argument("--embeddings", default="embeddings_cache.npz")
    parser.add_argument("--ocr-cache", default=None,
                        help="organize.py cache JSON with OCR signals "
                             "(default: <input>/.organizer_cache.json if present)")
    parser.add_argument("--config", default=None)
    parser.add_argument("--weight", type=float, default=None,
                        help="Override blend weight (few-shot share, from model by default)")
    parser.add_argument("--trash-dir", default="labeled/_Trash",
                        help="Folder of user-marked trash copies "
                             "(default: labeled/_Trash; matched files go to _Trash/)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    script_dir = Path(__file__).resolve().parent
    config = load_config(Path(args.config) if args.config
                         else script_dir / "config.yaml")
    config_cats = list(config["categories"].keys())
    input_dir = Path(args.input)
    if not input_dir.is_dir():
        print(f"error: input folder not found: {input_dir}", file=sys.stderr)
        return 2

    model_data = np.load(args.model, allow_pickle=False)
    model = {k: model_data[k] for k in model_data.files}
    model_classes = [str(c) for c in model["classes"]]
    weight = args.weight if args.weight is not None else float(model["weight"])
    print(f"model: method={model['method']}, weight={weight} on "
          f"{model_classes}")

    emb_cache = load_cache(Path(args.embeddings))
    if not emb_cache:
        print(f"error: no embeddings in {args.embeddings}", file=sys.stderr)
        return 2

    ocr_cache: dict = {}
    ocr_path = Path(args.ocr_cache) if args.ocr_cache else \
        input_dir / ".organizer_cache.json"
    if ocr_path.exists():
        try:
            ocr_cache = json.loads(ocr_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            ocr_cache = {}
    if not ocr_cache:
        print("warning: no OCR cache found; keyword/caption bonuses disabled")

    extensions = {e.lower() for e in config.get("image_extensions", [".png", ".jpg"])}
    images = collect_images(input_dir, extensions)
    print(f"{len(images)} images to classify")

    # Zero-shot probs for ALL config categories from cached embeddings.
    print("computing zero-shot scores from embeddings…")
    clf = ClipClassifier(config)
    hashes = sorted(emb_cache.keys())
    x_all = normalize_rows(np.stack([emb_cache[h] for h in hashes]).astype(np.float64))
    from train_fewshot import zero_shot_probs
    zero_all = zero_shot_probs(x_all, clf, config, config_cats)
    few_model_order = fewshot_probs(x_all, model, model_classes)
    few_all = align_model_probs(few_model_order, model_classes, config_cats)
    hash_index = {h: i for i, h in enumerate(hashes)}

    output_dir = Path(args.output)
    trash_hashes = collect_trash_hashes(Path(args.trash_dir), extensions)
    if trash_hashes:
        print(f"trash list: {len(trash_hashes)} marked files "
              f"(from {args.trash_dir}) -> _Trash/")
    seen: set[str] = set()
    rows: list[dict] = []
    counts = {"copied": 0, "dry-run": 0, "duplicate": 0, "error": 0, "trash": 0}
    for idx, path in enumerate(images):
        if (idx + 1) % 200 == 0:
            print(f"  {idx + 1}/{len(images)}")
        try:
            digest = file_hash(path)
        except OSError as exc:
            rows.append(_error_row(path, str(exc)))
            counts["error"] += 1
            continue
        if digest in seen:
            counts["duplicate"] += 1
            rows.append({
                "source_path": str(path), "filename": path.name,
                "predicted": "", "folder": "", "confidence": "", "margin": "",
                "reason": "exact duplicate (same hash as an earlier file)",
                "status": "duplicate", "destination": "", "scores": "",
                "ocr_preview": "",
            })
            continue
        seen.add(digest)
        if digest not in hash_index:
            rows.append(_error_row(
                path, "no embedding cached — run: python embeddings.py "
                      f"{input_dir}"))
            counts["error"] += 1
            continue

        i = hash_index[digest]
        fused = {}
        for ci, cat in enumerate(config_cats):
            few_p = float(few_all[i, model_classes.index(cat)]) \
                if cat in model_classes else 0.0
            fused[cat] = weight * few_p + (1 - weight) * float(zero_all[i, ci])

        signals = ocr_cache.get(digest, {})
        decision = decide(fused, signals.get("ocr_text", ""), config,
                          signals.get("ocr_features"))
        is_trash = digest in trash_hashes
        effective_folder = "_Trash" if is_trash else decision.folder
        dest_dir = output_dir / effective_folder
        destination = unique_destination(dest_dir, path.name)
        if args.dry_run:
            status = "dry-run"
        else:
            dest_dir.mkdir(parents=True, exist_ok=True)
            existing = dest_dir / path.name
            if not (existing.exists() and file_hash(existing) == digest):
                shutil.copy2(path, destination)
            else:
                destination = existing
            status = "trash" if is_trash else "copied"
        counts[status] += 1
        rows.append({
            "source_path": str(path),
            "filename": path.name,
            "predicted": decision.label,
            "folder": effective_folder,
            "confidence": f"{decision.confidence:.3f}",
            "margin": f"{decision.margin:.3f}",
            "reason": (f"user-marked trash | {decision.reason}" if is_trash
                       else decision.reason),
            "status": status,
            "destination": "" if args.dry_run else str(destination),
            "scores": score_preview(decision.scores),
            "ocr_preview": " ".join(decision.ocr_text.split())[:120],
        })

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
    print(f"Folders: {output_dir}\nReport:  {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
