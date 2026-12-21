#!/usr/bin/env python3
"""Classify videos by representative frames (majority vote -> 1 category).

Extracts frames at 10%/50%/90%, embeds them (shared cache), classifies
each frame with the trained model via classify_v3 logic, then copies the
VIDEO FILE into the winning category folder. Frames are kept in
<output>/_frames/<video_stem>/ for audit. Appends to <output>/report.csv
when it exists (classification format), else writes a fresh one.

    python classify_videos.py --input <folder> -o <output> [--model M]
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from classifier import ClipClassifier, decide
from embeddings import load_cache
from organize import REPORT_FIELDS, file_hash, load_config, score_preview, unique_destination
from train_fewshot import normalize_rows, zero_shot_probs
from video_frames import collect_videos, extract_frames, majority_label

try:
    from classify_v3 import align_model_probs, fewshot_probs
except Exception:  # pragma: no cover
    align_model_probs = None
    fewshot_probs = None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, help="Folder containing videos")
    parser.add_argument("-o", "--output", default="sorted_future")
    parser.add_argument("--model", default="fewshot_model_v7.npz")
    parser.add_argument("--embeddings", default="embeddings_cache.npz")
    parser.add_argument("--config", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    script_dir = Path(__file__).resolve().parent
    config = load_config(Path(args.config) if args.config else script_dir / "config.yaml")
    config_cats = list(config["categories"].keys())
    # Video-only categories (config.yaml `video_categories`, e.g. Video
    # Diary): zero-shot only, no few-shot head — merged in here so frame
    # voting/decide() can land videos in those folders. Images and the
    # Android bundle are unaffected.
    video_cats = list(config.get("video_categories", {}).keys())
    video_config = {**config, "categories": {**config["categories"],
                                             **config.get("video_categories", {})}}
    all_cats = config_cats + video_cats
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    if not input_dir.is_dir():
        print(f"error: input folder not found: {input_dir}", file=sys.stderr)
        return 2

    videos = collect_videos(input_dir)
    if args.limit:
        videos = videos[:args.limit]
    print(f"{len(videos)} videos found")
    if not videos:
        return 0

    frames_root = output_dir / "_frames"
    frame_files: dict[str, list[Path]] = {}
    for video in videos:
        vdir = frames_root / video.stem
        try:
            frames = extract_frames(video, vdir)
        except Exception as exc:
            print(f"warning: frame extraction failed for {video.name}: {exc}", file=sys.stderr)
            frames = []
        frame_files[video.name] = frames
        print(f"  {video.name}: {len(frames)} frames")

    # Embed any missing frames into the shared cache.
    emb_cache = load_cache(Path(args.embeddings))
    missing = []
    frame_hash: dict[Path, str] = {}
    for frames in frame_files.values():
        for f in frames:
            h = file_hash(f)
            frame_hash[f] = h
            if h not in emb_cache:
                missing.append(f)
    clf = None  # loaded once, reused for frame embedding + classification
    if missing:
        print(f"embedding {len(missing)} new frames… (run embeddings.py for progress)")
        # Import here to reuse the proven batching.
        from embeddings import save_cache
        clf = ClipClassifier(config)
        from PIL import Image
        for batch_no, start in enumerate(range(0, len(missing), 32), start=1):
            batch = missing[start:start + 32]
            imgs = []
            ok = []
            for f in batch:
                try:
                    with Image.open(f) as im:
                        imgs.append(im.convert("RGB").copy())
                    ok.append(f)
                except Exception:
                    continue
            if imgs:
                for f, emb in zip(ok, clf.image_embeddings_batch(imgs)):
                    emb_cache[frame_hash[f]] = np.array(emb, dtype=np.float32)
            print(f"  embedded {min(start + 32, len(missing))}/{len(missing)}", flush=True)
            if batch_no % 10 == 0:  # persist progress for resume
                save_cache(Path(args.embeddings), emb_cache)
        save_cache(Path(args.embeddings), emb_cache)

    # Classify frames with the trained model.
    model_data = np.load(args.model, allow_pickle=False)
    model = {k: model_data[k] for k in model_data.files}
    model_classes = [str(c) for c in model["classes"]]
    weight = float(model["weight"])
    if clf is None:
        clf = ClipClassifier(config)

    hashes = sorted(emb_cache.keys())
    x_all = normalize_rows(np.stack([emb_cache[h] for h in hashes]).astype(np.float64))
    zero_all = zero_shot_probs(x_all, clf, video_config, all_cats)
    few_model = fewshot_probs(x_all, model, model_classes)
    if align_model_probs is not None:
        few_all = align_model_probs(few_model, model_classes, all_cats)
    else:
        few_all = few_model
    hash_index = {h: i for i, h in enumerate(hashes)}

    report_path = output_dir / "report.csv"
    existing_rows = []
    if report_path.is_file():
        with report_path.open(newline="", encoding="utf-8") as fh:
            existing_rows = list(csv.DictReader(fh))

    new_rows = []
    for video in videos:
        frames = frame_files.get(video.name, [])
        labels, decisions, best_decision = [], [], None
        for f in frames:
            h = frame_hash.get(f)
            if h is None or h not in hash_index:
                continue
            i = hash_index[h]
            fused = {}
            for ci, cat in enumerate(all_cats):
                few_p = float(few_all[i, ci]) if align_model_probs is not None else (
                    float(few_all[i, model_classes.index(cat)]) if cat in model_classes else 0.0)
                fused[cat] = weight * few_p + (1 - weight) * float(zero_all[i, ci])
            decision = decide(fused, "", video_config)
            decisions.append(decision)
            labels.append(decision.label)
            if best_decision is None or decision.confidence > best_decision.confidence:
                best_decision = decision
        if not decisions:
            predicted = "Others"
            folder_name = config["categories"].get("Others", {}).get("folder", "Others")
        else:
            # Majority vote over each frame's effective folder — decide()
            # already routes unsure frames to _Review, so a video whose
            # frames are mostly unsure lands in _Review like an image.
            winner_folder = majority_label([d.folder for d in decisions])
            if winner_folder == "_Review":
                predicted, folder_name = best_decision.label, "_Review"
            else:
                predicted = next(
                    (cat for cat, cfg in video_config["categories"].items()
                     if cfg.get("folder", cat) == winner_folder),
                    best_decision.label)
                folder_name = winner_folder

        if args.dry_run:
            status, destination = "dry-run", ""
        else:
            dest_dir = output_dir / folder_name
            dest_dir.mkdir(parents=True, exist_ok=True)
            destination = unique_destination(dest_dir, video.name)
            existing = dest_dir / video.name
            if not (existing.exists() and file_hash(existing) == file_hash(video)):
                shutil.copy2(video, destination)
            else:
                destination = existing
            status = "copied"

        new_rows.append({
            "source_path": str(video),
            "filename": video.name,
            "predicted": predicted,
            "folder": folder_name,
            "confidence": f"{best_decision.confidence:.3f}" if best_decision else "",
            "margin": f"{best_decision.margin:.3f}" if best_decision else "",
            "reason": f"video frames {Counter(labels)} -> {folder_name}",
            "status": status,
            "destination": str(destination),
            "scores": score_preview(best_decision.scores) if best_decision else "",
            "ocr_preview": "",
        })
        print(f"  {video.name} -> {folder_name} (frames: {labels})")

    output_dir.mkdir(parents=True, exist_ok=True)
    all_rows = existing_rows + new_rows
    with report_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=REPORT_FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nDone. {len(new_rows)} videos classified. Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
