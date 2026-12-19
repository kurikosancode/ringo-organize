#!/usr/bin/env python3
"""Mine a labeling pool from the latest full run (sorted_v2) for few-shot.

Copies a stratified, oversampled candidate set into label_pool/ (flat,
prefixed by their v2 folder) and creates labeled/<Category>/ folders.
You then COPY (don't move) the true examples into the labeled folders —
aim ~25 per category. Originals in sorted_v2 are never touched.

Pool recipe (seeded, deterministic):
- every _Review file (the uncertain ones — most informative)
- a random slice of Others (hides YouTube/Facebook/TikTok/School files)
- per other v2 folder: lowest-confidence files + random files
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path

from organize import load_config

INSTRUCTIONS = """\
HOW TO LABEL (for few-shot training)
====================================
1. Browse label_pool/ — filenames look like "Others__Screenshot_....jpg"
   (prefix = where v2 put it; that label is often WRONG, that's the point).
2. COPY each image into the labeled/<Category>/ folder where it truly
   belongs. Aim for ~25 per category. Quality/diversity beats quantity:
   pick clear, typical examples (different sub-types per category).
3. Categories: {categories}

Precedence rule (container vs content):
- App UI/chrome dominates the frame -> app category
  (e.g. YouTube channel page -> YouTube; FB feed -> Facebook;
   TikTok profile -> TikTok)
- Content fills the frame -> content category
  (e.g. full-screen anime scene in Shorts -> Anime;
   meme macro in an FB post filling the post -> Memes;
   MLBB gameplay/profile screens -> Mobile Legends)
- School slides, docs, forms, code -> School/Code
- Duolingo app screens ONLY -> Duolingo (school/education != Duolingo)
- Optional buckets: if you find 15+ clear Japanese-LESSON screenshots
  (grammar/vocab charts like "ga vs ha"), label them in
  labeled/Japanese Study/ and tell the assistant — it becomes a real
  category. If they're rare, skip them (fold into School/Code or leave
  unlabeled). Same for labeled/Shows/ (live-action show/movie stills).
  Do NOT label anime/manga as either — those stay in Anime.
- Everything else (browser, settings, chats, photos, misc) -> Others

Skip images you can't decide on — a smaller consistent set beats a
bigger contradictory one.

Images that fit NO category: skip them entirely (leave them out of every
folder) — unlabeled images don't affect training at all. Do NOT force
them into Others; junk examples labelled "Others" teach the classifier
that random screenshots belong there.

Trash you don't care about anymore: copy those into labeled/_Trash/
(not a trained category — it's your delete list). classify_v3.py puts
them in sorted_v3/_Trash/ for you to review and delete in bulk.
Skipping a pool image is always fine too.

When done, tell the assistant and run:
  python embeddings.py labeled -o embeddings_cache.npz
  python train_fewshot.py
"""


def pick(rows, predicate, n, rng):
    pool = [r for r in rows if predicate(r)]
    rng.shuffle(pool)
    return pool[:n]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default="sorted_v2",
                        help="Folder from the last full run (default: sorted_v2)")
    parser.add_argument("--pool", default="label_pool")
    parser.add_argument("--labeled", default="labeled")
    parser.add_argument("--config", default=None)
    parser.add_argument("--others-random", type=int, default=180)
    parser.add_argument("--per-folder", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    source = Path(args.source)
    script_dir = Path(__file__).resolve().parent
    config = load_config(Path(args.config) if args.config
                         else script_dir / "config.yaml")
    categories = list(config["categories"].keys())

    with open(source / "report.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    rng = random.Random(args.seed)

    chosen: dict[str, dict] = {}  # filename -> row

    def add(selected):
        for r in selected:
            chosen[r["filename"]] = r

    add([r for r in rows if r["folder"] == "_Review"])
    add(pick(rows, lambda r: r["folder"] == "Others", args.others_random, rng))
    for folder in sorted({r["folder"] for r in rows} - {"_Review", "Others"}):
        folder_rows = [r for r in rows if r["folder"] == folder]
        lowest = sorted(folder_rows,
                        key=lambda r: float(r["confidence"] or 1.0))[:args.per_folder]
        add(lowest)
        add(pick(rows, lambda r, f=folder: r["folder"] == f, args.per_folder, rng))

    pool_dir = Path(args.pool)
    pool_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for filename, row in sorted(chosen.items()):
        src = source / row["folder"] / filename
        if not src.exists():
            continue
        shutil.copy2(src, pool_dir / f"{row['folder']}__{filename}")
        copied += 1

    labeled_dir = Path(args.labeled)
    for cat in categories:
        (labeled_dir / config["categories"][cat].get("folder", cat)).mkdir(
            parents=True, exist_ok=True)
    # _Trash is NOT a trained category: build_dataset() only reads config
    # categories, so it is ignored for training and used as a delete list.
    (labeled_dir / "_Trash").mkdir(parents=True, exist_ok=True)

    (pool_dir / "LABELING_INSTRUCTIONS.txt").write_text(
        INSTRUCTIONS.format(categories=", ".join(categories)), encoding="utf-8")
    print(f"pool: {copied} candidates in {pool_dir}/")
    print(f"labeled/ folders ready for: {', '.join(categories)}")
    print("Copy true examples into labeled/<Category>/ (~25 each), "
          "then run train_fewshot.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
