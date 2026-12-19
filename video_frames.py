#!/usr/bin/env python3
"""Extract representative frames from videos for classification.

Default sampling: 10%, 50%, 90% of duration (middle-heavy, avoids
black intro/outro frames). Uses OpenCV if available, else ffmpeg.
Frames are saved as <stem>__f10.jpg, <stem>__f50.jpg, <stem>__f90.jpg.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


def frame_times(duration: float) -> list[float]:
    """Representative timestamps: 10%, 50%, 90% (clamped)."""
    if duration <= 0:
        return [0.0]
    return [duration * f for f in (0.10, 0.50, 0.90)]


def _extract_opencv(video: Path, out_dir: Path) -> list[Path]:
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open {video}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frames / fps if fps else 0.0
        saved = []
        for t in frame_times(duration):
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()
            if not ok:
                continue
            pct = int(round((t / duration * 100) if duration else 0))
            out = out_dir / f"{video.stem}__f{pct:02d}.jpg"
            if cv2.imwrite(str(out), frame):
                saved.append(out)
        return saved
    finally:
        cap.release()


def _extract_ffmpeg(video: Path, out_dir: Path) -> list[Path]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Neither OpenCV nor ffmpeg available for frame extraction")
    # Probe duration.
    probe = subprocess.run(
        [ffmpeg, "-i", str(video)], capture_output=True, text=True)
    m = re_duration(probe.stderr)
    duration = m or 0.0
    saved = []
    for t in frame_times(duration):
        pct = int(round((t / duration * 100) if duration else 0))
        out = out_dir / f"{video.stem}__f{pct:02d}.jpg"
        proc = subprocess.run(
            [ffmpeg, "-y", "-ss", f"{t:.2f}", "-i", str(video),
             "-frames:v", "1", "-q:v", "2", str(out)],
            capture_output=True, text=True)
        if proc.returncode == 0 and out.exists():
            saved.append(out)
    return saved


def re_duration(stderr: str) -> float:
    import re
    m = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", stderr or "")
    if not m:
        return 0.0
    h, mnt, sec = int(m.group(1)), int(m.group(2)), float(m.group(3))
    return h * 3600 + mnt * 60 + sec


def extract_frames(video: Path, out_dir: Path) -> list[Path]:
    """Extract 3 representative frames; returns saved frame paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        import cv2  # noqa: F401
        return _extract_opencv(video, out_dir)
    except Exception:
        return _extract_ffmpeg(video, out_dir)


def collect_videos(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.rglob("*")
                  if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)


def majority_label(labels: list[str]) -> str:
    """Majority vote; ties break to the earliest frame's label order."""
    if not labels:
        return "Others"
    counts: dict[str, int] = {}
    for lab in labels:
        counts[lab] = counts.get(lab, 0) + 1
    best = max(counts.values())
    for lab in labels:
        if counts[lab] == best:
            return lab
    return labels[0]
