"""Cross-platform helper for opening a file/folder with the desktop app.

Replaces Windows-only ``os.startfile`` (absent on Linux/macOS).
Returns True when an opener was launched, False when none is available
(e.g. headless Linux without xdg-open) so callers can simply ignore it.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def open_path(path: str | Path) -> bool:
    target = str(path)
    if sys.platform.startswith("win"):
        os.startfile(target)  # noqa: S606 - Windows-only, guarded above
        return True
    if sys.platform == "darwin":
        tool = shutil.which("open")
    else:
        tool = shutil.which("xdg-open")
    if not tool:
        return False
    subprocess.Popen([tool, target],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return True
