"""Bridge to the sibling Drive Manager project (upload sorted output).

Extracted from the retired legacy gui.py; used by future_gui.py to plan
+ execute routed Drive uploads via Drive Manager's ringo_bridge.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent


def find_drive_manager_dir():
    """Drive Manager project dir (env override or sibling checkout)."""
    env = os.environ.get("DRIVE_MANAGER_DIR")
    candidates = [Path(env) if env else None,
                  PROJECT_DIR.parent / "drive-manager",
                  PROJECT_DIR.parent / "drive_manager"]
    for cand in candidates:
        if cand and (cand / "src" / "ringo_bridge.py").exists():
            return cand
    return None


def drive_manager_python(dm_dir: Path) -> str:
    """Interpreter with Drive Manager deps: its venv, else Ringo's venv."""
    for cand in (dm_dir / ".venv" / "bin" / "python",
                 dm_dir / ".venv" / "Scripts" / "python.exe",
                 PROJECT_DIR / ".venv" / "bin" / "python",
                 PROJECT_DIR / ".venv" / "Scripts" / "python.exe"):
        if cand.exists():
            return str(cand)
    return sys.executable


_DM_DRIVER = (
    "import glob, os, signal, subprocess, sys\n"
    "dm, sorted_dir, ringo_dir, py = sys.argv[1:5]\n"
    "acct = sys.argv[5] if len(sys.argv) > 5 else ''\n"
    "_child = None\n"
    "def _term(signum, frame):\n"
    "    if _child: _child.terminate()\n"
    "    sys.exit(130)\n"
    "signal.signal(signal.SIGTERM, _term)\n"
    "def run(args):\n"
    "    global _child\n"
    "    print('$ ' + ' '.join(args), flush=True)\n"
    "    _child = subprocess.Popen(args, cwd=dm)\n"
    "    return _child.wait()\n"
    "plan_args = [py, '-m', 'src.ringo_bridge', 'plan', '--sorted-dir', sorted_dir,\n"
    "             '--ringo-dir', ringo_dir, '--output-dir', os.path.join(dm, 'reports')]\n"
    "if acct: plan_args += ['--target-account', acct]\n"
    "rc = run(plan_args)\n"
    "if rc: sys.exit(rc)\n"
    "plans = sorted(glob.glob(os.path.join(dm, 'reports', 'ringo_upload_plan_*.csv')))\n"
    "if not plans: print('no upload plan produced', flush=True); sys.exit(1)\n"
    "plan = plans[-1]\n"
    "print(f'upload plan: {plan}', flush=True)\n"
    "sys.exit(run([py, '-m', 'src.ringo_bridge', 'upload', '--plan', plan,\n"
    "              '--execute', '--confirm']))\n"
)


def load_drive_manager_accounts(dm_dir: Path) -> list[str]:
    """Account names from Drive Manager's accounts.yaml (best effort)."""
    path = dm_dir / "accounts.yaml"
    if not path.exists():
        return []
    try:
        import yaml
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return [str(k) for k in (data.get("accounts") or {})]
    except Exception:
        names, in_accounts = [], False
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("accounts:"):
                in_accounts = True
            elif in_accounts and line and not line[0].isspace():
                break
            elif in_accounts and line.strip() and not line.lstrip().startswith("#"):
                indent = len(line) - len(line.lstrip())
                if indent == 2 and ":" in line:
                    names.append(line.strip().split(":", 1)[0].strip(" '\""))
        return names


def build_drive_manager_command(sorted_dir, dm_dir=None, target_account=None):
    """Command that plans + uploads sorted output via Drive Manager.

    Runs Drive Manager's ringo_bridge (routing.yaml destinations,
    idempotent skip, undo log) with an interpreter that has its deps.
    With target_account, the whole sorted folder goes to that one
    account (category folders still apply inside it). Returns None
    when Drive Manager is not found next to this project.
    """
    dm_dir = dm_dir or find_drive_manager_dir()
    if dm_dir is None:
        return None
    py = drive_manager_python(dm_dir)
    return [py, "-c", _DM_DRIVER, str(dm_dir), str(sorted_dir),
            str(PROJECT_DIR), py, target_account or ""]
