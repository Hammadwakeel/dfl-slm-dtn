"""Code version of the running backend, read once at import (i.e. when the backend starts)."""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
# Code that decides or runs experiments. Evidence and docs are excluded, so committing
# evidence mid-campaign never marks the code as changed; every untracked file under them counts,
# so a new module or schema that is used but never committed does.
CODE_PATHS = ("dtn/backend/app", "common", "config", "scripts")


def _git(*args: str, root: Path = REPO_ROOT) -> str:
    try:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def read_code_version(root: Path = REPO_ROOT) -> dict[str, object]:
    """Commit of the checkout and whether its code paths differ from it (changed or untracked .py)."""
    commit = _git("rev-parse", "HEAD", root=root)
    if not commit:
        return {"commit": None, "dirty": None}
    status = _git("status", "--porcelain", "--untracked-files=all", "--", *CODE_PATHS, root=root)
    dirty = bool(status.strip())
    return {"commit": commit, "dirty": dirty}


def same_code(commit_a: str, commit_b: str, root: Path = REPO_ROOT) -> bool:
    """True if two commits have identical code paths (e.g. one only added evidence)."""
    if commit_a == commit_b:
        return True
    try:
        result = subprocess.run(["git", "diff", "--quiet", commit_a, commit_b, "--", *CODE_PATHS],
                                cwd=root, capture_output=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


CODE_VERSION = read_code_version()
