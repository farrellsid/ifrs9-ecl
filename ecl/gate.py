"""Pre-registration gates (plan §2: committed before A3 fits anything; 2020 predictions
committed before any 2020 outcome is read). Every module that fits a model calls
require_preregistered first, and every module that reads the 2020 outcome file calls
require_frozen_2020 first; tests/acceptance/test_gate.py checks both.
"""
from __future__ import annotations

import subprocess
from pathlib import Path


class GateClosed(Exception):
    pass


def _tracked(repo: Path, rel: str) -> bool:
    r = subprocess.run(
        ["git", "ls-files", "--error-unmatch", rel], cwd=repo, capture_output=True, text=True,
    )
    return r.returncode == 0


def _clean(repo: Path, rel: str) -> bool:
    r = subprocess.run(
        ["git", "status", "--porcelain", "--", rel], cwd=repo, capture_output=True, text=True,
    )
    return r.stdout.strip() == ""


def _require(repo: Path, rel: str) -> None:
    if not (repo / rel).exists():
        raise GateClosed(f"{rel} does not exist")
    if not _tracked(repo, rel):
        raise GateClosed(f"{rel} exists but is not committed")
    if not _clean(repo, rel):
        raise GateClosed(f"{rel} has uncommitted changes")


def require_preregistered(repo: str | Path = ".") -> None:
    """Raise GateClosed unless plans/preregistration.md is committed and clean."""
    _require(Path(repo), "plans/preregistration.md")


def require_frozen_2020(repo: str | Path = ".") -> None:
    """Raise GateClosed unless both the 2020 addendum and the frozen predictions are
    committed and clean."""
    repo = Path(repo)
    _require(repo, "plans/prereg-2020.md")
    _require(repo, "frozen/predictions_2020.parquet")
