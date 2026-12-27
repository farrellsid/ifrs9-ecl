"""One row per logged number, appended to results/experiments.csv (the HQ run-log format)."""
from __future__ import annotations

import csv
import subprocess
from datetime import date
from pathlib import Path

CSV_PATH = Path("results/experiments.csv")
COLUMNS = ["run_id", "date", "commit", "arm", "metric", "value", "baseline_run_id", "outcome", "notes"]


def _current_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True,
        )
        return out.stdout.strip()
    except Exception:
        return ""


def _next_run_id(path: Path) -> str:
    if not path.exists():
        return "r001"
    max_n = 0
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rid = row.get("run_id", "")
            if rid[:1] == "r" and rid[1:].isdigit():
                max_n = max(max_n, int(rid[1:]))
    return f"r{max_n + 1:03d}"


def log_run(arm: str, metric: str, value, outcome: str, baseline_run_id: str | None = None,
            notes: str = "", path: Path = CSV_PATH) -> str:
    """Append one row and return its run_id. outcome is one of baseline|kept|dead-end."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    run_id = _next_run_id(path)
    row = {
        "run_id": run_id,
        "date": date.today().isoformat(),
        "commit": _current_commit(),
        "arm": arm,
        "metric": metric,
        "value": value,
        "baseline_run_id": baseline_run_id or "",
        "outcome": outcome,
        "notes": notes,
    }
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if write_header:
            w.writeheader()
        w.writerow(row)
    return run_id
