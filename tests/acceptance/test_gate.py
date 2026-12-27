"""Acceptance tests. Pre-registration gates (§2: committed before A3; 2020 predictions before outcomes)."""
import re
import subprocess
from pathlib import Path
import pytest
gate = pytest.importorskip("ecl.gate")


def _repo(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=tmp_path, check=True)
    return tmp_path


def _commit(repo, rel, text):
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(text if isinstance(text, bytes) else text.encode())
    subprocess.run(["git", "add", rel], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "x"], cwd=repo, check=True)


def test_preregistration_gate(tmp_path):
    repo = _repo(tmp_path)
    with pytest.raises(gate.GateClosed):
        gate.require_preregistered(repo)
    (repo / "plans").mkdir()
    (repo / "plans/preregistration.md").write_text("draft")
    with pytest.raises(gate.GateClosed):            # exists but untracked
        gate.require_preregistered(repo)
    _commit(repo, "plans/preregistration.md", "final")
    gate.require_preregistered(repo)
    (repo / "plans/preregistration.md").write_text("edited after the fact")
    with pytest.raises(gate.GateClosed):            # modified after commit
        gate.require_preregistered(repo)


def test_frozen_2020_gate(tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, "plans/prereg-2020.md", "addendum")
    with pytest.raises(gate.GateClosed):
        gate.require_frozen_2020(repo)
    _commit(repo, "frozen/predictions_2020.parquet", b"PAR1")
    gate.require_frozen_2020(repo)


ROOT = Path(__file__).resolve().parents[2] / "ecl"
EXEMPT = {"gate.py", "hazard.py", "data.py"}


def test_every_module_that_fits_or_reads_2020_outcomes_is_gated():
    if not ROOT.exists():
        pytest.skip("ecl/ not built yet")
    for f in ROOT.rglob("*.py"):
        if f.name in EXEMPT:
            continue
        s = f.read_text(encoding="utf-8")
        if re.search(r"fit_cause\(", s):
            assert "require_preregistered" in s, f"{f.name} fits a model without require_preregistered"
        if re.search(r"lc2020|2007-2020|20072020", s):
            assert "require_frozen_2020" in s or "profile" in f.name, \
                f"{f.name} touches the 2020 file without require_frozen_2020"
