"""Unit tests for the data layer, exits, panel, experiments and gate. The
acceptance tests in tests/acceptance/ are the spec; these cover things beyond that spec: the
sha256 verify CLI, a 20k-loan smoke run of the full load -> exits -> panel pipeline, the
denylist's completeness against the real schema, and the experiments run-log format.
"""
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from ecl import data, exits, experiments, gate, panel

RAW_PARQUET = Path("data/raw/accepted_varchar.parquet")


# ---------------------------------------------------------------------------
# data.py: month arithmetic edge cases beyond the acceptance test
# ---------------------------------------------------------------------------

def test_month_index_edge_cases():
    assert data.month_index("Jan-2007") == 2007 * 12
    assert data.month_index(float("nan")) is None
    assert data.month_label(None) is None


def test_denylist_columns_all_exist_in_real_schema():
    schema_names = set(duckdb.connect().execute(
        f"SELECT * FROM read_parquet('{RAW_PARQUET.as_posix()}') LIMIT 0"
    ).fetchdf().columns)
    missing = data.DENYLIST - schema_names
    assert not missing, f"denylist names not in the real schema (typo?): {missing}"


def test_check_features_allow_is_per_call_not_global():
    with pytest.raises(data.LeakError):
        data.check_features(["hardship_flag"])
    data.check_features(["hardship_flag"], allow=["hardship_flag"])
    with pytest.raises(data.LeakError):
        data.check_features(["hardship_flag"])  # allow= does not leak across calls


# ---------------------------------------------------------------------------
# data.py: verify() hash parsing and mismatch detection, on fabricated small files
# (the real pinned files are exercised once, outside pytest, as a one-off manual check;
# hashing ~2GB+ of real data on every test run would make the suite too slow to be a unit test)
# ---------------------------------------------------------------------------

def test_verify_detects_mismatch_and_accepts_match(tmp_path, capsys):
    root = tmp_path
    (root / "lc2020").mkdir()
    (root / "fred").mkdir()

    accepted = root / "accepted_2007_to_2018Q4.csv"
    accepted.write_bytes(b"hello world")
    good_hash = data._sha256_file(accepted)
    (root / "accepted_sha256.txt").write_text(
        f"{good_hash}  accepted_2007_to_2018Q4.csv  (note)\n"
    )

    lc2020 = root / "lc2020" / "lending-club-20072020q1.zip"
    lc2020.write_bytes(b"PAR1")
    (root / "lc2020" / "sha256.txt").write_text(
        f"{data._sha256_file(lc2020)} *E:/some/other/path/lending-club-20072020q1.zip\n"
    )

    fred_file = root / "fred" / "AKUR.csv"
    fred_file.write_bytes(b"1,2,3")
    (root / "fred_sha256.txt").write_text(f"{data._sha256_file(fred_file)} *AKUR.csv\n")
    (root / "fred" / "fred_extra_sha256.txt").write_text("")

    assert data.verify(root) is True

    fred_file.write_bytes(b"tampered")
    assert data.verify(root) is False
    out = capsys.readouterr().out
    assert "MISMATCH AKUR.csv" in out


# ---------------------------------------------------------------------------
# panel.py: fico_band bin edges
# ---------------------------------------------------------------------------

def test_fico_band_edges():
    s = pd.Series([669, 670, 699, 700, 729, 730, 759, 760, 850])
    bands = panel.fico_band(s).tolist()
    assert bands == ["<670", "670-699", "670-699", "700-729", "700-729",
                      "730-759", "730-759", ">=760", ">=760"]


# ---------------------------------------------------------------------------
# exits.py: the v2 default_after_snapshot modes ("cap" is v1's unchanged default; "censor" is
# the v2 fix for validator finding C4 -- a charge-off whose k-month-dated month falls after the
# snapshot is censored at the snapshot instead of booked as a default there)
# ---------------------------------------------------------------------------

def _exit_cols(rows):
    cols = ["id", "issue_m", "term", "status", "state", "last_pymnt_m", "settle_flag",
            "settle_flag_m"]
    df = pd.DataFrame(rows, columns=cols)
    df["last_pymnt_m"] = pd.array(df["last_pymnt_m"], dtype="Int64")
    df["settle_flag_m"] = pd.array(df["settle_flag_m"], dtype="Int64")
    return df


def test_default_after_snapshot_rejects_unknown_mode():
    rows = [(1, data.month_index("Jan-2018"), 36, "Charged Off", "CA",
             data.month_index("Dec-2018"), "N", None)]
    with pytest.raises(ValueError):
        exits.exit_table(_exit_cols(rows), k=6, default_after_snapshot="drop")


def test_default_after_snapshot_cap_is_the_byte_identical_v1_default():
    rows = [(1, data.month_index("Jan-2018"), 36, "Charged Off", "CA",
             data.month_index("Dec-2018"), "N", None)]
    default_call = exits.exit_table(_exit_cols(rows), k=6).set_index("id")
    explicit_cap = exits.exit_table(
        _exit_cols(rows), k=6, default_after_snapshot="cap"
    ).set_index("id")
    pd.testing.assert_frame_equal(default_call, explicit_cap)
    # Dec-2018 + 6 = Jun-2019, after the Mar-2019 snapshot: "cap" still books it as a default,
    # dated at the snapshot.
    assert default_call.loc[1, "exit"] == "default"
    assert default_call.loc[1, "exit_m"] == data.SNAPSHOT


def test_default_after_snapshot_censor_relabels_the_same_loan_as_censored():
    rows = [(1, data.month_index("Jan-2018"), 36, "Charged Off", "CA",
             data.month_index("Dec-2018"), "N", None)]
    t = exits.exit_table(
        _exit_cols(rows), k=6, default_after_snapshot="censor"
    ).set_index("id")
    # Same exit month as "cap" (the snapshot), but the exit *type* is now censored, not default:
    # the k-month rule has not yet dated a default for this loan as of the snapshot.
    assert t.loc[1, "exit"] == "censored"
    assert t.loc[1, "exit_m"] == data.SNAPSHOT


def test_default_after_snapshot_censor_leaves_an_on_time_default_unchanged():
    # last payment + k lands before the snapshot either way: both modes must agree.
    rows = [(1, data.month_index("Jan-2015"), 36, "Charged Off", "CA",
             data.month_index("Jun-2016"), "N", None)]
    cap = exits.exit_table(_exit_cols(rows), k=6, default_after_snapshot="cap").set_index("id")
    censor = exits.exit_table(
        _exit_cols(rows), k=6, default_after_snapshot="censor"
    ).set_index("id")
    pd.testing.assert_frame_equal(cap, censor)
    assert cap.loc[1, "exit"] == "default"
    assert cap.loc[1, "exit_m"] == data.month_index("Jun-2016") + 6


def test_default_after_snapshot_censor_leaves_prepay_and_open_loans_unchanged():
    issue = data.month_index("Jan-2017")
    rows = [
        (1, issue, 36, "Fully Paid", "CA", issue + 10, "N", None),         # prepay
        (2, issue, 36, "Current", "CA", data.month_index("Jan-2019"), "N", None),  # open
    ]
    cap = exits.exit_table(_exit_cols(rows), k=6, default_after_snapshot="cap").set_index("id")
    censor = exits.exit_table(
        _exit_cols(rows), k=6, default_after_snapshot="censor"
    ).set_index("id")
    pd.testing.assert_frame_equal(cap, censor)


# ---------------------------------------------------------------------------
# experiments.py: run ids and header-once behaviour
# ---------------------------------------------------------------------------

def test_log_run_increments_run_id_and_writes_header_once(tmp_path):
    path = tmp_path / "experiments.csv"
    r1 = experiments.log_run("armA", "metric1", 1.0, "baseline", path=path)
    r2 = experiments.log_run("armA", "metric2", 2.0, "kept", baseline_run_id=r1, path=path)
    assert r1 == "r001" and r2 == "r002"
    text = path.read_text(encoding="utf-8")
    assert text.count("run_id,date,commit") == 1
    rows = text.strip().splitlines()
    assert len(rows) == 3  # header + 2 rows


# ---------------------------------------------------------------------------
# gate.py: nothing calls these yet, but a plain default-arg smoke check
# ---------------------------------------------------------------------------

def test_gate_closed_is_an_exception_subclass():
    assert issubclass(gate.GateClosed, Exception)


# ---------------------------------------------------------------------------
# full pipeline smoke test on a 20k-loan sample (not the full 2.26M build)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sample_parquet(tmp_path_factory):
    out = tmp_path_factory.mktemp("sample") / "sample.parquet"
    con = duckdb.connect()
    con.execute("PRAGMA memory_limit='1GB'")
    con.execute(
        f"COPY (SELECT * FROM read_parquet('{RAW_PARQUET.as_posix()}') LIMIT 20000) "
        f"TO '{out.as_posix()}' (FORMAT PARQUET)"
    )
    con.close()
    return out


def test_pipeline_smoke_20k_loans(sample_parquet):
    loans = data.load_loans(str(sample_parquet))
    assert len(loans) == 20000
    assert loans["issue_m"].notna().all()

    exit_cols = loans[["id", "issue_m", "term", "status", "state", "last_pymnt_m",
                        "settle_flag", "settle_flag_m"]]
    ex = exits.exit_table(exit_cols, k=6)
    assert set(ex["exit"].unique()) <= {"default", "prepay", "censored"}
    assert (ex["exit_m"] <= data.SNAPSHOT).all()
    assert (ex["exit_age"] >= 0).all()

    loans_keys = panel._prep_loans_with_keys(loans)
    cells_m0 = panel.build_cells(loans_keys, ex, ["grade", "term", "vintage", "fico_band"])
    cells_macro = panel.build_cells(loans_keys, ex, ["grade", "term", "vintage", "state"])

    assert len(cells_m0) > 0 and len(cells_macro) > 0
    for cells in (cells_m0, cells_macro):
        assert (cells["at_risk"] >= cells["n_default"] + cells["n_prepay"]).all()
        assert (cells["at_risk"] > 0).all()

    n_excluded = int(ex["excluded"].sum())
    n_at_risk_loans = len(ex) - n_excluded
    # every non-excluded loan with exit_age >= 1 contributes at least one at-risk row to cells_m0
    assert cells_m0["at_risk"].sum() <= n_at_risk_loans * loans["term"].max()
