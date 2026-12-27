"""Acceptance tests. Data loading, month arithmetic, leak denylist."""
import pandas as pd
import pytest
data = pytest.importorskip("ecl.data")


def test_month_index_round_trip():
    assert data.month_index("Mar-2019") == 2019 * 12 + 2
    assert data.month_label(data.month_index("Dec-2015")) == "Dec-2015"
    assert data.month_index("") is None and data.month_index(None) is None
    assert data.SNAPSHOT == data.month_index("Mar-2019")


def test_denylist_blocks_post_origination_features():
    for c in ("loan_status", "recoveries", "last_pymnt_d", "total_rec_prncp", "last_fico_range_low",
              "debt_settlement_flag", "hardship_flag"):
        assert c in data.DENYLIST
    with pytest.raises(data.LeakError):
        data.check_features(["grade", "recoveries"])
    data.check_features(["grade", "term", "addr_state", "int_rate"])
    data.check_features(["grade", "last_fico_range_low"], allow=["last_fico_range_low"])


def test_load_loans_parses_raw_varchar_columns(tmp_path):
    raw = pd.DataFrame({
        "id": ["1", "2"], "issue_d": ["Dec-2015", "Jan-2016"], "term": [" 36 months", " 60 months"],
        "int_rate": ["13.99", "7.5"], "installment": ["341.70", "200.00"], "funded_amnt": ["10000", "12000"],
        "grade": ["C", "A"], "sub_grade": ["C4", "A2"], "addr_state": ["NV", "CA"],
        "loan_status": ["Charged Off", "Current"], "last_pymnt_d": ["Jan-2017", "Feb-2019"],
        "debt_settlement_flag": ["Y", "N"], "debt_settlement_flag_date": ["Nov-2017", None],
        "settlement_status": ["COMPLETE", None], "recoveries": ["500.5", "0"],
        "collection_recovery_fee": ["10", "0"], "fico_range_low": ["690", "740"],
        "last_fico_range_low": ["540", "735"], "policy_code": ["1", "1"]})
    p = tmp_path / "x.parquet"
    raw.to_parquet(p)
    df = data.load_loans(str(p))
    r = df.set_index("id").loc[1]
    assert r["issue_m"] == data.month_index("Dec-2015")
    assert r["term"] == 36 and abs(r["int_rate"] - 13.99) < 1e-9
    assert r["state"] == "NV" and r["status"] == "Charged Off"
    assert r["last_pymnt_m"] == data.month_index("Jan-2017")
    assert r["settle_flag"] == "Y" and r["settle_flag_m"] == data.month_index("Nov-2017")
    assert df.set_index("id").loc[2]["term"] == 60
    assert pd.isna(df.set_index("id").loc[2]["settle_flag_m"])
