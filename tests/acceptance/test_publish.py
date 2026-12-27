"""Acceptance tests. Nothing published may carry row-level data or a cell under 100 loans."""
import pandas as pd
import pytest
publish = pytest.importorskip("ecl.publish")


def test_publish_gate():
    ok = pd.DataFrame({"grade": ["A", "B"], "n_loans": [150, 100], "rate": [0.01, 0.02]})
    assert publish.check_table(ok)
    with pytest.raises(publish.PublishError):
        publish.check_table(ok.assign(n_loans=[150, 99]))
    with pytest.raises(publish.PublishError):
        publish.check_table(ok.assign(id=[1, 2]))
    with pytest.raises(publish.PublishError):
        publish.check_table(ok.drop(columns="n_loans"))
