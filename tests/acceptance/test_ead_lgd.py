"""Acceptance tests. EAD at balance(t - k) + accrued interest (§2.6) and LGD arithmetic."""
import numpy as np
import pytest
ead = pytest.importorskip("ecl.ead")
lgd = pytest.importorskip("ecl.lgd")


def _loop_balance(P, rate_pct, A, t):
    b, r = P, rate_pct / 1200
    for _ in range(t):
        b = b * (1 + r) - A
    return max(b, 0.0)


def test_scheduled_balance_matches_payment_loop():
    P, rate, n = 10000.0, 13.99, 36
    r = rate / 1200
    A = P * r / (1 - (1 + r) ** -n)
    for t in (0, 1, 12, 35):
        assert abs(ead.scheduled_balance(P, rate, A, t) - _loop_balance(P, rate, A, t)) < 1e-6
    assert ead.scheduled_balance(P, rate, A, 36) < 1e-6
    assert ead.scheduled_balance(P, rate, A, -3) == pytest.approx(P)


def test_ead_is_balance_k_months_back_plus_k_months_interest():
    P, rate, n, k, age = 12000.0, 10.0, 60, 6, 20
    r = rate / 1200
    A = P * r / (1 - (1 + r) ** -n)
    b = _loop_balance(P, rate, A, age - k)
    assert ead.ead(P, rate, A, age, k) == pytest.approx(b * (1 + r * k))


def test_realized_lgd_discounts_net_recoveries_and_clips():
    v = lgd.realized_lgd(1000.0, 300.0, 50.0, 12.0, lag_months=12)
    assert v == pytest.approx(1 - 250.0 / (1.01 ** 12) / 1000.0)
    assert lgd.realized_lgd(1000.0, 5000.0, 0.0, 12.0) == 0.0
    assert lgd.realized_lgd(1000.0, 0.0, 10.0, 12.0) == 1.0


def test_lgd_mixture():
    assert lgd.mixture(0.9, 0.5, 0.25) == pytest.approx(0.8)
    with pytest.raises(ValueError):
        lgd.mixture(0.9, 0.5, 1.5)
