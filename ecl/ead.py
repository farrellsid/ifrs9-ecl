"""EAD at balance(t - k) + k months accrued interest (plan §2.6). Pure arithmetic, no fit --
exercised directly by tests/acceptance/test_ead_lgd.py. The CLI that uses these on real data
(and the curtailment check) lives in ecl.lgd, since §2.6 groups both under the same `fit` run.
"""
from __future__ import annotations

import numpy as np


def scheduled_balance(principal, rate_pct, installment, t):
    """Amortized balance after t monthly payments of `installment` at monthly rate
    rate_pct/1200, starting from `principal`. t <= 0 returns `principal` unchanged (the loan
    has not started amortizing yet). Clipped at 0 (a loan cannot amortize past paid-off).

    Closed form of the recurrence b_i = b_{i-1} * (1 + r) - installment, b_0 = principal:
    b_t = principal * (1+r)^t - installment * ((1+r)^t - 1) / r (r == 0 handled separately so
    a 0% promotional-rate loan doesn't divide by zero). Scalar or array inputs both work.
    """
    principal = np.asarray(principal, dtype=float)
    rate_pct = np.asarray(rate_pct, dtype=float)
    installment = np.asarray(installment, dtype=float)
    t = np.asarray(t, dtype=float)

    r = rate_pct / 1200.0
    t_pos = np.clip(t, 0, None)
    growth = (1.0 + r) ** t_pos
    geom = np.where(r == 0.0, t_pos, np.divide(growth - 1.0, r, out=np.zeros_like(growth), where=(r != 0.0)))
    balance = principal * growth - installment * geom
    balance = np.where(t > 0, balance, principal)
    balance = np.maximum(balance, 0.0)
    return float(balance) if balance.ndim == 0 else balance


def ead(principal, rate_pct, installment, age, k):
    """Exposure at default (plan §2.6): the scheduled balance k months before the default age,
    plus k months of (simple, non-compounded) accrued interest at the monthly rate on that
    balance: scheduled_balance(age - k) * (1 + r * k).
    """
    rate_pct_arr = np.asarray(rate_pct, dtype=float)
    r = rate_pct_arr / 1200.0
    age = np.asarray(age, dtype=float)
    k = np.asarray(k, dtype=float)
    balance_at_k_back = scheduled_balance(principal, rate_pct, installment, age - k)
    exposure = balance_at_k_back * (1.0 + r * k)
    return exposure
