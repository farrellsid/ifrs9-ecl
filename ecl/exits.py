"""Exit rules of plans/preregistration.md §2.2. Vectorised over the whole loan table (no row loop:
2.26M rows makes a Python-level loop too slow).
"""
from __future__ import annotations

import pandas as pd

from . import data as _data

POLICY_PREFIX = "Does not meet the credit policy. Status:"


def _nullable_min(a: pd.Series, b: pd.Series) -> pd.Series:
    """Elementwise min of two nullable Int64 series, treating a missing side as +inf (ignored)."""
    out = a.copy()
    use_b = out.isna() | (b.notna() & (b < out))
    return out.where(~use_b, b)


def _base_status(status: pd.Series):
    s = status.astype(str)
    is_policy = s.str.startswith(POLICY_PREFIX)
    base = s.where(~is_policy, s.str.slice(len(POLICY_PREFIX)))
    return base, is_policy


def exit_table(loans: pd.DataFrame, k: int, snapshot=None, exclude_policy: bool = True,
                exclude_states=("IA",), default_after_snapshot: str = "cap") -> pd.DataFrame:
    """One row per loan: exit type (default/prepay/censored), exit month, exit age, exclusion.

    §2.2 rules:
    - Charge-off (incl. "Default", read as the same event for this purpose -- no test fixture
      covers a bare "Default" status, but IFRS 9 treats it as the same event as Charged Off, and
      leaving it uncovered would silently misdate an unknown number of loans; recorded as a
      decision): default month = min(last payment, settlement-flag date) + k if settled,
      last payment + k if not settled but paid at least once, else issue + k.
    - Fully Paid: prepay if last payment >= 3 months before maturity (issue + term), else treated
      as a normal matured payoff (censored, not an event) at the last-payment month.
    - Fully Paid with no last-payment date: not covered by §2.2 or by any test fixture. Chose to
      fall back to issue_m (a degenerate "paid on day one" censor) rather than raising, because
      raising would stop the whole panel build over what is expected to be a handful of rows (a
      Fully Paid loan with a null last_pymnt_d is a data-quality gap, not a modelled outcome).
      A choice to revisit if such rows turn out not to be rare.
    - Anything else still open at the snapshot (Current, In Grace Period, Late *, ...): censored
      at the snapshot.
    - Exclusion (policy / state) is flagged, never dropped: the exit type and date are still
      computed from the underlying status so the excluded rows stay usable for a sensitivity run.

    `default_after_snapshot` (added for v2, validator finding C4) decides what happens to a charge-off
    whose dated month -- (last payment | settlement flag | issue month) + k -- falls *after* the
    snapshot:
    - "cap" (default, v1's behaviour, byte-identical reruns): the default is still booked, dated
      AT the snapshot. This piles every such loan's event into the snapshot month -- at k=6,
      Mar-2019 alone carries about 20k defaults against 5-8k/month in the months before it (the
      validator's C4 finding) -- which can inflate young-vintage hazards relative to a loan whose
      true k-month-dated default genuinely falls in that month.
    - "censor": the loan is censored at the snapshot instead (exit="censored", exit_m=snapshot):
      under the §2.2 dating rule, this loan's default has not yet been *dated* as having happened
      by the snapshot, so treating it as censored (unknown fate past the snapshot) rather than as
      an event is the more literal reading of the rule, at the cost of discarding the fact that
      the loan did eventually charge off.
    """
    if snapshot is None:
        snapshot = _data.SNAPSHOT
    if default_after_snapshot not in ("cap", "censor"):
        raise ValueError(
            f"default_after_snapshot must be 'cap' or 'censor', got {default_after_snapshot!r}"
        )

    df = loans
    base_status, is_policy = _base_status(df["status"])

    is_charged_off = base_status.eq("Charged Off") | base_status.eq("Default")
    is_fully_paid = base_status.eq("Fully Paid")
    is_open = ~is_charged_off & ~is_fully_paid

    last_pymnt = df["last_pymnt_m"]
    settle_flag_m = df["settle_flag_m"]
    is_settled = df["settle_flag"].eq("Y")
    issue_m = df["issue_m"]

    default_basis = pd.array([pd.NA] * len(df), dtype="Int64")
    default_basis = pd.Series(default_basis, index=df.index)

    mask_settled = is_charged_off & is_settled
    default_basis.loc[mask_settled] = _nullable_min(
        last_pymnt.loc[mask_settled], settle_flag_m.loc[mask_settled]
    )
    mask_unsettled_paid = is_charged_off & ~is_settled & last_pymnt.notna()
    default_basis.loc[mask_unsettled_paid] = last_pymnt.loc[mask_unsettled_paid]
    mask_fallback_issue = is_charged_off & default_basis.isna()
    default_basis.loc[mask_fallback_issue] = issue_m.loc[mask_fallback_issue]

    default_exit_m_raw = (default_basis + k).astype("Int64")
    after_snapshot = is_charged_off & (default_exit_m_raw > snapshot)
    default_exit_m = default_exit_m_raw.where(default_exit_m_raw <= snapshot, snapshot)

    # "cap" keeps every charge-off as a default event, dated at the snapshot once its k-month
    # date would fall past it. "censor" instead treats those loans as censored at the snapshot
    # (unknown fate past it), the same exit type/date an open loan gets -- see the docstring.
    is_default_event = is_charged_off if default_after_snapshot == "cap" else (
        is_charged_off & ~after_snapshot
    )

    maturity_m = issue_m + df["term"]
    prepay_cutoff = maturity_m - 3
    has_last_pymnt = last_pymnt.notna()
    is_prepay = is_fully_paid & has_last_pymnt & (last_pymnt <= prepay_cutoff)

    fp_exit_m = pd.Series(pd.array([pd.NA] * len(df), dtype="Int64"), index=df.index)
    fp_exit_m.loc[is_fully_paid & has_last_pymnt] = last_pymnt.loc[is_fully_paid & has_last_pymnt]
    fp_missing_payment = is_fully_paid & ~has_last_pymnt
    fp_exit_m.loc[fp_missing_payment] = issue_m.loc[fp_missing_payment]

    exit_type = pd.Series("censored", index=df.index, dtype="object")
    exit_type.loc[is_default_event] = "default"
    exit_type.loc[is_prepay] = "prepay"

    exit_m = pd.Series(pd.array([pd.NA] * len(df), dtype="Int64"), index=df.index)
    exit_m.loc[is_charged_off] = default_exit_m.loc[is_charged_off]
    exit_m.loc[is_fully_paid] = fp_exit_m.loc[is_fully_paid]
    exit_m.loc[is_open] = snapshot
    exit_m = exit_m.astype("Int64")

    exit_age = (exit_m - issue_m).astype("Int64")

    excluded_policy = is_policy if exclude_policy else pd.Series(False, index=df.index)
    excluded_state = df["state"].isin(exclude_states)
    excluded = (excluded_policy | excluded_state).astype(bool)

    reason = pd.Series("", index=df.index, dtype="object")
    reason.loc[excluded_state] = "state"
    reason.loc[excluded_policy] = "policy"

    return pd.DataFrame({
        "id": df["id"],
        "exit": exit_type,
        "exit_m": exit_m,
        "exit_age": exit_age,
        "excluded": excluded,
        "reason": reason,
    })
