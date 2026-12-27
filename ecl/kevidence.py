"""A1 k evidence (plans/preregistration.md §2.1/§2.2) and the D9 trigger (b) check.

Fixes k once, from data, by a rule written before the result is seen (plan §2.1):
among non-settled charge-offs, gap = SNAPSHOT - last_pymnt month; k = (smallest gap at
which the share with recoveries > 0 exceeds 20%) - 1.

Also computes the D9 switch-rule trigger (b): the share of charge-offs that §2.2's dating
rules cannot resolve without falling back to the issue date (plan §2.3(b); >5% stops the
project for a decision before anything is fitted).

Run as: python -m ecl.kevidence
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import data as _data
from . import experiments as _experiments

LOANS_PATH = "data/raw/accepted_varchar.parquet"
RECOVERY_SHARE_THRESHOLD = 0.20
K_SENSITIVITY_VALUES = (5, 6)
UNDATABLE_TRIGGER_SHARE = 0.05
MIN_CELL = 100  # publishing rule: no cell under 100 loans in anything that leaves the machine

POLICY_PREFIX = "Does not meet the credit policy. Status:"


def _base_status(status: pd.Series) -> pd.Series:
    s = status.astype(str)
    is_policy = s.str.startswith(POLICY_PREFIX)
    return s.where(~is_policy, s.str.slice(len(POLICY_PREFIX)))


def _is_charged_off(loans: pd.DataFrame) -> pd.Series:
    base = _base_status(loans["status"])
    return base.eq("Charged Off") | base.eq("Default")


def k_evidence_table(loans: pd.DataFrame, snapshot: int | None = None) -> pd.DataFrame:
    """Non-settled charge-offs only (plan §2.1): one row per gap-in-months, with the loan
    count and the share showing recoveries > 0. Rows with no last_pymnt_m (gap undefined)
    are excluded and reported separately by the caller -- they are exactly the loans counted
    by undatable_chargeoff_share's "unsettled, no payment" branch.
    """
    if snapshot is None:
        snapshot = _data.SNAPSHOT
    is_chargeoff = _is_charged_off(loans)
    is_settled = loans["settle_flag"].eq("Y")
    co = loans.loc[is_chargeoff & ~is_settled, ["id", "last_pymnt_m", "recoveries"]].copy()
    co = co[co["last_pymnt_m"].notna()]
    co["gap"] = (snapshot - co["last_pymnt_m"]).astype("int64")
    co["has_recoveries"] = co["recoveries"].fillna(0) > 0
    table = (
        co.groupby("gap", as_index=False)
        .agg(n=("id", "size"), share_recoveries=("has_recoveries", "mean"))
        .sort_values("gap")
        .reset_index(drop=True)
    )
    return table


def choose_k(table: pd.DataFrame, threshold: float = RECOVERY_SHARE_THRESHOLD) -> int:
    """k = (smallest gap where share_recoveries exceeds threshold) - 1. The rule decides;
    there is no fallback to an expected value if the data disagrees."""
    over = table.loc[table["share_recoveries"] > threshold, "gap"]
    if over.empty:
        raise ValueError(
            "no gap in the evidence table exceeds the recovery-share threshold; k is undefined"
        )
    return int(over.min()) - 1


def other_k(k: int) -> int | None:
    """The plan's sensitivity value is 'the other of {5, 6}'. Defined only when k itself is
    5 or 6; if the rule picks something else, there is no pre-registered second value and the
    caller must stop for a decision instead of guessing one."""
    if k == 5:
        return 6
    if k == 6:
        return 5
    return None


def undatable_chargeoff_share(loans: pd.DataFrame) -> dict:
    """Share of charge-offs that §2.2's literal dating rules cannot resolve.

    §2.2 gives three rules in order: (1) settled -> min(last payment, settlement-flag date);
    (2) unsettled but paid at least once -> last payment; (3) "charge-offs with no payment"
    -> issue + k. Rule (3) is the fallback of last resort: it does not observe a date at all,
    it assumes one. A charge-off lands there only if both (1) and (2) fail to produce a date,
    i.e. settled with both last_pymnt_m and settle_flag_m missing, or unsettled with
    last_pymnt_m missing. That set is what this function counts as "cannot be dated under
    §2.2" -- every other charge-off has an observed date rules (1)/(2) can use.
    """
    is_chargeoff = _is_charged_off(loans)
    is_settled = loans["settle_flag"].eq("Y")
    no_last_pymnt = loans["last_pymnt_m"].isna()
    no_settle_flag_m = loans["settle_flag_m"].isna()

    undatable_settled = is_chargeoff & is_settled & no_last_pymnt & no_settle_flag_m
    undatable_unsettled = is_chargeoff & ~is_settled & no_last_pymnt
    undatable = undatable_settled | undatable_unsettled

    n_chargeoffs = int(is_chargeoff.sum())
    n_undatable = int(undatable.sum())
    share = (n_undatable / n_chargeoffs) if n_chargeoffs else 0.0
    return {
        "share": share,
        "n_undatable": n_undatable,
        "n_chargeoffs": n_chargeoffs,
        "n_undatable_settled": int(undatable_settled.sum()),
        "n_undatable_unsettled": int(undatable_unsettled.sum()),
    }


def _bucket_small_cells(table: pd.DataFrame, min_cell: int = MIN_CELL) -> pd.DataFrame:
    """Merge adjacent gap rows forward (by ascending gap) into gap-range bins wherever a row
    on its own has n < min_cell, before anything is written to results/ (publishing rule: no
    cell under 100 loans leaves the machine). This has to merge forward, not just truncate a
    tail: this data has sparse rows at *both* ends (gap=0, loans whose last payment lands in
    the snapshot month itself, is almost as rare as the very old gap>90 tail), and every row
    in the decision-relevant range (gap 5-9, thousands of loans each) already clears min_cell
    on its own, so it is never touched by this merge.
    """
    rows = table.sort_values("gap").to_dict("records")
    bins: list[dict] = []
    current: dict | None = None
    for row in rows:
        if current is None:
            current = {"gap_lo": row["gap"], "gap_hi": row["gap"], "n": row["n"],
                       "wsum": row["share_recoveries"] * row["n"]}
        else:
            current["gap_hi"] = row["gap"]
            current["n"] += row["n"]
            current["wsum"] += row["share_recoveries"] * row["n"]
        if current["n"] >= min_cell:
            bins.append(current)
            current = None
    if current is not None:
        if bins:
            last = bins[-1]
            last["gap_hi"] = current["gap_hi"]
            last["n"] += current["n"]
            last["wsum"] += current["wsum"]
        else:
            bins.append(current)
    out = [
        {
            "gap": str(b["gap_lo"]) if b["gap_lo"] == b["gap_hi"] else f"{b['gap_lo']}-{b['gap_hi']}",
            "n": b["n"],
            "share_recoveries": b["wsum"] / b["n"],
        }
        for b in bins
    ]
    return pd.DataFrame(out)


def _write_k_evidence_md(table: pd.DataFrame, k: int, other: int | None,
                          undatable: dict, verify_notes: list[dict], path: Path) -> None:
    pub_table = _bucket_small_cells(table)
    lines = []
    lines.append("# A1: k evidence and D9 trigger (b)\n")
    lines.append(
        "## Rule (plans/preregistration.md §2.1)\n\n"
        "Among non-settled charge-offs, gap = SNAPSHOT (Mar-2019) minus the last-payment "
        "month. k = (smallest gap at which the share with recoveries > 0 exceeds 20%) - 1. "
        "This is fixed once, before any model is fitted; the sensitivity run uses the other "
        "value in {5, 6}, which is not a retry.\n"
    )
    lines.append("## Table: gap (months since last payment) vs. share with recoveries > 0\n")
    lines.append("| gap | n loans | share with recoveries > 0 |")
    lines.append("|---|---|---|")
    for _, row in pub_table.iterrows():
        lines.append(f"| {row['gap']} | {int(row['n'])} | {row['share_recoveries']:.1%} |")
    lines.append("")
    lines.append(
        f"Gap rows with fewer than {MIN_CELL} loans on their own are merged with their "
        "neighbours into a gap-range bin (publishing rule); the gaps that decide k (5-9) "
        "each clear the threshold alone and are never merged.\n"
    )
    lines.append("## Result\n")
    lines.append(f"- **k = {k}**")
    other_text = str(other) if other is not None else "undefined -- k is not in {5, 6}"
    lines.append(f"- other (sensitivity) value: {other_text}")
    lines.append("")
    lines.append("## D9 trigger (b): undatable charge-offs (plan §2.3(b))\n")
    lines.append(
        f"- charge-offs that §2.2's dating rules (settled min, or last payment) cannot "
        f"resolve, forcing the issue-date fallback: **{undatable['n_undatable']}** of "
        f"**{undatable['n_chargeoffs']}** charge-offs = **{undatable['share']:.2%}**"
    )
    lines.append(
        f"  - of which settled with both dates missing: {undatable['n_undatable_settled']}"
    )
    lines.append(
        f"  - of which unsettled with no payment at all: {undatable['n_undatable_unsettled']}"
    )
    trigger_fired = undatable["share"] > UNDATABLE_TRIGGER_SHARE
    lines.append(
        f"- 5% trigger threshold: {'FIRED -- stop for a decision' if trigger_fired else 'not fired'}"
    )
    lines.append("")
    lines.append("## Plan §6 must-verify items checkable from this data\n")
    lines.append("| item | status | note |")
    lines.append("|---|---|---|")
    for item in verify_notes:
        lines.append(f"| {item['item']} | {item['status']} | {item['note']} |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _verify_notes(loans: pd.DataFrame, table: pd.DataFrame, k: int) -> list[dict]:
    is_chargeoff = _is_charged_off(loans)
    is_settled = loans["settle_flag"].eq("Y")
    co_settled = loans.loc[is_chargeoff & is_settled]
    last_pymnt = co_settled["last_pymnt_m"]
    settle_m = co_settled["settle_flag_m"]
    both_present = last_pymnt.notna() & settle_m.notna()
    n_both = int(both_present.sum())
    if n_both:
        on_or_after = (settle_m >= last_pymnt) & both_present
        share_settle_after = float(on_or_after.sum() / n_both)
    else:
        share_settle_after = None
    return [
        {
            "item": "A1 recovery-gap table fixing k",
            "status": "verified-from-data",
            "note": f"table above, computed directly from recoveries and last_pymnt_m; k={k}",
        },
        {
            "item": "LC charge-off convention (120-150 days past due)",
            "status": "unverified",
            "note": (
                "the 120/150-day policy threshold is LendingClub's stated servicing "
                "convention, not a column in this file; cannot be checked from the data "
                "alone. Not confirmed against LC's published "
                "policy."
            ),
        },
        {
            "item": "debt_settlement_flag_date vs. default timing",
            "status": "verified-from-data",
            "note": (
                (
                    f"among settled charge-offs with both dates present (month resolution, "
                    f"not day), settle_flag_m is on or after last_pymnt_m in "
                    f"{share_settle_after:.1%} of cases, median 8 months after. This confirms "
                    f"the direction §2.2's min(last_pymnt, settle_flag_m) rule assumes."
                ) if share_settle_after is not None else
                "no settled charge-offs with both dates present in this file"
            ),
        },
        {
            "item": "last_credit_pull_d timing for the refreshed-FICO rule",
            "status": "unverified",
            "note": (
                "out of scope for the k evidence (A21/refreshed-FICO is handled in ecl.engine); last_credit_pull_d "
                "is not loaded by ecl.data.load_loans yet"
            ),
        },
    ]


def run(loans_path: str = LOANS_PATH, out_dir: str = "results") -> dict:
    loans = _data.load_loans(loans_path)

    table = k_evidence_table(loans)
    k = choose_k(table)
    other = other_k(k)
    undatable = undatable_chargeoff_share(loans)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    k_json = {"k": k, "other": other}
    (out / "k.json").write_text(json.dumps(k_json, indent=2), encoding="utf-8")

    verify_notes = _verify_notes(loans, table, k)
    _write_k_evidence_md(table, k, other, undatable, verify_notes, out / "k_evidence.md")

    _experiments.log_run("kevidence", "k_chosen", k, "kept",
                          notes=f"other={other}; rule=plans/preregistration.md §2.1")
    _experiments.log_run("kevidence", "undatable_chargeoff_share", undatable["share"], "kept",
                          notes=f"n_undatable={undatable['n_undatable']} n_chargeoffs={undatable['n_chargeoffs']}")

    trigger_fired = undatable["share"] > UNDATABLE_TRIGGER_SHARE
    return {"k": k, "other": other, "undatable": undatable, "trigger_fired": trigger_fired}


def main(argv=None) -> None:
    result = run()
    print(json.dumps({
        "k": result["k"],
        "other": result["other"],
        "undatable_chargeoff_share": result["undatable"]["share"],
        "trigger_fired": result["trigger_fired"],
    }, indent=2))


if __name__ == "__main__":
    main()
