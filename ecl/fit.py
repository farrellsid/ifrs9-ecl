"""M0: the pre-registered cause-specific hazard fit (plan §2.1 "the PD spine", §2.7 "Compute";
menu item A3). Two binomial GLMs on loan-month cell counts -- one per competing cause -- plus
the lifetime curves the G1 test (ecl.g1) and the ECL engine (ecl.engine) read off them.

Run as: python -m ecl.fit m0 [--k auto|<int>] [--l2 X] [--sample-frac F]

Nothing here runs before `plans/preregistration.md` is committed: fit_m0 calls
ecl.gate.require_preregistered first, and tests/acceptance/test_gate.py scans this file for that
call because it calls fit_cause.
"""
from __future__ import annotations

import json
import pickle
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import experiments as _experiments
from . import gate as _gate
from . import hazard as _hazard

ARM = "M0 hazards"
MODEL_DIR = Path("data/processed/models")
SUMMARY_PATH = Path("results/m0_fit.json")

#: Design terms, in the order their dummies enter the matrix. `age_cat` is age in months as a
#: category (see age_category); the other four are the origination keys cells_m0 is built on.
TERMS = ["age_cat", "grade", "term", "vintage", "fico_band"]

#: Last loan age (months) that keeps its own monthly dummy. 60 is the longest contractual term,
#: so every at-risk loan-month past it is a dating artefact, not a month of the loan's life --
#: see _POOLING_NOTE.
AGE_CAP = 60

#: §2.2 defines prepay as "Fully Paid with the last payment >= 3 months before maturity", so a
#: prepay exit is impossible in the final 3 months of the contract and after it.
PREPAY_TAIL_MONTHS = 3

_POOLING_NOTE = (
    "age keeps one dummy per month to age 60 (the longest contractual term); ages 61+ are pooled "
    "into a single level. Past age 60 the only loan-months left at risk are dating artefacts -- a "
    "charge-off whose default month is last payment + k and so lands after maturity, or a loan "
    "still flagged open at the 2019-03 snapshot past its own maturity. At k=6 that is 4,836 of "
    "45,776,493 loan-months (0.011%, carrying 325 defaults) and the raw hazard there climbs from "
    "0.022 at age 61 to 1.0 at age 72 on single-digit counts. Pooling keeps those rows in the "
    "likelihood (nothing is dropped) while giving the artefact one parameter instead of twelve "
    "near-empty ones, and no lifetime curve reads it: lifetime_curves runs to the contractual "
    "term."
)

_DEFAULT_RISK_SET_NOTE = (
    "the default hazard is fitted only on loan-months at age >= k, and predict_hazards returns "
    "exactly 0 below that. §2.2 dates every default at (last payment | settlement flag | issue "
    "month) + k, and none of those bases precedes the issue month, so no default can be dated "
    "before age k: at k=6 the real panel has 0 defaults at ages 1 and 2 and 13/24/85 at ages "
    "3/4/5, against 2,304 at age 6. Those 122 are the snapshot cap pulling the date back for "
    "loans issued within k months of 2019-03, not months of genuine early risk. Keeping them in "
    "separates the fit perfectly at the reference age level and the IRLS Hessian goes singular "
    "(seen, not predicted: a 5% sample fit failed this way before the rule was added). Dropping "
    "them removes 10,907,929 at-risk months (23.8%) and 122 of about 250k defaults (0.05%) from "
    "the default likelihood. The consequence to disclose: the k-month dating lag shifts the whole "
    "default curve right by k months, so the first k months of any projection -- and the first "
    "(k - age) months for a loan younger than k at the snapshot -- carry no modelled default "
    "risk. That is a property of the pre-registered dating rule, not a fitted result, and the "
    "Aalen-Johansen benchmark G1 compares against is built from the same dated panel, so the "
    "comparison is like for like."
)

_PREPAY_NOTE = (
    "the prepay hazard is fitted only on loan-months where a prepay exit is possible under §2.2 "
    "(age <= term - 3), and predict_hazards returns exactly 0 outside that window. Those 893,521 "
    "at-risk months (2.0% of the panel) contain exactly 0 prepay events, so this drops no event: "
    "it is a structural zero, not a filter. Leaving them in would mix the zeros into the shared "
    "monthly age effect: 64.5% of the at-risk months at age 34 belong to 36-month loans that can "
    "no longer prepay by definition, so the pooled age-34 prepay hazard comes out at 0.0070 "
    "against the 0.0198 actually run by the 60-month loans that can -- a 2.8x understatement "
    "right where G1 reads the 36-month curve."
)


# ---------------------------------------------------------------------------
# design helpers
# ---------------------------------------------------------------------------

def age_category(age, age_cap: int = AGE_CAP) -> np.ndarray:
    """Loan age in months as a string category: '01'..'<age_cap>', then one pooled '<cap+1>+'.

    Zero-padded so the levels sort in age order, which makes the youngest age present the
    reference level (ecl.hazard._dummy_matrix drops each term's first level) and makes the
    fitted coefficient vector readable in age order: '06' for the default design, '01' for
    prepay.
    """
    a = np.asarray(age, dtype=np.int64)
    labels = np.char.zfill(a.astype(str), 2)
    return np.where(a > age_cap, f"{age_cap + 1}+", labels)


def prepay_possible(age, term, tail: int = PREPAY_TAIL_MONTHS) -> np.ndarray:
    """True where a prepay exit is possible at all: age <= term - tail (plan §2.2 -- see
    _PREPAY_NOTE)."""
    return np.asarray(age, dtype=np.int64) <= np.asarray(term, dtype=np.int64) - tail


def default_possible(age, k: int) -> np.ndarray:
    """True where a default exit can be dated at all: age >= k (plan §2.2 -- see
    _DEFAULT_RISK_SET_NOTE)."""
    return np.asarray(age, dtype=np.int64) >= int(k)


def _normalise_keys(df: pd.DataFrame) -> pd.DataFrame:
    """term and vintage are integer keys. Force them to int64 in place, so that they stringify to
    '36' and '2014' rather than '36.0' and '2014.0': a float-typed term in a caller's profile
    would otherwise read as an unseen category and fall back to the reference level in silence.
    """
    for key in ("term", "vintage"):
        if key in df.columns:
            df[key] = pd.to_numeric(df[key]).astype("int64")
    return df


def design_cells(cells: pd.DataFrame, age_cap: int = AGE_CAP) -> pd.DataFrame:
    """Collapse loan-month cells onto the M0 design keys, summing over cal_m.

    M0 carries no calendar term (it is the no-macro spine), so cells that share
    (age_cat, grade, term, vintage, fico_band) share a fitted hazard. Summing them is exact, not
    an approximation: the weighted-binomial log-likelihood of two cells with the same p is
    n1*log(p)+(w1-n1)*log(1-p) + n2*log(p)+(w2-n2)*log(1-p), i.e. the single summed cell's
    contribution. It takes the real k=6 panel from 237,711 rows to 26,814, and to 23,546 (default)
    and 23,839 (prepay) once each cause's risk set is applied.
    """
    df = cells.loc[:, ["age", "grade", "term", "vintage", "fico_band",
                       "at_risk", "n_default", "n_prepay"]].copy()
    df["age_cat"] = age_category(df["age"], age_cap)
    _normalise_keys(df)
    return (
        df.groupby(TERMS, as_index=False, observed=True)[["at_risk", "n_default", "n_prepay"]]
        .sum()
    )


# ---------------------------------------------------------------------------
# the fitted model
# ---------------------------------------------------------------------------

@dataclass
class M0Model:
    """The pair of fitted cause-specific hazards plus everything needed to defend the fit."""
    default: _hazard.HazardModel
    prepay: _hazard.HazardModel
    k: int
    l2: float
    age_cap: int = AGE_CAP
    prepay_tail_months: int = PREPAY_TAIL_MONTHS
    terms: list = field(default_factory=lambda: list(TERMS))
    n_cells_input: int = 0
    n_design_rows_default: int = 0
    n_design_rows_prepay: int = 0
    n_defaults_dropped_before_k: int = 0
    loglik_default: float = float("nan")
    loglik_prepay: float = float("nan")
    fitted_on: str = ""
    sample_frac: float | None = None

    def predict_hazards(self, frame: pd.DataFrame):
        """(hazard_default, hazard_prepay) for a frame carrying age, grade, term, vintage,
        fico_band.

        Each hazard is forced to 0 wherever §2.2 makes that exit impossible (default before age
        k, prepay in the final 3 months of the contract). That is also the only safe answer
        there: those age levels are absent from the cause's design by construction, so the raw
        GLM would silently fall back to its reference age -- this is why nothing outside
        ecl.fit should call model.default.predict / model.prepay.predict directly.
        """
        f = _normalise_keys(frame.copy())
        f["age_cat"] = age_category(f["age"], self.age_cap)
        h_default = np.asarray(self.default.predict(f), dtype=float)
        h_prepay = np.asarray(self.prepay.predict(f), dtype=float)
        h_default = np.where(default_possible(f["age"], self.k), h_default, 0.0)
        h_prepay = np.where(
            prepay_possible(f["age"], f["term"], self.prepay_tail_months), h_prepay, 0.0
        )
        return h_default, h_prepay


_CURVE_COLUMNS = ["month_ahead", "age", "hazard_default", "hazard_prepay",
                  "marginal_default", "marginal_prepay", "cif_default", "cif_prepay", "surv"]


def lifetime_curves(model: M0Model, profile, horizon: int | None = None,
                    age_from: int = 0) -> pd.DataFrame:
    """Marginal default PD by month ahead for one origination profile, via cumulative_incidence.

    `profile` is a mapping with grade, term, vintage and fico_band. The curve starts at
    age_from + 1 and is conditional on the loan still being alive at age_from (cumulative_incidence
    sets the prior survival of the first month to 1), so age_from=0 gives the at-origination
    lifetime curve and age_from=a the remaining-lifetime curve the SICR PD ratio (§2.5) needs.
    `horizon` defaults to the rest of the contractual term.

    marginal_default[j] is the probability of defaulting in month j and not before -- the
    competing-risk version, net of prepayment, which is what an ECL sum of PD x LGD x EAD wants.
    """
    term = int(profile["term"])
    if horizon is None:
        horizon = term - age_from
    horizon = int(max(horizon, 0))
    if horizon == 0:
        return pd.DataFrame({c: pd.Series(dtype="float64") for c in _CURVE_COLUMNS})

    ages = np.arange(age_from + 1, age_from + horizon + 1, dtype=np.int64)
    frame = pd.DataFrame({
        "age": ages,
        "grade": str(profile["grade"]),
        "term": int(profile["term"]),
        "vintage": int(profile["vintage"]),
        "fico_band": str(profile["fico_band"]),
    })

    h_default, h_prepay = model.predict_hazards(frame)
    cif = _hazard.cumulative_incidence(h_default, h_prepay)
    return pd.DataFrame({
        "month_ahead": np.arange(1, horizon + 1, dtype=np.int64),
        "age": ages,
        "hazard_default": h_default,
        "hazard_prepay": h_prepay,
        "marginal_default": cif["marginal_default"],
        "marginal_prepay": cif["marginal_prepay"],
        "cif_default": cif["cif_default"],
        "cif_prepay": cif["cif_prepay"],
        "surv": cif["surv"],
    })


def _registered_k() -> int | None:
    """The k results/k.json fixes, or None if it does not exist yet."""
    p = Path("results/k.json")
    if not p.exists():
        return None
    return int(json.loads(p.read_text(encoding="utf-8"))["k"])


def model_path(sample_frac: float | None = None, k: int | None = None) -> Path:
    """data/processed/models/m0.pkl for the real fit at the registered k; a separate name for a
    sample probe (so a speed check can never be mistaken for or overwrite the registered model)
    or for a non-registered k (so A17's sensitivity fit at the other k in {5, 6} gets its own
    file instead of overwriting the registered one).

    Calling this with no arguments resolves to "m0.pkl", which is what `load_m0()`'s own
    no-argument default (and every other reference to the pickle) depends on.
    """
    if sample_frac is not None:
        return MODEL_DIR / f"m0_sample{sample_frac:g}.pkl"
    if k is not None:
        registered = _registered_k()
        if registered is not None and int(k) != registered:
            return MODEL_DIR / f"m0_k{k}.pkl"
    return MODEL_DIR / "m0.pkl"


class _M0Unpickler(pickle.Unpickler):
    """Redirects M0Model lookups away from "__main__".

    Running the real fit as `python -m ecl.fit m0` (the documented entry point) executes this
    file with __name__ == "__main__", so Python's class statement stamps M0Model.__module__ as
    "__main__" at definition time -- a plain pickle.load() of that file from any other process
    (any normal `import ecl.fit`, as every consumer other than the CLI itself does) then fails
    with "Can't get attribute 'M0Model' on <module '...__main__' ...>", because that other
    process's own __main__ module has no M0Model. This is a stdlib pickling gotcha with `-m`,
    not specific to this project; found while loading the already-committed m0.pkl
    from a test process. HazardModel is unaffected: it is defined in ecl.hazard, a module
    ecl.fit always reaches via a normal package import, so its __module__ is "ecl.hazard"
    regardless of how ecl.fit itself was invoked.
    """

    def find_class(self, module, name):
        if module == "__main__" and name == "M0Model":
            module = __name__
        return super().find_class(module, name)


def load_m0(path: str | Path | None = None) -> M0Model:
    path = Path(path) if path is not None else model_path()
    with open(path, "rb") as f:
        return _M0Unpickler(f).load()


# ---------------------------------------------------------------------------
# the fit
# ---------------------------------------------------------------------------

def _resolve_k(k_arg: str) -> int:
    if str(k_arg) == "auto":
        p = Path("results/k.json")
        if not p.exists():
            raise SystemExit(
                "results/k.json not found: --k auto needs the k-evidence result (python -m ecl.kevidence); pass --k "
                "explicitly (5 or 6) until then"
            )
        return int(json.loads(p.read_text(encoding="utf-8"))["k"])
    return int(k_arg)


def _peak_rss_mb() -> float | None:
    """Peak working set of this process, in MB (Windows/psapi; None anywhere else). Reported so
    the full compute run can be scheduled against the 16 GB the GPU job shares."""
    try:
        import ctypes
        from ctypes import wintypes

        class _Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                    "PagefileUsage", "PeakPagefileUsage",
                )
            ]

        # argtypes matter here: without them ctypes passes the (HANDLE)-1 pseudo-handle as a
        # 32-bit int, which truncates on 64-bit Windows and the call just returns 0.
        current_process = ctypes.windll.kernel32.GetCurrentProcess
        current_process.restype = wintypes.HANDLE
        get_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD]
        get_info.restype = wintypes.BOOL

        c = _Counters()
        c.cb = ctypes.sizeof(c)
        ok = get_info(current_process(), ctypes.byref(c), c.cb)
        return c.PeakWorkingSetSize / (1024 * 1024) if ok else None
    except Exception:
        return None


def fit_m0(k_arg: str = "auto", l2: float = 0.0, sample_frac: float | None = None,
           seed: int = 0, repo: str | Path = ".") -> M0Model:
    """Fit both M0 hazards on cells_m0_k<k> and save them to data/processed/models/m0.pkl.

    With sample_frac set this is a speed/memory probe only: it fits a random fraction of the
    input cells, writes a separate pickle and logs nothing, so a probe cannot be mistaken for the
    pre-registered fit.
    """
    _gate.require_preregistered(repo)

    k = _resolve_k(k_arg)
    cells = pd.read_parquet(f"data/processed/cells_m0_k{k}.parquet")
    n_cells_input = len(cells)
    if sample_frac is not None:
        cells = cells.sample(frac=sample_frac, random_state=seed).reset_index(drop=True)
        print(f"SAMPLE PROBE: {len(cells):,} of {n_cells_input:,} cells (frac={sample_frac}), "
              f"seed={seed} -- not a result, nothing is logged")

    in_default_risk_set = default_possible(cells["age"], k)
    dropped_defaults = int(cells.loc[~in_default_risk_set, "n_default"].sum())
    default_cells = design_cells(cells[in_default_risk_set], AGE_CAP)
    prepay_cells = design_cells(
        cells[prepay_possible(cells["age"], cells["term"])], AGE_CAP
    )
    print(f"k={k}: {n_cells_input:,} input cells -> {len(default_cells):,} default design rows "
          f"(age >= {k}; {dropped_defaults} default(s) at age < {k} left out, snapshot-cap "
          f"artefacts) and {len(prepay_cells):,} prepay design rows "
          f"(age <= term - {PREPAY_TAIL_MONTHS})")

    timings = {}
    fitted = {}
    for cause, frame in (("default", default_cells), ("prepay", prepay_cells)):
        t0 = time.perf_counter()
        try:
            fitted[cause] = _hazard.fit_cause(frame, cause, TERMS, l2=l2)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError(
                f"the {cause} hazard's IRLS Hessian went singular at l2={l2}. This does not "
                f"happen on the registered design -- at k=6 the thinnest level of any term is the "
                f"2007 vintage with 45 defaults over 5,809 at-risk months, and the design is full "
                f"rank -- but it does happen on a thinned one: a --sample-frac probe leaves the "
                f"2007 vintage about 2 defaults, which separates that level. If you are fitting a "
                f"subsample, re-run with a small --l2 (1e-8 is enough). If you are fitting the "
                f"full panel, count the events behind each level before reaching for a penalty."
            ) from exc
        timings[cause] = time.perf_counter() - t0
        print(f"  {cause}: fitted in {timings[cause]:.1f}s, "
              f"{len(fitted[cause].glm.coef_) + 1} coefficients")

    ll_default = _hazard.loglik(fitted["default"], default_cells, "default")
    ll_prepay = _hazard.loglik(fitted["prepay"], prepay_cells, "prepay")

    model = M0Model(
        default=fitted["default"], prepay=fitted["prepay"], k=k, l2=l2, age_cap=AGE_CAP,
        prepay_tail_months=PREPAY_TAIL_MONTHS, terms=list(TERMS),
        n_cells_input=n_cells_input,
        n_design_rows_default=len(default_cells), n_design_rows_prepay=len(prepay_cells),
        n_defaults_dropped_before_k=dropped_defaults,
        loglik_default=ll_default, loglik_prepay=ll_prepay,
        fitted_on=date.today().isoformat(), sample_frac=sample_frac,
    )

    out = model_path(sample_frac, k=k)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(model, f)
    peak = _peak_rss_mb()
    rss = f", peak RSS {peak:.0f} MB" if peak is not None else ""
    print(f"wrote {out} (loglik default {ll_default:,.1f}, prepay {ll_prepay:,.1f}{rss})")

    if sample_frac is None:
        head = f"k={k}, l2={l2}, terms={'+'.join(TERMS)}; loan-month Bernoulli log-likelihood"
        _experiments.log_run(
            ARM, "m0_loglik_default", ll_default, "baseline",
            notes=f"{head} on {len(default_cells):,} design rows. {_DEFAULT_RISK_SET_NOTE} "
                  f"{_POOLING_NOTE}",
        )
        _experiments.log_run(
            ARM, "m0_loglik_prepay", ll_prepay, "baseline",
            notes=f"{head} on {len(prepay_cells):,} design rows. {_PREPAY_NOTE}",
        )
        _experiments.log_run(
            ARM, "m0_n_cells", len(default_cells), "kept",
            notes=f"design rows actually fitted for the default hazard, after summing the "
                  f"{n_cells_input:,} cells of cells_m0_k{k}.parquet over cal_m (M0 has no "
                  f"calendar term), restricting to age >= k and pooling the age tail; the prepay "
                  f"design has {len(prepay_cells):,} rows",
        )
        _experiments.log_run(
            ARM, "m0_defaults_dropped_before_k", dropped_defaults, "kept",
            notes=f"defaults dated at age < k={k}, left out of the default likelihood: §2.2 "
                  f"cannot date a default before age k, so these are the 2019-03 snapshot cap "
                  f"pulling the date back for loans issued within k months of the snapshot",
        )
        _write_summary(model, timings, peak)
    return model


def _write_summary(model: M0Model, timings: dict, peak_rss_mb: float | None) -> None:
    """A small aggregates-only record of the fit (no loan rows, no cell counts under the publish
    floor -- only model metadata and log-likelihoods)."""
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps({
        "k": model.k,
        "l2": model.l2,
        "terms": model.terms,
        "age_cap": model.age_cap,
        "prepay_tail_months": model.prepay_tail_months,
        "n_cells_input": model.n_cells_input,
        "n_design_rows_default": model.n_design_rows_default,
        "n_design_rows_prepay": model.n_design_rows_prepay,
        "n_defaults_dropped_before_k": model.n_defaults_dropped_before_k,
        "n_coefficients_default": int(len(model.default.glm.coef_) + 1),
        "n_coefficients_prepay": int(len(model.prepay.glm.coef_) + 1),
        "loglik_default": model.loglik_default,
        "loglik_prepay": model.loglik_prepay,
        "fit_seconds": {k: round(v, 2) for k, v in timings.items()},
        "peak_rss_mb": None if peak_rss_mb is None else round(peak_rss_mb, 1),
        "fitted_on": model.fitted_on,
        "age_pooling": _POOLING_NOTE,
        "default_risk_set": _DEFAULT_RISK_SET_NOTE,
        "prepay_risk_set": _PREPAY_NOTE,
    }, indent=2), encoding="utf-8")
    print(f"wrote {SUMMARY_PATH}")


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(
        prog="python -m ecl.fit",
        description="Fit the pre-registered cause-specific hazard models (plan §2.1/§2.7).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    m0 = sub.add_parser("m0", help="fit the M0 default and prepay hazards on cells_m0_k<k>")
    m0.add_argument("--k", default="auto", help="int, or 'auto' to read results/k.json (default)")
    m0.add_argument("--l2", type=float, default=0.0,
                    help="ridge penalty on every dummy (default 0: M0's design is low-dimensional "
                         "and densely populated, so the unpenalised fit is a true maximum "
                         "likelihood and leaves G1's vintage effects unshrunk)")
    m0.add_argument("--sample-frac", type=float, default=None,
                    help="speed/memory probe: fit a random fraction of the input cells, write a "
                         "separate pickle and log nothing. Thinning the cells can separate the "
                         "smallest vintage, so a probe usually needs --l2 1e-8; the full fit "
                         "does not")
    m0.add_argument("--seed", type=int, default=0, help="sample seed (default 0)")
    args = p.parse_args(argv)
    if args.cmd == "m0":
        fit_m0(k_arg=args.k, l2=args.l2, sample_frac=args.sample_frac, seed=args.seed)


if __name__ == "__main__":
    main()
