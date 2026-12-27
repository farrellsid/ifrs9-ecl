"""A5 / G2: the macro-identification ladder (plan §2.4).

Six rungs of a cause-specific default hazard, each adding one more thing the state
unemployment coefficient has to survive:

    M1       national UR, no state or period fixed effects
    M2       state UR + state fixed effects
    M3       M2 + calendar-quarter fixed effects
    M5       M3 + state linear trends
    M3+HPI   M3 + state house-price growth (the "HPI rung"; LEAN-39 would drop it)
    placebo  M3's design with a 12-month *lead* of the same UR series

Every rung reports a CR2 (Bell-McCaffrey) cluster-robust standard error clustered by state and
a t(50) confidence interval, and the six betas feed `g2_verdict`, which is allowed to return
"not identified". The precision argument (about 100-150 effective shocks, so a CI running from
0 to "large" is a plausible outcome rather than a bug) is printed and written to results/g2.md
*before* anything is fitted, as the plan requires.

Run as:
    python -m ecl.macro precision-note
    python -m ecl.macro ladder [--k auto|<int>] [--ur-lag <int>] [--l2 X]
                               [--sample-frac F] [--seed S]

`ladder` calls ecl.gate.require_preregistered before it reads a single cell. It never calls
ecl.hazard.fit_cause -- the macro designs carry continuous regressors (UR, HPI growth, state
trends) that fit_cause's categorical-only design cannot express -- so it builds its own sparse
design and drives glum directly; that is also what makes the final IRLS weighted least squares
available for CR2.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from glum import GeneralizedLinearRegressor
from scipy.linalg import cholesky, solve_triangular
from scipy.stats import t as _tdist

from . import data as _data
from . import experiments as _experiments
from . import fit as _fit
from . import gate as _gate
from . import publish as _publish

FRED_DIR = Path("data/raw/fred")
REPORT_PATH = Path("results/g2.md")
SUMMARY_PATH = Path("results/g2.json")

#: t(50) critical values, as registered in plans/preregistration.md §2.4 (51 state
#: clusters, so G-1 = 50). The realised cluster count is reported alongside every estimate; IA is
#: excluded from the panel by §2.2, so G is 50 in practice and t(49) would be the exact G-1 choice.
#: The registered 50 is kept, and the gap is immaterial
#: (t.ppf(0.975, 50) = 2.00856 against 2.00958 at 49, a 0.05 % difference in the half-width).
CLUSTER_DF = 50

#: Controls carried by every rung: M0's own spine (plan §2.1/§2.7) minus fico_band, which the
#: macro cells replace with state. age_cat uses ecl.fit's pooling so the age profile means the
#: same thing in G2 as it does in M0.
BASE_TERMS = ("age_cat", "grade", "term", "vintage")

#: 4-quarter (year-over-year) percent change of the FHFA state HPI, in percent, so the HPI rung's
#: regressor is on the same "per percentage point" footing as UR.
HPI_GROWTH_QUARTERS = 4

#: The placebo's lead, in months, applied to the same aligned UR series (plan §2.4).
PLACEBO_LEAD_MONTHS = 12

#: glum's own gradient tolerance (1e-4, on its internally normalised weight scale) is loose
#: enough to leave beta_ur a measurable fraction of a standard error short of the likelihood
#: maximum -- about 7 % of an SE on a small panel, measured, not guessed. That default is kept
#: for M0, where nothing downstream reads a second derivative; here the whole output is a
#: standard error whose derivation assumes the working normal equations hold, so it is tightened
#: explicitly. Each rung reports the Newton step the leftover score still implies, in SEs.
GRADIENT_TOL = 1e-8

PRECISION_NOTE = """\
### Precision note (printed before the fit, plan §2.4)

The identifying variation in this ladder is *not* 2.26M loans, and it is not the ~1.8M
loan-month cells either. Once M3 absorbs a calendar-quarter fixed effect, the state
unemployment coefficient is identified only by how much a state's unemployment rate deviates
from the national path in that quarter. Over 2007-2019 that is about 50 states (IA is excluded
from the panel by §2.2) across roughly 45 calendar quarters, but those ~2,000 state-quarters are
not 2,000 independent draws: a state's unemployment rate is close to a random walk
(quarter-to-quarter changes are strongly autocorrelated) and the whole cross-section is driven by
one national cycle -- the 2008-2009 recession and the long recovery. The number of genuinely
independent state-level unemployment *shocks* in this window is of the order of two or three per
state, i.e. **about 100-150 effective shocks** in total.

Three consequences, all stated before the first coefficient is computed:

1. A confidence interval that runs from roughly 0 to "large" is a plausible, non-pathological
   outcome here. If it happens it is **not** evidence of a coding error, and it is not a reason
   to go looking for a specification that tightens it.
2. The pre-registered verdict rules (§2.4) therefore allow the answer **"not identified"**, and
   in that case the stress test is run at the CI bounds rather than at a point estimate.
3. CR2 (Bell-McCaffrey) standard errors with t(50) critical values are used precisely because
   about 50 clusters is small: CR1 is known to over-reject at this cluster count.
"""

CONFOUNDS_NOTE = """\
### Confounds named in the memo (plan §2.4)

- **House-price recovery.** State unemployment and state house prices both recover from the same
  shock, so a UR coefficient can pick up the housing recovery's effect on borrower balance
  sheets. The HPI rung exists to show how much of the UR beta that explains.
- **LendingClub's state rollout.** The platform did not lend in all states throughout. ND enters
  only in 2015; IA is excluded from the panel entirely (plan §2.2); ID, ME, NE and TN have gaps.
  A state fixed effect absorbs the level, but it cannot absorb the fact that a state's loans are
  drawn from a different calendar window than its neighbours'.
- **Marketing mix.** Grade is controlled for, but within-grade borrower composition shifted as
  LC changed acquisition channels, and that shift is not uniform across states.
- **Uneven within-grade deterioration.** The finding that grade-E 36-month
  charge-offs went from 23.3 % to 32.8 % across vintages is a composition change inside a
  controlled-for grade; any part of it that correlates with state unemployment lands in the UR
  coefficient.
"""


# ---------------------------------------------------------------------------
# FRED loaders
# ---------------------------------------------------------------------------

def _month_index_from_iso(dates: pd.Series) -> pd.Series:
    """'1976-01-01' -> ecl.data.month_index('Jan-1976'). Same year*12 + (month-1) convention, so
    a FRED month index is directly comparable with the panel's issue_m / cal_m."""
    d = pd.to_datetime(dates, errors="coerce")
    return (d.dt.year * 12 + (d.dt.month - 1)).astype("Int64")


def _read_fred_csv(path: Path) -> pd.DataFrame:
    """One FRED series -> DataFrame(cal_m, value).

    FRED's current export writes `observation_date,<SERIESID>`; older exports wrote `DATE`.
    Both are handled by taking the first column as the date and the second as the value, rather
    than hard-coding either header. A '.' (FRED's missing marker) becomes NaN.
    """
    raw = pd.read_csv(path)
    if raw.shape[1] < 2:
        raise ValueError(f"{path} does not look like a FRED csv (needs 2 columns)")
    date_col, value_col = raw.columns[0], raw.columns[1]
    out = pd.DataFrame({
        "cal_m": _month_index_from_iso(raw[date_col]),
        "value": pd.to_numeric(raw[value_col], errors="coerce"),
    })
    return out.dropna(subset=["cal_m"]).reset_index(drop=True)


def fred_states(fred_dir: Path | str = FRED_DIR) -> list[str]:
    """The two-letter codes with a monthly <ST>UR.csv on disk (50 states + DC = 51)."""
    fred_dir = Path(fred_dir)
    return sorted(
        p.name[:-6] for p in fred_dir.glob("*UR.csv")
        if len(p.name) == len("XXUR.csv") and p.name not in {"UNRATE.csv"}
    )


def load_state_ur(fred_dir: Path | str = FRED_DIR) -> pd.DataFrame:
    """Monthly state unemployment: DataFrame(state, cal_m, ur). One row per state-month."""
    fred_dir = Path(fred_dir)
    frames = []
    for st in fred_states(fred_dir):
        one = _read_fred_csv(fred_dir / f"{st}UR.csv").rename(columns={"value": "ur"})
        one.insert(0, "state", st)
        frames.append(one)
    if not frames:
        raise FileNotFoundError(f"no <ST>UR.csv files under {fred_dir}")
    out = pd.concat(frames, ignore_index=True)
    out["cal_m"] = out["cal_m"].astype("int64")
    return out


def load_national_ur(fred_dir: Path | str = FRED_DIR) -> pd.DataFrame:
    """Monthly national unemployment (UNRATE): DataFrame(cal_m, ur_national)."""
    out = _read_fred_csv(Path(fred_dir) / "UNRATE.csv").rename(columns={"value": "ur_national"})
    out["cal_m"] = out["cal_m"].astype("int64")
    return out


def load_state_hpi(fred_dir: Path | str = FRED_DIR) -> pd.DataFrame:
    """Quarterly FHFA state house-price index: DataFrame(state, cal_m, hpi), cal_m being the
    first month of the quarter (FRED's own observation_date convention for a quarterly series).
    USSTHPI (the national index) is loaded as state='US' so a caller can use it if it wants to;
    nothing in the ladder does."""
    fred_dir = Path(fred_dir)
    frames = []
    for p in sorted(fred_dir.glob("*STHPI.csv")):
        st = p.name[: -len("STHPI.csv")]
        one = _read_fred_csv(p).rename(columns={"value": "hpi"})
        one.insert(0, "state", st)
        frames.append(one)
    if not frames:
        raise FileNotFoundError(f"no <ST>STHPI.csv files under {fred_dir}")
    out = pd.concat(frames, ignore_index=True)
    out["cal_m"] = out["cal_m"].astype("int64")
    return out


def state_hpi_growth(fred_dir: Path | str = FRED_DIR,
                     quarters: int = HPI_GROWTH_QUARTERS) -> pd.DataFrame:
    """State house-price growth, expanded to a monthly index: DataFrame(state, cal_m, hpi_growth).

    hpi_growth is the `quarters`-quarter percent change of the FHFA state index (4 quarters =
    year on year), in percent. Every month of a quarter carries that quarter's value, because the
    index is only published quarterly: within-quarter interpolation would invent variation the
    source does not have, and the regressor is a slow-moving control, not the object of interest.
    """
    hpi = load_state_hpi(fred_dir)
    hpi = hpi[hpi["state"] != "US"].sort_values(["state", "cal_m"]).reset_index(drop=True)
    hpi["hpi_growth"] = (
        hpi.groupby("state", observed=True)["hpi"].pct_change(periods=quarters) * 100.0
    )
    hpi = hpi.dropna(subset=["hpi_growth"])
    # expand each quarter to its three months
    rep = hpi.loc[hpi.index.repeat(3), ["state", "cal_m", "hpi_growth"]].copy()
    rep["cal_m"] = rep["cal_m"].to_numpy() + np.tile([0, 1, 2], len(hpi))
    return rep.reset_index(drop=True)


# ---------------------------------------------------------------------------
# CR2 (Bell-McCaffrey) cluster-robust covariance
# ---------------------------------------------------------------------------

def cr2_vcov(X, e, w, clusters, tol: float = 1e-9, diagnostics: dict | None = None) -> np.ndarray:
    """CR2 (Bell-McCaffrey) cluster-robust covariance of a weighted least squares fit.

    Parameters
    ----------
    X : (n, p) array or scipy sparse matrix
        The design, *including* whatever intercept column the fit used.
    e : (n,) array
        Unweighted residuals y - X @ beta.
    w : (n,) array
        Regression weights (the diagonal of W). For a GLM this is the final IRLS working weight.
    clusters : (n,) array
        Cluster label per row. Need not be sorted or numeric.
    diagnostics : dict, optional
        If given, filled in with "bread" ((X'WX)^-1), "score" (X'We) and "n_clusters". The bread
        and the score are byproducts of the construction, and a caller that wants to check the
        fit converged needs both; recomputing X'WX outside would be a second pass over a sparse
        design with over a million rows.

    Construction. Write Xt = W^(1/2) X and et = W^(1/2) e, B = (X'WX)^-1, H = Xt B Xt'. CR2
    replaces each cluster's residual block with A_g et_g, where A_g = (I - H_gg)^(-1/2), and sums
    the outer products of Xt_g' A_g et_g. With singleton clusters A_g = (1 - h_i)^(-1/2) and the
    whole thing collapses to HC2, which is the acceptance test's first assertion.

    Why it is not computed from an n_g x n_g matrix. A state cluster here has tens of thousands
    of cells, so (I - H_gg)^(-1/2) is a 10^4-square matrix per cluster and cannot be formed. It
    does not have to be: with Xt_g = U S V' (thin SVD of the cluster's whitened rows, via
    Qt = Xt L^-T for the Cholesky X'WX = L L'), I - H_gg = U(I - S^2)U' + (I - UU'), so

        A_g et_g = et_g + U [ (I - S^2)^(-1/2) - I ] U' et_g

    and everything that survives the Xt_g' premultiplication depends on the cluster only through
    its p x p Gram matrix M_g = Xt_g' Xt_g and its p-vector score s_g = Xt_g' et_g. The whole
    covariance is therefore exact and costs one sparse pass plus 51 small eigendecompositions,
    with peak memory O(G p^2) rather than O(n_g^2).

    Rank-one-per-cluster directions. When the design contains a cluster's own fixed effect --
    which M2 onwards all do -- I - H_gg is exactly singular in the direction of that cluster's
    weight vector, because the fitted model reproduces the cluster mean exactly. The
    Moore-Penrose square root is used there (the standard clubSandwich treatment): the component
    is dropped rather than divided by zero. Nothing is lost by it, because the weighted residuals
    within a cluster are orthogonal to that direction anyway -- that is the same first-order
    condition that made I - H_gg singular.
    """
    e = np.asarray(e, dtype=float).ravel()
    w = np.asarray(w, dtype=float).ravel()
    clusters = np.asarray(clusters).ravel()
    sparse = sp.issparse(X)
    Xd = X.tocsr() if sparse else np.asarray(X, dtype=float)
    n, p = Xd.shape
    if not (len(e) == len(w) == len(clusters) == n):
        raise ValueError("X, e, w and clusters must agree on the number of rows")

    sw = np.sqrt(w)
    Xt = (sp.diags(sw) @ Xd) if sparse else Xd * sw[:, None]
    et = sw * e

    order = np.argsort(clusters, kind="stable")
    labels = clusters[order]
    edges = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1], True])

    grams: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        rows = order[lo:hi]
        Xg = Xt[rows]
        eg = et[rows]
        gram = Xg.T @ Xg
        grams.append(np.asarray(gram.todense()) if sp.issparse(gram) else np.asarray(gram, float))
        scores.append(np.asarray(Xg.T @ eg, dtype=float).ravel())

    XtX = np.zeros((p, p))
    for gram in grams:
        XtX += gram
    XtX = 0.5 * (XtX + XtX.T)
    try:
        bread = np.linalg.inv(XtX)
        chol = cholesky(XtX, lower=True)
    except np.linalg.LinAlgError as exc:          # pragma: no cover - guarded, see fit_rung
        raise RuntimeError(
            "X'WX is singular, so no cluster-robust covariance exists for this design. The usual "
            "cause in this project is a collinear fixed-effect block (state linear trends next to "
            "calendar-quarter fixed effects, or an age/vintage/quarter combination that a thinned "
            "--sample-frac panel has made rank deficient). Count the levels before reaching for a "
            "penalty."
        ) from exc

    meat = np.zeros((p, p))
    for gram, score in zip(grams, scores):
        # G_g = L^-1 M_g L^-T, the cluster's whitened leverage block in p-space
        g_block = solve_triangular(chol, solve_triangular(chol, gram, lower=True).T, lower=True).T
        g_block = 0.5 * (g_block + g_block.T)
        s2, vecs = np.linalg.eigh(g_block)
        s2 = np.clip(s2, 0.0, 1.0)
        root = np.sqrt(np.maximum(1.0 - s2, 0.0))
        # coef = ((1 - s2)^(-1/2) - 1) / s2, written as 1/(root(1+root)) so it stays accurate as
        # s2 -> 0; where root == 0 the Moore-Penrose branch sets (1 - s2)^(-1/2) := 0.
        coef = np.zeros_like(s2)
        live = root > tol
        coef[live] = 1.0 / (root[live] * (1.0 + root[live]))
        dead = (~live) & (s2 > tol)
        coef[dead] = -1.0 / s2[dead]
        adj = coef * (vecs.T @ solve_triangular(chol, score, lower=True))
        contrib = score + gram @ solve_triangular(chol.T, vecs @ adj, lower=False)
        meat += np.outer(contrib, contrib)

    if diagnostics is not None:
        total_score = np.zeros(p)
        for score in scores:
            total_score += score
        diagnostics["bread"] = bread
        diagnostics["score"] = total_score
        diagnostics["n_clusters"] = len(grams)

    vcov = bread @ meat @ bread
    return 0.5 * (vcov + vcov.T)


def t_interval(beta: float, se: float, df: int = CLUSTER_DF, level: float = 0.95):
    """(lo, hi) for beta +/- t(df) * se."""
    crit = float(_tdist.ppf(0.5 + level / 2.0, df))
    return beta - crit * se, beta + crit * se


def t_pvalue(beta: float, se: float, df: int = CLUSTER_DF) -> float:
    """Two-sided p-value of beta against 0 under t(df). se == 0 -> 1.0 (nothing to reject)."""
    if not np.isfinite(se) or se <= 0:
        return 1.0
    return float(2.0 * _tdist.sf(abs(beta / se), df))


# ---------------------------------------------------------------------------
# the pre-registered verdict (§2.4)
# ---------------------------------------------------------------------------

def g2_verdict(ci_lo: float, ci_hi: float, beta_m3: float, beta_m5: float,
               beta_hpi: float | None, placebo_p: float,
               tol: float = 0.5, alpha: float = 0.05) -> str:
    """"estimated" or "not identified", by the pre-registered §2.4 rules.

    "Estimated sensitivity" requires all of: the M3 CI excludes 0; the M5 beta and the HPI-rung
    beta both lie within +/- `tol` (50 %) of the M3 beta; and the 12-month-lead placebo is
    insignificant at `alpha` (5 %). `beta_hpi=None` is the LEAN-39 case where the HPI rung was
    cut, and skips that clause only. The +/-50 % band is relative to |beta_m3|, so the rule is
    sign-agnostic: a negative ladder is judged exactly like a positive one.
    """
    lo, hi = (ci_lo, ci_hi) if ci_lo <= ci_hi else (ci_hi, ci_lo)
    if not (lo > 0 or hi < 0):
        return "not identified"
    if not np.isfinite(beta_m3) or beta_m3 == 0:
        return "not identified"
    band = tol * abs(beta_m3)
    if not np.isfinite(beta_m5) or abs(beta_m5 - beta_m3) > band:
        return "not identified"
    if beta_hpi is not None:
        if not np.isfinite(beta_hpi) or abs(beta_hpi - beta_m3) > band:
            return "not identified"
    if not np.isfinite(placebo_p) or placebo_p <= alpha:
        return "not identified"
    return "estimated"


# ---------------------------------------------------------------------------
# the ladder's designs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Rung:
    """One rung of the §2.4 ladder: which UR series it reads and which fixed effects it carries."""
    name: str
    arm: str
    ur: str
    state_fe: bool = False
    quarter_fe: bool = False
    state_trends: bool = False
    hpi: bool = False
    spec: str = ""


LADDER: tuple[Rung, ...] = (
    Rung("M1", "G2 M1", "ur_national",
         spec="national UR; controls only (age, grade, term, vintage). Period-confounded by "
              "construction -- O4 reports its uplift as an upper reference, not as the estimate."),
    Rung("M2", "G2 M2", "ur_state", state_fe=True,
         spec="state UR + state fixed effects; identified off the national time path plus "
              "cross-state level differences, so still period-confounded."),
    Rung("M3", "G2 M3", "ur_state", state_fe=True, quarter_fe=True,
         spec="M2 + calendar-quarter fixed effects; identified only off a state's deviation from "
              "the national path in that quarter. This is the rung the verdict's CI comes from."),
    Rung("M5", "G2 M5", "ur_state", state_fe=True, quarter_fe=True, state_trends=True,
         spec="M3 + state linear trends (centred calendar time interacted with state, reference "
              "state dropped); asks whether the beta survives each state having its own slope."),
    Rung("M3+HPI", "G2 M3+HPI", "ur_state", state_fe=True, quarter_fe=True, hpi=True,
         spec="M3 + state house-price growth (4-quarter FHFA change, %); asks how much of the UR "
              "beta is the housing recovery."),
    Rung("placebo", "G2 placebo", "ur_state_lead12", state_fe=True, quarter_fe=True,
         spec="M3's design with the UR regressor replaced by its 12-month lead. Future "
              "unemployment cannot cause today's default, so a significant coefficient here says "
              "the ladder is reading a trend, not a shock."),
)

LADDER_BY_NAME = {rung.name: rung for rung in LADDER}


def _dummy_block(values, prefix: str, drop_first: bool = True):
    """One-hot CSR block for a categorical, lowest sorted level dropped as the reference."""
    v = pd.Series(np.asarray(values)).astype(str).to_numpy()
    cats = np.unique(v)
    codes = pd.Index(cats).get_indexer(v)
    if drop_first:
        codes = codes - 1
        cats = cats[1:]
    rows = np.flatnonzero(codes >= 0)
    block = sp.csr_matrix(
        (np.ones(len(rows)), (rows, codes[rows])), shape=(len(v), len(cats))
    )
    return block, [f"{prefix}={c}" for c in cats]


def _state_trend_block(states, t_years: np.ndarray):
    """state x centred-calendar-time interactions, reference state dropped.

    The reference state's trend has to go: with calendar-quarter fixed effects in the design, the
    sum of all 51 state trends is the common time trend, which the quarter dummies already span
    (exactly so if the trend is measured in quarters, near-exactly in months), leaving the block
    rank deficient. Dropping one makes every remaining slope a deviation from the reference
    state's, which is the standard reading of "state linear trends" next to period effects.
    Calendar time is centred before the interaction so the trend columns are close to orthogonal
    to the state dummies they sit next to.
    """
    v = pd.Series(np.asarray(states)).astype(str).to_numpy()
    cats = np.unique(v)
    codes = pd.Index(cats).get_indexer(v) - 1
    cats = cats[1:]
    rows = np.flatnonzero(codes >= 0)
    block = sp.csr_matrix(
        (t_years[rows], (rows, codes[rows])), shape=(len(v), len(cats))
    )
    return block, [f"trend={c}" for c in cats]


def build_design(panel: pd.DataFrame, rung: Rung):
    """(X, column_names) for one rung. X is CSR with an explicit intercept in column 0.

    The intercept is a real column rather than glum's fit_intercept, so that X, the coefficient
    vector and the CR2 covariance are all indexed the same way and the UR coefficient can be read
    off by name. Column 1 is always the rung's UR regressor.
    """
    n = len(panel)
    blocks = [sp.csr_matrix(np.ones((n, 1)))]
    names = ["intercept"]

    cont = [panel[rung.ur].to_numpy(dtype=float)]
    cont_names = [rung.ur]
    if rung.hpi:
        cont.append(panel["hpi_growth"].to_numpy(dtype=float))
        cont_names.append("hpi_growth")
    blocks.append(sp.csr_matrix(np.column_stack(cont)))
    names.extend(cont_names)

    for term in BASE_TERMS:
        block, cols = _dummy_block(panel[term], term)
        blocks.append(block)
        names.extend(cols)
    if rung.state_fe:
        block, cols = _dummy_block(panel["state"], "state")
        blocks.append(block)
        names.extend(cols)
    if rung.quarter_fe:
        block, cols = _dummy_block(panel["quarter"], "quarter")
        blocks.append(block)
        names.extend(cols)
    if rung.state_trends:
        block, cols = _state_trend_block(panel["state"], panel["t_years"].to_numpy(dtype=float))
        blocks.append(block)
        names.extend(cols)

    X = sp.hstack(blocks, format="csr")
    return X, names


# ---------------------------------------------------------------------------
# the panel
# ---------------------------------------------------------------------------

_CELL_COLUMNS = ["grade", "term", "vintage", "state", "age", "cal_m",
                 "at_risk", "n_default", "n_prepay"]

_UR_LAG_NOTE = (
    "UR enters at the loan-month shifted back by k months. §2.2 dates a default at (last payment "
    "| settlement flag | issue month) + k, so a cell that books an event at calendar month t is "
    "booking a borrower who actually stopped paying at t - k. The macro state that could have "
    "caused it is therefore the one at t - k, and reading UR at t would attribute the default to "
    "conditions k months after the loan had already gone quiet. The lag is the project's own "
    "dating constant, not a tuned parameter: it is k, whatever A1 fixed k to be."
)

_EMPTY_QUARTER_NOTE = (
    "Calendar quarters with zero dated defaults are dropped from the ladder's estimation sample, "
    "uniformly across all six rungs. In a model carrying a calendar-quarter fixed effect such a "
    "quarter contributes nothing to any other coefficient: the maximum-likelihood value of its own "
    "effect is -infinity, every fitted hazard in it goes to 0, and its log-likelihood contribution "
    "goes to 0 whatever the remaining coefficients are. Keeping those rows in does not add "
    "information, it makes the IRLS Hessian exactly singular -- which is how this was found, on the "
    "real panel and not on a thinned sample. The dropped rows are a start-of-panel censoring "
    "artefact, not a quiet period: §2.2 cannot date a default before loan age k, LendingClub's "
    "2007 origination volume is tiny, and so the first few calendar quarters have at-risk "
    "loan-months but no loan old enough to have a dated default yet. They are dropped from M1 and "
    "M2 as well, which do not carry a quarter effect and so would technically keep them, because a "
    "ladder whose whole purpose is comparing one coefficient across six specifications has to "
    "compare them on one sample."
)


def _resolve_k(k_arg) -> int:
    if str(k_arg) == "auto":
        p = Path("results/k.json")
        if not p.exists():
            raise SystemExit(
                "results/k.json not found: --k auto needs the k-evidence result (python -m ecl.kevidence); pass --k "
                "explicitly (5 or 6) until then"
            )
        return int(json.loads(p.read_text(encoding="utf-8"))["k"])
    return int(k_arg)


def macro_panel(k: int, ur_lag: int | None = None, sample_frac: float | None = None,
                seed: int = 0, cells_path: str | Path | None = None,
                fred_dir: Path | str = FRED_DIR) -> pd.DataFrame:
    """cells_macro_k<k> restricted to the default risk set and joined to the macro series.

    Adds: age_cat (ecl.fit's pooling), quarter (cal_m // 3), ur_month (cal_m - ur_lag), t_years
    (centred calendar time, in years), ur_state, ur_national, ur_state_lead12 and hpi_growth.
    Rows are returned sorted by state so each CR2 cluster is one contiguous block.
    """
    lag = int(k if ur_lag is None else ur_lag)
    path = Path(cells_path) if cells_path else Path(f"data/processed/cells_macro_k{k}.parquet")
    cells = pd.read_parquet(path, columns=_CELL_COLUMNS)
    n_input = len(cells)
    cells = cells[_fit.default_possible(cells["age"], k)].reset_index(drop=True)
    if sample_frac is not None:
        cells = cells.sample(frac=sample_frac, random_state=seed).reset_index(drop=True)

    for key in ("term", "vintage", "age", "cal_m"):
        cells[key] = pd.to_numeric(cells[key]).astype("int64")
    cells["grade"] = cells["grade"].astype(str)
    cells["state"] = cells["state"].astype(str)
    cells["age_cat"] = _fit.age_category(cells["age"])
    cells["quarter"] = cells["cal_m"] // 3
    cells["ur_month"] = cells["cal_m"] - lag
    cells["t_years"] = (cells["cal_m"] - cells["cal_m"].mean()) / 12.0

    ur = load_state_ur(fred_dir)
    cells = cells.merge(
        ur.rename(columns={"cal_m": "ur_month", "ur": "ur_state"}),
        on=["state", "ur_month"], how="left",
    )
    lead = ur.rename(columns={"cal_m": "ur_month", "ur": "ur_state_lead12"}).copy()
    lead["ur_month"] = lead["ur_month"] - PLACEBO_LEAD_MONTHS
    cells = cells.merge(lead, on=["state", "ur_month"], how="left")
    cells = cells.merge(
        load_national_ur(fred_dir).rename(columns={"cal_m": "ur_month"}),
        on="ur_month", how="left",
    )
    cells = cells.merge(
        state_hpi_growth(fred_dir).rename(columns={"cal_m": "ur_month"}),
        on=["state", "ur_month"], how="left",
    )

    missing = int(cells["ur_state"].isna().sum())
    if missing:
        unmatched = sorted(cells.loc[cells["ur_state"].isna(), "state"].unique())
        print(f"  WARNING: {missing:,} cells have no state UR (states: {unmatched}); they are "
              f"dropped from every rung that needs state UR")

    # Separation guard, applied before any design is built -- see _EMPTY_QUARTER_NOTE.
    by_quarter = cells.groupby("quarter", observed=True)["n_default"].sum()
    empty = [int(q) for q in by_quarter.index[by_quarter == 0]]
    dropped_cells = dropped_at_risk = 0
    if empty:
        drop = cells["quarter"].isin(set(empty)).to_numpy()
        dropped_cells = int(drop.sum())
        dropped_at_risk = int(cells.loc[drop, "at_risk"].sum())
        cells = cells.loc[~drop]
        labels = ", ".join(_data.month_label(3 * q) for q in empty)
        print(f"  dropping {len(empty)} calendar quarter(s) with zero dated defaults "
              f"(starting {labels}): {dropped_cells:,} cells, {dropped_at_risk:,} at-risk "
              f"loan-months, 0 defaults")

    out = cells.sort_values("state", kind="stable").reset_index(drop=True)
    out.attrs["n_input_cells"] = n_input
    out.attrs["ur_lag"] = lag
    out.attrs["empty_quarters"] = empty
    out.attrs["empty_quarter_labels"] = [_data.month_label(3 * q) for q in empty]
    out.attrs["dropped_cells_empty_quarters"] = dropped_cells
    out.attrs["dropped_at_risk_empty_quarters"] = dropped_at_risk
    return out


# ---------------------------------------------------------------------------
# fitting one rung
# ---------------------------------------------------------------------------

@dataclass
class RungResult:
    """Everything needed to report and defend one rung's UR coefficient."""
    name: str
    arm: str
    spec: str
    ur_column: str
    beta: float
    se: float
    t_stat: float
    p_value: float
    ci_lo: float
    ci_hi: float
    n_cells: int
    n_defaults: int
    n_at_risk: int
    n_loans_at_k: int
    n_clusters: int
    n_coef: int
    fit_seconds: float
    cr2_seconds: float
    beta_hpi: float | None = None
    extras: dict = field(default_factory=dict)


def fit_rung(panel: pd.DataFrame, rung: Rung, l2: float = 0.0, df: int = CLUSTER_DF,
             k: int | None = None, gradient_tol: float = GRADIENT_TOL) -> RungResult:
    """Fit one rung's binomial default-hazard GLM and attach its CR2 standard error.

    The hazard is n_default/at_risk weighted by at_risk -- the exact loan-month Bernoulli
    likelihood on cell counts -- and the CR2 covariance is computed on the *final*
    IRLS weighted least squares: weights at_risk * mu * (1 - mu) and residuals (y - mu) /
    (mu * (1 - mu)). At convergence X'W e is the GLM's score, which is 0, so the construction is
    the standard GLM sandwich with a CR2 rather than an HC0 adjustment. It is an approximation in
    one respect only, stated here: the leverage correction treats the
    working regression as if its weights were fixed, whereas they are themselves functions of
    beta.
    """
    mask = np.isfinite(panel[rung.ur].to_numpy(dtype=float))
    if rung.hpi:
        mask &= np.isfinite(panel["hpi_growth"].to_numpy(dtype=float))
    sub = panel.loc[mask]
    if not len(sub):
        raise ValueError(f"rung {rung.name}: no cells left after dropping missing {rung.ur}")

    X, names = build_design(sub, rung)
    at_risk = sub["at_risk"].to_numpy(dtype=float)
    y = sub["n_default"].to_numpy(dtype=float) / at_risk

    t0 = time.perf_counter()
    glm = GeneralizedLinearRegressor(
        family="binomial", alpha=l2, l1_ratio=0.0, fit_intercept=False,
        gradient_tol=gradient_tol, max_iter=500,
    )
    try:
        glm.fit(X.tocsc(), y, sample_weight=at_risk)
    except np.linalg.LinAlgError as exc:
        raise RuntimeError(
            f"rung {rung.name}: the IRLS Hessian went singular at l2={l2} on a design of "
            f"{X.shape[1]} columns and {X.shape[0]:,} cells. On the full registered panel this "
            f"should not happen; on a --sample-frac probe it can, because thinning the cells can "
            f"empty a state-quarter and leave the state-trend or quarter block rank deficient. "
            f"Re-run the probe with a small --l2 (1e-8), or with a larger fraction."
        ) from exc
    fit_seconds = time.perf_counter() - t0

    mu = np.clip(np.asarray(glm.predict(X.tocsc()), dtype=float), 1e-12, 1.0 - 1e-12)
    var = mu * (1.0 - mu)
    weights = at_risk * var
    resid = (y - mu) / var

    t0 = time.perf_counter()
    diag: dict = {}
    vcov = cr2_vcov(X, resid, weights, sub["state"].to_numpy(), diagnostics=diag)
    cr2_seconds = time.perf_counter() - t0

    j = names.index(rung.ur)
    beta = float(glm.coef_[j])
    se = float(np.sqrt(max(vcov[j, j], 0.0)))
    lo, hi = t_interval(beta, se, df)
    beta_hpi = float(glm.coef_[names.index("hpi_growth")]) if rung.hpi else None

    at_k = sub.loc[sub["age"] == int(k), "at_risk"].sum() if k is not None else 0
    # How far the reported beta still is from the exact maximum of the likelihood, measured in its
    # own standard errors: the Newton step the remaining score implies, (X'WX)^-1 X'We, divided by
    # the CR2 standard error. glum stops on a *normalised* gradient tolerance (M0 keeps that default
    # deliberately), so the raw score X'We is not machine zero on a panel whose weights sum to
    # tens of millions; what matters for CR2 -- whose derivation assumes the working normal
    # equations hold -- is that the implied correction is negligible next to the standard error.
    step = diag["bread"] @ diag["score"]
    remaining = float(abs(step[j]) / se) if se > 0 else float("nan")

    return RungResult(
        name=rung.name, arm=rung.arm, spec=rung.spec, ur_column=rung.ur,
        beta=beta, se=se, t_stat=(beta / se if se > 0 else float("nan")),
        p_value=t_pvalue(beta, se, df), ci_lo=lo, ci_hi=hi,
        n_cells=int(len(sub)), n_defaults=int(sub["n_default"].sum()),
        n_at_risk=int(at_risk.sum()), n_loans_at_k=int(at_k),
        n_clusters=int(sub["state"].nunique()), n_coef=int(X.shape[1]),
        fit_seconds=fit_seconds, cr2_seconds=cr2_seconds, beta_hpi=beta_hpi,
        extras={
            "remaining_newton_step_in_se": remaining,
            "max_abs_score": float(np.max(np.abs(diag["score"]))),
            "total_weight": float(weights.sum()),
        },
    )


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------

def precision_note(panel: pd.DataFrame | None = None, k: int | None = None,
                   ur_lag: int | None = None) -> str:
    """The §2.4 precision argument, plus the realised panel dimensions when they are known."""
    parts = [PRECISION_NOTE]
    if k is not None:
        parts.append(
            f"\nFit at k={k}; UR is read at the loan-month minus {ur_lag if ur_lag is not None else k} "
            f"month(s). {_UR_LAG_NOTE}\n"
        )
    if panel is not None and len(panel):
        n_states = panel["state"].nunique()
        n_quarters = panel["quarter"].nunique()
        parts.append(
            f"\nRealised panel: {len(panel):,} loan-month cells, {int(panel['at_risk'].sum()):,} "
            f"loan-months at risk, {int(panel['n_default'].sum()):,} dated defaults, across "
            f"{n_states} state clusters x {n_quarters} calendar quarters "
            f"({n_states * n_quarters:,} state-quarter deviations, of which about 100-150 are "
            f"independent shocks by the argument above).\n"
        )
        if panel.attrs.get("empty_quarters"):
            parts.append(
                f"\nDropped before fitting: {len(panel.attrs['empty_quarters'])} calendar "
                f"quarter(s) with zero dated defaults (starting "
                f"{', '.join(panel.attrs['empty_quarter_labels'])}), costing "
                f"{panel.attrs['dropped_cells_empty_quarters']:,} cells and "
                f"{panel.attrs['dropped_at_risk_empty_quarters']:,} at-risk loan-months and no "
                f"defaults at all. {_EMPTY_QUARTER_NOTE}\n"
            )
    return "".join(parts)


def bootstrap_cost_note(seconds_per_fit: float, n_rungs: int = len(LADDER),
                        reps: int = 200) -> str:
    """The costed alternative to CR2: a cluster bootstrap by state.

    One replication redraws the 51 state clusters with replacement and refits every rung, so the
    cost is reps x n_rungs x (one fit). This is the number that decided it.
    """
    total = seconds_per_fit * n_rungs * reps
    return (
        f"Cluster bootstrap by state, costed: the slowest rung's fit takes {seconds_per_fit:.1f}s "
        f"on this panel, so {reps} replications x {n_rungs} rungs is about "
        f"{total / 3600.0:.1f} compute-hours of fitting alone, before the per-replication redraw "
        f"and re-encoding of the design (which roughly doubles it). CR2 instead reuses the design "
        f"already in memory and costs one sparse pass plus {n_rungs} small eigendecompositions. A "
        f"bootstrap would also have to decide what to do with replications in which a redrawn "
        f"sample drops a state entirely, taking that state's fixed effect with it -- a question "
        f"CR2 never faces."
    )


def _ladder_table(results: list[RungResult], verdict: str) -> pd.DataFrame:
    """Aggregates-only ladder table, the thing ecl.publish.check_table is asked to clear.

    n_loans is the number of loans that reached age k in the fitted panel (the at-risk count at
    the first age the default hazard is defined on), i.e. the cohort behind the coefficient.
    """
    return pd.DataFrame([{
        "model": r.name,
        "arm": r.arm,
        "ur_series": r.ur_column,
        "beta_ur": r.beta,
        "se_cr2": r.se,
        "t_stat": r.t_stat,
        "p_value": r.p_value,
        "ci_lo": r.ci_lo,
        "ci_hi": r.ci_hi,
        "n_cells": r.n_cells,
        "n_defaults": r.n_defaults,
        "n_coef": r.n_coef,
        "n_clusters": r.n_clusters,
        "n_loans": r.n_loans_at_k,
        "verdict": verdict,
    } for r in results])


def _write_report(path: Path, k: int, ur_lag: int, l2: float, results: list[RungResult],
                  verdict: str, panel_note: str, sample_frac: float | None) -> None:
    lines = [
        "# G2: the macro-identification ladder (plan §2.4, menu A5)",
        "",
        f"Generated {date.today().isoformat()} by `python -m ecl.macro ladder` at k={k}, "
        f"UR lag {ur_lag} month(s), l2={l2}. Default hazard only. Numbers are **illustrative, "
        f"not bookable**; US unsecured consumer loans.",
        "",
    ]
    if sample_frac is not None:
        lines += [
            f"> **SAMPLE PROBE ({sample_frac:g} of the cells) -- not a result.** Nothing here is "
            f"logged to results/experiments.csv. The registered ladder is the full run.",
            "",
        ]
    lines += [panel_note, "", "## Ladder", "",
              "| model | spec | beta_ur | CR2 se | t(50) | p | 95% CI | cells | defaults | coefs |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(
            f"| {r.name} | {r.ur_column} | {r.beta:+.5f} | {r.se:.5f} | {r.t_stat:+.2f} | "
            f"{r.p_value:.3f} | [{r.ci_lo:+.5f}, {r.ci_hi:+.5f}] | {r.n_cells:,} | "
            f"{r.n_defaults:,} | {r.n_coef} |"
        )
    hpi = next((r for r in results if r.beta_hpi is not None), None)
    lines += [
        "",
        "beta_ur is the coefficient on the unemployment rate in **percentage points**, on the "
        "log-odds scale of the monthly default hazard: a 1 pp rise in state unemployment "
        "multiplies the odds of default in that loan-month by exp(beta_ur).",
        "",
    ]
    if hpi is not None:
        lines += [
            f"The HPI rung's own house-price coefficient is {hpi.beta_hpi:+.5f} per percentage "
            f"point of 4-quarter state house-price growth.",
            "",
        ]
    m3 = next((r for r in results if r.name == "M3"), None)
    m5 = next((r for r in results if r.name == "M5"), None)
    placebo = next((r for r in results if r.name == "placebo"), None)
    lines += ["## Verdict", "", f"**{verdict}**", "", "Against the pre-registered §2.4 rules:", ""]
    if m3 is not None:
        excludes = (m3.ci_lo > 0 or m3.ci_hi < 0)
        lines.append(
            f"- M3 CI excludes 0: **{'yes' if excludes else 'no'}** "
            f"([{m3.ci_lo:+.5f}, {m3.ci_hi:+.5f}])."
        )
        if m5 is not None and m3.beta:
            rel = abs(m5.beta - m3.beta) / abs(m3.beta)
            lines.append(
                f"- M5 beta within +/-50 % of M3: **{'yes' if rel <= 0.5 else 'no'}** "
                f"(off by {rel * 100:.0f} %)."
            )
        if hpi is not None and m3.beta:
            rel = abs(hpi.beta - m3.beta) / abs(m3.beta)
            lines.append(
                f"- HPI-rung beta within +/-50 % of M3: **{'yes' if rel <= 0.5 else 'no'}** "
                f"(off by {rel * 100:.0f} %)."
            )
    if placebo is not None:
        lines.append(
            f"- 12-month-lead placebo insignificant at 5 %: "
            f"**{'yes' if placebo.p_value > 0.05 else 'no'}** (p = {placebo.p_value:.3f})."
        )
    lines += [
        "",
        "A verdict of \"not identified\" is a pre-registered outcome, not a failure: the stress "
        "test (§2.7 / O4) is then run at the CI bounds of the model in use rather than at a point "
        "estimate, and the result is labelled a *relative-shock elasticity transferred to a "
        "national shock*.",
        "",
        CONFOUNDS_NOTE,
        "## Standard errors",
        "",
        "CR2 (Bell-McCaffrey), clustered by state, applied to the GLM's final IRLS weighted least "
        "squares, with t(50) critical values (registered in §2.4). The approximation "
        "and the costed alternative (a state cluster bootstrap) are described in ecl/macro.py.",
        "",
        bootstrap_cost_note(max((r.fit_seconds for r in results), default=0.0)),
        "",
        "## Per-rung diagnostics",
        "",
        "| model | fit s | CR2 s | remaining Newton step (in SEs) | clusters | loans at age k |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.name} | {r.fit_seconds:.1f} | {r.cr2_seconds:.1f} | "
            f"{r.extras.get('remaining_newton_step_in_se', float('nan')):.2e} | {r.n_clusters} | "
            f"{r.n_loans_at_k:,} |"
        )
    lines += [
        "",
        "CR2's derivation assumes the working regression's normal equations hold at the reported "
        "coefficients. glum stops on a normalised gradient tolerance, so the raw score X'We is not "
        "machine zero on a panel whose weights sum to tens of millions. The column above is the "
        "honest version of that check: the Newton step the leftover score still implies for "
        "beta_ur, (X'WX)^-1 X'We, expressed as a fraction of beta_ur's own CR2 standard error. "
        "Anything far below 1 means the convergence tolerance cannot move the conclusion.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {path}")


def write_precision_note(path: Path = REPORT_PATH, k: int | None = None,
                         ur_lag: int | None = None) -> str:
    """Print the precision note and write it to `path` as that file's whole content.

    The plan says the memo prints the precision argument *before* the fit, so this is the first
    thing `ladder` does and it is also available on its own (`python -m ecl.macro precision-note`)
    so that the argument can be committed before any macro model exists to be flattered by it.
    """
    note = precision_note(k=k, ur_lag=ur_lag)
    body = (
        "# G2: the macro-identification ladder (plan §2.4, menu A5)\n\n"
        "The ladder has not been fitted into this file yet; `python -m ecl.macro ladder` "
        "overwrites it with the results, keeping this note at the top.\n\n"
        + note
    )
    print(note)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    print(f"wrote {path}")
    return note


def run_ladder(k_arg: str = "auto", ur_lag: int | None = None, l2: float = 0.0,
               sample_frac: float | None = None, seed: int = 0, repo: str | Path = ".",
               fred_dir: Path | str = FRED_DIR) -> dict:
    """Fit the whole §2.4 ladder, decide the verdict, write the report and log the numbers.

    With `sample_frac` set this is a probe: it fits a random fraction of the cells, writes its
    report under data/processed/ and logs nothing, so a speed check cannot be mistaken for the
    registered ladder (the same split ecl.fit uses for M0).
    """
    _gate.require_preregistered(repo)
    k = _resolve_k(k_arg)
    lag = int(k if ur_lag is None else ur_lag)

    if sample_frac is None:
        report_path = REPORT_PATH
        write_precision_note(report_path, k=k, ur_lag=lag)
    else:
        report_path = Path(f"data/processed/g2_sample{sample_frac:g}.md")
        print(precision_note(k=k, ur_lag=lag))
        print(f"SAMPLE PROBE: frac={sample_frac}, seed={seed} -- not a result, nothing is logged")

    panel = macro_panel(k, ur_lag=lag, sample_frac=sample_frac, seed=seed, fred_dir=fred_dir)
    panel_note = precision_note(panel=panel, k=k, ur_lag=lag)
    print(panel_note)

    results = []
    for rung in LADDER:
        print(f"fitting {rung.name} ({rung.ur}) ...")
        res = fit_rung(panel, rung, l2=l2, k=k)
        print(f"  beta_ur {res.beta:+.5f}  CR2 se {res.se:.5f}  t {res.t_stat:+.2f}  "
              f"p {res.p_value:.3f}  CI [{res.ci_lo:+.5f}, {res.ci_hi:+.5f}]  "
              f"({res.n_cells:,} cells, {res.n_coef} coefs, {res.fit_seconds:.1f}s fit + "
              f"{res.cr2_seconds:.1f}s CR2)")
        results.append(res)

    by_name = {r.name: r for r in results}
    m3, m5 = by_name["M3"], by_name["M5"]
    hpi = by_name.get("M3+HPI")
    placebo = by_name["placebo"]
    verdict = g2_verdict(
        m3.ci_lo, m3.ci_hi, m3.beta, m5.beta,
        None if hpi is None else hpi.beta, placebo.p_value,
    )
    identified = 1 if verdict == "estimated" else 0
    print(f"\nG2 verdict: {verdict} (g2_identified={identified})")

    table = _ladder_table(results, verdict)
    _publish.check_table(table)
    _write_report(report_path, k, lag, l2, results, verdict, panel_note, sample_frac)

    if sample_frac is None:
        _log_ladder(results, verdict, identified, k, lag, l2)
        _write_summary(results, verdict, identified, k, lag, l2, panel)
    return {"k": k, "ur_lag": lag, "verdict": verdict, "g2_identified": identified,
            "results": results, "table": table}


def _log_ladder(results: list[RungResult], verdict: str, identified: int, k: int, ur_lag: int,
                l2: float) -> None:
    head = (f"k={k}, UR lag {ur_lag}m, l2={l2}; default hazard; CR2 clustered by state, t({CLUSTER_DF})")
    for r in results:
        notes = (
            f"{head}. {r.name}: {r.spec} beta is per percentage point of unemployment, on the "
            f"log-odds scale of the monthly default hazard. CR2 se {r.se:.6f}, t {r.t_stat:+.3f}, "
            f"p {r.p_value:.4f}, {r.n_cells:,} cells, {r.n_defaults:,} dated defaults, "
            f"{r.n_coef} coefficients, {r.n_clusters} state clusters."
        )
        _experiments.log_run(r.arm, "beta_ur", r.beta, "kept", notes=notes)
        _experiments.log_run(r.arm, "ci_lo", r.ci_lo, "kept", notes=notes)
        _experiments.log_run(r.arm, "ci_hi", r.ci_hi, "kept", notes=notes)
    _experiments.log_run(
        "G2 verdict", "g2_identified", identified, "kept",
        notes=f"{head}. verdict: {verdict}. {_verdict_sentence(results, verdict)}",
    )


def _verdict_sentence(results: list[RungResult], verdict: str) -> str:
    by_name = {r.name: r for r in results}
    m3, m5, placebo = by_name["M3"], by_name["M5"], by_name["placebo"]
    hpi = by_name.get("M3+HPI")
    bits = [
        f"M3 CI [{m3.ci_lo:+.5f}, {m3.ci_hi:+.5f}] "
        f"{'excludes' if (m3.ci_lo > 0 or m3.ci_hi < 0) else 'covers'} 0",
        f"M5 beta {m5.beta:+.5f} vs M3 {m3.beta:+.5f}",
    ]
    if hpi is not None:
        bits.append(f"HPI-rung beta {hpi.beta:+.5f}")
    bits.append(f"12-month-lead placebo p={placebo.p_value:.4f}")
    return "; ".join(bits) + f" -> {verdict}."


def _write_summary(results: list[RungResult], verdict: str, identified: int, k: int, ur_lag: int,
                   l2: float, panel: pd.DataFrame) -> None:
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps({
        "k": k,
        "ur_lag_months": ur_lag,
        "l2": l2,
        "cluster_df": CLUSTER_DF,
        "base_terms": list(BASE_TERMS),
        "verdict": verdict,
        "g2_identified": identified,
        "n_cells": int(len(panel)),
        "n_defaults": int(panel["n_default"].sum()),
        "n_at_risk": int(panel["at_risk"].sum()),
        "n_state_clusters": int(panel["state"].nunique()),
        "n_quarters": int(panel["quarter"].nunique()),
        "empty_quarters_dropped": panel.attrs.get("empty_quarter_labels", []),
        "cells_dropped_empty_quarters": panel.attrs.get("dropped_cells_empty_quarters", 0),
        "at_risk_dropped_empty_quarters": panel.attrs.get("dropped_at_risk_empty_quarters", 0),
        "ur_lag_note": _UR_LAG_NOTE,
        "empty_quarter_note": _EMPTY_QUARTER_NOTE,
        "rungs": [{
            "model": r.name, "arm": r.arm, "ur_series": r.ur_column, "spec": r.spec,
            "beta_ur": r.beta, "se_cr2": r.se, "t_stat": r.t_stat, "p_value": r.p_value,
            "ci_lo": r.ci_lo, "ci_hi": r.ci_hi, "beta_hpi": r.beta_hpi,
            "n_cells": r.n_cells, "n_defaults": r.n_defaults, "n_coef": r.n_coef,
            "n_clusters": r.n_clusters, "fit_seconds": round(r.fit_seconds, 2),
            "cr2_seconds": round(r.cr2_seconds, 2),
            "remaining_newton_step_in_se": r.extras.get("remaining_newton_step_in_se"),
            "max_abs_score": r.extras.get("max_abs_score"),
        } for r in results],
        "fitted_on": date.today().isoformat(),
    }, indent=2), encoding="utf-8")
    print(f"wrote {SUMMARY_PATH}")


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(
        prog="python -m ecl.macro",
        description="G2, the macro-identification ladder (plan §2.4 / menu A5): M1-M5, the state "
                    "HPI rung and the 12-month-lead placebo, with CR2 standard errors clustered "
                    "by state and the pre-registered identification verdict.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser(
        "precision-note",
        help="print the §2.4 precision argument and write it to results/g2.md (no fit)",
    )

    lad = sub.add_parser("ladder", help="fit the whole ladder on cells_macro_k<k> and log it")
    lad.add_argument("--k", default="auto",
                     help="int, or 'auto' to read results/k.json (default)")
    lad.add_argument("--ur-lag", type=int, default=None,
                     help="months the UR series is shifted back from the loan-month (default: k, "
                          "the §2.2 dating lag -- see the module docstring)")
    lad.add_argument("--l2", type=float, default=0.0,
                     help="ridge penalty on every coefficient (default 0: the registered ladder "
                          "is an unpenalised maximum-likelihood fit, so the reported CI is a "
                          "likelihood CI and not a shrunk one)")
    lad.add_argument("--sample-frac", type=float, default=None,
                     help="speed/memory probe: fit a random fraction of the cells, write the "
                          "report under data/processed/ and log nothing")
    lad.add_argument("--seed", type=int, default=0, help="sample seed (default 0)")

    args = p.parse_args(argv)
    if args.cmd == "precision-note":
        write_precision_note()
    elif args.cmd == "ladder":
        run_ladder(k_arg=args.k, ur_lag=args.ur_lag, l2=args.l2,
                   sample_frac=args.sample_frac, seed=args.seed)


if __name__ == "__main__":
    main()
