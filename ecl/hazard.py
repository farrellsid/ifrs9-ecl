"""Cause-specific hazard GLMs (binomial, on loan-month cell counts) and the cumulative-incidence
map from fitted hazards (plan §2.1/§2.3; the hazards -> CIF recursion is the same one
ecl.km.aalen_johansen runs on raw counts, just starting from model-predicted hazard rates).

fit_cause is exercised here only on simulated cells (tests/acceptance/test_hazard.py). The
pre-registered fit on real cells lives in ecl.fit, behind ecl.gate.require_preregistered.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from glum import GeneralizedLinearRegressor


def cumulative_incidence(hazard_default, hazard_prepay) -> dict:
    """Same recursion as ecl.km.aalen_johansen, starting from hazard rates (e.g. model
    predictions) instead of raw at-risk/event counts. One value per age, ages assumed
    contiguous and increasing from age 1."""
    h_default = np.asarray(hazard_default, dtype=float)
    h_prepay = np.asarray(hazard_prepay, dtype=float)
    retention = 1.0 - h_default - h_prepay
    surv = np.cumprod(retention)
    surv_prior = np.concatenate(([1.0], surv[:-1]))
    marginal_default = surv_prior * h_default
    marginal_prepay = surv_prior * h_prepay
    return {
        "cif_default": np.cumsum(marginal_default),
        "cif_prepay": np.cumsum(marginal_prepay),
        "surv": surv,
        "marginal_default": marginal_default,
        "marginal_prepay": marginal_prepay,
    }


def _design_coords(df: pd.DataFrame, terms: list[str], categories: dict[str, list[str]]):
    """Row/column coordinates of the 1s in the one-hot design, plus its width.

    Each term's first level is the reference and gets no column, so the design stays full column
    rank next to an intercept. A value that is not in `categories[term]` -- an unseen category at
    predict time -- maps to code -1 and so contributes no 1 at all: every dummy for that term is
    0, which falls back to the reference-level prediction instead of raising or producing NaN
    (glum's own behaviour on an unseen pandas-categorical level is NaN).
    """
    rows, cols = [], []
    width = 0
    for term in terms:
        levels = list(categories[term])[1:]
        codes = pd.Index(levels).get_indexer(df[term].astype(str).to_numpy())
        hit = np.nonzero(codes >= 0)[0]
        rows.append(hit)
        cols.append(codes[hit].astype(np.int64) + width)
        width += len(levels)
    rows = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
    cols = np.concatenate(cols) if cols else np.zeros(0, dtype=np.int64)
    return rows, cols, width


def _dummy_matrix(df: pd.DataFrame, terms: list[str], categories: dict[str, list[str]],
                  sparse: bool = False):
    """One-hot encode `terms` against each term's fixed, already-seen category list.

    sparse=True returns a scipy CSC matrix instead of a dense array -- the "sparse FE" the
    plan's §2.7 compute commitment names. One-hot fixed effects are >95% zeros once age (up to
    60 monthly levels) is in the design, so CSC keeps the macro-sized designs (1.78M cells for the macro ladder)
    inside the memory rule. glum consumes scipy sparse directly.
    """
    rows, cols, width = _design_coords(df, terms, categories)
    shape = (len(df), width)
    if sparse:
        return sp.csc_matrix((np.ones(len(rows)), (rows, cols)), shape=shape)
    X = np.zeros(shape)
    X[rows, cols] = 1.0
    return X


@dataclass
class HazardModel:
    """A fitted cause-specific binomial hazard: the glum GLM, its terms, and the reference
    category lists the design matrix was built against (needed to align predict()'s matrix)."""
    glm: GeneralizedLinearRegressor
    terms: list
    categories: dict
    sparse: bool = False

    def predict(self, new: pd.DataFrame) -> np.ndarray:
        X = _dummy_matrix(new, self.terms, self.categories, sparse=self.sparse)
        return np.asarray(self.glm.predict(X))


def fit_cause(cells: pd.DataFrame, cause: str, terms: list, l2: float = 0.0,
              sparse: bool = True) -> HazardModel:
    """Binomial GLM for one cause's hazard: n_<cause>/at_risk, weighted by at_risk, on
    categorical `terms`. l2 > 0 ridge-penalises every dummy (alpha=l2, l1_ratio=0 -- pure L2,
    since this is meant to stabilise sparse cells, not to do variable selection). sparse=True
    (the default, and what the real fits use) builds the fixed-effect design as a scipy CSC
    matrix; pass sparse=False for a dense design on a small problem."""
    at_risk = cells["at_risk"].to_numpy(dtype=float)
    n_events = cells[f"n_{cause}"].to_numpy(dtype=float)
    y = np.divide(n_events, at_risk, out=np.zeros_like(at_risk), where=at_risk > 0)

    categories = {term: sorted(cells[term].astype(str).unique().tolist()) for term in terms}
    X = _dummy_matrix(cells, terms, categories, sparse=sparse)

    glm = GeneralizedLinearRegressor(family="binomial", alpha=l2, l1_ratio=0.0, fit_intercept=True)
    glm.fit(X, y, sample_weight=at_risk)
    return HazardModel(glm=glm, terms=list(terms), categories=categories, sparse=sparse)


def loglik(model: HazardModel, cells: pd.DataFrame, cause: str) -> float:
    """Log-likelihood of `cells` under `model`, as the Bernoulli likelihood of the underlying
    loan-months: sum over cells of n_<cause>*log(p) + (at_risk - n_<cause>)*log(1-p).

    This is the loan-month logit's log-likelihood without the binomial coefficient (a constant
    that does not depend on the model), so it is comparable across models fitted on the same
    cells but is not a "binomial" log-likelihood in the per-cell sense.
    """
    p = np.clip(np.asarray(model.predict(cells), dtype=float), 1e-12, 1.0 - 1e-12)
    at_risk = cells["at_risk"].to_numpy(dtype=float)
    n_events = cells[f"n_{cause}"].to_numpy(dtype=float)
    return float(np.sum(n_events * np.log(p) + (at_risk - n_events) * np.log1p(-p)))
