"""Acceptance tests. CR2 cluster-robust covariance and the G2 identification verdict (§2.4)."""
import numpy as np
import pytest
macro = pytest.importorskip("ecl.macro")


def test_cr2_with_singleton_clusters_equals_hc2():
    rng = np.random.default_rng(0)
    n = 40
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    w = rng.uniform(0.5, 2.0, size=n)
    y = X @ [1.0, 2.0] + rng.normal(size=n)
    W = np.diag(w)
    beta = np.linalg.solve(X.T @ W @ X, X.T @ W @ y)
    e = y - X @ beta
    B = np.linalg.inv(X.T @ W @ X)
    h = np.einsum("ij,jk,ik->i", np.sqrt(W) @ X, B, np.sqrt(W) @ X)
    hc2 = B @ (X.T @ np.diag(w ** 2 * e ** 2 / (1 - h)) @ X) @ B
    v = macro.cr2_vcov(X, e, w, np.arange(n))
    assert np.allclose(v, hc2, rtol=1e-8)


def test_cr2_clustered_is_symmetric_psd_and_larger_than_naive_under_cluster_shocks():
    rng = np.random.default_rng(1)
    G, m = 30, 20
    g = np.repeat(np.arange(G), m)
    x = np.repeat(rng.normal(size=G), m) + 0.1 * rng.normal(size=G * m)
    X = np.column_stack([np.ones(G * m), x])
    y = 1 + 0.5 * x + np.repeat(rng.normal(size=G), m) + rng.normal(size=G * m)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta
    v = macro.cr2_vcov(X, e, np.ones(G * m), g)
    assert np.allclose(v, v.T) and np.all(np.linalg.eigvalsh(v) >= -1e-12)
    naive = np.linalg.inv(X.T @ X) * (e @ e) / (len(y) - 2)
    assert v[1, 1] > 2 * naive[1, 1]


def test_g2_verdict_rules():
    V = macro.g2_verdict
    assert V(0.1, 0.5, 0.3, 0.35, 0.25, 0.4) == "estimated"
    assert V(-0.1, 0.5, 0.3, 0.35, 0.25, 0.4) == "not identified"     # CI covers 0
    assert V(0.1, 0.5, 0.3, 0.50, 0.25, 0.4) == "not identified"     # M5 off by > 50 %
    assert V(0.1, 0.5, 0.3, 0.35, 0.10, 0.4) == "not identified"     # HPI rung off
    assert V(0.1, 0.5, 0.3, 0.35, 0.25, 0.01) == "not identified"    # placebo significant
    assert V(0.1, 0.5, 0.3, 0.35, None, 0.4) == "estimated"          # LEAN-39: no HPI rung
    assert V(-0.5, -0.1, -0.3, -0.35, None, 0.4) == "estimated"      # sign-agnostic
