"""
conformal.py -- split-conformal APS / RAPS, size-stratified coverage (adaptivity),
and ECE. Standard estimators; implemented from scratch (numpy only).

References the paper will cite:
  APS   Romano, Sesia, Candes (NeurIPS 2020)
  RAPS  Angelopoulos, Bates, Jordan, Malik (ICLR 2021)
  SSC   Angelopoulos & Bates, "A Gentle Introduction to Conformal Prediction" (2021)
"""
import numpy as np


def _rng(seed): return np.random.RandomState(seed)


def aps_scores(P, y, u):
    """Non-conformity score E_i for the TRUE label, randomized APS.
    P (n,K) softmax, y (n,) true labels, u (n,) uniform. Returns (n,)."""
    n, K = P.shape
    order = np.argsort(-P, axis=1)                       # classes high->low prob
    sortedP = np.take_along_axis(P, order, axis=1)
    csum = np.cumsum(sortedP, axis=1)
    rank_of_true = np.argmax(order == y[:, None], axis=1)  # 0-indexed rank of true label
    cum_incl = csum[np.arange(n), rank_of_true]            # cumsum up to & incl true
    p_true = P[np.arange(n), y]
    return cum_incl - u * p_true                           # subtract randomized part of true


def raps_true_scores(P, y, u, lam, kreg):
    """Randomized RAPS score for the true label."""
    n, K = P.shape
    order = np.argsort(-P, axis=1)
    sortedP = np.take_along_axis(P, order, axis=1)
    csum = np.cumsum(sortedP, axis=1)
    rank_of_true = np.argmax(order == y[:, None], axis=1)  # 0-indexed
    cum_incl = csum[np.arange(n), rank_of_true]
    p_true = P[np.arange(n), y]
    base = cum_incl - u * p_true
    # regularization: penalize by (rank - kreg)_+  (rank is 1-indexed position of true label)
    reg = lam * np.maximum(0, (rank_of_true + 1) - kreg)
    return base + reg


def qhat_from_scores(scores, alpha):
    n = len(scores)
    level = np.ceil((n + 1) * (1 - alpha)) / n
    level = min(level, 1.0)
    return np.quantile(scores, level, method="higher")


def build_sets_aps(P, qhat, u):
    """Return list of boolean membership (n,K) for randomized APS at threshold qhat."""
    n, K = P.shape
    order = np.argsort(-P, axis=1)
    sortedP = np.take_along_axis(P, order, axis=1)
    csum = np.cumsum(sortedP, axis=1)
    # cumsum BEFORE including class at position r:
    prev = csum - sortedP
    # include class at rank r if prev + u*p_r <= qhat  (randomized)
    include_sorted = (prev + u[:, None] * sortedP) <= qhat
    # ensure at least the top-1 is always in the set
    include_sorted[:, 0] = True
    sets = np.zeros((n, K), dtype=bool)
    np.put_along_axis(sets, order, include_sorted, axis=1)
    return sets


def build_sets_raps(P, qhat, u, lam, kreg):
    n, K = P.shape
    order = np.argsort(-P, axis=1)
    sortedP = np.take_along_axis(P, order, axis=1)
    csum = np.cumsum(sortedP, axis=1)
    prev = csum - sortedP
    ranks = np.arange(1, K + 1)[None, :]
    reg = lam * np.maximum(0, ranks - kreg)
    include_sorted = (prev + u[:, None] * sortedP + reg) <= qhat
    include_sorted[:, 0] = True
    sets = np.zeros((n, K), dtype=bool)
    np.put_along_axis(sets, order, include_sorted, axis=1)
    return sets


def size_stratified_coverage(sets, y, nbins=None):
    """Return dict: overall coverage, mean size, and SSCV (max |cov_stratum - target|).
    Strata = prediction-set sizes; target passed separately by caller."""
    n, K = sets.shape
    sizes = sets.sum(1)
    covered = sets[np.arange(n), y]
    strata = {}
    for s in np.unique(sizes):
        m = sizes == s
        strata[int(s)] = (float(covered[m].mean()), int(m.sum()))
    return {"cov": float(covered.mean()), "size": float(sizes.mean()),
            "strata": strata, "sizes": sizes, "covered": covered}


def sscv(strata_info, target, min_count=20):
    """Size-Stratified Coverage Violation: max over strata (with >=min_count pts)
    of |coverage - target|. Higher = worse conditional coverage / adaptivity."""
    worst = 0.0
    for s, (cov, cnt) in strata_info["strata"].items():
        if cnt >= min_count:
            worst = max(worst, abs(cov - target))
    return worst


def ece(P, y, nbins=15):
    """Top-label expected calibration error (equal-width bins)."""
    conf = P.max(1); pred = P.argmax(1); acc = (pred == y).astype(float)
    bins = np.linspace(0, 1, nbins + 1)
    e = 0.0; n = len(y)
    for b in range(nbins):
        m = (conf > bins[b]) & (conf <= bins[b + 1])
        if m.sum() > 0:
            e += (m.sum() / n) * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def conformal_eval(P, y, alpha=0.1, method="aps", lam=0.01, kreg=5, seed=0, n_cal=5000):
    """Split P/y into cal/test, fit qhat, evaluate. Returns metrics dict."""
    rng = _rng(seed)
    n = len(y)
    perm = rng.permutation(n)
    cal, te = perm[:n_cal], perm[n_cal:]
    Pc, yc, Pt, yt = P[cal], y[cal], P[te], y[te]
    uc = rng.uniform(size=len(cal)); ut = rng.uniform(size=len(te))
    target = 1 - alpha
    if method == "aps":
        sc = aps_scores(Pc, yc, uc); qh = qhat_from_scores(sc, alpha)
        sets = build_sets_aps(Pt, qh, ut)
    else:
        sc = raps_true_scores(Pc, yc, uc, lam, kreg); qh = qhat_from_scores(sc, alpha)
        sets = build_sets_raps(Pt, qh, ut, lam, kreg)
    info = size_stratified_coverage(sets, yt)
    return {"method": method, "cov": info["cov"], "size": info["size"],
            "sscv": sscv(info, target), "qhat": float(qh), "target": target,
            "ece": ece(Pt, yt), "acc": float((Pt.argmax(1) == yt).mean())}
