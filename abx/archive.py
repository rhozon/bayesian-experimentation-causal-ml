"""What 32,000 real A/B tests say about the next one (Upworthy Research Archive, Matias et al., 2021).

Every test compared several headline and image packages on random readers. From each test two arms
are drawn at random, and the difference in click rate is measured in log-odds (about the relative
lift). Across tests the true differences follow a prior that is learned from the archive: a mixture
of two normals centred at zero, most tests with tiny effects and a minority with large ones. That
prior is the team's default: it shrinks every new estimate, shows how much the "winners" are
exaggerated, and gives the chance of a wrong sign (type S) and the exaggeration (type M) of a
significant result for a test of a given size (Gelman and Carlin, 2014).

The prior is fitted on the exploratory part of the archive and checked on the holdout part, which
the archive's authors set aside for this purpose.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

COLS = {"clickability_test_id": "test"}


def load(path) -> pd.DataFrame:
    df = pd.read_csv(path).drop(columns=["Unnamed: 0"], errors="ignore").drop_duplicates()
    return df.rename(columns=COLS)[["test", "impressions", "clicks", "created_at"]]


def pairs(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Two random arms per test: log-odds difference (0.5 added to each cell) and its standard error."""
    rng = np.random.default_rng(seed)
    df = df[df["impressions"] > 0].copy()
    df["u"] = rng.random(len(df))
    df = df.sort_values(["test", "u"])
    df["k"] = df.groupby("test").cumcount()
    a = df[df.k == 0].set_index("test")
    b = df[df.k == 1].set_index("test")
    a = a.loc[b.index]

    def lo(c, n):
        return np.log((c + 0.5) / (n - c + 0.5)), 1 / (c + 0.5) + 1 / (n - c + 0.5)

    la, va = lo(a.clicks.to_numpy(float), a.impressions.to_numpy(float))
    lb, vb = lo(b.clicks.to_numpy(float), b.impressions.to_numpy(float))
    return pd.DataFrame({"test": b.index, "est": lb - la, "se": np.sqrt(va + vb), "n": (a.impressions.to_numpy() + b.impressions.to_numpy()),
                         "ctr": (a.clicks.to_numpy() + b.clicks.to_numpy()) / (a.impressions.to_numpy() + b.impressions.to_numpy())}).reset_index(drop=True)


def _loglik(theta, est, se):
    pi = 1 / (1 + np.exp(-theta[0]))
    t1, t2 = np.exp(theta[1]), np.exp(theta[2])
    f = pi * norm.pdf(est, 0, np.sqrt(t1 ** 2 + se ** 2)) + (1 - pi) * norm.pdf(est, 0, np.sqrt(t2 ** 2 + se ** 2))
    return -np.log(np.maximum(f, 1e-300)).sum()


def fit_prior(est: np.ndarray, se: np.ndarray) -> dict:
    """Maximum marginal likelihood of the two-normal prior (empirical Bayes)."""
    best = None
    for start in ([1.0, np.log(0.03), np.log(0.3)], [0.0, np.log(0.08), np.log(0.5)], [2.0, np.log(0.01), np.log(0.15)]):
        r = minimize(_loglik, start, args=(est, se), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 4000})
        if best is None or r.fun < best.fun:
            best = r
    pi = 1 / (1 + np.exp(-best.x[0]))
    t1, t2 = np.exp(best.x[1]), np.exp(best.x[2])
    if t1 > t2:
        pi, t1, t2 = 1 - pi, t2, t1
    return {"pi": float(pi), "tau_small": float(t1), "tau_big": float(t2), "loglik": float(-best.fun)}


def posterior_mean(est, se, pr: dict):
    """Posterior mean of the true effect under the mixture prior."""
    est, se = np.asarray(est, float), np.asarray(se, float)
    out_w, out_m = [], []
    for w, t in ((pr["pi"], pr["tau_small"]), (1 - pr["pi"], pr["tau_big"])):
        out_w.append(w * norm.pdf(est, 0, np.sqrt(t ** 2 + se ** 2)))
        out_m.append(est * t ** 2 / (t ** 2 + se ** 2))
    W = np.array(out_w)
    W = W / W.sum(0)
    return (W * np.array(out_m)).sum(0)


def type_sm(pr: dict, se: float, alpha: float = 0.05, sims: int = 400_000, seed: int = 0) -> dict:
    """Among results significant at alpha, the share with the wrong sign and the mean exaggeration."""
    rng = np.random.default_rng(seed)
    big = rng.random(sims) > pr["pi"]
    d = np.where(big, rng.normal(0, pr["tau_big"], sims), rng.normal(0, pr["tau_small"], sims))
    e = d + rng.normal(0, se, sims)
    sig = np.abs(e / se) > norm.ppf(1 - alpha / 2)
    return {"significant": float(sig.mean()), "type_s": float((np.sign(e[sig]) != np.sign(d[sig])).mean()),
            "type_m": float(np.median(np.abs(e[sig]) / np.abs(d[sig])))}


def predictive_significance(pr: dict, se: np.ndarray, alpha: float = 0.05) -> float:
    """Share of tests the prior predicts to be significant, given their standard errors."""
    z = norm.ppf(1 - alpha / 2)
    p = 0.0
    for w, t in ((pr["pi"], pr["tau_small"]), (1 - pr["pi"], pr["tau_big"])):
        s = np.sqrt(t ** 2 + se ** 2)
        p = p + w * 2 * norm.sf(z * se / s)
    return float(np.mean(p))


def bh(pvals: np.ndarray, q: float = 0.05) -> np.ndarray:
    p = np.asarray(pvals)
    o = np.argsort(p)
    m = len(p)
    ok = p[o] <= q * np.arange(1, m + 1) / m
    k = ok.nonzero()[0].max() + 1 if ok.any() else 0
    rej = np.zeros(m, bool)
    rej[o[:k]] = True
    return rej
