"""Who responds to the treatment, on randomised data.

Meta-learners for the conditional average treatment effect (CATE), cross-fitted so that every
user's effect is predicted by models that never saw that user: S, T and X learners (Künzel et al.,
2019), the DR-learner (Kennedy, 2023) and the R-learner (Nie and Wager, 2021), all with gradient
boosting; the causal forest of grf (Athey, Tibshirani and Wager, 2019) runs in R on the same data.
The propensity is known because the treatment was randomised.

Without a known truth the effects are checked by what they do: the Qini curve (incremental outcomes
when users are treated in order of predicted effect), the best linear predictor and the group
average effects by quintile (Chernozhukov, Demirer, Duflo and Fernández-Val), and the value of a
policy that treats the top share of users under a budget, by inverse probability weighting.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
from scipy.stats import norm
from sklearn.model_selection import KFold

PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, verbose=-1)


# the second stage fits a noisy pseudo-outcome, so it is kept small and smooth
FINAL = dict(n_estimators=150, learning_rate=0.03, num_leaves=8, min_child_samples=1000, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.8, reg_lambda=10.0, verbose=-1)


def _reg(seed):
    return lgb.LGBMRegressor(random_state=seed, **PARAMS)


def _final(seed):
    return lgb.LGBMRegressor(random_state=seed, **FINAL)


def fit_cate(X: np.ndarray, y: np.ndarray, t: np.ndarray, e: float | np.ndarray = 0.5, learner: str = "dr",
             folds: int = 5, seed: int = 0) -> np.ndarray:
    n = len(y)
    e = np.broadcast_to(np.asarray(e, float), (n,))
    out = np.zeros(n)
    for tr, te in KFold(folds, shuffle=True, random_state=seed).split(X):
        Xa, ya, ta, ea = X[tr], y[tr], t[tr], e[tr]
        if learner == "s":
            m = _reg(seed).fit(np.c_[Xa, ta], ya)
            out[te] = m.predict(np.c_[X[te], np.ones(len(te))]) - m.predict(np.c_[X[te], np.zeros(len(te))])
            continue
        m1 = _reg(seed).fit(Xa[ta == 1], ya[ta == 1])
        m0 = _reg(seed).fit(Xa[ta == 0], ya[ta == 0])
        if learner == "t":
            out[te] = m1.predict(X[te]) - m0.predict(X[te])
        elif learner == "x":
            d1 = ya[ta == 1] - m0.predict(Xa[ta == 1])
            d0 = m1.predict(Xa[ta == 0]) - ya[ta == 0]
            g1 = _final(seed).fit(Xa[ta == 1], d1)
            g0 = _final(seed).fit(Xa[ta == 0], d0)
            out[te] = e[te] * g0.predict(X[te]) + (1 - e[te]) * g1.predict(X[te])
        elif learner == "dr":
            # pseudo-outcome on the training fold from nuisance models fitted on its other half
            half = np.random.default_rng(seed).random(len(tr)) < 0.5
            n1 = _reg(seed).fit(Xa[half & (ta == 1)], ya[half & (ta == 1)])
            n0 = _reg(seed).fit(Xa[half & (ta == 0)], ya[half & (ta == 0)])
            Xb, yb, tb, eb = Xa[~half], ya[~half], ta[~half], ea[~half]
            mu1, mu0 = n1.predict(Xb), n0.predict(Xb)
            psi = mu1 - mu0 + tb * (yb - mu1) / eb - (1 - tb) * (yb - mu0) / (1 - eb)
            out[te] = _final(seed).fit(Xb, psi).predict(X[te])
        elif learner == "r":
            mm = _reg(seed).fit(Xa, ya)
            r_y = ya - mm.predict(Xa)
            r_t = ta - ea
            w = r_t ** 2
            out[te] = _final(seed).fit(Xa, r_y / r_t, sample_weight=w).predict(X[te])
        else:
            raise ValueError(learner)
    return out


def qini(y: np.ndarray, t: np.ndarray, score: np.ndarray, e: float = 0.5, points: int = 50) -> dict:
    """Incremental outcomes when the top share of users by score is treated (IPW, per user of the
    population), and the area between that curve and random targeting."""
    n = len(y)
    order = np.argsort(-score, kind="stable")
    ys, ts = y[order], t[order]
    contrib = ts * ys / e - (1 - ts) * ys / (1 - e)
    cum = np.cumsum(contrib) / n
    fr = np.linspace(0, 1, points + 1)
    idx = np.clip((fr * n).astype(int) - 1, -1, n - 1)
    curve = [[float(f), float(cum[i]) if i >= 0 else 0.0] for f, i in zip(fr, idx)]
    total = cum[-1]
    auuc = float(np.trapezoid([c[1] for c in curve], fr) - total / 2)
    return {"curve": curve, "auuc": auuc, "ate": float(total)}


def gates(y, t, score, e: float = 0.5, groups: int = 5) -> list[dict]:
    q = np.quantile(score, np.linspace(0, 1, groups + 1))
    g = np.clip(np.searchsorted(q, score, side="right") - 1, 0, groups - 1)
    out = []
    for k in range(groups):
        m = g == k
        y1, y0 = y[m & (t == 1)], y[m & (t == 0)]
        ate = y1.mean() - y0.mean()
        se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
        out.append({"group": k + 1, "ate": float(ate), "lo": float(ate - 1.96 * se), "hi": float(ate + 1.96 * se),
                    "score_mean": float(score[m].mean()), "n": int(m.sum())})
    return out


def blp(y, t, score, e: float = 0.5) -> dict:
    """Best linear predictor of the effect: y ~ a + b1 (t - e) + b2 (t - e)(S - mean S), weighted by
    1 / (e (1 - e)). b1 is the average effect; b2 = 1 if the score is the effect, 0 if it is noise."""
    w = 1 / (e * (1 - e))
    d = t - e
    s = score - score.mean()
    Z = np.c_[np.ones(len(y)), d, d * s]
    ZtW = Z.T * w
    beta = np.linalg.solve(ZtW @ Z, ZtW @ y)
    res = y - Z @ beta
    meat = (Z * (w * res)[:, None]).T @ (Z * (w * res)[:, None])
    bread = np.linalg.inv(ZtW @ Z)
    V = bread @ meat @ bread
    se = np.sqrt(np.diag(V))
    return {"beta1": float(beta[1]), "se1": float(se[1]), "beta2": float(beta[2]), "se2": float(se[2]),
            "p_beta2": float(norm.sf(beta[2] / se[2]))}


def policy_value(y, t, score, e: float = 0.5, budget: float = 0.1) -> dict:
    """Gain per user, against treating nobody, of treating the top `budget` share by score."""
    n = len(y)
    k = int(round(budget * n))
    pi = np.zeros(n)
    pi[np.argsort(-score, kind="stable")[:k]] = 1
    v_pol = np.mean(y * (t * pi / e + (1 - t) * (1 - pi) / (1 - e)))
    v_none = np.mean(y * (1 - t) / (1 - e))
    psi = y * (t * pi / e + (1 - t) * (1 - pi) / (1 - e)) - y * (1 - t) / (1 - e)
    return {"budget": budget, "gain_per_user": float(v_pol - v_none), "se": float(psi.std(ddof=1) / np.sqrt(n))}
