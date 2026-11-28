"""What looking at a test every day does to it.

Each simulated test has two arms with a true conversion rate; results are checked after every
batch of users. Rules compared:

* fixed test read once at the end (the planned design);
* fixed test stopped at the first look with p < 0.05 (peeking);
* mSPRT, the always-valid mixture sequential test (Johari et al., 2022), normal approximation;
* Bayesian rule stopped at the first look with P(B > A) above 0.975 or below 0.025: peeking costs
  here too;
* Bayesian expected-loss rule: stop when choosing the leader costs less than a tolerance.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def simulate_peeking(effect: float, looks: int = 20, n_per_look: int = 1000, base: float = 0.1, sims: int = 2000,
                     seed: int = 0, tau: float = 0.01, alpha: float = 0.05, loss_tol: float = 0.0002) -> dict:
    rng = np.random.default_rng(seed)
    ca = rng.binomial(n_per_look, base, (sims, looks)).cumsum(1).astype(float)
    cb = rng.binomial(n_per_look, base + effect, (sims, looks)).cumsum(1).astype(float)
    n = n_per_look * np.arange(1, looks + 1, dtype=float)
    pa, pb = ca / n, cb / n
    pooled = (ca + cb) / (2 * n)
    se = np.sqrt(np.maximum(pooled * (1 - pooled), 1e-12) * 2 / n)
    z = (pb - pa) / se
    p_fixed = 2 * norm.sf(np.abs(z))
    # mSPRT with a N(0, tau^2) mixture on the difference
    V = (pa * (1 - pa) + pb * (1 - pb)) / n
    V = np.maximum(V, 1e-12)
    lam = np.sqrt(V / (V + tau ** 2)) * np.exp(tau ** 2 * (pb - pa) ** 2 / (2 * V * (V + tau ** 2)))
    # Bayesian posterior of the difference (normal approximation of the Beta posteriors)
    post_sd = np.sqrt(((ca + 1) * (n - ca + 1) / (n + 2) ** 2 / (n + 3)) + ((cb + 1) * (n - cb + 1) / (n + 2) ** 2 / (n + 3)))
    m = (cb + 1) / (n + 2) - (ca + 1) / (n + 2)
    p_b = norm.cdf(m / post_sd)
    # expected loss of choosing the current leader, E[max(other - leader, 0)] for a normal difference
    dm = np.abs(m)
    loss = post_sd * norm.pdf(dm / post_sd) - dm * norm.sf(dm / post_sd)

    def first(mask):
        hit = mask.any(1)
        t = np.where(hit, mask.argmax(1) + 1, looks)
        return hit, t

    fp_hit, fp_t = first(p_fixed < alpha)
    ms_hit, ms_t = first(lam >= 1 / alpha)
    bp_hit, bp_t = first((p_b > 0.975) | (p_b < 0.025))   # same two-sided 5% as the z-test
    lo_hit, lo_t = first(loss < loss_tol)
    lo_right = np.take_along_axis(m, (lo_t - 1)[:, None], 1).ravel() > 0
    out = {"fixed_end": float((p_fixed[:, -1] < alpha).mean()), "fixed_peek": float(fp_hit.mean()), "msprt": float(ms_hit.mean()),
           "bayes_peek": float(bp_hit.mean()), "loss_stop": float(lo_hit.mean()),
           "loss_right": float(lo_right[lo_hit].mean()) if lo_hit.any() else float("nan"),
           "looks_fixed_peek": float(fp_t[fp_hit].mean()) if fp_hit.any() else float("nan"),
           "looks_msprt": float(ms_t[ms_hit].mean()) if ms_hit.any() else float("nan"),
           "looks_loss": float(lo_t[lo_hit].mean()) if lo_hit.any() else float("nan")}
    return out
