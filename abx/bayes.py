"""Bayesian reading of an A/B test.

Conversion rates get Beta(1, 1) priors, so the posteriors are Beta(1 + conversions, 1 + misses).
P(B > A) and the expected loss of each choice have closed forms (sums of Beta functions), with no
sampling, so the page's JavaScript gives the same numbers. Continuous outcomes with heavy tails
(revenue) use the Bayesian bootstrap. A normal model of the difference, with a prior learned from
an archive of past tests, gives shrinkage and the chance that a test of a given size reaches the
right decision ("assurance"), the Bayesian counterpart of power.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import betaln, gammaln
from scipy.stats import norm


def _p_greater(a1: float, b1: float, a2: int, b2: float) -> float:
    """P(X2 > X1), X1 ~ Beta(a1, b1), X2 ~ Beta(a2, b2), a2 a positive integer (Evan Miller's sum)."""
    i = np.arange(int(a2))
    terms = betaln(a1 + i, b1 + b2) - np.log(b2 + i) - betaln(1 + i, b2) - betaln(a1, b1)
    return float(np.exp(terms).sum())


def prob_b_beats_a(ca: int, na: int, cb: int, nb: int) -> float:
    return _p_greater(1 + ca, 1 + na - ca, 1 + cb, 1 + nb - cb)


def expected_loss(ca: int, na: int, cb: int, nb: int) -> tuple[float, float]:
    """(loss of choosing A, loss of choosing B): the conversion rate given up, in expectation."""
    aA, bA, aB, bB = 1 + ca, 1 + na - ca, 1 + cb, 1 + nb - cb
    mA, mB = aA / (aA + bA), aB / (aB + bB)
    eB_win = mB * _p_greater(aA, bA, aB + 1, bB)        # E[pB 1{pB > pA}]
    eA_bwin = mA * _p_greater(aA + 1, bA, aB, bB)       # E[pA 1{pB > pA}]
    loss_a = eB_win - eA_bwin                            # E[max(pB - pA, 0)]
    loss_b = loss_a - (mB - mA)                          # E[max(pA - pB, 0)]
    return float(loss_a), float(loss_b)


def posterior_diff(ca: int, na: int, cb: int, nb: int) -> tuple[float, float]:
    """Mean and standard deviation of pB - pA (exact moments of the two Beta posteriors)."""
    def mv(c, n):
        a, b = 1 + c, 1 + n - c
        return a / (a + b), a * b / ((a + b) ** 2 * (a + b + 1))
    (mA, vA), (mB, vB) = mv(ca, na), mv(cb, nb)
    return mB - mA, math.sqrt(vA + vB)


def rope_decision(ca: int, na: int, cb: int, nb: int, rope: float = 0.005, z: float = 1.96) -> dict:
    """Kruschke's rule on the 95% interval of pB - pA (normal approximation) and a region of
    practical equivalence [-rope, rope]."""
    m, s = posterior_diff(ca, na, cb, nb)
    lo, hi = m - z * s, m + z * s
    if -rope <= lo and hi <= rope:
        d = "equivalent"
    elif lo > rope:
        d = "B better"
    elif hi < -rope:
        d = "A better"
    else:
        d = "undecided"
    return {"diff": m, "lo": lo, "hi": hi, "decision": d}


def srm_bayes_factor(na: int, nb: int) -> float:
    """Bayes factor of 'the split is not 50/50' (uniform prior on the share) against 'it is 50/50'.
    Above 10 is strong evidence of a sample-ratio mismatch; below 1 favours a correct split."""
    n = na + nb
    log_m1 = -math.log(n + 1)
    log_m0 = gammaln(n + 1) - gammaln(na + 1) - gammaln(nb + 1) - n * math.log(2)
    return float(math.exp(log_m1 - log_m0))


def normal_posterior(est: float, var: float, prior_mean: float, prior_var: float) -> tuple[float, float]:
    if math.isinf(prior_var):
        return est, var
    w = prior_var / (prior_var + var)
    return w * est + (1 - w) * prior_mean, w * var


def assurance(true_diff: float, var: float, prior_mean: float, prior_var: float, prob: float = 0.95) -> float:
    """Chance that the test ends with P(effect > 0 | data) > prob, if the true effect is true_diff
    and the estimate has variance var. With a flat prior this is the one-sided power."""
    w = 1.0 if math.isinf(prior_var) else prior_var / (prior_var + var)
    z = norm.ppf(prob)
    c = (z * math.sqrt(var * w) - (1 - w) * prior_mean) / w
    return float(1 - norm.cdf((c - true_diff) / math.sqrt(var)))


def classical_n(base: float, mde: float, alpha: float = 0.05, power: float = 0.8, var_reduction: float = 0.0) -> int:
    """Users per arm for a two-sided z-test of two proportions (absolute effect mde)."""
    v = 2 * base * (1 - base) * (1 - var_reduction)
    return int(math.ceil((norm.ppf(1 - alpha / 2) + norm.ppf(power)) ** 2 * v / mde ** 2))


def bayesian_bootstrap_diff(a: np.ndarray, b: np.ndarray, draws: int = 4000, seed: int = 0) -> np.ndarray:
    """Posterior draws of mean(b) - mean(a) under the Bayesian bootstrap (Rubin, 1981)."""
    rng = np.random.default_rng(seed)
    wa = rng.dirichlet(np.ones(len(a)), draws)
    wb = rng.dirichlet(np.ones(len(b)), draws)
    return wb @ b - wa @ a


def mixture_prob_positive(x: float, se: float, pr: dict) -> float:
    """P(effect > 0 | estimate x) under the two-normal prior centred at zero learned from the archive."""
    ws, ps = [], []
    for w, t in ((pr["pi"], pr["tau_small"]), (1 - pr["pi"], pr["tau_big"])):
        s2 = t ** 2 + se ** 2
        ws.append(w * math.exp(-x * x / (2 * s2)) / math.sqrt(s2))
        m, v = x * t ** 2 / s2, t ** 2 * se ** 2 / s2
        ps.append(norm.cdf(m / math.sqrt(v)))
    return float((ws[0] * ps[0] + ws[1] * ps[1]) / (ws[0] + ws[1]))


def assurance_mixture(true_diff: float, se: float, pr: dict, prob: float = 0.95) -> float:
    """Chance of ending with P(effect > 0 | data) > prob under the archive prior, by bisection on the
    estimate at which the posterior crosses prob."""
    lo, hi = 0.0, 20 * se + 10 * pr["tau_big"]
    for _ in range(100):
        mid = (lo + hi) / 2
        if mixture_prob_positive(mid, se, pr) > prob:
            hi = mid
        else:
            lo = mid
    return float(1 - norm.cdf((hi - true_diff) / se))
