import numpy as np
import pandas as pd
import pytest

from abx import archive


def _sim(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    big = rng.random(n) < 0.2
    d = np.where(big, rng.normal(0, 0.30, n), rng.normal(0, 0.05, n))
    se = rng.uniform(0.05, 0.25, n)
    return d, d + rng.normal(0, se), se


def test_mixture_fit_recovers_the_prior():
    _, est, se = _sim()
    pr = archive.fit_prior(est, se)
    assert pr["pi"] == pytest.approx(0.8, abs=0.08)
    assert pr["tau_small"] == pytest.approx(0.05, abs=0.03)
    assert pr["tau_big"] == pytest.approx(0.30, abs=0.05)


def test_posterior_mean_shrinks_and_beats_raw_estimate():
    true, est, se = _sim(seed=1)
    pr = archive.fit_prior(est, se)
    post = archive.posterior_mean(est, se, pr)
    assert np.all(np.abs(post) <= np.abs(est) + 1e-12)
    assert np.mean((post - true) ** 2) < 0.6 * np.mean((est - true) ** 2)


def test_type_s_and_m_errors():
    pr = {"pi": 0.8, "tau_small": 0.05, "tau_big": 0.30}
    precise = archive.type_sm(pr, se=0.01, sims=200_000, seed=0)
    noisy = archive.type_sm(pr, se=0.2, sims=200_000, seed=0)
    assert precise["type_s"] < 0.01 and precise["type_m"] < 1.2
    assert noisy["type_m"] > 1.5 and noisy["type_s"] > precise["type_s"]


def test_pairs_take_two_arms_per_test_with_log_odds():
    df = pd.DataFrame({"test": ["a", "a", "a", "b", "b", "c"], "impressions": [1000, 1000, 1000, 2000, 2000, 500],
                       "clicks": [10, 20, 15, 40, 40, 5]})
    p = archive.pairs(df, seed=0)
    assert len(p) == 2                               # test c has one arm
    assert set(p.columns) >= {"test", "est", "se", "n"}
    row = p[p.test == "b"].iloc[0]
    assert row.est == pytest.approx(0.0) and row.se > 0
