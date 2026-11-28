import numpy as np
import pytest

from abx import bayes, sequential


def test_prob_b_beats_a_matches_monte_carlo():
    p = bayes.prob_b_beats_a(120, 1000, 150, 1000)
    rng = np.random.default_rng(0)
    a = rng.beta(1 + 120, 1 + 880, 400_000)
    b = rng.beta(1 + 150, 1 + 850, 400_000)
    assert p == pytest.approx((b > a).mean(), abs=0.003)


def test_prob_b_beats_a_is_one_half_for_identical_data():
    assert bayes.prob_b_beats_a(50, 500, 50, 500) == pytest.approx(0.5, abs=1e-6)


def test_expected_loss_matches_monte_carlo():
    la, lb = bayes.expected_loss(120, 1000, 150, 1000)
    rng = np.random.default_rng(1)
    a = rng.beta(121, 881, 400_000)
    b = rng.beta(151, 851, 400_000)
    assert la == pytest.approx(np.maximum(b - a, 0).mean(), abs=2e-4)   # loss of choosing A
    assert lb == pytest.approx(np.maximum(a - b, 0).mean(), abs=2e-4)


def test_rope_decision():
    # a huge test with no difference: practically equivalent
    assert bayes.rope_decision(10_000, 100_000, 10_020, 100_000, rope=0.005)["decision"] == "equivalent"
    # a clear win
    assert bayes.rope_decision(1000, 10_000, 1300, 10_000, rope=0.005)["decision"] == "B better"
    # too little data
    assert bayes.rope_decision(10, 100, 12, 100, rope=0.005)["decision"] == "undecided"


def test_srm_bayes_factor_flags_a_broken_split():
    assert bayes.srm_bayes_factor(50_000, 50_100) < 1        # fine: evidence for 50/50
    assert bayes.srm_bayes_factor(50_000, 51_500) > 100      # broken split


def test_assurance_with_flat_prior_equals_classical_power():
    # flat prior: P(d > 0 | data) > 0.95 is the one-sided z-test at 5%
    a = bayes.assurance(true_diff=0.01, var=(0.004) ** 2, prior_mean=0.0, prior_var=np.inf, prob=0.95)
    from scipy.stats import norm
    assert a == pytest.approx(norm.cdf(0.01 / 0.004 - norm.ppf(0.95)), abs=1e-9)


def test_normal_posterior_shrinks_toward_prior():
    m, v = bayes.normal_posterior(0.05, 0.02 ** 2, prior_mean=0.0, prior_var=0.02 ** 2)
    assert m == pytest.approx(0.025) and v == pytest.approx(0.02 ** 2 / 2)


def test_msprt_controls_false_positives_under_peeking():
    fp = sequential.simulate_peeking(effect=0.0, looks=20, n_per_look=500, base=0.1, sims=400, seed=0)
    assert fp["fixed_peek"] > 0.15         # stopping at the first p < 0.05 inflates errors
    assert fp["msprt"] <= 0.07             # always-valid test stays near 5%


def test_bayesian_bootstrap_mean_difference_is_centered():
    rng = np.random.default_rng(2)
    a = rng.lognormal(0, 1, 2000) * (rng.random(2000) < 0.1)
    b = rng.lognormal(0, 1, 2000) * (rng.random(2000) < 0.1)
    draws = bayes.bayesian_bootstrap_diff(a, b, draws=2000, seed=0)
    assert abs(draws.mean() - (b.mean() - a.mean())) < 0.02


def test_archive_prior_needs_more_evidence_than_a_flat_prior():
    pr = {"pi": 0.6, "tau_small": 0.15, "tau_big": 0.45}
    se = 0.05
    flat = bayes.assurance(0.1, se ** 2, 0.0, np.inf)
    mix = bayes.assurance_mixture(0.1, se, pr)
    assert 0 < mix < flat
    assert bayes.mixture_prob_positive(0.0, se, pr) == pytest.approx(0.5)
