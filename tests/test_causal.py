import numpy as np
import pandas as pd
import pytest

from abx import causal, subscription


def test_simulator_true_effect_matches_the_randomised_difference():
    df = subscription.simulate(60_000, seed=0, experiment="coach")
    diff = df[df["T"] == 1]["paid"].mean() - df[df["T"] == 0]["paid"].mean()
    assert diff == pytest.approx(df["true_cate"].mean(), abs=0.012)


def test_x_learner_ranks_users_by_their_true_effect():
    df = subscription.simulate(40_000, seed=1, experiment="coach")
    X = subscription.features(df).to_numpy()
    y, t = df["paid"].to_numpy(float), df["T"].to_numpy()
    tau = causal.fit_cate(X, y, t, e=0.5, learner="x", folds=3, seed=0)
    assert np.corrcoef(tau, df["true_cate"])[0, 1] > 0.5


def test_qini_of_the_true_effect_beats_random_targeting():
    df = subscription.simulate(30_000, seed=2, experiment="coach")
    y, t = df["paid"].to_numpy(float), df["T"].to_numpy()
    q_true = causal.qini(y, t, df["true_cate"].to_numpy(), e=0.5)
    q_rand = causal.qini(y, t, np.random.default_rng(0).random(len(y)), e=0.5)
    assert q_true["auuc"] > q_rand["auuc"]
    assert q_true["curve"][-1][1] == pytest.approx(q_rand["curve"][-1][1])   # same end point: treat everyone


def test_gates_are_increasing_with_the_true_effect():
    df = subscription.simulate(60_000, seed=3, experiment="coach")
    g = causal.gates(df["paid"].to_numpy(float), df["T"].to_numpy(), df["true_cate"].to_numpy(), e=0.5, groups=5)
    est = [r["ate"] for r in g]
    assert est[-1] > est[0]
    blp = causal.blp(df["paid"].to_numpy(float), df["T"].to_numpy(), df["true_cate"].to_numpy(), e=0.5)
    assert blp["beta2"] == pytest.approx(1.0, abs=0.35) and blp["p_beta2"] < 0.01


def test_policy_value_ipw_matches_known_answer():
    rng = np.random.default_rng(0)
    n = 200_000
    t = (rng.random(n) < 0.5).astype(int)
    x = rng.random(n)
    tau_true = np.where(x > 0.5, 0.2, 0.0)
    y = (rng.random(n) < 0.1 + t * tau_true).astype(float)
    v = causal.policy_value(y, t, x, e=0.5, budget=0.5)
    assert v["gain_per_user"] == pytest.approx(0.5 * 0.2, abs=0.01)   # treat the top half, all with x > 0.5
