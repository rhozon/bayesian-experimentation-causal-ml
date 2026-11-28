import numpy as np
import pandas as pd
import pytest

from abx import bayes, reader, retention, subscription


def test_sbg_fit_matches_fader_and_hardie_2007():
    # the paper's two segments, years 0 to 7, and its published estimates
    a, b = retention.fit_sbg([1000, 631, 468, 382, 326, 289, 262, 241])
    assert a == pytest.approx(0.704, abs=0.005) and b == pytest.approx(1.182, abs=0.01)
    a, b = retention.fit_sbg([1000, 869, 743, 653, 593, 551, 517, 491])
    assert a == pytest.approx(0.668, abs=0.005) and b == pytest.approx(3.806, abs=0.03)


def test_sbg_recovers_simulated_parameters():
    rng = np.random.default_rng(0)
    th = rng.beta(1.2, 4.0, 200_000)
    m = np.minimum(rng.geometric(th), 13)
    a, b = retention.fit_sbg(np.array(retention.survival(m, 12)) * len(m))
    assert a == pytest.approx(1.2, rel=0.08) and b == pytest.approx(4.0, rel=0.08)


def test_growth_accounting_identity():
    df = subscription.simulate(5000, seed=0)
    g = retention.growth_accounting(df)
    prev = g["active"].shift(1).fillna(0)
    assert (g["active"] == prev + g["new"] - g["churned"]).iloc[1:].all()


def test_surrogate_catches_the_coach_effect_and_misses_the_fade():
    hist = subscription.simulate(60_000, seed=10, experiment="coach", treat_share=0.0)
    model = retention.fit_surrogate(hist)
    coach = retention.surrogate_effect(model, subscription.simulate(60_000, seed=11, experiment="coach"))
    disc = retention.surrogate_effect(model, subscription.simulate(60_000, seed=12, experiment="discount"))
    assert coach["index_effect"] > 0 and coach["true_effect"] > 0
    assert disc["short_effect"] > 0.03                   # the discount lifts conversion
    assert disc["index_effect"] > disc["true_effect"] + 0.01   # the index overstates the long run


def test_reader_text_uses_only_numbers_from_the_result():
    ca, na, cb, nb = 1200, 10_000, 1400, 10_000
    rd = bayes.rope_decision(ca, na, cb, nb, rope=0.005)
    la, lb = bayes.expected_loss(ca, na, cb, nb)
    r = {"name": "Coach onboarding", "metric": "trial to paid", "na": na, "ca": ca, "nb": nb, "cb": cb,
         "p_b_better": bayes.prob_b_beats_a(ca, na, cb, nb), "loss_a": la, "loss_b": lb, "lo": rd["lo"], "hi": rd["hi"],
         "rope": 0.005, "decision": rd["decision"], "srm_bf": bayes.srm_bayes_factor(na, nb), "looks": 1, "metrics": 1}
    text = reader.summary(r)
    assert "Ship the variant" in text
    assert reader.check(text, r) == []
    assert reader.check(text.replace("12.00%", "13.00%"), r) == ["13.00"]
