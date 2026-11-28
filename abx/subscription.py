"""A subscription product with a known truth.

No open, randomised data set of a consumer health subscription exists without an account, so the
subscription side is simulated, with every parameter stated, so that the right answer is known
and each method can be checked against it.

Users arrive with an age, a goal, an acquisition channel, a device and a number of sessions in the
first week. A 14-day trial converts to a paid monthly plan with a logistic probability. Paying users
cancel each month with their own probability, drawn from a Beta distribution (so a cohort's survival
follows the shifted beta-geometric model of Fader and Hardie, 2007). Two experiments run on new
users:

* ``coach``: onboarding with a human coach. It helps users with low first-week engagement to
  convert and to stay; it does almost nothing for users who already engage.
* ``discount``: half price in the first month. It lifts conversion for everyone, but the extra
  converts are price-driven and cancel fast, so the gain in paying users fades by month six.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRICE = 30.0
HORIZON = 12
CHANNELS = ["organic", "search", "paid_social", "referral"]
GOALS = ["weight", "fitness", "sleep"]
DEVICES = ["ios", "android", "web"]


def _sig(x):
    return 1 / (1 + np.exp(-x))


def simulate(n: int = 40_000, seed: int = 0, experiment: str = "coach", treat_share: float = 0.5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 71, n)
    goal = rng.choice(GOALS, n, p=[0.55, 0.30, 0.15])
    channel = rng.choice(CHANNELS, n, p=[0.30, 0.25, 0.35, 0.10])
    device = rng.choice(DEVICES, n, p=[0.5, 0.35, 0.15])
    ch_eff = pd.Series({"organic": 0.3, "search": 0.1, "paid_social": -0.4, "referral": 0.6})[channel].to_numpy()
    lam = np.exp(0.9 + 0.35 * (channel == "referral") - 0.3 * (channel == "paid_social") + 0.004 * (age - 40) + rng.normal(0, 0.5, n))
    s1 = rng.poisson(lam)                                     # sessions in week 1
    low = np.clip((4 - s1) / 4, 0, 1)                         # 1 for no sessions, 0 from 4 sessions on
    T = (rng.random(n) < treat_share).astype(int)

    base = -1.3 + 0.18 * np.minimum(s1, 10) + ch_eff + 0.2 * (goal == "weight") - 0.15 * (device == "web")
    if experiment == "coach":
        tau_logit = 0.4 * low + 0.02
        churn_shift = -0.5 * low                              # coached low-engagement users stay longer
        price_driven = np.zeros(n, bool)
    elif experiment == "discount":
        tau_logit = np.full(n, 0.3)
        churn_shift = np.zeros(n)
        price_driven = np.zeros(n, bool)
    else:
        raise ValueError(experiment)
    p0, p1 = _sig(base), _sig(base + tau_logit)
    u = rng.random(n)
    conv0, conv1 = u < p0, u < p1                             # potential outcomes share the draw
    conv = np.where(T == 1, conv1, conv0)
    if experiment == "discount":
        price_driven = (T == 1) & conv1 & ~conv0              # would not have converted at full price

    # monthly cancellation probability: Beta heterogeneity (sBG), shifted by engagement and treatment
    a, b = 1.2, 4.0
    theta = rng.beta(a, b, n)
    lo = np.log(theta / (1 - theta)) - 0.12 * (np.minimum(s1, 10) - 3) + np.where(T == 1, churn_shift, 0)
    theta = _sig(lo)
    theta = np.where(price_driven, np.maximum(theta, 0.6), theta)
    months = np.where(conv, np.minimum(rng.geometric(theta), HORIZON + 1), 0)   # paid months observed (13 = still active)
    s2 = rng.poisson(lam * (0.6 + 0.8 * (1 - theta)) * (1 + 0.3 * conv))         # sessions in week 2, an early signal
    df = pd.DataFrame({"user": np.arange(n), "age": age, "goal": goal, "channel": channel, "device": device, "s1": s1, "s2": s2,
                       "T": T, "paid": conv.astype(int), "months": months, "theta": theta, "p0": p0, "p1": p1})
    df["active_m6"] = (df["months"] > 6).astype(int)
    df["revenue12"] = PRICE * np.minimum(df["months"], HORIZON) * np.where((df["T"] == 1) & (experiment == "discount"), 1, 1)
    if experiment == "discount":
        df.loc[(df["T"] == 1) & (df["paid"] == 1), "revenue12"] -= PRICE / 2
    df["true_cate"] = p1 - p0
    df["signup_month"] = rng.integers(0, 12, n)
    return df


def features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.get_dummies(df[["age", "goal", "channel", "device", "s1"]], columns=["goal", "channel", "device"], dtype=float)
    return X
