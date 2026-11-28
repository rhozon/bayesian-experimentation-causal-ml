"""Retention, lifetime value and the long-term effect of an experiment.

* Survival of paying users by month, per arm (the share still paying after m months).
* The shifted beta-geometric model (Fader and Hardie, 2007): each user cancels each month with
  their own probability, Beta-distributed across users, so the cohort's churn rate falls over time
  as the most likely to leave are the first to go. Fitted by maximum likelihood, with a parametric
  bootstrap for the interval of the lifetime value.
* The surrogate index (Athey, Chetty, Imbens and Kang, 2019): a model learned on past users
  predicts six-month retention from the first two weeks; an experiment is then read on the index
  long before six months have passed. It is checked here against the six-month truth, including a
  case where it fails.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln

SQL = Path(__file__).resolve().parent.parent / "sql"


def survival(months: np.ndarray, horizon: int = 12) -> list[float]:
    """Share of paying users still paying after m months, m = 0..horizon (no censoring before the horizon)."""
    months = np.asarray(months)
    return [float((months > m).mean()) for m in range(horizon + 1)]


def sbg_survival(alpha: float, beta: float, t: np.ndarray) -> np.ndarray:
    return np.exp(betaln(alpha, beta + t) - betaln(alpha, beta))


def fit_sbg(survivors: list[float]) -> tuple[float, float]:
    """Maximum likelihood from a cohort's survivor counts S(0), S(1), ..., S(k)."""
    s = np.asarray(survivors, float)
    lost = -np.diff(s)
    k = len(s) - 1
    t = np.arange(1, k + 1)

    def nll(th):
        a, b = np.exp(th)
        p = np.exp(betaln(a + 1, b + t - 1) - betaln(a, b))
        alive = sbg_survival(a, b, np.array([k]))[0]
        return -(lost @ np.log(np.maximum(p, 1e-300)) + s[-1] * np.log(max(alive, 1e-300)))

    r = minimize(nll, [0.0, 1.0], method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-10, "maxiter": 5000})
    a, b = np.exp(r.x)
    return float(a), float(b)


def ltv(alpha: float, beta: float, price: float, months: int = 36) -> float:
    """Expected revenue over `months` billing periods (the first is always paid)."""
    return float(price * sbg_survival(alpha, beta, np.arange(months)).sum())


def ltv_interval(months_paid: np.ndarray, price: float, horizon: int = 12, draws: int = 200, seed: int = 0) -> dict:
    """sBG fitted to the observed survival, with a parametric bootstrap for the 95% interval."""
    n = len(months_paid)
    s = np.array(survival(months_paid, horizon)) * n
    a, b = fit_sbg(s)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(draws):
        th = rng.beta(a, b, n)
        m = np.minimum(rng.geometric(th), horizon + 1)
        aa, bb = fit_sbg(np.array(survival(m, horizon)) * n)
        vals.append(ltv(aa, bb, price))
    return {"alpha": a, "beta": b, "ltv36": ltv(a, b, price), "lo": float(np.quantile(vals, 0.025)), "hi": float(np.quantile(vals, 0.975)),
            "curve": [float(x) for x in sbg_survival(a, b, np.arange(37))]}


SURR = ["s1", "s2", "paid", "age"]


def fit_surrogate(history: pd.DataFrame, seed: int = 0) -> lgb.LGBMClassifier:
    """Six-month retention from what is known after two weeks, learned on past (untreated) users."""
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=200, random_state=seed, verbose=-1)
    return m.fit(history[SURR], history["active_m6"])


def surrogate_effect(model, exp: pd.DataFrame) -> dict:
    idx = model.predict_proba(exp[SURR])[:, 1]
    t = exp["T"].to_numpy() == 1
    y = exp["active_m6"].to_numpy()
    return {"index_effect": float(idx[t].mean() - idx[~t].mean()), "true_effect": float(y[t].mean() - y[~t].mean()),
            "short_effect": float(exp["paid"][t].mean() - exp["paid"][~t].mean())}


def growth_accounting(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly paying users split into new, retained and churned, in DuckDB SQL (sql/growth_accounting.sql)."""
    con = duckdb.connect()
    con.register("users", df[["user", "signup_month", "months"]])
    out = con.execute((SQL / "growth_accounting.sql").read_text()).df()
    con.close()
    return out
