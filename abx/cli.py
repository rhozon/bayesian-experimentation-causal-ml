"""Run every part and write results/*.json.

    python -m abx.cli bayes | archive | causal | retention | all
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import archive, bayes, causal, reader, retention, sequential, subscription

DATA = Path(os.environ.get("AB_DIR", Path.home() / "data" / "ab-bayes"))
OUT = Path("results")
ROOT = Path(__file__).resolve().parent.parent


def _dump(name, obj):
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float))


def run_archive() -> dict:
    ex = archive.pairs(archive.load(DATA / "upworthy-exploratory.csv"), seed=0)
    ho = archive.pairs(archive.load(DATA / "upworthy-holdout.csv"), seed=0)
    pr = archive.fit_prior(ex.est.to_numpy(), ex.se.to_numpy())
    pr_ho = archive.fit_prior(ho.est.to_numpy(), ho.se.to_numpy())
    z = norm.ppf(0.975)
    res = {"tests_exploratory": int(len(ex)), "tests_holdout": int(len(ho)), "prior": pr, "prior_holdout": pr_ho,
           "median_ctr": float(ex.ctr.median()), "median_n": float(ex.n.median()),
           "check": {"observed_significant": float((np.abs(ho.est / ho.se) > z).mean()),
                     "predicted_significant": archive.predictive_significance(pr, ho.se.to_numpy())}}
    # winners: significant pairs in the holdout, raw against shrunk with the exploratory prior
    post = archive.posterior_mean(ho.est, ho.se, pr)
    sig = np.abs(ho.est / ho.se) > z
    res["winners"] = {"n": int(sig.sum()), "raw_abs": float(np.abs(ho.est[sig]).mean()), "shrunk_abs": float(np.abs(post[sig]).mean())}
    # many tests: what survives
    p = 2 * norm.sf(np.abs(ho.est / ho.se))
    pos = np.array([bayes.mixture_prob_positive(x, s, pr) for x, s in zip(ho.est, ho.se)])
    res["many"] = {"tests": int(len(ho)), "p05": int((p < 0.05).sum()), "bh": int(archive.bh(p, 0.05).sum()),
                   "bayes_975": int(((pos > 0.975) | (pos < 0.025)).sum())}
    # type S and M by test size (standard error of the log-odds difference)
    bands = []
    for q0, q1 in ((0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)):
        lo, hi = ex.se.quantile(q0), ex.se.quantile(q1)
        m = (ex.se >= lo) & (ex.se <= hi)
        se = float(ex.se[m].median())
        bands.append({"se": se, "n_median": float(ex.n[m].median()), **archive.type_sm(pr, se, sims=400_000, seed=1)})
    res["type_sm"] = bands
    rng = np.random.default_rng(0)
    k = rng.choice(len(ho), 1500, replace=False)
    res["scatter"] = {"est": np.round(ho.est.to_numpy()[k], 4).tolist(), "post": np.round(post[k], 4).tolist(),
                      "se": np.round(ho.se.to_numpy()[k], 4).tolist()}
    _dump("archive", res)
    return res


def run_bayes() -> dict:
    pr = json.loads((OUT / "archive.json").read_text())["prior"] if (OUT / "archive.json").exists() else run_archive()["prior"]
    df = subscription.simulate(40_000, seed=5, experiment="coach")
    a, b = df[df["T"] == 0], df[df["T"] == 1]
    ca, na, cb, nb = int(a.paid.sum()), len(a), int(b.paid.sum()), len(b)
    rd = bayes.rope_decision(ca, na, cb, nb, rope=0.005)
    la, lb = bayes.expected_loss(ca, na, cb, nb)
    r = {"name": "Coach onboarding", "metric": "trial to paid", "na": na, "ca": ca, "nb": nb, "cb": cb,
         "p_b_better": bayes.prob_b_beats_a(ca, na, cb, nb), "loss_a": la, "loss_b": lb, "lo": rd["lo"], "hi": rd["hi"],
         "rope": 0.005, "decision": rd["decision"], "srm_bf": bayes.srm_bayes_factor(na, nb), "looks": 1, "metrics": 1}
    text = reader.summary(r)
    assert reader.check(text, r) == []
    rev = bayes.bayesian_bootstrap_diff(a.revenue12.to_numpy(), b.revenue12.to_numpy(), draws=4000, seed=0)
    res = {"example": r, "reader": text, "true_effect": float(df.true_cate.mean()),
           "revenue": {"mean": float(rev.mean()), "lo": float(np.quantile(rev, 0.025)), "hi": float(np.quantile(rev, 0.975)),
                       "p_positive": float((rev > 0).mean())}}
    peek = []
    for eff in (0.0, 0.005, 0.01):
        for looks in (1, 5, 10, 20):
            r2 = sequential.simulate_peeking(eff, looks=looks, n_per_look=10_000 // looks, base=0.1, sims=4000, seed=1)
            peek.append({"effect": eff, "looks": looks, **r2})
    res["peeking"] = peek
    res["prior"] = pr
    _dump("bayes", res)
    return res


def _grf(X: np.ndarray, y, t, e, seed=0) -> tuple[np.ndarray, str]:
    with tempfile.TemporaryDirectory() as d:
        inp, out = Path(d) / "in.csv", Path(d) / "out.csv"
        pd.DataFrame(np.c_[y, t, X], columns=["y", "t"] + [f"x{i}" for i in range(X.shape[1])]).to_csv(inp, index=False)
        log = subprocess.run(["Rscript", str(ROOT / "R" / "causal_forest.R"), str(inp), str(out), str(e), str(seed)],
                             capture_output=True, text=True, check=True).stdout
        return pd.read_csv(out)["tau"].to_numpy(), log


def _evaluate(name, X, y, t, e, learners, truth=None, grf=True, budgets=(0.1, 0.25, 0.5)) -> dict:
    out = {"name": name, "n": int(len(y)), "ate": float(y[t == 1].mean() - y[t == 0].mean()), "learners": {}}
    taus = {}
    for L in learners:
        t0 = time.time()
        taus[L] = causal.fit_cate(X, y, t, e, L, folds=3, seed=0)
        print(name, L, f"{time.time() - t0:.0f}s", flush=True)
    if grf:
        taus["grf"], log = _grf(X, y, t, e)
        out["grf_log"] = log
    for L, tau in taus.items():
        q = causal.qini(y, t, tau, e)
        b = causal.blp(y, t, tau, e)
        r = {"auuc": q["auuc"], "curve": [[round(a, 3), round(v, 6)] for a, v in q["curve"]], "blp": b,
             "policy": [causal.policy_value(y, t, tau, e, bu) for bu in budgets]}
        if truth is not None:
            r["pehe"] = float(np.sqrt(np.mean((tau - truth) ** 2)))
        out["learners"][L] = r
    best = max(out["learners"], key=lambda k: out["learners"][k]["auuc"])
    out["best"] = best
    out["gates"] = causal.gates(y, t, taus[best], e, 5)
    if truth is not None:
        out["pehe_flat"] = float(np.sqrt(np.mean((truth.mean() - truth) ** 2)))
    return out


def run_causal() -> dict:
    res = {}
    # simulator: the truth is known
    df = subscription.simulate(120_000, seed=7, experiment="coach")
    X = subscription.features(df).to_numpy(float)
    res["simulator"] = _evaluate("simulator", X, df.paid.to_numpy(float), df["T"].to_numpy(), 0.5, ["s", "t", "x", "dr", "r"], truth=df.true_cate.to_numpy())
    # Hillstrom: e-mail (either version) against no e-mail, outcome: visit within two weeks
    h = pd.read_csv(DATA / "hillstrom.csv")
    t = (h.segment != "No E-Mail").astype(int).to_numpy()
    Xh = pd.get_dummies(h[["recency", "history", "mens", "womens", "zip_code", "newbie", "channel"]], columns=["zip_code", "channel"], dtype=float).to_numpy()
    res["hillstrom"] = _evaluate("hillstrom", Xh, h.visit.to_numpy(float), t, float(t.mean()), ["s", "t", "x", "dr", "r"])
    res["hillstrom"]["spend"] = {"treated_mean": float(h.spend[t == 1].mean()), "control_mean": float(h.spend[t == 0].mean())}
    # Criteo: a 1 million-row random sample, outcome: visit (only aggregates are published)
    cr = pd.read_csv(DATA / "criteo-uplift-v2.1.csv.gz").sample(1_000_000, random_state=0)
    tc = cr.treatment.to_numpy()
    feats = [f"f{i}" for i in range(12)]
    res["criteo"] = _evaluate("criteo", cr[feats].to_numpy(float), cr.visit.to_numpy(float), tc, float(tc.mean()), ["t", "x", "dr", "r"], grf=False,
                              budgets=(0.1, 0.25, 0.5))
    res["criteo"]["base_rate"] = float(cr.visit[tc == 0].mean())
    _dump("causal", res)
    return res


def run_retention() -> dict:
    res = {}
    hist = subscription.simulate(60_000, seed=10, experiment="coach", treat_share=0.0)
    model = retention.fit_surrogate(hist)
    for exp, seed in (("coach", 11), ("discount", 12)):
        df = subscription.simulate(60_000, seed=seed, experiment=exp)
        arms = {}
        for k, g in df.groupby("T"):
            payers = g[g.paid == 1]
            arms["treatment" if k == 1 else "control"] = {"users": int(len(g)), "paid": float(g.paid.mean()),
                                                         "survival": retention.survival(payers.months.to_numpy(), 12),
                                                         "ltv": retention.ltv_interval(payers.months.to_numpy(), subscription.PRICE, draws=100, seed=0),
                                                         "revenue_per_user_12m": float(g.revenue12.mean())}
        res[exp] = {"arms": arms, "surrogate": retention.surrogate_effect(model, df)}
    g = retention.growth_accounting(subscription.simulate(20_000, seed=13, experiment="coach", treat_share=0.0))
    res["growth"] = g.to_dict(orient="list")
    _dump("retention", res)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["archive", "bayes", "causal", "retention", "all"])
    a = ap.parse_args()
    for p in (["archive", "bayes", "retention", "causal"] if a.part == "all" else [a.part]):
        t = time.time()
        globals()[f"run_{p}"]()
        print(p, f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
