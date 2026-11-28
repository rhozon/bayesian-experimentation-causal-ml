# Bayesian experimentation and causal ML for a subscription product

How a product data science team reads, plans and learns from experiments:

1. **Bayesian A/B reading.** Beta-Binomial posteriors with P(B > A) and the expected loss of each
   choice in closed form, a region of practical equivalence, a Bayes factor for sample-ratio
   mismatch, and the Bayesian bootstrap for revenue.
2. **What peeking does.** Simulated tests looked at 1 to 20 times: the fixed test stopped at the
   first p < 0.05, the same rule in Bayesian clothes, the always-valid mSPRT, and an expected-loss
   stopping rule.
3. **Priors learned from 32,000 real tests.** The Upworthy Research Archive: a two-normal prior on
   the true effect fitted on the exploratory part and checked on the holdout part; shrinkage, the
   winner's curse, type S and type M errors by test size, and how many "winners" survive
   Benjamini-Hochberg and the Bayesian prior. The prior also sets the planner's assurance, the
   Bayesian counterpart of power.
4. **Who to treat.** S, T, X, DR and R meta-learners (cross-fitted gradient boosting) and grf's
   causal forest on randomised data: a subscription simulator with a known effect, the Hillstrom
   e-mail experiment and a 1 million-row sample of Criteo Uplift. Qini curves, the best linear
   predictor and group effects by quintile, and the value of treating the top 10%, 25% or 50%.
5. **Retention and lifetime value.** Survival by arm, the shifted beta-geometric model with a
   bootstrap interval for the 36-month LTV, the surrogate index read at two weeks against the
   six-month truth, and monthly growth accounting in DuckDB SQL.
6. **A reading for a product manager.** A one-page summary written by rules from the numbers, with
   a check that every number in the text comes from the result.

The subscription data is simulated so that the right answer is known; the real experiments come
from the Upworthy archive, Hillstrom and Criteo.

## Run

With Python 3.11 or later (and R with grf for the causal forest):

```bash
pip install -e ".[dev]"
pytest -v
node tests/check_js.js                                # the page's Bayesian functions = Python
python -I tools/fetch_ab_data.py ~/data/ab-bayes      # public data, no account
python -m abx.cli all                                 # writes results/*.json
python tools/export_site.py site
```

`AB_DIR` points to another data folder. The causal part takes about half an hour on a laptop.

## Data

* Upworthy Research Archive (Matias, Munger, Le Quere and Ebersole, 2021), OSF, CC BY 4.0.
* Kevin Hillstrom's MineThatData e-mail analytics challenge (2008).
* Criteo Uplift Prediction Dataset v2.1 (Diemert et al., 2018), CC BY-NC-SA 4.0: only aggregates
  are published here.

## Layout

```
abx/bayes.py          Beta-Binomial, expected loss, ROPE, SRM, assurance, Bayesian bootstrap
abx/sequential.py     peeking simulation, mSPRT
abx/archive.py        Upworthy pairs, empirical Bayes prior, shrinkage, type S and M
abx/causal.py         meta-learners, Qini, BLP, GATES, policy value
abx/subscription.py   the simulator
abx/retention.py      survival, sBG, LTV, surrogate index, growth accounting
abx/reader.py         the summary for a product manager and its number check
sql/                  growth accounting in DuckDB SQL
R/causal_forest.R     grf
site/                 the page's app (plain JavaScript + Chart.js)
```

MIT licence.
