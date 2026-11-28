"""Write tests/js_reference.json: inputs and Python results of the functions the page ports to JS."""
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import norm

from abx import archive, bayes

PR = {"pi": 0.6046, "tau_small": 0.1495, "tau_big": 0.4535}
CASES = [(120, 1000, 150, 1000), (6733, 19880, 7668, 20120), (5, 50, 9, 60), (10_000, 100_000, 10_020, 100_000), (0, 100, 3, 100), (431, 5000, 400, 5000)]
out = {"prior": PR, "ab": [], "mix": [], "assure": [], "n": []}
for ca, na, cb, nb in CASES:
    la, lb = bayes.expected_loss(ca, na, cb, nb)
    rd = bayes.rope_decision(ca, na, cb, nb, 0.005)
    out["ab"].append({"in": [ca, na, cb, nb], "p": bayes.prob_b_beats_a(ca, na, cb, nb), "la": la, "lb": lb, "lo": rd["lo"], "hi": rd["hi"],
                      "decision": rd["decision"], "srm": bayes.srm_bayes_factor(na, nb)})
for x, se in [(0.0, 0.1), (0.2, 0.1), (-0.5, 0.3), (0.05, 0.02), (1.0, 0.5)]:
    out["mix"].append({"in": [x, se], "p": bayes.mixture_prob_positive(x, se, PR), "m": float(archive.posterior_mean([x], [se], PR)[0])})
for d, se in [(0.1, 0.05), (0.05, 0.05), (0.2, 0.08), (0.02, 0.01)]:
    out["assure"].append({"in": [d, se], "flat": bayes.assurance(d, se ** 2, 0.0, math.inf), "mix": bayes.assurance_mixture(d, se, PR)})
for base, mde, vr in [(0.3, 0.015, 0.0), (0.05, 0.005, 0.3), (0.1, 0.01, 0.0)]:
    out["n"].append({"in": [base, mde, vr], "n": bayes.classical_n(base, mde, var_reduction=vr)})
Path(__file__).with_name("js_reference.json").write_text(json.dumps(out, indent=1))
print("ok")
