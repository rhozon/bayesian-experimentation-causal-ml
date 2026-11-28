"""A one-page reading of an experiment for a product manager, written from the numbers by rules.

Every number in the text comes from the result dictionary, and `check` verifies it: a number in the
text that is not in the result fails the check.
"""
from __future__ import annotations

import re


def _pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def summary(r: dict) -> str:
    """r: name, metric, na, ca, nb, cb, p_b_better, loss_a, loss_b, lo, hi, rope, decision, srm_bf, looks, metrics."""
    ra, rb = r["ca"] / r["na"], r["cb"] / r["nb"]
    lines = [f"Experiment: {r['name']}. Primary metric: {r['metric']}."]
    lines.append(f"Control converted {_pct(ra, 2)} of {r['na']:,} users; the variant {_pct(rb, 2)} of {r['nb']:,}.")
    lines.append(f"The chance that the variant is better is {_pct(r['p_b_better'])}. The difference is between "
                 f"{100 * r['lo']:.2f} and {100 * r['hi']:.2f} percentage points (95% interval).")
    lines.append(f"Choosing the variant risks losing {100 * r['loss_b']:.3f} points of conversion in expectation; keeping control risks {100 * r['loss_a']:.3f}.")
    verdict = {"B better": "Ship the variant: the whole interval is above the smallest difference that matters "
                           f"({100 * r['rope']:.1f} points).",
               "A better": "Keep control: the whole interval is below the smallest difference that matters "
                           f"({100 * r['rope']:.1f} points).",
               "equivalent": f"The two are equivalent in practice: the whole interval is within {100 * r['rope']:.1f} points of zero. Choose on cost or simplicity.",
               "undecided": f"Not decided yet: the interval still crosses the smallest difference that matters ({100 * r['rope']:.1f} points). Keep the test running as planned."}
    lines.append(verdict[r["decision"]])
    if r["srm_bf"] > 10:
        lines.append(f"Warning: the split between arms is off (Bayes factor {r['srm_bf']:.0f} against a 50/50 split). Check the assignment before trusting the result.")
    if r.get("looks", 1) > 1:
        lines.append(f"The result was looked at {r['looks']} times; the reading above uses the expected-loss rule, which is the planned stopping rule.")
    if r.get("metrics", 1) > 3:
        lines.append(f"{r['metrics']} metrics were compared: a single metric moving alone is weak evidence.")
    return "\n".join(lines)


NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def check(text: str, r: dict) -> list[str]:
    """Numbers in the text that cannot be produced from the result (empty list = passes)."""
    allowed = set()
    vals = [v for v in r.values() if isinstance(v, (int, float))] + [r["ca"] / r["na"], r["cb"] / r["nb"], 0.95, 50]
    for v in vals:
        for d in range(0, 4):
            allowed.add(f"{v:,.{d}f}")
            allowed.add(f"{100 * v:.{d}f}")
            allowed.add(f"{v:.{d}f}")
    allowed |= {str(v) for v in vals if isinstance(v, int)}
    return [m for m in NUM.findall(text) if m.rstrip(".") not in allowed]
