"""Collect results/*.json into the page's data file: python tools/export_site.py site"""
import json
import sys
from pathlib import Path

R = Path("results")
out = Path(sys.argv[1] if len(sys.argv) > 1 else "site")
out.mkdir(exist_ok=True)
d = {k: json.loads((R / f"{k}.json").read_text()) for k in ("bayes", "archive", "causal", "retention")}
for k in d["causal"].values():
    k.pop("grf_log", None)
for arm in ("coach", "discount"):
    for a in d["retention"][arm]["arms"].values():
        a["ltv"].pop("curve", None)
(out / "data.json").write_text(json.dumps(d, separators=(",", ":"), default=float).replace("NaN", "null"))
print({k: len(json.dumps(v)) for k, v in d.items()})
