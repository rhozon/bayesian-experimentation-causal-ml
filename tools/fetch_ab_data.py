"""Download the public data for the experimentation case (no account needed).

    python -I tools/fetch_ab_data.py ~/data/ab-bayes

* Upworthy Research Archive (Matias et al., 2021), OSF jd64p, CC BY 4.0: exploratory,
  confirmatory and holdout packages;
* Hillstrom MineThatData e-mail challenge (2008), 64,000 customers in three random arms;
* Criteo Uplift v2.1 (Diemert et al., 2018), Hugging Face, CC BY-NC-SA 4.0: only aggregates are
  published from it.
"""
import sys
import time
import urllib.request
from pathlib import Path

UA = {"User-Agent": "Mozilla/5.0 (data download)"}
FILES = {
    "upworthy-exploratory.csv": "https://osf.io/download/3vqmp/",
    "upworthy-confirmatory.csv": "https://osf.io/download/vy8mj/",
    "upworthy-holdout.csv": "https://osf.io/download/ynf3k/",
    "hillstrom.csv": "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
    "criteo-uplift-v2.1.csv.gz": "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz",
}


def save(url: str, path: Path) -> None:
    """Stream to disk, resuming with an HTTP Range request when the server cuts the transfer."""
    if path.exists() and path.stat().st_size > 0:
        print("have", path.name)
        return
    part = path.with_suffix(path.suffix + ".part")
    total = None
    for attempt in range(30):
        have = part.stat().st_size if part.exists() else 0
        hdr = dict(UA, **({"Range": f"bytes={have}-"} if have else {}))
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=300) as r:
                if have and r.status != 206:
                    part.unlink()
                    have = 0
                cl = r.headers.get("Content-Length")
                if cl and total is None:
                    total = have + int(cl)
                with open(part, "ab") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
            if total is None or part.stat().st_size >= total:
                break
        except Exception as e:
            print("retry", path.name, attempt, type(e).__name__, flush=True)
            time.sleep(3)
    if total is not None and part.stat().st_size < total:
        raise RuntimeError(f"{path.name}: incomplete download")
    part.rename(path)
    print("got", path.name, f"{path.stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1]).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        save(url, root / name)
