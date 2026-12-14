"""Convert the SWAN-SF benchmark (Angryk et al. 2020) into compact .npz files.

SWAN-SF: Space Weather ANalytics for Solar Flares, Harvard Dataverse
doi:10.7910/DVN/EBCFKM. Five partitions, each a folder of FL/ (flaring) and
NF/ (non-flaring) CSV files. Every CSV is one 12 h multivariate time series
(60 steps, 12 min cadence) of SHARP magnetic parameters for one active region,
and the file name starts with the class of the largest flare in the following
24 h (X, M, C, B, or FQ = flare-quiet), e.g.
    M1.0@265:Primary_ar115_s2010-08-04T06:36:00_e2010-08-04T18:24:00.csv
    FQ_ar2_s2010-05-01T00:00:00_e2010-05-01T11:48:00.csv
On Windows, extract with ':' replaced by '%3A' (it is not a legal file name character).

    python prepare_swansf.py --root data/swan-sf --out data

writes data/swansf_partition{k}.npz with
    X      float16 (N, 60, F)  signed log10(1+|x|) of the SHARP features
    cls    str     (N,)        flare class letter: X M C B Q
    harp   int32   (N,)        HARP number
    start  str     (N,)        start time of the 12 h window
    feats  str     (F,)        feature names
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["TOTUSJH", "TOTBSQ", "TOTPOT", "TOTUSJZ", "ABSNJZH", "SAVNCPP", "USFLUX", "TOTFZ",
            "MEANPOT", "EPSZ", "MEANSHR", "SHRGT45", "MEANGAM", "MEANGBT", "MEANGBZ", "MEANGBH",
            "MEANJZH", "TOTFY", "MEANJZD", "MEANALP", "TOTFX", "EPSY", "EPSX", "R_VALUE"]
T = 60
NAME_RE = re.compile(r"^(?P<cls>[A-Z]+)[^_]*_?.*?ar(?P<harp>\d+)_s(?P<start>[0-9T:\-]+)_e")


def read_one(path: Path) -> np.ndarray | None:
    df = pd.read_csv(path, sep="\t")  # SWAN-SF files are tab-separated
    df.columns = [c.strip() for c in df.columns]
    if any(f not in df.columns for f in FEATURES):
        return None
    x = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    x = x.interpolate(limit_direction="both").fillna(0.0).to_numpy(np.float64)
    if len(x) != T:  # resample to 60 steps
        src = np.linspace(0, 1, len(x))
        dst = np.linspace(0, 1, T)
        x = np.stack([np.interp(dst, src, x[:, j]) for j in range(x.shape[1])], 1)
    return (np.sign(x) * np.log10(1 + np.abs(x))).astype(np.float16)


def convert(part_dir: Path, out: Path):
    files = sorted(part_dir.rglob("*.csv"))
    X, cls, harp, start = [], [], [], []
    for i, f in enumerate(files):
        m = NAME_RE.match(f.name.replace("%3A", ":"))
        if not m:
            continue
        x = read_one(f)
        if x is None:
            continue
        c = m["cls"][0]
        X.append(x); cls.append("Q" if c == "F" else c); harp.append(int(m["harp"])); start.append(m["start"])
        if i % 5000 == 0:
            print(f"  {part_dir.name}: {i}/{len(files)}", flush=True)
    np.savez_compressed(out, X=np.stack(X), cls=np.array(cls), harp=np.array(harp, np.int32),
                        start=np.array(start), feats=np.array(FEATURES))
    u, n = np.unique(cls, return_counts=True)
    print(f"{out}: {len(X)} samples, classes {dict(zip(u, n))}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="folder containing the extracted partition folders")
    p.add_argument("--out", default="data")
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    parts = sorted({d for d in Path(a.root).rglob("*") if d.is_dir() and re.search(r"partition\s*_?(\d)", d.name, re.I)
                    and any(d.rglob("*.csv"))}, key=lambda d: d.name)
    # keep the outermost folder per partition number
    seen = {}
    for d in sorted(parts, key=lambda d: len(d.parts)):
        k = re.search(r"(\d)", d.name).group(1)
        seen.setdefault(k, d)
    for k, d in sorted(seen.items()):
        convert(d, out / f"swansf_partition{k}.npz")


if __name__ == "__main__":
    main()
