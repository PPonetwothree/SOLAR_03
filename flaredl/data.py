"""Datasets: windows of SHARP-like time series with a "flare >= M1 in the next 24 h" label.

Two sources share one format, X of shape (N, T=60, F) in signed-log units,
y in {0, 1}, and a meta dict:

* ``synthetic``: active regions simulated by ``physics.py``. Train, validation
  and test use different random seeds, so they contain *different active
  regions*. (Splitting windows of the same AR at random between train and test
  leaks information and inflates scores; it is the most common mistake in the
  flare-forecasting literature.)
* ``swansf``: the SWAN-SF benchmark (Angryk et al. 2020), prepared with
  ``scripts/prepare_swansf.py``. Its five partitions cover disjoint time
  ranges (2010-2018), so splitting by partition is also leak-free.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .physics import CADENCE_H, M_CLASS, SYNTH_FEATURES, ARConfig, observe, signed_log, simulate_ar

WINDOW = 60                       # 60 x 12 min = 12 h of history
HORIZON_H = 24.0                  # forecast window
SWANSF_DEFAULT_FEATURES = ["TOTUSJH", "TOTBSQ", "TOTPOT", "TOTUSJZ", "ABSNJZH", "SAVNCPP", "USFLUX", "TOTFZ",
                           "MEANPOT", "EPSZ", "MEANSHR", "SHRGT45", "MEANGAM", "MEANGBT", "MEANGBZ", "MEANGBH",
                           "MEANJZH", "TOTFY", "MEANJZD", "MEANALP", "TOTFX", "EPSY", "EPSX", "R_VALUE"]


def ar_windows(t, x_obs, flares, stride_h=6.0, threshold=M_CLASS, window=WINDOW, horizon_h=HORIZON_H):
    """Cut one AR's observation sequence into (history window, label) pairs."""
    ft = np.array([f[0] for f in flares]) if flares else np.zeros(0)
    ff = np.array([f[2] for f in flares]) if flares else np.zeros(0)
    stride = max(1, int(round(stride_h / CADENCE_H)))
    xs, ys, tend, peak = [], [], [], []
    for i in range(window - 1, len(t), stride):
        te = t[i]
        if te + horizon_h > t[-1]:
            break
        sel = (ft > te) & (ft <= te + horizon_h)
        pk = ff[sel].max() if sel.any() else 0.0
        xs.append(x_obs[i - window + 1:i + 1]); ys.append(pk >= threshold); tend.append(te); peak.append(pk)
    return xs, ys, tend, peak


def build_synthetic(n_ars: int, seed: int, cfg: ARConfig = ARConfig(), stride_h: float = 6.0,
                    threshold: float = M_CLASS):
    rng = np.random.default_rng(seed)
    X, y, ar, tend, peak = [], [], [], [], []
    for k in range(n_ars):
        t, hidden, flares = simulate_ar(rng, cfg)
        x_obs = signed_log(observe(hidden, rng, cfg)).astype(np.float32)
        xs, ys, te, pk = ar_windows(t, x_obs, flares, stride_h, threshold)
        X += xs; y += ys; tend += te; peak += pk; ar += [k] * len(xs)
    meta = dict(ar=np.array(ar), t_end=np.array(tend), peak_flux=np.array(peak), feats=np.array(SYNTH_FEATURES))
    return np.stack(X), np.array(y, np.float32), meta


def load_swansf(data_dir: str | Path, partitions, features=None, classes_pos=("M", "X")):
    data_dir = Path(data_dir)
    Xs, ys, cls, harp = [], [], [], []
    feats_out = None
    for k in partitions:
        f = data_dir / f"swansf_partition{k}.npz"
        if not f.exists():
            raise FileNotFoundError(f"{f} not found: run scripts/prepare_swansf.py first (see README)")
        d = np.load(f, allow_pickle=False)
        feats = list(d["feats"])
        use = features or SWANSF_DEFAULT_FEATURES
        idx = [feats.index(u) for u in use]
        Xs.append(d["X"][:, :, idx].astype(np.float32))
        c = d["cls"].astype(str)
        cls.append(c); ys.append(np.isin(c, classes_pos).astype(np.float32)); harp.append(d["harp"])
        feats_out = use
    meta = dict(cls=np.concatenate(cls), ar=np.concatenate(harp), feats=np.array(feats_out))
    return np.concatenate(Xs), np.concatenate(ys), meta


@dataclass
class Normalizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X):
        m = X.reshape(-1, X.shape[-1]).mean(0)
        s = X.reshape(-1, X.shape[-1]).std(0) + 1e-6
        return cls(m.astype(np.float32), s.astype(np.float32))

    def __call__(self, X):
        return ((X - self.mean) / self.std).astype(np.float32)

    def to_dict(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d):
        return cls(np.array(d["mean"], np.float32), np.array(d["std"], np.float32))


def get_splits(source: str = "synthetic", data_dir: str = "data", n_ars=(2000, 500, 1000), seed: int = 0,
               swansf_parts=((1, 2), (3,), (4, 5)), cfg: ARConfig = ARConfig()):
    """Return {'train': (X, y, meta), 'val': ..., 'test': ...} (un-normalised)."""
    if source == "synthetic":
        return {name: build_synthetic(n, seed * 1000 + 17 * (j + 1), cfg)
                for j, (name, n) in enumerate(zip(("train", "val", "test"), n_ars))}
    if source == "swansf":
        return {name: load_swansf(data_dir, parts) for name, parts in zip(("train", "val", "test"), swansf_parts)}
    raise ValueError(source)
