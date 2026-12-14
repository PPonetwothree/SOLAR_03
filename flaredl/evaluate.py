"""Evaluate neural forecasters against classical baselines on the held-out test set.

    python -m flaredl.evaluate --runs runs/synthetic/lstm runs/synthetic/cnn1d runs/synthetic/mlp
    python -m flaredl.evaluate --source swansf --runs runs/swansf/lstm runs/swansf/cnn1d

Every method gets its decision threshold from the *validation* set (the one
that maximises TSS) and is scored once on the test set.

Writes to --out (default results/<source>/):
  metrics.json      TSS, HSS2, AUC, BSS, POD, FAR and the confusion matrix per method
  skill.png         TSS / HSS2 / AUC per method
  roc.png           ROC curves
  reliability.png   predicted probability vs observed flare frequency
  training.png      training loss and validation AUC per epoch
  timeline.png      (synthetic) one active region: flux, free energy, flares, forecasts
  examples.png      (synthetic) mean feature histories before flaring vs quiet windows
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_curve

from .baselines import BASELINES, Baseline
from .data import WINDOW, Normalizer, ar_windows
from .metrics import all_scores, best_tss_threshold
from .models import build_model
from .physics import CADENCE_H, M_CLASS, X_CLASS, ARConfig, observe, signed_log, simulate_ar
from .train import add_data_args, get_device, predict, splits_from_args

COLORS = {"lstm": "#257de0", "cnn1d": "#f47230", "mlp": "#00b894", "logreg_trend": "#6a4ce2",
          "logreg": "#d28e05", "rvalue": "#777777"}
LABELS = {"lstm": "LSTM", "cnn1d": "1D CNN (TCN)", "mlp": "MLP (last step)", "logreg_trend": "LogReg + trends",
          "logreg": "LogReg (last step)", "rvalue": "R-value only"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "font.size": 10,
                     "axes.axisbelow": True})


def load_run(run_dir: Path, device):
    ck = torch.load(Path(run_dir) / "model.pt", map_location=device, weights_only=False)
    model = build_model(ck["model"], ck["n_features"]).to(device)
    model.load_state_dict(ck["state_dict"])
    return ck, model


def plot_skill(scores, path):
    names = list(scores)
    keys = ["TSS", "HSS2", "AUC"]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for j, k in enumerate(keys):
        v = [scores[n][k] for n in names]
        ax[j].barh(range(len(names)), v, color=[COLORS[n] for n in names], height=0.6)
        for i, x in enumerate(v):
            ax[j].text(x + 0.01, i, f"{x:.3f}", va="center", fontsize=9, color="#191919")
        ax[j].set_title(k)
        ax[j].set_xlim(0, 1.12)
        ax[j].grid(axis="y", visible=False)
    ax[0].set_yticks(range(len(names)), [LABELS[n] for n in names])
    ax[0].invert_yaxis()
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_roc(y, preds, scores, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    for n, p in preds.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=COLORS[n], lw=2, label=f"{LABELS[n]}  AUC {scores[n]['AUC']:.3f}")
    ax.plot([0, 1], [0, 1], color="#aaaaaa", lw=1, ls="--")
    ax.set_xlabel("false alarm rate (FPR)"); ax.set_ylabel("probability of detection (TPR)")
    ax.set_xscale("symlog", linthresh=0.01); ax.set_xlim(0, 1)
    ax.legend(fontsize=8, loc="lower right", frameon=False)
    ax.set_title("ROC on the test set (TSS = TPR - FPR)")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_reliability(y, preds, path, bins=10):
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    edges = np.concatenate([[0], np.logspace(-3, 0, bins)])
    for n, p in preds.items():
        if n == "rvalue":
            continue
        idx = np.clip(np.digitize(p, edges) - 1, 0, len(edges) - 2)
        xs, ys = [], []
        for b in range(len(edges) - 1):
            m = idx == b
            if m.sum() >= 30:
                xs.append(p[m].mean()); ys.append(y[m].mean())
        ax.plot(xs, ys, "o-", color=COLORS[n], lw=2, ms=5, label=LABELS[n])
    ax.plot([1e-3, 1], [1e-3, 1], color="#aaaaaa", lw=1, ls="--", label="perfect calibration")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-3, 1); ax.set_ylim(1e-3, 1)
    ax.set_xlabel("forecast probability of an M/X flare in 24 h"); ax.set_ylabel("observed frequency")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Reliability (bins with >= 30 windows)")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_examples(X, y, feats, path, show=("USFLUX", "TOTUSJH", "TOTPOT", "MEANSHR", "R_VALUE", "SAVNCPP")):
    show = [s for s in show if s in feats]
    t = (np.arange(WINDOW) - WINDOW + 1) * CADENCE_H
    fig, ax = plt.subplots(1, len(show), figsize=(2.4 * len(show), 2.8))
    for j, s in enumerate(show):
        k = feats.index(s)
        for lab, col, name in ((0, "#777777", "quiet next 24 h"), (1, "#f47230", ">= M1 within 24 h")):
            v = X[y == lab, :, k]
            ax[j].plot(t, v.mean(0), color=col, lw=2, label=name)
            ax[j].fill_between(t, np.percentile(v, 25, 0), np.percentile(v, 75, 0), color=col, alpha=0.15, lw=0)
        ax[j].set_title(s); ax[j].set_xlabel("hours before forecast")
    ax[0].set_ylabel("signed log10 value"); ax[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Synthetic SHARP histories: mean and interquartile band", y=1.02)
    fig.tight_layout(); fig.savefig(path, dpi=140, bbox_inches="tight"); plt.close(fig)


def plot_timeline(runs, baselines, path, seed=3, device="cpu"):
    """Find a flare-productive simulated AR and replay forecasts every hour across its disk passage."""
    rng = np.random.default_rng(seed)
    cfg = ARConfig()
    for _ in range(500):
        t, hid, fl = simulate_ar(rng, cfg)
        f = np.array([x[2] for x in fl]) if fl else np.zeros(0)
        if (f >= M_CLASS).sum() >= 3 and t[-1] > 8 * 24:
            break
    x_obs = signed_log(observe(hid, rng, cfg)).astype(np.float32)
    xs, ys, tend, _ = ar_windows(t, x_obs, fl, stride_h=1.0, horizon_h=0.0)
    xs = np.stack(xs); tend = np.array(tend) / 24
    fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [1, 1, 1.3]})
    td = t / 24
    ax[0].plot(td, hid["phi"] / hid["phi"].max(), color="#257de0", lw=2,
               label=f"unsigned flux (peak {hid['phi'].max():.1e} Mx)")
    ax[0].plot(td, hid["e_free"] / hid["e_free"].max(), color="#6a4ce2", lw=2,
               label=f"free magnetic energy, hidden (peak {hid['e_free'].max():.1e} erg)")
    ax[0].set_ylabel("fraction of peak"); ax[0].set_ylim(0, 1.05)
    ax[0].legend(loc="upper left", fontsize=8, frameon=False)
    for tt, _, ff in fl:
        ax[1].vlines(tt / 24, 1e-7, ff, color="#f47230" if ff >= M_CLASS else "#bbbbbb", lw=1.5)
    ax[1].axhline(M_CLASS, color="#f47230", ls="--", lw=1); ax[1].axhline(X_CLASS, color="#c0392b", ls="--", lw=1)
    ax[1].text(td[0], M_CLASS * 1.15, "M1", color="#f47230", fontsize=8)
    ax[1].text(td[0], X_CLASS * 1.15, "X1", color="#c0392b", fontsize=8)
    ax[1].set_yscale("log"); ax[1].set_ylim(1e-7, 1e-3); ax[1].set_ylabel("GOES peak [W/m²]")
    ax[1].set_title("flares (orange: M class and above)", fontsize=9, loc="left")
    for name, (ck, model) in runs.items():
        norm = Normalizer.from_dict(ck["normalizer"])
        ax[2].plot(tend, predict(model, norm(xs), device), color=COLORS[name], lw=2, label=LABELS[name])
    for name, b in baselines.items():
        if name != "rvalue":
            ax[2].plot(tend, b.predict(xs), color=COLORS[name], lw=1.5, ls="--", label=LABELS[name])
    # shade the true "M flare within the next 24 h" periods
    mt = np.array([x[0] for x in fl if x[2] >= M_CLASS]) / 24
    for m in mt:
        ax[2].axvspan(m - 1, m, color="#f47230", alpha=0.08, lw=0)
    ax[2].set_ylim(0, 1); ax[2].set_ylabel("P(≥M1 in next 24 h)"); ax[2].set_xlabel("days since the AR appeared on the disk")
    ax[2].legend(fontsize=8, frameon=False, loc="upper left", ncol=2)
    ax[2].set_title("hourly forecasts (shaded: an M flare really does follow within 24 h)", fontsize=9, loc="left")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_history(run_dirs, path):
    """Training loss and validation AUC per epoch: shows when a network starts to memorise."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for r in run_dirs:
        h = json.loads((Path(r) / "history.json").read_text())
        name = h["args"]["model"]
        ep = [e["epoch"] for e in h["history"]]
        ax[0].plot(ep, [e["train_loss"] for e in h["history"]], "o-", ms=4, lw=2, color=COLORS[name], label=LABELS[name])
        ax[1].plot(ep, [e["val_auc"] for e in h["history"]], "o-", ms=4, lw=2, color=COLORS[name], label=LABELS[name])
    ax[0].set_yscale("log"); ax[0].set_title("training loss"); ax[0].set_xlabel("epoch")
    ax[1].set_title("validation AUC (other years)"); ax[1].set_xlabel("epoch")
    ax[0].legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--no-baselines", action="store_true")
    add_data_args(p)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="auto")
    a = p.parse_args(argv)
    device = get_device(a.device)
    out = Path(a.out or f"results/{a.source}")
    out.mkdir(parents=True, exist_ok=True)

    sp = splits_from_args(a)
    (x_tr, y_tr, m_tr), (x_va, y_va, _), (x_te, y_te, _) = sp["train"], sp["val"], sp["test"]
    feats = list(m_tr["feats"])
    clim = float(y_tr.mean())
    print(f"test: {len(y_te)} windows, {y_te.mean():.1%} flaring (train climatology {clim:.1%})")

    preds, scores, runs, bls = {}, {}, {}, {}
    if not a.no_baselines:
        for b in BASELINES:
            if b == "rvalue" and "R_VALUE" not in feats:
                continue
            bl = Baseline(b, feats).fit(x_tr, y_tr)
            thr = best_tss_threshold(y_va, bl.predict(x_va))
            preds[b] = bl.predict(x_te)
            scores[b] = all_scores(y_te, preds[b], thr, clim)
            if b == "rvalue":
                scores[b]["BSS"] = None   # a score, not a probability
            bls[b] = bl
    for r in a.runs:
        ck, model = load_run(r, device)
        norm = Normalizer.from_dict(ck["normalizer"])
        name = ck["model"]
        preds[name] = predict(model, norm(x_te), device)
        scores[name] = all_scores(y_te, preds[name], ck["threshold"], clim)
        runs[name] = (ck, model)

    order = [n for n in ["lstm", "cnn1d", "mlp", "logreg_trend", "logreg", "rvalue"] if n in scores]
    scores = {n: scores[n] for n in order}
    preds = {n: preds[n] for n in order}
    print(f"{'method':22s} {'TSS':>6s} {'HSS2':>6s} {'AUC':>6s} {'BSS':>6s} {'POD':>6s} {'FAR':>6s}")
    for n, s in scores.items():
        bss = f"{s['BSS']:6.3f}" if s["BSS"] is not None else "   n/a"
        print(f"{LABELS[n]:22s} {s['TSS']:6.3f} {s['HSS2']:6.3f} {s['AUC']:6.3f} {bss} {s['POD']:6.3f} {s['FAR']:6.3f}")

    plot_skill(scores, out / "skill.png")
    plot_roc(y_te, preds, scores, out / "roc.png")
    plot_reliability(y_te, preds, out / "reliability.png")
    if a.runs:
        plot_history(a.runs, out / "training.png")
    if a.source == "synthetic":
        plot_examples(x_te, y_te, feats, out / "examples.png")
        plot_timeline(runs, bls, out / "timeline.png", device=device)
    meta = {"source": a.source, "n_test": int(len(y_te)), "test_flaring_frac": float(y_te.mean()),
            "train_climatology": clim, "scores": scores}
    (out / "metrics.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
