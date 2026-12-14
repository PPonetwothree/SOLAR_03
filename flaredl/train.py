"""Train a neural flare forecaster.

    python -m flaredl.train --model lstm                    # synthetic active regions (no download)
    python -m flaredl.train --model cnn1d
    python -m flaredl.train --model lstm --source swansf    # real SHARP data (see README)

The checkpoint stores the feature normaliser and the decision threshold that
maximises TSS on the validation set, so evaluate.py applies it unchanged to
the test set.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from .data import Normalizer, get_splits
from .metrics import best_tss_threshold, confusion, tss
from .models import build_model, count_params


def get_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict(model, x: np.ndarray, device, batch: int = 2048) -> np.ndarray:
    model.eval()
    out = [torch.sigmoid(model(torch.from_numpy(x[s:s + batch]).to(device))).float().cpu().numpy()
           for s in range(0, len(x), batch)]
    return np.concatenate(out)


def add_data_args(p):
    p.add_argument("--source", choices=["synthetic", "swansf"], default="synthetic")
    p.add_argument("--data-dir", default="data", help="folder with swansf_partition*.npz")
    p.add_argument("--n-ars", type=int, nargs=3, default=[2000, 500, 1000], help="synthetic ARs in train/val/test")
    p.add_argument("--seed", type=int, default=0)


def splits_from_args(a):
    return get_splits(a.source, a.data_dir, tuple(a.n_ars), a.seed)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["lstm", "cnn1d", "mlp"], default="lstm")
    add_data_args(p)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--pos-weight", type=float, default=1.0,
                   help="up-weight flaring windows in the loss (>1 trades calibration for recall)")
    p.add_argument("--out", default=None, help="run directory (default runs/<source>/<model>)")
    p.add_argument("--device", default="auto")
    a = p.parse_args(argv)

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = get_device(a.device)
    out = Path(a.out or f"runs/{a.source}/{a.model}")
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    sp = splits_from_args(a)
    x_tr, y_tr, m_tr = sp["train"]
    x_va, y_va, _ = sp["val"]
    norm = Normalizer.fit(x_tr)
    x_tr, x_va = norm(x_tr), norm(x_va)
    feats = list(m_tr["feats"])
    print(f"data: train {len(y_tr)} ({y_tr.mean():.1%} flaring)  val {len(y_va)} ({y_va.mean():.1%})  "
          f"features {len(feats)}  [{time.time() - t0:.0f}s]")

    model = build_model(a.model, len(feats)).to(device)
    print(f"model={a.model} params={count_params(model):,} device={device}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps = int(np.ceil(len(y_tr) / a.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(a.pos_weight, device=device))

    history, best = [], -1.0
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        perm = rng.permutation(len(y_tr))
        tot = 0.0
        for s in range(0, len(perm), a.batch_size):
            idx = perm[s:s + a.batch_size]
            xb = torch.from_numpy(x_tr[idx]).to(device)
            yb = torch.from_numpy(y_tr[idx]).to(device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item() * len(idx)
        pv = predict(model, x_va, device)
        auc = float(roc_auc_score(y_va, pv))
        thr = best_tss_threshold(y_va, pv)
        vt = tss(*confusion(y_va, pv, thr))
        rec = dict(epoch=epoch, train_loss=tot / len(perm), val_auc=auc, val_tss=vt, sec=time.time() - t0)
        history.append(rec)
        print(f"epoch {epoch:3d}  train_loss {rec['train_loss']:.4f}  val_auc {auc:.4f}  val_tss {vt:.3f}  "
              f"({rec['sec']:.0f}s)", flush=True)
        if auc > best:
            best = auc
            torch.save({"model": a.model, "n_features": len(feats), "feats": feats, "state_dict": model.state_dict(),
                        "normalizer": norm.to_dict(), "threshold": thr, "source": a.source,
                        "args": vars(a), "epoch": epoch}, out / "model.pt")

    (out / "history.json").write_text(json.dumps({"args": vars(a), "history": history}, indent=2))
    print(f"best val AUC {best:.4f}; checkpoint at {out / 'model.pt'}")


if __name__ == "__main__":
    main()
