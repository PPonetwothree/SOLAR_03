"""Forecast verification scores used in space weather (Bloomfield et al. 2012).

TSS (true skill statistic, Hanssen-Kuipers) = hit rate - false alarm rate. It
does not depend on the event rate, which is why it is the standard for flare
forecasting, where M/X events are rare (2-7% of windows). HSS2 (Heidke) is
skill over random chance and does depend on the event rate. The Brier skill
score (BSS) checks the probabilities themselves against climatology.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def confusion(y, p, thr):
    yhat = p >= thr
    y = y.astype(bool)
    tp = int((yhat & y).sum()); fp = int((yhat & ~y).sum())
    fn = int((~yhat & y).sum()); tn = int((~yhat & ~y).sum())
    return tp, fp, fn, tn


def tss(tp, fp, fn, tn):
    return tp / max(tp + fn, 1) - fp / max(fp + tn, 1)


def hss2(tp, fp, fn, tn):
    den = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    return 2 * (tp * tn - fn * fp) / den if den else 0.0


def best_tss_threshold(y, p):
    """Threshold that maximises TSS (choose it on validation data, apply on test)."""
    cands = np.unique(np.quantile(p, np.linspace(0, 1, 401)))
    scores = [tss(*confusion(y, p, c)) for c in cands]
    return float(cands[int(np.argmax(scores))])


def brier_skill(y, p, climatology=None):
    clim = y.mean() if climatology is None else climatology
    bs = np.mean((p - y) ** 2)
    bs_ref = np.mean((clim - y) ** 2)
    return 1 - bs / bs_ref


def all_scores(y, p, thr, climatology=None):
    c = confusion(y, p, thr)
    tp, fp, fn, tn = c
    return dict(TSS=tss(*c), HSS2=hss2(*c), AUC=float(roc_auc_score(y, p)), BSS=float(brier_skill(y, p, climatology)),
                POD=tp / max(tp + fn, 1), FAR=fp / max(tp + fp, 1), threshold=thr, tp=tp, fp=fp, fn=fn, tn=tn)
