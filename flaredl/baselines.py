"""Classical baselines.

* ``rvalue``: Schrijver (2007) R, the unsigned flux near strong-gradient
  polarity inversion lines, used alone as the forecast score. One physical
  number, no learning except a threshold.
* ``logreg``: logistic regression on the SHARP parameters at the last time
  step, the snapshot approach of Bobra & Couvidat (2015), who used an SVM.
* ``logreg_trend``: the same, plus hand-made history features per parameter
  (12 h mean, standard deviation, and linear slope). Tells you how much of the
  network's edge is "it sees the history" versus "it is a neural net".
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASELINES = ("rvalue", "logreg", "logreg_trend")


def snapshot_features(X):
    return X[:, -1]


def trend_features(X):
    T = X.shape[1]
    tt = (np.arange(T) - (T - 1) / 2) / T
    slope = np.einsum("ntf,t->nf", X - X.mean(1, keepdims=True), tt) / (tt ** 2).sum()
    return np.concatenate([X[:, -1], X.mean(1), X.std(1), slope], 1)


class Baseline:
    def __init__(self, name: str, feats):
        self.name, self.feats = name, list(feats)
        self.clf = None

    def _f(self, X):
        return snapshot_features(X) if self.name == "logreg" else trend_features(X)

    def fit(self, X, y):
        if self.name == "rvalue":
            return self
        self.clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
        self.clf.fit(self._f(X), y)
        return self

    def predict(self, X):
        if self.name == "rvalue":
            return X[:, -1, self.feats.index("R_VALUE")]  # a score, not a probability: only its ranking matters
        return self.clf.predict_proba(self._f(X))[:, 1]
