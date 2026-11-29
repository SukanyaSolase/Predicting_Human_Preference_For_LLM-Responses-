"""Baselines, linear and boosted models, calibration and blending."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import SWAP_PERM

EPS = 1e-7


class Prior:
    """Predicts the training class frequencies for every row."""

    def fit(self, X, y, **_):
        self.p = np.bincount(y, minlength=3) / len(y)
        return self

    def predict_proba(self, X):
        return np.tile(self.p, (len(X), 1))


def logistic(C: float = 0.5):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))


class LGBM:
    """LightGBM multiclass with early stopping on a validation set."""

    def __init__(self, **params):
        self.params = dict(
            objective="multiclass", num_class=3, learning_rate=0.03, num_leaves=31,
            min_child_samples=40, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
            lambda_l2=1.0, verbose=-1, seed=42,
        )
        self.params.update(params)

    def fit(self, X, y, X_val=None, y_val=None, num_rounds: int = 3000):
        dtrain = lgb.Dataset(X, y)
        valid = [lgb.Dataset(X_val, y_val)] if X_val is not None else []
        callbacks = [lgb.early_stopping(100, verbose=False)] if valid else []
        self.booster = lgb.train(
            self.params, dtrain, num_boost_round=num_rounds if valid else 600,
            valid_sets=valid, callbacks=callbacks,
        )
        return self

    def predict_proba(self, X):
        return self.booster.predict(X, num_iteration=self.booster.best_iteration or None)


def symmetric_proba(model, X, X_swapped) -> np.ndarray:
    """Average the predictions for (A, B) and the label-mapped predictions for (B, A)."""
    p = model.predict_proba(X)
    q = model.predict_proba(X_swapped)[:, SWAP_PERM]
    return (p + q) / 2


class Temperature:
    """Temperature scaling of probabilities, fitted on validation predictions."""

    def fit(self, p, y):
        logp = np.log(np.clip(p, EPS, 1))
        res = minimize_scalar(
            lambda t: log_loss(y, _softmax(logp / t), labels=[0, 1, 2]),
            bounds=(0.2, 5.0), method="bounded",
        )
        self.t = float(res.x)
        return self

    def transform(self, p):
        return _softmax(np.log(np.clip(p, EPS, 1)) / self.t)


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def blend_weights(preds: list[np.ndarray], y) -> np.ndarray:
    """Non-negative weights (summing to 1) for a geometric blend, minimising val log loss."""
    logs = [np.log(np.clip(p, EPS, 1)) for p in preds]

    def loss(w):
        w = np.abs(w) / np.abs(w).sum()
        return log_loss(y, _softmax(sum(wi * l for wi, l in zip(w, logs))), labels=[0, 1, 2])

    res = minimize(loss, np.ones(len(preds)) / len(preds), method="Nelder-Mead")
    w = np.abs(res.x)
    return w / w.sum()


def apply_blend(preds: list[np.ndarray], w: np.ndarray) -> np.ndarray:
    return _softmax(sum(wi * np.log(np.clip(p, EPS, 1)) for wi, p in zip(w, preds)))
