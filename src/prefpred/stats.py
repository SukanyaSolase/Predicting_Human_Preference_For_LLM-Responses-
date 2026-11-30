"""Bootstrap confidence intervals and paired model comparisons on the test set.

All models are resampled with the *same* row indices in each bootstrap round,
so differences between models are paired (much tighter than comparing two
independent intervals).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-7


def row_stats(y: np.ndarray, p: np.ndarray) -> dict[str, np.ndarray]:
    """Per-row log loss, 3-class correctness, and A-vs-B correctness (NaN on ties)."""
    y = np.asarray(y)
    ll = -np.log(np.clip(p[np.arange(len(y)), y], EPS, 1))
    correct = (p.argmax(1) == y).astype(float)
    ab = np.where(y != 2, (p[:, :2].argmax(1) == y).astype(float), np.nan)
    return {"log_loss": ll, "accuracy": correct, "accuracy_no_ties": ab}


def _boot_idx(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def _boot_means(v: np.ndarray, idx: np.ndarray) -> np.ndarray:
    s = v[idx]
    return np.nanmean(s, axis=1)


def bootstrap_table(y, preds: dict[str, np.ndarray], n_boot: int = 2000, seed: int = 0,
                    level: float = 0.95) -> pd.DataFrame:
    """Point estimate and percentile CI of each metric for each model."""
    idx = _boot_idx(len(y), n_boot, seed)
    lo, hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    rows = []
    for name, p in preds.items():
        rs = row_stats(y, p)
        row = {"model": name}
        for metric, v in rs.items():
            b = _boot_means(v, idx)
            row[metric] = float(np.nanmean(v))
            row[f"{metric}_lo"], row[f"{metric}_hi"] = (float(x) for x in np.percentile(b, [lo, hi]))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("log_loss").reset_index(drop=True)


def paired_comparison(y, preds: dict[str, np.ndarray], ref: str, n_boot: int = 2000, seed: int = 0,
                      level: float = 0.95) -> pd.DataFrame:
    """Difference (other - ref) per metric with a CI and a one-sided bootstrap p-value.

    For log loss a positive difference means `ref` is better; for accuracy a
    negative difference means `ref` is better. `p` is a two-sided bootstrap
    p-value for "no difference" (small = significant).
    """
    idx = _boot_idx(len(y), n_boot, seed)
    lo, hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    r0 = row_stats(y, preds[ref])
    rows = []
    for name, p in preds.items():
        if name == ref:
            continue
        r1 = row_stats(y, p)
        row = {"model": name}
        for metric in r0:
            b = _boot_means(r1[metric], idx) - _boot_means(r0[metric], idx)
            d = float(np.nanmean(r1[metric]) - np.nanmean(r0[metric]))
            row[f"{metric}_diff"] = d
            row[f"{metric}_lo"], row[f"{metric}_hi"] = (float(x) for x in np.percentile(b, [lo, hi]))
            row[f"{metric}_p"] = float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean())))
        rows.append(row)
    return pd.DataFrame(rows)
