"""Metrics, breakdowns and diagnostic plots."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss

from .data import LABELS


def metrics(y, p) -> dict:
    return {
        "log_loss": float(log_loss(y, p, labels=[0, 1, 2])),
        "accuracy": float(accuracy_score(y, p.argmax(1))),
        # A vs B accuracy on decisive battles (ties removed): pick the likelier of A/B
        "accuracy_no_ties": float(np.mean(p[np.asarray(y) != 2][:, :2].argmax(1) == np.asarray(y)[np.asarray(y) != 2])),
        "n": int(len(y)),
    }


def breakdown(df: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    """Metrics by language (top 5), turn count and length-difference bucket."""
    y = df["label"].values
    lang = df["language"].where(df["language"].isin(df["language"].value_counts().index[:5]), "other")
    turns = np.where(df["n_turns"] > 1, "multi-turn", "single-turn")
    ld = np.abs(np.log1p(df["response_a"].str.len()) - np.log1p(df["response_b"].str.len()))
    ldb = pd.cut(ld, [-0.01, 0.2, 0.5, 1.0, np.inf], labels=["<0.2", "0.2-0.5", "0.5-1", ">1"])
    rows = []
    for name, key in (("language", lang), ("turns", turns), ("|log len diff|", ldb)):
        for g in pd.Series(key).dropna().unique():
            m = np.asarray(key == g)
            if m.sum() >= 20:
                rows.append({"group": name, "value": str(g), **metrics(y[m], p[m])})
    return pd.DataFrame(rows)


def plot_confusion(y, p, path: Path, title: str):
    cm = confusion_matrix(y, p.argmax(1), labels=[0, 1, 2], normalize="true")
    fig, ax = plt.subplots(figsize=(4, 3.5))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm[i, j] > 0.5 else "black")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_reliability(y, p, path: Path, title: str, bins: int = 10):
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    for c, name in enumerate(LABELS):
        conf = p[:, c]
        hit = (y == c).astype(float)
        edges = np.linspace(0, 1, bins + 1)
        idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
        xs, ys = [], []
        for b in range(bins):
            m = idx == b
            if m.sum() >= 10:
                xs.append(conf[m].mean())
                ys.append(hit[m].mean())
        ax.plot(xs, ys, marker="o", label=name)
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("observed frequency")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
