"""Error analysis: per-class quality, confidence vs. accuracy, ties, and worst mistakes."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from .data import LABELS


def per_class(y, p) -> pd.DataFrame:
    pr, rc, f1, n = precision_recall_fscore_support(y, p.argmax(1), labels=[0, 1, 2], zero_division=0)
    pred_share = np.bincount(p.argmax(1), minlength=3) / len(y)
    return pd.DataFrame({"class": LABELS, "precision": pr, "recall": rc, "f1": f1,
                         "n_true": n, "share_predicted": pred_share})


def coverage_curve(y, p, steps=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)) -> pd.DataFrame:
    """Accuracy on the most confident X% of battles (selective prediction).

    3-class confidence = max probability; A-vs-B confidence on decisive battles
    = |P(A) - P(B)|."""
    y = np.asarray(y)
    order = np.argsort(-p.max(1))
    dec = np.where(y != 2)[0]
    dec_order = dec[np.argsort(-np.abs(p[dec, 0] - p[dec, 1]))]
    rows = []
    for c in steps:
        k = max(1, int(round(c * len(y))))
        kd = max(1, int(round(c * len(dec))))
        top, topd = order[:k], dec_order[:kd]
        rows.append({
            "coverage": c,
            "accuracy": float((p[top].argmax(1) == y[top]).mean()),
            "accuracy_no_ties": float((p[topd, :2].argmax(1) == y[topd]).mean()),
        })
    return pd.DataFrame(rows)


def plot_coverage(curves: dict[str, pd.DataFrame], path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharex=True)
    for name, c in curves.items():
        axes[0].plot(100 * c["coverage"], 100 * c["accuracy"], marker="o", ms=3, label=name)
        axes[1].plot(100 * c["coverage"], 100 * c["accuracy_no_ties"], marker="o", ms=3, label=name)
    axes[0].set_title("A / B / tie")
    axes[1].set_title("A vs B (decisive battles)")
    for ax in axes:
        ax.set_xlabel("most confident % of test battles")
        ax.set_ylabel("accuracy (%)")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def tie_summary(df: pd.DataFrame, y, p) -> dict:
    y = np.asarray(y)
    is_tie = y == 2
    p_tie = p[:, 2]
    dec = pd.qcut(p_tie, 5, labels=False, duplicates="drop")
    by_q = pd.DataFrame({"q": dec, "tie": is_tie, "p_tie": p_tie}).groupby("q").agg(
        mean_p_tie=("p_tie", "mean"), observed_tie_rate=("tie", "mean"), n=("tie", "size")).reset_index()
    return {
        "tie_rate": float(is_tie.mean()),
        "mean_p_tie_true_ties": float(p_tie[is_tie].mean()),
        "mean_p_tie_non_ties": float(p_tie[~is_tie].mean()),
        "share_ties_predicted_as_tie": float((p[is_tie].argmax(1) == 2).mean()),
        "max_p_tie": float(p_tie.max()),
        "by_quintile": by_q,
    }


def plot_tie_probability(y, p, path: Path, title: str):
    y = np.asarray(y)
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    bins = np.linspace(0, max(0.6, p[:, 2].max()), 30)
    for c, name in enumerate(LABELS):
        ax.hist(p[y == c, 2], bins=bins, alpha=0.5, density=True, label=f"true {name}")
    ax.set_xlabel("predicted P(tie)")
    ax.set_ylabel("density")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _clip(text: str, n: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n].rstrip() + " …"


def _example_md(r: pd.Series, p: np.ndarray, n_chars: int) -> str:
    probs = ", ".join(f"{l}={v:.2f}" for l, v in zip(LABELS, p))
    return "\n".join([
        f"**True: {LABELS[int(r['label'])]} · predicted: {probs}** "
        f"· {r['model_a']} vs {r['model_b']} · len A={len(r['response_a'])}, B={len(r['response_b'])} chars",
        "",
        f"> **Prompt:** {_clip(r['prompt'], n_chars)}",
        ">",
        f"> **A:** {_clip(r['response_a'], n_chars)}",
        ">",
        f"> **B:** {_clip(r['response_b'], n_chars)}",
        "",
    ])


def confident_errors(df: pd.DataFrame, p, k: int = 6, n_chars: int = 300, english_only: bool = True) -> str:
    y = df["label"].values
    wrong = np.where(p.argmax(1) != y)[0]
    if english_only and "language" in df:
        wrong = wrong[df["language"].values[wrong] == "English"]
    top = wrong[np.argsort(-p[wrong].max(1))][:k]
    return "\n".join(_example_md(df.iloc[i], p[i], n_chars) for i in top)


def tie_examples(df: pd.DataFrame, p, k: int = 4, n_chars: int = 250, seed: int = 0) -> str:
    y = df["label"].values
    ties = np.where(y == 2)[0]
    if "language" in df:
        ties = ties[df["language"].values[ties] == "English"]
    pick = np.random.default_rng(seed).choice(ties, size=min(k, len(ties)), replace=False)
    return "\n".join(_example_md(df.iloc[i], p[i], n_chars) for i in pick)
