"""Which features go with winning? Correlations, bucketed win rates, model strength, SHAP."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pointbiserialr, spearmanr
from sklearn.linear_model import LogisticRegression


def position_bias(df: pd.DataFrame) -> dict:
    vc = df["label"].value_counts(normalize=True)
    return {"A wins": float(vc.get(0, 0)), "B wins": float(vc.get(1, 0)), "tie": float(vc.get(2, 0))}


def feature_correlations(X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    """Correlate each A-B difference with 'A won' on decisive (non-tie) battles,
    and each symmetric feature with 'tie' on all battles."""
    rows = []
    decisive = y != 2
    a_won = (y[decisive] == 0).astype(int)
    for c in X.columns:
        if c.endswith("_a") or c.endswith("_b") or c.startswith(("svd", "emb_diff", "emb_prod")):
            continue
        v = X[c].values.astype(float)
        if np.nanstd(v) == 0:
            continue
        if c.endswith("_diff") or c in ("log_len_ratio", "len_ratio", "emb_cos_diff"):
            target, vals, kind = a_won, v[decisive], "A wins (decisive)"
        else:
            target, vals, kind = (y == 2).astype(int), v, "tie (all)"
        rho, p_s = spearmanr(vals, target)
        r, _ = pointbiserialr(target, vals)
        rows.append(dict(feature=c, target=kind, spearman=rho, point_biserial=r, p_value=p_s))
    out = pd.DataFrame(rows)
    return out.reindex(out["spearman"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def win_rate_by_length(df: pd.DataFrame, path: Path | None = None) -> pd.DataFrame:
    """P(A wins | decisive) and P(tie) by log length ratio bucket."""
    lr = np.log1p(df["response_a"].str.len()) - np.log1p(df["response_b"].str.len())
    bins = [-np.inf, -1.5, -1, -0.5, -0.2, 0.2, 0.5, 1, 1.5, np.inf]
    g = pd.cut(lr, bins)
    t = pd.DataFrame({"bucket": g, "a": df["label"] == 0, "b": df["label"] == 1, "tie": df["label"] == 2})
    res = t.groupby("bucket", observed=True).agg(n=("a", "size"), a=("a", "sum"), b=("b", "sum"), tie=("tie", "mean"))
    res["p_a_wins_decisive"] = res["a"] / (res["a"] + res["b"]).replace(0, np.nan)
    res = res.rename(columns={"tie": "p_tie"})[["n", "p_a_wins_decisive", "p_tie"]]
    if path:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        x = range(len(res))
        ax.bar(x, res["p_a_wins_decisive"], color="#4C78A8", label="P(A wins | not tie)")
        ax.plot(x, res["p_tie"], "o-", color="#F58518", label="P(tie)")
        ax.axhline(0.5, color="gray", lw=0.8, ls="--")
        ax.set_xticks(list(x), [str(i) for i in res.index], rotation=35, ha="right", fontsize=8)
        ax.set_xlabel("log(len A) - log(len B)")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)
        ax.set_title("Longer answers win more often")
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
    return res


def tie_rate_by_similarity(sim: np.ndarray, y: np.ndarray, q: int = 5) -> pd.DataFrame:
    g = pd.qcut(sim, q, duplicates="drop")
    return pd.DataFrame({"sim_bucket": g, "tie": y == 2}).groupby("sim_bucket", observed=True)["tie"].agg(["size", "mean"]).rename(columns={"mean": "p_tie"})


def model_strength(df: pd.DataFrame, min_battles: int = 50) -> pd.DataFrame:
    """Empirical win rate and Bradley-Terry strength (Elo scale) per model."""
    counts = pd.concat([df["model_a"], df["model_b"]]).value_counts()
    models = counts[counts >= min_battles].index.tolist()
    d = df[df["model_a"].isin(models) & df["model_b"].isin(models) & (df["label"] != 2)]
    idx = {m: i for i, m in enumerate(models)}
    X = np.zeros((len(d), len(models)))
    X[np.arange(len(d)), d["model_a"].map(idx)] = 1
    X[np.arange(len(d)), d["model_b"].map(idx)] = -1
    y = (d["label"] == 0).astype(int).values
    # Duplicate with flipped sides so the intercept (position bias) is not absorbed.
    lr = LogisticRegression(fit_intercept=False, C=1e6, max_iter=5000).fit(np.vstack([X, -X]), np.r_[y, 1 - y])
    elo = 1000 + 400 / np.log(10) * lr.coef_[0]
    wins = {m: 0 for m in models}
    games = {m: 0 for m in models}
    for a, b, l in zip(d["model_a"], d["model_b"], d["label"]):
        games[a] += 1
        games[b] += 1
        wins[a if l == 0 else b] += 1
    out = pd.DataFrame(
        {"model": models, "bt_elo": elo, "battles": [counts[m] for m in models],
         "win_rate_decisive": [wins[m] / max(games[m], 1) for m in models]}
    )
    return out.sort_values("bt_elo", ascending=False).reset_index(drop=True)


def model_winrate_heatmap(df: pd.DataFrame, models: list[str], path: Path):
    d = df[df["model_a"].isin(models) & df["model_b"].isin(models) & (df["label"] != 2)]
    M = pd.DataFrame(np.nan, index=models, columns=models)
    for a in models:
        for b in models:
            if a == b:
                continue
            ab = d[(d.model_a == a) & (d.model_b == b)]
            ba = d[(d.model_a == b) & (d.model_b == a)]
            n = len(ab) + len(ba)
            if n >= 5:
                M.loc[a, b] = ((ab.label == 0).sum() + (ba.label == 1).sum()) / n
    fig, ax = plt.subplots(figsize=(0.45 * len(models) + 3, 0.45 * len(models) + 2))
    im = ax.imshow(M.values.astype(float), cmap="RdBu", vmin=0, vmax=1)
    ax.set_xticks(range(len(models)), models, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(models)), models, fontsize=7)
    ax.set_xlabel("opponent")
    ax.set_title("Row model's win rate vs column model (ties excluded)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def shap_summary(booster, X: pd.DataFrame, path: Path, n: int = 2000) -> pd.DataFrame:
    """Mean |SHAP| for the 'A wins' class, plus a beeswarm plot."""
    import shap

    Xs = X.sample(min(n, len(X)), random_state=0)
    sv = shap.TreeExplainer(booster).shap_values(Xs)
    sv_a = sv[:, :, 0] if np.ndim(sv) == 3 else sv[0]
    plt.figure()
    shap.summary_plot(sv_a, Xs, max_display=20, show=False)
    plt.title("SHAP values for P(A wins)")
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    imp = pd.DataFrame({"feature": Xs.columns, "mean_abs_shap": np.abs(sv_a).mean(0)})
    return imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
