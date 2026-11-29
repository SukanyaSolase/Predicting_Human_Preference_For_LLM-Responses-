"""Feature analysis: what correlates with winning? Writes reports/feature_analysis.md + figures.

    python scripts/analyze.py                 # real data
    python scripts/analyze.py --synthetic 3000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prefpred import analysis as A  # noqa: E402
from prefpred import data as D  # noqa: E402
from prefpred.features import FeatureBuilder  # noqa: E402
from prefpred.models import LGBM  # noqa: E402
from prefpred.pipeline import add_data_args, get_df  # noqa: E402


def md_table(df, floatfmt=".3f", max_rows=None):
    df = df.head(max_rows) if max_rows else df
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:{floatfmt}}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    add_data_args(ap)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = ROOT / (args.out or ("reports/synthetic" if args.synthetic else "reports"))
    fig = out / "figures"
    fig.mkdir(parents=True, exist_ok=True)

    df = get_df(args)
    y = df["label"].values
    print(f"analysing {len(df)} battles", flush=True)

    # Descriptive analysis uses the train split only, so the test set stays untouched.
    sp = D.split(df, args.seed)
    tr = sp["train"]
    X = FeatureBuilder(use_svd=False).fit_transform(tr)
    ytr = tr["label"].values

    bias = A.position_bias(tr)
    corr = A.feature_correlations(X, ytr)
    corr.to_csv(out / "feature_correlations.csv", index=False)
    lenwin = A.win_rate_by_length(tr, fig / "win_rate_by_length.png")
    tiesim = A.tie_rate_by_similarity(X["ab_tfidf_sim"].values, ytr)
    strength = A.model_strength(tr, min_battles=20 if args.synthetic else 100)
    strength.to_csv(out / "model_strength.csv", index=False)
    A.model_winrate_heatmap(tr, strength["model"].head(15).tolist(), fig / "model_winrate_heatmap.png")

    # SHAP on a LightGBM trained on augmented train (hand features, no SVD for readability).
    aug = D.augment(tr)
    fb = FeatureBuilder(use_svd=False).fit(aug)
    Xa, Xv = fb.transform(aug), fb.transform(sp["val"])
    booster = LGBM().fit(Xa, aug["label"].values, Xv, sp["val"]["label"].values).booster
    shap_imp = A.shap_summary(booster, Xv, fig / "shap_summary.png")
    shap_imp.to_csv(out / "shap_importance.csv", index=False)

    decisive = corr[corr["target"].str.startswith("A wins")]
    tie = corr[corr["target"].str.startswith("tie")]
    lenwin = lenwin.reset_index().assign(bucket=lambda d: d["bucket"].astype(str))
    tiesim = tiesim.reset_index().assign(sim_bucket=lambda d: d["sim_bucket"].astype(str))
    report = f"""# What makes a response win?

Computed on the training split ({len(tr):,} battles). Each feature is measured for both
responses; `_diff` means A minus B. A positive correlation with "A wins" means "more of this
than the other answer → more likely to win". Correlations use decisive battles only (ties removed).

## Position bias
Raw outcome rates: A wins {bias['A wins']:.3f}, B wins {bias['B wins']:.3f}, tie {bias['tie']:.3f}.
The models remove any position effect by training on swapped copies and averaging both orders.

## Features most correlated with winning (top 20 by |Spearman ρ|)
{md_table(decisive[['feature', 'spearman', 'point_biserial', 'p_value']].assign(p_value=lambda d: d.p_value.map(lambda v: f"{v:.1e}")), max_rows=20)}

## Features most correlated with a tie
{md_table(tie[['feature', 'spearman', 'point_biserial']], max_rows=10)}

## Win rate by relative length
![](figures/win_rate_by_length.png)

{md_table(lenwin)}

## Tie rate by A/B similarity (TF-IDF cosine, quintiles)
{md_table(tiesim)}

## Model strength (Bradley-Terry, Elo scale) — context, not used by content models
{md_table(strength, max_rows=20)}

![](figures/model_winrate_heatmap.png)

## SHAP importance for P(A wins) (LightGBM on hand-built features)
![](figures/shap_summary.png)

{md_table(shap_imp, floatfmt='.4f', max_rows=20)}
"""
    (out / "feature_analysis.md").write_text(report)
    (out / "position_bias.json").write_text(json.dumps(bias, indent=2))
    print(f"wrote {out / 'feature_analysis.md'}")


if __name__ == "__main__":
    main()
