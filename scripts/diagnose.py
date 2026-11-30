"""Significance tests and error analysis for the saved test predictions.

Runs on CPU in a minute or two; needs the dataset (to rebuild the same test
split) and reports/preds/*_test.npy from scripts/train.py.

    python scripts/diagnose.py                    # reference model: stack
    python scripts/diagnose.py --ref embed_rm --n-boot 5000
    python scripts/diagnose.py --synthetic 3000   # after a --synthetic train run

Writes reports/significance.md, reports/error_analysis.md and figures.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prefpred import errors as ER  # noqa: E402
from prefpred import stats as S  # noqa: E402
from prefpred.data import split  # noqa: E402
from prefpred.pipeline import add_data_args, get_df  # noqa: E402

NOT_CONTENT_ONLY = {"embed_ids"}  # uses model identity


def md_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.astype(object).iterrows():
        out.append("| " + " | ".join(f"{v:{floatfmt}}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def ci(v, lo, hi, pct=False, digits=3) -> str:
    f = (lambda x: f"{100 * x:.1f}%") if pct else (lambda x: f"{x:.{digits}f}")
    return f"{f(v)} [{f(lo)}, {f(hi)}]"


def signed(v, lo, hi, pct=False) -> str:
    f = (lambda x: f"{100 * x:+.1f} pts") if pct else (lambda x: f"{x:+.4f}")
    g = (lambda x: f"{100 * x:+.1f}") if pct else (lambda x: f"{x:+.4f}")
    return f"{f(v)} [{g(lo)}, {g(hi)}]"


def main():
    ap = argparse.ArgumentParser()
    add_data_args(ap)
    ap.add_argument("--ref", default="stack", help="reference model for paired comparisons and error analysis")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default=None, help="reports dir (default reports/, or reports/synthetic/)")
    args = ap.parse_args()

    reports = ROOT / (args.out or ("reports/synthetic" if args.synthetic else "reports"))
    pred_dir, fig_dir = reports / "preds", reports / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    results = json.loads((reports / "results.json").read_text())

    test = split(get_df(args), args.seed)["test"]
    y = test["label"].values
    preds = {}
    for name in sorted(results, key=lambda n: results[n]["test"]["log_loss"]):
        f = pred_dir / f"{name}_test.npy"
        if f.exists():
            p = np.load(f)
            if len(p) != len(y):
                sys.exit(f"{f} has {len(p)} rows but the test split has {len(y)}: "
                         "use the same data/--seed/--sample as scripts/train.py")
            preds[name] = p
    ref = args.ref if args.ref in preds else min(
        (n for n in preds if n not in NOT_CONTENT_ONLY), key=lambda n: results[n]["test"]["log_loss"])
    print(f"models: {', '.join(preds)}  |  reference: {ref}  |  n test: {len(y)}", flush=True)

    # ---------------- significance ----------------
    boot = S.bootstrap_table(y, preds, n_boot=args.n_boot, seed=args.seed)
    comp = S.paired_comparison(y, preds, ref, n_boot=args.n_boot, seed=args.seed)
    boot.to_csv(reports / "bootstrap_ci.csv", index=False)
    comp.to_csv(reports / f"paired_vs_{ref}.csv", index=False)

    t1 = pd.DataFrame({
        "model": boot["model"] + boot["model"].map(lambda n: " *" if n in NOT_CONTENT_ONLY else ""),
        "test log loss [95% CI]": [ci(r.log_loss, r.log_loss_lo, r.log_loss_hi) for r in boot.itertuples()],
        "accuracy [95% CI]": [ci(r.accuracy, r.accuracy_lo, r.accuracy_hi, pct=True) for r in boot.itertuples()],
        "accuracy, no ties [95% CI]": [ci(r.accuracy_no_ties, r.accuracy_no_ties_lo, r.accuracy_no_ties_hi, pct=True)
                                       for r in boot.itertuples()],
    })
    t2 = pd.DataFrame({
        "model": comp["model"],
        "Δ log loss vs ref [95% CI]": [signed(r.log_loss_diff, r.log_loss_lo, r.log_loss_hi) for r in comp.itertuples()],
        "p (log loss)": [f"{r.log_loss_p:.3f}" for r in comp.itertuples()],
        "Δ accuracy vs ref [95% CI]": [signed(r.accuracy_diff, r.accuracy_lo, r.accuracy_hi, pct=True)
                                       for r in comp.itertuples()],
        "p (accuracy)": [f"{r.accuracy_p:.3f}" for r in comp.itertuples()],
    })
    sig = [n for n, lo in zip(comp["model"], comp["log_loss_lo"]) if lo > 0]
    worse = [n for n, hi in zip(comp["model"], comp["log_loss_hi"]) if hi < 0]
    unclear = [n for n in comp["model"] if n not in sig + worse]
    summary = [f"- `{ref}` has significantly lower log loss than: {', '.join(f'`{n}`' for n in sig) or 'none'}."]
    if worse:
        summary.append(f"- Significantly better than `{ref}`: {', '.join(f'`{n}`' for n in worse)}"
                       + (" (uses model identity, not content-only)." if set(worse) <= NOT_CONTENT_ONLY else "."))
    if unclear:
        summary.append(f"- Not distinguishable from `{ref}` at the 95% level: {', '.join(f'`{n}`' for n in unclear)}.")

    (reports / "significance.md").write_text("\n".join([
        "# Are the differences between models real?", "",
        f"Test set: {len(y)} battles. {args.n_boot} bootstrap resamples of the test set; every model is scored on the "
        "same resampled rows each round, so the model differences below are *paired*. Intervals are 95% percentile "
        "intervals. `*` = uses which chatbot wrote each answer (not content-only).", "",
        "## Metrics with confidence intervals", "", md_table(t1), "",
        f"## Paired comparison against `{ref}`", "",
        "Δ = other model − reference. For log loss, Δ > 0 means the reference is better; for accuracy, Δ < 0 means "
        "the reference is better. A difference is significant when its interval does not include 0. "
        "p = two-sided bootstrap p-value for no difference.", "",
        md_table(t2), "", "**Summary**", "", *summary, "",
    ]))

    # ---------------- error analysis ----------------
    p = preds[ref]
    pc = ER.per_class(y, p)
    curve_models = [n for n in (ref, "lgbm", "embed_ids") if n in preds]
    curves = {n: ER.coverage_curve(y, preds[n]) for n in dict.fromkeys(curve_models)}
    ER.plot_coverage(curves, fig_dir / "coverage_curve.png")
    cov = curves[ref].assign(coverage=lambda d: (100 * d["coverage"]).round().astype(int).astype(str) + "%",
                             accuracy=lambda d: (100 * d["accuracy"]).round(1),
                             accuracy_no_ties=lambda d: (100 * d["accuracy_no_ties"]).round(1))
    ts = ER.tie_summary(test, y, p)
    ER.plot_tie_probability(y, p, fig_dir / f"tie_probability_{ref}.png", f"P(tie) by true outcome ({ref})")
    tq = ts["by_quintile"].assign(q=lambda d: d["q"] + 1)

    (reports / "error_analysis.md").write_text("\n".join([
        f"# Error analysis (`{ref}`, test set)", "",
        "## Per-class quality", "", md_table(pc), "",
        "`share_predicted` = how often the model picks each class as its top guess.", "",
        "## Confidence vs. accuracy", "",
        "Accuracy when the model only answers on the battles it is most confident about "
        "(3-class: highest max probability; A vs B: largest |P(A) − P(B)| among decisive battles).", "",
        "![](figures/coverage_curve.png)", "",
        md_table(cov.rename(columns={"accuracy": "accuracy %", "accuracy_no_ties": "accuracy, no ties %"}), ".1f"), "",
        "## Ties", "",
        f"- Ties are {100 * ts['tie_rate']:.1f}% of test battles.",
        f"- Mean predicted P(tie): {ts['mean_p_tie_true_ties']:.3f} on real ties vs {ts['mean_p_tie_non_ties']:.3f} "
        "on decisive battles.",
        f"- {100 * ts['share_ties_predicted_as_tie']:.1f}% of real ties get 'tie' as the top prediction; "
        f"the highest P(tie) the model ever gives is {ts['max_p_tie']:.2f}.", "",
        "Observed tie rate by quintile of predicted P(tie) (1 = lowest):", "",
        md_table(tq), "",
        f"![](figures/tie_probability_{ref}.png)", "",
        "## Most confident mistakes (English)", "",
        ER.confident_errors(test, p), "",
        "## Random real ties (English)", "",
        ER.tie_examples(test, p, seed=args.seed), "",
    ]))
    print(f"wrote {reports / 'significance.md'} and {reports / 'error_analysis.md'}")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
