"""Train and evaluate preference models.

Examples
    python scripts/train.py --model all                 # prior, lr, lgbm, embed, embed_ids, stack
    python scripts/train.py --model lgbm --sample 5000  # quick run
    python scripts/train.py --model deberta --sample 4000 --hf-model microsoft/deberta-v3-xsmall
    python scripts/train.py --model all --synthetic 3000  # offline smoke test
    python scripts/train.py --model reward_lr embed_rm stack   # reward-model features (GPU recommended)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prefpred import evaluate as E  # noqa: E402
from prefpred import models as M  # noqa: E402
from prefpred.features import model_identity  # noqa: E402
from prefpred.pipeline import Splits, add_data_args, get_df, hand_features  # noqa: E402

PRED_DIR = ROOT / "reports" / "preds"
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
RESULTS = REPORTS / "results.json"
BASIC = ["prior", "lr", "lgbm", "embed", "embed_ids"]
REWARD = ["reward_lr", "embed_rm"]  # need the reward model; not part of "all" (slow without a GPU)
STACK_CANDIDATES = ("lgbm", "embed", "embed_rm", "deberta")


def lr_columns(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if not (c.endswith("_a") or c.endswith("_b") or c.startswith("svd"))]


def finish(name, sp: Splits, p_val, p_test, results, desc):
    """Calibrate on val, report on test, save predictions and plots."""
    y_val, y_test = sp.val["label"].values, sp.test["label"].values
    temp = M.Temperature().fit(p_val, y_val)
    p_val_c, p_test_c = temp.transform(p_val), temp.transform(p_test)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(PRED_DIR / f"{name}_val.npy", p_val_c)
    np.save(PRED_DIR / f"{name}_test.npy", p_test_c)
    r = {
        "model": name, "description": desc, "temperature": temp.t,
        "val": E.metrics(y_val, p_val_c), "test": E.metrics(y_test, p_test_c),
        "test_uncalibrated": E.metrics(y_test, p_test),
    }
    results[name] = r
    FIG.mkdir(parents=True, exist_ok=True)
    E.plot_confusion(y_test, p_test_c, FIG / f"confusion_{name}.png", name)
    E.plot_reliability(y_test, p_test_c, FIG / f"reliability_{name}.png", name)
    E.breakdown(sp.test, p_test_c).to_csv(REPORTS / f"breakdown_{name}.csv", index=False)
    print(f"[{name}] test log loss {r['test']['log_loss']:.4f}  acc {r['test']['accuracy']:.4f}  (T={temp.t:.2f})", flush=True)


def write_markdown(results: dict):
    lines = [
        "# Results (held-out test set)", "",
        "Log loss is the main metric (lower is better). Predictions are averaged over the A/B and swapped B/A order, then temperature-calibrated on the validation set. \"Accuracy, no ties\" picks A or B on battles that had a winner (coin flip = 0.50).", "",
        "| model | description | test log loss | test accuracy | accuracy, no ties | val log loss | n test |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in sorted(results.values(), key=lambda r: r["test"]["log_loss"]):
        lines.append(
            f"| {r['model']} | {r['description']} | {r['test']['log_loss']:.4f} | {r['test']['accuracy']:.4f} "
            f"| {r['test'].get('accuracy_no_ties', float('nan')):.4f} | {r['val']['log_loss']:.4f} | {r['test']['n']} |"
        )
    (REPORTS / "results.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", default=["all"],
                    choices=BASIC + REWARD + ["deberta", "stack", "all"])
    ap.add_argument("--hf-model", default="microsoft/deberta-v3-small")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--rm-model", default=None, help="reward model for reward_lr/embed_rm (default: OpenAssistant DeBERTa-v3-large)")
    ap.add_argument("--rm-batch-size", type=int, default=16)
    add_data_args(ap)
    ap.add_argument("--out", default=None, help="reports dir (default reports/, or reports/synthetic/)")
    args = ap.parse_args()
    global PRED_DIR, REPORTS, FIG, RESULTS
    if args.out or args.synthetic:
        REPORTS = ROOT / (args.out or "reports/synthetic")
        FIG, RESULTS, PRED_DIR = REPORTS / "figures", REPORTS / "results.json", REPORTS / "preds"
    todo = BASIC + ["stack"] if "all" in args.model else args.model

    t0 = time.time()
    df = get_df(args)
    sp = Splits.from_df(df, args.seed)
    print(f"rows: {len(df)}  train(aug) {len(sp.train)}  val {len(sp.val)}  test {len(sp.test)}", flush=True)
    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    y_tr, y_val = sp.train["label"].values, sp.val["label"].values

    X = None
    if any(m in todo for m in ("lr", "lgbm", "embed", "embed_ids", "embed_rm")):
        X = hand_features(sp)
        print(f"hand features: {X['train'].shape[1]} columns ({time.time() - t0:.0f}s)", flush=True)

    if "prior" in todo:
        m = M.Prior().fit(None, y_tr)
        finish("prior", sp, m.predict_proba(sp.val), m.predict_proba(sp.test), results, "class frequencies")

    if "lr" in todo:
        cols = lr_columns(X["train"])
        m = M.logistic().fit(X["train"][cols], y_tr)
        pv = M.symmetric_proba(m, X["val"][cols], X["val_sw"][cols])
        pt = M.symmetric_proba(m, X["test"][cols], X["test_sw"][cols])
        finish("lr", sp, pv, pt, results, "logistic regression, hand-built A-B features")

    def run_lgbm(name, feats, desc):
        m = M.LGBM().fit(feats["train"], y_tr, feats["val"], y_val)
        pv = M.symmetric_proba(m, feats["val"], feats["val_sw"])
        pt = M.symmetric_proba(m, feats["test"], feats["test_sw"])
        finish(name, sp, pv, pt, results, desc)
        m.booster.save_model(str(PRED_DIR / f"{name}_booster.txt"))

    if "lgbm" in todo:
        run_lgbm("lgbm", X, "LightGBM, hand-built features + TF-IDF SVD")

    XE = None
    if any(m in todo for m in ("embed", "embed_ids", "embed_rm")):
        from prefpred.embeddings import pair_features

        XE = {k: pd.concat([X[k], pair_features(v)], axis=1) for k, v in sp.frames().items()}
        print(f"+ embeddings: {XE['train'].shape[1]} columns ({time.time() - t0:.0f}s)", flush=True)
        if "embed" in todo:
            run_lgbm("embed", XE, "LightGBM, + MiniLM sentence embeddings")
        if "embed_ids" in todo:
            counts = pd.concat([sp.train["model_a"], sp.train["model_b"]]).value_counts()
            names = counts[counts >= 20].index.tolist()
            XI = {k: pd.concat([XE[k], model_identity(v, names)], axis=1) for k, v in sp.frames().items()}
            run_lgbm("embed_ids", XI, "ablation: + model identity (not content-only)")

    if any(m in todo for m in REWARD):
        from prefpred import reward as R

        rm_name = "synthetic-scorer" if args.synthetic else (args.rm_model or R.MODEL_NAME)
        scorer = R.synthetic_scorer() if args.synthetic else None
        XR = {k: R.pair_features(v, rm_name, scorer=scorer, batch_size=args.rm_batch_size)
              for k, v in sp.frames().items()}
        print(f"reward scores ready ({time.time() - t0:.0f}s)", flush=True)
        if "reward_lr" in todo:
            cols = R.RM_LR_COLUMNS
            m = M.logistic().fit(XR["train"][cols], y_tr)
            pv = M.symmetric_proba(m, XR["val"][cols], XR["val_sw"][cols])
            pt = M.symmetric_proba(m, XR["test"][cols], XR["test_sw"][cols])
            finish("reward_lr", sp, pv, pt, results, f"logistic regression on {rm_name.split('/')[-1]} scores only (no fine-tuning)")
        if "embed_rm" in todo:
            XER = {k: pd.concat([XE[k], XR[k]], axis=1) for k in XE}
            run_lgbm("embed_rm", XER, "LightGBM, + MiniLM embeddings + reward-model scores")

    if "deberta" in todo:
        from prefpred.finetune import CrossEncoder

        ce = CrossEncoder(
            args.hf_model, max_len=args.max_len, epochs=args.epochs,
            batch_size=args.batch_size, grad_accum=args.grad_accum,
        ).fit(sp.train, sp.val)
        pv = ce.predict_symmetric(sp.val, sp.val_sw)
        pt = ce.predict_symmetric(sp.test, sp.test_sw)
        finish("deberta", sp, pv, pt, results, f"fine-tuned {args.hf_model} cross-encoder")

    if "stack" in todo:
        names = [n for n in STACK_CANDIDATES if (PRED_DIR / f"{n}_val.npy").exists() and n in results]
        if len(names) >= 2:
            pv = [np.load(PRED_DIR / f"{n}_val.npy") for n in names]
            pt = [np.load(PRED_DIR / f"{n}_test.npy") for n in names]
            w = M.blend_weights(pv, y_val)
            desc = "blend of " + ", ".join(f"{n}×{wi:.2f}" for n, wi in zip(names, w))
            finish("stack", sp, M.apply_blend(pv, w), M.apply_blend(pt, w), results, desc)
        else:
            print(f"[stack] needs at least two of {'/'.join(STACK_CANDIDATES)}; skipped")

    REPORTS.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=2))
    write_markdown(results)
    print(f"done in {time.time() - t0:.0f}s -> {REPORTS / 'results.md'}")


if __name__ == "__main__":
    main()
