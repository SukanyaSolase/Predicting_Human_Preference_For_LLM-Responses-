import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prefpred import data as D  # noqa: E402
from prefpred.features import FeatureBuilder  # noqa: E402
from prefpred.models import LGBM, symmetric_proba  # noqa: E402


def test_flatten_and_labels():
    raw = {
        "question_id": ["q1", "q2"], "model_a": ["m1", "m2"], "model_b": ["m2", "m1"],
        "conversation_a": [
            [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
            [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
             {"role": "user", "content": "c"}, {"role": "assistant", "content": "d"}],
        ],
        "conversation_b": [
            [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hey"}],
            [{"role": "user", "content": "a"}, {"role": "assistant", "content": "x"},
             {"role": "user", "content": "c"}, {"role": "assistant", "content": "y"}],
        ],
        "turn": [1, 2], "language": ["English", None], "winner": ["model_b", "tie (bothbad)"],
    }
    import pandas as pd

    df = D.flatten(pd.DataFrame(raw))
    assert df["label"].tolist() == [1, 2]
    assert df.loc[1, "prompt"] == "a\n\nc"
    assert df.loc[1, "response_a"] == "b\n\nd"


def test_split_grouped_and_complete():
    df = D.synthetic(1000)
    s = D.split(df)
    assert sum(len(v) for v in s.values()) == len(df)
    prompts = [set(v["prompt"].str.strip().str.lower()) for v in s.values()]
    assert not (prompts[0] & prompts[1]) and not (prompts[0] & prompts[2]) and not (prompts[1] & prompts[2])
    dist = df["label"].value_counts(normalize=True)
    assert abs(dist.sum() - 1) < 1e-9


def test_swap_flips_labels_and_features():
    df = D.synthetic(200)
    sw = D.swap(df)
    assert (sw["label"].values == np.array(D.SWAP_PERM)[df["label"].values]).all()
    assert (D.swap(sw)["response_a"] == df["response_a"]).all()
    fb = FeatureBuilder(n_svd=8).fit(df)
    X, Xs = fb.transform(df), fb.transform(sw)
    assert np.allclose(X["n_chars_diff"], -Xs["n_chars_diff"])
    assert np.allclose(X["svd0_diff"], -Xs["svd0_diff"], atol=1e-9)
    assert np.allclose(X["ab_tfidf_sim"], Xs["ab_tfidf_sim"])


def test_lgbm_beats_prior_on_synthetic():
    from sklearn.metrics import log_loss

    df = D.synthetic(3000)
    s = D.split(df)
    tr = D.augment(s["train"])
    fb = FeatureBuilder(n_svd=8).fit(tr)
    m = LGBM().fit(fb.transform(tr), tr["label"], fb.transform(s["val"]), s["val"]["label"])
    p = symmetric_proba(m, fb.transform(s["test"]), fb.transform(D.swap(s["test"])))
    prior = np.bincount(tr["label"], minlength=3) / len(tr)
    y = s["test"]["label"]
    assert np.allclose(p.sum(1), 1)
    assert log_loss(y, p, labels=[0, 1, 2]) < log_loss(y, np.tile(prior, (len(y), 1)), labels=[0, 1, 2]) - 0.02


def test_reward_features_antisymmetric_and_cached(tmp_path):
    from prefpred import reward as R

    df = D.synthetic(200)
    calls = []
    base = R.synthetic_scorer()

    def scorer(p, r):
        calls.append(len(r))
        return base(p, r)

    scorer.batch_size = 64
    cache = tmp_path / "rm.parquet"
    f = R.pair_features(df, "fake", scorer=scorer, cache_path=cache)
    fs = R.pair_features(D.swap(df), "fake", scorer=scorer, cache_path=cache)
    assert np.allclose(f["rm_diff"], -fs["rm_diff"])
    assert np.allclose(f["rm_abs_diff"], fs["rm_abs_diff"])
    n_scored = sum(calls)
    assert n_scored <= 2 * len(df)  # swapped copy was served from the cache
    R.pair_features(df, "fake", scorer=scorer, cache_path=cache)
    assert sum(calls) == n_scored


def test_bootstrap_and_paired_comparison():
    from prefpred import stats as S

    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 600)
    good = np.full((600, 3), 0.15)
    good[np.arange(600), y] = 0.7
    bad = np.full((600, 3), 1 / 3)
    t = S.bootstrap_table(y, {"good": good, "bad": bad}, n_boot=300)
    assert t.loc[0, "model"] == "good"
    assert (t["log_loss_lo"] <= t["log_loss"]).all() and (t["log_loss"] <= t["log_loss_hi"]).all()
    c = S.paired_comparison(y, {"good": good, "bad": bad}, ref="good", n_boot=300)
    assert c.loc[0, "log_loss_lo"] > 0 and c.loc[0, "log_loss_p"] < 0.01


def test_coverage_curve_monotone_on_informative_model():
    from prefpred import errors as ER

    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 1000)
    conf = rng.uniform(0.5, 1.0, 1000)
    correct = rng.random(1000) < conf
    pred = np.where(correct, y, 1 - y)
    p = np.zeros((1000, 3))
    p[np.arange(1000), pred] = conf * 0.9
    p[np.arange(1000), 1 - pred] = (1 - conf) * 0.9
    p[:, 2] = 0.1
    c = ER.coverage_curve(y, p)
    assert c["accuracy"].iloc[0] > c["accuracy"].iloc[-1]
    assert len(ER.per_class(y, p)) == 3
