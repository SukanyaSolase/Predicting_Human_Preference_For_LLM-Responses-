"""Hand-built features for each response, combined as A, B and A-B columns."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

REFUSAL_RE = re.compile(
    r"\b(?:i'?m sorry|i am sorry|i apologi[sz]e|as an ai|as a language model|i cannot|i can'?t"
    r"|i'?m not able to|i am unable|i'?m unable|not appropriate|i do not have|i don'?t have)\b",
    re.I,
)
HEDGE_RE = re.compile(r"\b(?:however|it depends|might|may|possibly|generally|typically|note that)\b", re.I)
EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
VOWEL_GROUPS_RE = re.compile(r"[aeiouy]+", re.I)
WORD_RE = re.compile(r"\w+")


def _syllables(word: str) -> int:
    return max(1, len(VOWEL_GROUPS_RE.findall(word)))


def _readability(text: str) -> tuple[float, float, float, float]:
    """Flesch reading ease, mean sentence length, mean word length, type/token ratio."""
    words = WORD_RE.findall(text)
    if not words:
        return 0.0, 0.0, 0.0, 0.0
    sentences = max(1, len(re.findall(r"[.!?]+(\s|$)", text)))
    syl = sum(_syllables(w) for w in words[:2000])
    n = min(len(words), 2000)
    flesch = 206.835 - 1.015 * (n / sentences) - 84.6 * (syl / n)
    return (
        float(np.clip(flesch, -100, 130)),
        len(words) / sentences,
        float(np.mean([len(w) for w in words])),
        len({w.lower() for w in words}) / len(words),
    )


def response_features(s: pd.Series) -> pd.DataFrame:
    """Per-response surface features, vectorised where possible."""
    s = s.fillna("")
    f = pd.DataFrame(index=s.index)
    f["n_chars"] = s.str.len()
    f["n_words"] = s.str.count(r"\w+")
    f["n_lines"] = s.str.count("\n") + 1
    f["n_paragraphs"] = s.str.count(r"\n\s*\n") + 1
    f["n_headers"] = s.str.count(r"(?m)^\s*#{1,6}\s")
    f["n_bullets"] = s.str.count(r"(?m)^\s*[-*•]\s")
    f["n_numbered"] = s.str.count(r"(?m)^\s*\d+[.)]\s")
    f["n_code_blocks"] = s.str.count("```") // 2
    f["n_inline_code"] = s.str.count(r"`[^`\n]+`")
    f["n_bold"] = s.str.count(r"\*\*[^*]+\*\*")
    f["n_questions"] = s.str.count(r"\?")
    f["n_exclaims"] = s.str.count("!")
    f["n_urls"] = s.str.count(r"https?://")
    f["n_digits"] = s.str.count(r"\d")
    f["n_emoji"] = s.str.count(EMOJI_RE.pattern)
    f["refusal"] = s.str.contains(REFUSAL_RE, regex=True).astype(int)
    f["n_hedges"] = s.str.count(HEDGE_RE.pattern, flags=re.I)
    f["is_empty"] = (s.str.strip().str.len() == 0).astype(int)
    read = np.array([_readability(t) for t in s], dtype=float).reshape(-1, 4)
    f["flesch"], f["avg_sent_len"], f["avg_word_len"], f["ttr"] = read.T
    f["log_chars"] = np.log1p(f["n_chars"])
    return f


def _word_overlap(prompts: pd.Series, resps: pd.Series) -> np.ndarray:
    out = np.zeros(len(prompts))
    for i, (p, r) in enumerate(zip(prompts, resps)):
        pw = {w.lower() for w in WORD_RE.findall(p)}
        if pw:
            rw = {w.lower() for w in WORD_RE.findall(r)}
            out[i] = len(pw & rw) / len(pw)
    return out


class FeatureBuilder:
    """Fit TF-IDF/SVD on train, then build the full feature matrix for any split.

    Columns per base feature: `<f>_a`, `<f>_b`, `<f>_diff` (A-B). Symmetric
    pair features (A-B similarity, prompt stats) appear once.
    """

    def __init__(self, n_svd: int = 32, use_svd: bool = True, seed: int = 42):
        self.n_svd = n_svd
        self.use_svd = use_svd
        self.seed = seed

    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        corpus = pd.concat([df["prompt"], df["response_a"], df["response_b"]]).fillna("")
        self.tfidf = TfidfVectorizer(
            max_features=50_000, ngram_range=(1, 2), min_df=3, sublinear_tf=True
        ).fit(corpus)
        if self.use_svd:
            resp = self.tfidf.transform(pd.concat([df["response_a"], df["response_b"]]).fillna(""))
            k = min(self.n_svd, resp.shape[1] - 1)
            self.svd = TruncatedSVD(n_components=k, random_state=self.seed).fit(resp)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        fa = response_features(df["response_a"]).reset_index(drop=True)
        fb = response_features(df["response_b"]).reset_index(drop=True)
        tp = normalize(self.tfidf.transform(df["prompt"].fillna("")))
        ta = normalize(self.tfidf.transform(df["response_a"].fillna("")))
        tb = normalize(self.tfidf.transform(df["response_b"].fillna("")))
        fa["tfidf_sim_prompt"] = np.asarray(tp.multiply(ta).sum(1)).ravel()
        fb["tfidf_sim_prompt"] = np.asarray(tp.multiply(tb).sum(1)).ravel()
        fa["word_overlap_prompt"] = _word_overlap(df["prompt"], df["response_a"])
        fb["word_overlap_prompt"] = _word_overlap(df["prompt"], df["response_b"])

        cols = {}
        for c in fa.columns:
            cols[f"{c}_a"] = fa[c].values
            cols[f"{c}_b"] = fb[c].values
            cols[f"{c}_diff"] = fa[c].values - fb[c].values
        X = pd.DataFrame(cols)
        X["len_ratio"] = (fa["n_chars"] + 1) / (fb["n_chars"] + 1)
        X["log_len_ratio"] = np.log(X["len_ratio"])
        # Symmetric features: help the model decide between "winner" and "tie".
        X["ab_tfidf_sim"] = np.asarray(ta.multiply(tb).sum(1)).ravel()
        X["abs_log_len_diff"] = np.abs(fa["log_chars"] - fb["log_chars"]).values
        X["both_refuse"] = (fa["refusal"] & fb["refusal"]).values
        X["prompt_chars"] = df["prompt"].fillna("").str.len().values
        X["prompt_log_chars"] = np.log1p(X["prompt_chars"])
        X["n_turns"] = df["n_turns"].values
        if self.use_svd:
            sa, sb = self.svd.transform(ta), self.svd.transform(tb)
            for i in range(sa.shape[1]):
                X[f"svd{i}_diff"] = sa[:, i] - sb[:, i]
        return X

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


def model_identity(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """+1 for the model on side A, -1 for side B (antisymmetric one-hot)."""
    out = pd.DataFrame(0, index=range(len(df)), columns=[f"m_{m}" for m in models], dtype=np.int8)
    for side, sign in (("model_a", 1), ("model_b", -1)):
        for i, m in enumerate(df[side].values):
            if m in models:
                out.iat[i, models.index(m)] += sign
    return out
