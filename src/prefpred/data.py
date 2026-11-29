"""Load, flatten, label and split the LMSYS Chatbot Arena conversations."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

REPO_ID = "lmsys/chatbot_arena_conversations"
LABELS = ["a", "b", "tie"]  # class index 0, 1, 2
WINNER_TO_LABEL = {"model_a": 0, "model_b": 1, "tie": 2, "tie (bothbad)": 2}
# Swapping A and B maps class 0 <-> 1 and keeps tie.
SWAP_PERM = [1, 0, 2]

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def _download() -> Path:
    """Download the gated parquet file (needs `hf auth login` + accepted terms)."""
    from huggingface_hub import snapshot_download

    local = snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        allow_patterns=["data/*.parquet"],
        local_dir=DATA_DIR / "raw",
    )
    files = sorted(Path(local).glob("data/*.parquet"))
    if not files:
        raise FileNotFoundError("No parquet files downloaded from " + REPO_ID)
    return files[0]


def _join_role(conv, role: str) -> str:
    parts = [m.get("content") or "" for m in conv if m.get("role") == role]
    return "\n\n".join(p.strip() for p in parts)


def flatten(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn the raw arena rows into one row per battle with plain-text columns."""
    df = pd.DataFrame(
        {
            "question_id": raw["question_id"],
            "model_a": raw["model_a"],
            "model_b": raw["model_b"],
            "prompt": [_join_role(c, "user") for c in raw["conversation_a"]],
            "response_a": [_join_role(c, "assistant") for c in raw["conversation_a"]],
            "response_b": [_join_role(c, "assistant") for c in raw["conversation_b"]],
            "n_turns": raw["turn"].astype(int),
            "language": raw["language"].fillna("unknown"),
            "winner": raw["winner"],
        }
    )
    if "toxic_chat_tag" in raw:
        df["toxic"] = [
            bool((t or {}).get("roberta-large", {}).get("flagged", False))
            if isinstance(t, dict)
            else False
            for t in raw["toxic_chat_tag"]
        ]
    df["label"] = df["winner"].map(WINNER_TO_LABEL)
    df = df.dropna(subset=["label"]).astype({"label": int})
    # Exact duplicate battles add nothing and can leak across splits.
    df = df.drop_duplicates(subset=["prompt", "response_a", "response_b", "label"])
    return df.reset_index(drop=True)


def load(path: str | Path | None = None) -> pd.DataFrame:
    """Load the flattened dataset. Caches the result to data/flat.parquet."""
    cache = DATA_DIR / "flat.parquet"
    if path is None and cache.exists():
        return pd.read_parquet(cache)
    raw = pd.read_parquet(path or _download())
    df = flatten(raw)
    if path is None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache)
    return df


def split(df: pd.DataFrame, seed: int = 42) -> dict[str, pd.DataFrame]:
    """80/10/10 split, stratified on label, grouped by prompt text."""
    groups = df["prompt"].str.strip().str.lower()
    folds = np.empty(len(df), dtype=int)
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    for k, (_, idx) in enumerate(sgkf.split(df, df["label"], groups)):
        folds[idx] = k
    return {
        "train": df[folds >= 2].reset_index(drop=True),
        "val": df[folds == 1].reset_index(drop=True),
        "test": df[folds == 0].reset_index(drop=True),
    }


def swap(df: pd.DataFrame) -> pd.DataFrame:
    """Swap the A and B sides and flip the label accordingly."""
    out = df.copy()
    out["response_a"], out["response_b"] = df["response_b"].values, df["response_a"].values
    out["model_a"], out["model_b"] = df["model_b"].values, df["model_a"].values
    out["label"] = df["label"].map(dict(enumerate(SWAP_PERM)))
    return out


def augment(df: pd.DataFrame) -> pd.DataFrame:
    """Original rows plus their swapped copies (use on train only)."""
    return pd.concat([df, swap(df)], ignore_index=True)


def synthetic(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Small fake dataset with a length/format bias, for offline tests and smoke runs."""
    rng = np.random.default_rng(seed)
    words = "the model answer data python code list result value function explain example".split()
    models = ["gpt-4", "claude-v1", "vicuna-13b", "alpaca-13b", "llama-13b"]
    strength = dict(zip(models, [1.0, 0.8, 0.3, -0.4, -0.7]))

    def text(k, fmt):
        body = " ".join(rng.choice(words, size=k))
        return ("- " + body.replace(" result ", "\n- result ")) if fmt else body

    rows = []
    for i in range(n):
        ma, mb = rng.choice(models, size=2, replace=False)
        la, lb = rng.integers(3, 200, size=2)
        fa, fb = (rng.random(2) < 0.3).astype(int)
        score = 1.2 * (np.log1p(la) - np.log1p(lb)) + 1.0 * (fa - fb) + 0.5 * (strength[ma] - strength[mb])
        p_tie = 0.3 * np.exp(-abs(score))
        u = rng.random()
        if u < p_tie:
            winner = rng.choice(["tie", "tie (bothbad)"])
        else:
            winner = "model_a" if rng.random() < 1 / (1 + np.exp(-score)) else "model_b"
        rows.append(
            dict(
                question_id=f"q{i}", model_a=ma, model_b=mb,
                prompt=f"question {i % (n // 2)} " + " ".join(rng.choice(words, size=8)),
                response_a=text(la, fa), response_b=text(lb, fb),
                n_turns=int(rng.integers(1, 3)), language="English", winner=winner, toxic=False,
            )
        )
    df = pd.DataFrame(rows)
    df["label"] = df["winner"].map(WINNER_TO_LABEL).astype(int)
    return df
