"""Off-the-shelf reward-model scores as features.

A reward model (trained on separate human-preference data) gives each
(prompt, response) pair a scalar "quality" score. We score A and B separately
and feed the scores to the content models. No fine-tuning: the reward model is
used as-is, so this tests whether an independent judge of quality transfers
to Chatbot Arena votes.

Scores are cached per (prompt, response) text pair in data/reward_cache.parquet,
so swapped copies, reruns and Colab restarts don't recompute them.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

CACHE = Path(__file__).resolve().parents[2] / "data" / "reward_cache.parquet"
MODEL_NAME = "OpenAssistant/reward-model-deberta-v3-large-v2"
MAX_CHARS = 6000  # the model sees at most 512 tokens; trim very long texts before tokenizing

Scorer = Callable[[list[str], list[str]], np.ndarray]


def _key(prompt: str, response: str, model_name: str) -> str:
    return hashlib.sha1(f"{model_name}\x00{prompt}\x00{response}".encode()).hexdigest()[:24]


def _load_cache(path: Path) -> dict[str, float]:
    if path.exists():
        c = pd.read_parquet(path)
        return dict(zip(c["key"], c["score"]))
    return {}


def _save_cache(cache: dict[str, float], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    pd.DataFrame({"key": list(cache), "score": list(cache.values())}).to_parquet(tmp)
    tmp.replace(path)


def hf_scorer(model_name: str = MODEL_NAME, max_len: int = 512, batch_size: int = 16) -> Scorer:
    """Return a function scoring (prompt, response) pairs with a HF reward model."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from .embeddings import _device

    device = _device()
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, dtype=dtype).to(device).eval()

    state = {"model": model}

    @torch.no_grad()
    def score(prompts: list[str], responses: list[str]) -> np.ndarray:
        enc = tok(prompts, responses, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        out = state["model"](**enc).logits[:, 0].float().cpu().numpy()
        if not np.isfinite(out).all():  # fp16 overflow: switch to fp32 for the rest of the run
            print("[reward] non-finite scores in fp16; switching the reward model to fp32", flush=True)
            state["model"] = state["model"].float()
            out = state["model"](**enc).logits[:, 0].float().cpu().numpy()
        return out

    score.batch_size = batch_size
    return score


def score_pairs(prompts: pd.Series, responses: pd.Series, model_name: str = MODEL_NAME,
                scorer: Scorer | None = None, cache_path: Path = CACHE, batch_size: int = 16,
                save_every: int = 200) -> np.ndarray:
    """Reward score for each (prompt, response) row, using and updating the cache."""
    p = prompts.fillna("").str.slice(0, MAX_CHARS).tolist()
    r = responses.fillna("").str.slice(0, MAX_CHARS).tolist()
    keys = [_key(a, b, model_name) for a, b in zip(p, r)]
    cache = _load_cache(cache_path)

    todo: dict[str, tuple[str, str]] = {}
    for k, a, b in zip(keys, p, r):
        if k not in cache and k not in todo:
            todo[k] = (a, b)
    if todo:
        if scorer is None:
            scorer = hf_scorer(model_name, batch_size=batch_size)
        bs = getattr(scorer, "batch_size", batch_size)
        # Sort by length so each batch pads to a similar size (much faster).
        items = sorted(todo.items(), key=lambda kv: len(kv[1][0]) + len(kv[1][1]))
        n_batches = (len(items) + bs - 1) // bs
        print(f"[reward] scoring {len(items)} new pairs in {n_batches} batches", flush=True)
        for i in range(n_batches):
            chunk = items[i * bs:(i + 1) * bs]
            s = scorer([v[0] for _, v in chunk], [v[1] for _, v in chunk])
            cache.update({k: float(x) for (k, _), x in zip(chunk, s)})
            if (i + 1) % save_every == 0:
                _save_cache(cache, cache_path)
                print(f"[reward] {i + 1}/{n_batches} batches", flush=True)
        _save_cache(cache, cache_path)
    return np.array([cache[k] for k in keys], dtype=np.float32)


def pair_features(df: pd.DataFrame, model_name: str = MODEL_NAME, scorer: Scorer | None = None,
                  cache_path: Path = CACHE, batch_size: int = 16) -> pd.DataFrame:
    """Reward score of A and B, their difference, and symmetric summaries (tie signal)."""
    a = score_pairs(df["prompt"], df["response_a"], model_name, scorer, cache_path, batch_size)
    b = score_pairs(df["prompt"], df["response_b"], model_name, scorer, cache_path, batch_size)
    return pd.DataFrame({
        "rm_a": a, "rm_b": b, "rm_diff": a - b, "rm_abs_diff": np.abs(a - b),
        "rm_min": np.minimum(a, b), "rm_max": np.maximum(a, b),
    })


RM_LR_COLUMNS = ["rm_diff", "rm_abs_diff", "rm_min", "rm_max"]


def synthetic_scorer() -> Scorer:
    """Cheap offline stand-in (log length + bullet bonus) for tests and --synthetic runs."""

    def score(prompts: list[str], responses: list[str]) -> np.ndarray:
        r = pd.Series(responses)
        return (np.log1p(r.str.len()) + 0.5 * r.str.contains(r"(?m)^- ")).to_numpy(dtype=np.float32)

    score.batch_size = 256
    return score
