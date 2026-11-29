"""Sentence-transformer embeddings for prompt and responses, cached on disk."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path(__file__).resolve().parents[2] / "data" / "emb_cache"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_CHARS = 2000  # MiniLM truncates at 256 tokens anyway


def _device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


_model = None


def encode(texts: pd.Series, model_name: str = MODEL_NAME, batch_size: int = 64) -> np.ndarray:
    """Encode texts (L2-normalised), caching by content hash."""
    global _model
    texts = texts.fillna("").str.slice(0, MAX_CHARS).tolist()
    key = hashlib.sha1(("\x00".join(texts) + model_name).encode()).hexdigest()[:16]
    path = CACHE / f"{key}.npy"
    if path.exists():
        return np.load(path)
    if _model is None or _model[0] != model_name:
        from sentence_transformers import SentenceTransformer

        _model = (model_name, SentenceTransformer(model_name, device=_device()))
    emb = _model[1].encode(
        texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, emb)
    return emb


def pair_features(df: pd.DataFrame, model_name: str = MODEL_NAME) -> pd.DataFrame:
    """emb_A-emb_B, emb_A*emb_B and prompt/response cosine similarities."""
    p = encode(df["prompt"], model_name)
    a = encode(df["response_a"], model_name)
    b = encode(df["response_b"], model_name)
    d = a - b
    m = a * b
    cols = {f"emb_diff{i}": d[:, i] for i in range(d.shape[1])}
    cols.update({f"emb_prod{i}": m[:, i] for i in range(m.shape[1])})
    cos_pa, cos_pb = (p * a).sum(1), (p * b).sum(1)
    cols.update(
        emb_cos_pa=cos_pa, emb_cos_pb=cos_pb, emb_cos_diff=cos_pa - cos_pb, emb_cos_ab=(a * b).sum(1)
    )
    return pd.DataFrame(cols)
