"""Optional: fine-tune a DeBERTa-v3 cross-encoder on [prompt] [SEP] A [SEP] B.

On an 8 GB M2 use deberta-v3-xsmall/small with a subsample; for the full data
or bigger models, run on a CUDA GPU (e.g. Colab):
    python scripts/train.py --model deberta --hf-model microsoft/deberta-v3-base
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from .data import SWAP_PERM
from .embeddings import _device


def _head_tail(ids: list[int], n: int) -> list[int]:
    if len(ids) <= n:
        return ids
    head = n // 3
    return ids[:head] + ids[-(n - head):]


class CrossEncoder:
    def __init__(self, hf_model="microsoft/deberta-v3-small", max_len=512, lr=2e-5, epochs=2,
                 batch_size=8, grad_accum=2, seed=42):
        # Token budget: 1/4 prompt, 3/8 each response (minus 4 special tokens).
        n = max_len - 4
        self.hf_model, self.max_len, self.budgets = hf_model, max_len, (n // 4, 3 * n // 8, 3 * n // 8)
        self.lr, self.epochs, self.bs, self.accum, self.seed = lr, epochs, batch_size, grad_accum, seed
        self.device = _device()
        self.tok = AutoTokenizer.from_pretrained(hf_model)

    def _encode(self, df: pd.DataFrame) -> list[list[int]]:
        cls, sep = self.tok.cls_token_id, self.tok.sep_token_id
        bp, ba, bb = self.budgets
        out = []
        enc = lambda s: self.tok(s.tolist(), add_special_tokens=False, truncation=False)["input_ids"]
        for p, a, b in zip(enc(df["prompt"]), enc(df["response_a"]), enc(df["response_b"])):
            ids = [cls] + _head_tail(p, bp) + [sep] + _head_tail(a, ba) + [sep] + _head_tail(b, bb) + [sep]
            out.append(ids[: self.max_len])
        return out

    def _loader(self, ids, labels=None, shuffle=False):
        pad = self.tok.pad_token_id
        items = list(range(len(ids)))

        def collate(batch):
            L = max(len(ids[i]) for i in batch)
            x = torch.full((len(batch), L), pad, dtype=torch.long)
            m = torch.zeros((len(batch), L), dtype=torch.long)
            for r, i in enumerate(batch):
                x[r, : len(ids[i])] = torch.tensor(ids[i])
                m[r, : len(ids[i])] = 1
            y = torch.tensor([labels[i] for i in batch]) if labels is not None else None
            return x, m, y

        return DataLoader(items, batch_size=self.bs, shuffle=shuffle, collate_fn=collate)

    def fit(self, train: pd.DataFrame, val: pd.DataFrame | None = None):
        torch.manual_seed(self.seed)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.hf_model, num_labels=3, dtype=torch.float32  # transformers 5 keeps the fp16 checkpoint dtype otherwise -> NaN with AdamW
        ).to(self.device)
        if self.device != "cuda":
            self.model.gradient_checkpointing_enable()  # trades speed for memory on MPS/CPU
        ids, y = self._encode(train), train["label"].tolist()
        dl = self._loader(ids, y, shuffle=True)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.01)
        steps = self.epochs * len(dl) // self.accum
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        for ep in range(self.epochs):
            self.model.train()
            for step, (x, m, yb) in enumerate(dl):
                out = self.model(input_ids=x.to(self.device), attention_mask=m.to(self.device), labels=yb.to(self.device))
                (out.loss / self.accum).backward()
                if (step + 1) % self.accum == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad()
                if step % 200 == 0:
                    print(f"epoch {ep} step {step}/{len(dl)} loss {out.loss.item():.4f}", flush=True)
            if val is not None:
                from sklearn.metrics import log_loss
                print(f"epoch {ep} val log loss {log_loss(val['label'], self.predict_proba(val), labels=[0,1,2]):.4f}")
        return self

    @torch.no_grad()
    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        self.model.eval()
        probs = []
        for x, m, _ in self._loader(self._encode(df)):
            logits = self.model(input_ids=x.to(self.device), attention_mask=m.to(self.device)).logits
            probs.append(torch.softmax(logits.float(), -1).cpu().numpy())
        return np.vstack(probs)

    def predict_symmetric(self, df: pd.DataFrame, df_swapped: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df) + self.predict_proba(df_swapped)[:, SWAP_PERM]) / 2
