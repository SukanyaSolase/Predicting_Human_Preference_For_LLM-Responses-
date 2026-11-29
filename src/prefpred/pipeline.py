"""Shared glue for the scripts: get data, split it, build feature matrices."""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import pandas as pd

from . import data as D
from .features import FeatureBuilder


def add_data_args(ap: argparse.ArgumentParser):
    ap.add_argument("--data", help="local parquet file of the raw dataset (default: download from HF)")
    ap.add_argument("--synthetic", type=int, default=0, help="use N synthetic rows instead (offline smoke test)")
    ap.add_argument("--sample", type=int, default=0, help="subsample N rows for a quick run")
    ap.add_argument("--seed", type=int, default=42)


def get_df(args) -> pd.DataFrame:
    df = D.synthetic(args.synthetic, args.seed) if args.synthetic else D.load(args.data)
    if args.sample and args.sample < len(df):
        df = df.sample(args.sample, random_state=args.seed).reset_index(drop=True)
    return df


@dataclass
class Splits:
    train: pd.DataFrame      # augmented (original + swapped)
    val: pd.DataFrame
    val_sw: pd.DataFrame
    test: pd.DataFrame
    test_sw: pd.DataFrame

    @classmethod
    def from_df(cls, df: pd.DataFrame, seed: int = 42) -> "Splits":
        s = D.split(df, seed)
        return cls(D.augment(s["train"]), s["val"], D.swap(s["val"]), s["test"], D.swap(s["test"]))

    def frames(self) -> dict[str, pd.DataFrame]:
        return dict(train=self.train, val=self.val, val_sw=self.val_sw, test=self.test, test_sw=self.test_sw)


def hand_features(sp: Splits, use_svd: bool = True) -> dict[str, pd.DataFrame]:
    fb = FeatureBuilder(use_svd=use_svd).fit(sp.train)
    return {k: fb.transform(v) for k, v in sp.frames().items()}
