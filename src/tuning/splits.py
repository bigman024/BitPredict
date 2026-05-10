from __future__ import annotations

import pandas as pd


def split_data(
    df: pd.DataFrame,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a time-series DataFrame chronologically into train / val / test.

    No random shuffling — time order is preserved.
    test_frac = 1 - train_frac - val_frac (the remainder).

    Returns:
        (train_df, val_df, test_df)  — non-overlapping, in order
    """
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    train = df.iloc[:train_end].copy()
    val = df.iloc[train_end:val_end].copy()
    test = df.iloc[val_end:].copy()

    return train, val, test


def print_split_summary(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> None:
    total = len(train) + len(val) + len(test)
    for name, split in [("Train", train), ("Val  ", val), ("Test ", test)]:
        pct = len(split) / total * 100
        print(
            f"  {name}: {split.index[0].date()} → {split.index[-1].date()}"
            f"  n={len(split)}  ({pct:.0f}%)"
        )
