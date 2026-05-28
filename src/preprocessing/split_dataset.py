"""split_dataset.py — Standalone split helper (used by preprocess.py internally)."""
import pandas as pd
from sklearn.model_selection import train_test_split


def split(df: pd.DataFrame, label_col: str = "label", seed: int = 42):
    train, tmp = train_test_split(df, test_size=0.30, stratify=df[label_col], random_state=seed)
    val, test  = train_test_split(tmp, test_size=0.50, stratify=tmp[label_col], random_state=seed)
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )
