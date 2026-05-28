"""
preprocess.py — Full preprocessing pipeline.
Reads raw xlsx → cleans → normalises teencode → encodes labels → saves CSVs.
"""
import os
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.utils.config import (
    DATA_RAW, DATA_PROC, TEXT_COL, LABEL_COL,
    EMOTION_LABELS, RANDOM_SEED,
)
from src.preprocessing.clean_text import clean_text
from src.preprocessing.teencode_normalize import normalize_teencode
from src.preprocessing.social_features import extract_features_df, normalize_features, apply_normalization
from src.utils.seed import set_seed


def run_preprocessing(save: bool = True) -> dict:
    """
    Returns a dict with keys:
      train_df, val_df, test_df,
      label_encoder, feat_mins, feat_maxs
    """
    set_seed(RANDOM_SEED)
    os.makedirs(DATA_PROC, exist_ok=True)

    # ── 1. Load ──────────────────────────────────────────────────────────────
    print("[Preprocess] Loading dataset …")
    df = pd.read_excel(DATA_RAW)
    print(f"  Loaded {len(df)} rows, columns: {df.columns.tolist()}")

    # ── 2. Keep relevant columns ─────────────────────────────────────────────
    df = df[[TEXT_COL, LABEL_COL]].dropna().reset_index(drop=True)
    df.columns = ["text_raw", "label"]

    # ── 3. Clean text ────────────────────────────────────────────────────────
    print("[Preprocess] Cleaning text …")
    df["text_clean"] = df["text_raw"].apply(lambda t: clean_text(t, remove_emoji=False))

    # ── 4. Teencode normalisation ────────────────────────────────────────────
    print("[Preprocess] Normalising teencode …")
    df["text_norm"] = df["text_clean"].apply(normalize_teencode)

    # ── 5. Social features (on raw text to preserve emoji/hashtag counts) ───
    print("[Preprocess] Extracting social features …")
    feat_df = extract_features_df(df["text_raw"])
    df = pd.concat([df.reset_index(drop=True), feat_df], axis=1)

    # ── 6. Label encoding ────────────────────────────────────────────────────
    le = LabelEncoder()
    le.classes_ = np.array(sorted(df["label"].unique()))
    df["label_enc"] = le.transform(df["label"])
    print(f"  Classes: {le.classes_.tolist()}")

    # ── 7. Train / Val / Test split (stratified) ─────────────────────────────
    from sklearn.model_selection import train_test_split
    train_df, tmp_df = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=RANDOM_SEED
    )
    val_df, test_df = train_test_split(
        tmp_df, test_size=0.50, stratify=tmp_df["label"], random_state=RANDOM_SEED
    )
    train_df = train_df.reset_index(drop=True)
    val_df   = val_df.reset_index(drop=True)
    test_df  = test_df.reset_index(drop=True)
    print(f"  Split — train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")

    # ── 8. Normalise social features (fit on train only) ─────────────────────
    from src.preprocessing.social_features import FEATURE_NAMES
    feat_norm, feat_mins, feat_maxs = normalize_features(train_df[FEATURE_NAMES])
    train_df[FEATURE_NAMES] = feat_norm
    val_df[FEATURE_NAMES]   = apply_normalization(val_df[FEATURE_NAMES].values, feat_mins, feat_maxs)
    test_df[FEATURE_NAMES]  = apply_normalization(test_df[FEATURE_NAMES].values, feat_mins, feat_maxs)

    # ── 9. Save ───────────────────────────────────────────────────────────────
    if save:
        train_df.to_csv(os.path.join(DATA_PROC, "train.csv"), index=False)
        val_df.to_csv(os.path.join(DATA_PROC, "val.csv"),     index=False)
        test_df.to_csv(os.path.join(DATA_PROC, "test.csv"),   index=False)

        with open(os.path.join(DATA_PROC, "label_encoder.pkl"), "wb") as f:
            pickle.dump(le, f)

        meta = {
            "feat_mins": feat_mins.tolist(),
            "feat_maxs": feat_maxs.tolist(),
            "classes":   le.classes_.tolist(),
        }
        with open(os.path.join(DATA_PROC, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        print("[Preprocess] Saved to", DATA_PROC)

    return dict(
        train_df=train_df, val_df=val_df, test_df=test_df,
        label_encoder=le,
        feat_mins=feat_mins, feat_maxs=feat_maxs,
    )


if __name__ == "__main__":
    run_preprocessing()
