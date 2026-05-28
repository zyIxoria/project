"""
social_features.py — Extract social-media–specific numeric features.
"""
import re
import numpy as np
import pandas as pd


_EMOJI_RE = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "]+", flags=re.UNICODE
)
_HASHTAG_RE     = re.compile(r"#\w+")
_MENTION_RE     = re.compile(r"@\w+")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")  # 3+ consecutive same char
_UPPER_RE       = re.compile(r"[A-ZÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴĐ]")


FEATURE_NAMES = [
    "text_length",
    "word_count",
    "emoji_count",
    "hashtag_count",
    "mention_count",
    "exclamation_count",
    "uppercase_count",
    "repeated_char_count",
]


def extract_features(text: str) -> list:
    """Return a list of numeric social features for one text sample."""
    if not isinstance(text, str):
        return [0.0] * len(FEATURE_NAMES)

    features = [
        len(text),                                # text_length
        len(text.split()),                        # word_count
        len(_EMOJI_RE.findall(text)),             # emoji_count
        len(_HASHTAG_RE.findall(text)),           # hashtag_count
        len(_MENTION_RE.findall(text)),           # mention_count
        text.count("!"),                          # exclamation_count
        len(_UPPER_RE.findall(text)),             # uppercase_count
        len(_REPEAT_CHAR_RE.findall(text)),       # repeated_char_count
    ]
    return features


def extract_features_df(texts) -> pd.DataFrame:
    """Extract features for a pandas Series or list of texts."""
    rows = [extract_features(t) for t in texts]
    return pd.DataFrame(rows, columns=FEATURE_NAMES)


def normalize_features(df_feat: pd.DataFrame) -> np.ndarray:
    """Min-max normalize feature matrix to [0, 1]."""
    arr = df_feat.values.astype(np.float32)
    mins = arr.min(axis=0, keepdims=True)
    maxs = arr.max(axis=0, keepdims=True)
    denom = np.where(maxs - mins == 0, 1.0, maxs - mins)
    return (arr - mins) / denom, mins, maxs


def apply_normalization(arr: np.ndarray, mins, maxs) -> np.ndarray:
    denom = np.where(maxs - mins == 0, 1.0, maxs - mins)
    return (arr.astype(np.float32) - mins) / denom
