"""
predict.py — Inference pipeline for all three models.
Returns emotion label + confidence scores.
"""
import os, sys, json, pickle
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.utils.config import (
    OUT_MODELS, DATA_PROC,
    XLMR_MODEL_NAME, XLMR_MAX_LEN,
    FT_EMBED_DIM, FT_DEPTH, FT_HEADS, FT_DROPOUT,
    FUSION_HIDDEN, FUSION_DROPOUT,
    DEVICE, NUM_CLASSES, EMOTION_LABELS, EMOTION_NAMES,
    DNN_HIDDEN_DIMS, DNN_DROPOUT, TFIDF_MAX_FEATURES,
)
from src.preprocessing.clean_text import clean_text
from src.preprocessing.teencode_normalize import normalize_teencode
from src.preprocessing.social_features import extract_features, FEATURE_NAMES


# ── helpers ─────────────────────────────────────────────────────────────────
def _preprocess_text(raw: str):
    cleaned  = clean_text(raw, remove_emoji=False)
    normed   = normalize_teencode(cleaned)
    return cleaned, normed


def _get_social_feats(raw: str, meta: dict) -> np.ndarray:
    feats = np.array(extract_features(raw), dtype=np.float32)
    mins  = np.array(meta["feat_mins"], dtype=np.float32)
    maxs  = np.array(meta["feat_maxs"], dtype=np.float32)
    denom = np.where(maxs - mins == 0, 1.0, maxs - mins)
    return (feats - mins) / denom


def _load_meta():
    with open(os.path.join(DATA_PROC, "meta.json"), encoding="utf-8") as f:
        return json.load(f)


def _logits_to_result(logits: torch.Tensor, classes: list) -> dict:
    probs = F.softmax(logits, dim=-1).squeeze().cpu().numpy()
    pred_idx  = int(probs.argmax())
    pred_code = classes[pred_idx]
    return {
        "predicted_label": pred_code,
        "predicted_name":  EMOTION_NAMES.get(pred_code, pred_code),
        "confidence":      float(probs[pred_idx]),
        "probabilities":   {c: float(p) for c, p in zip(classes, probs)},
    }


# ── DNN predictor ─────────────────────────────────────────────────────────────
class DNNPredictor:
    def __init__(self):
        self.meta = _load_meta()
        self.classes = self.meta["classes"]

        with open(os.path.join(OUT_MODELS, "tfidf.pkl"), "rb") as f:
            self.tfidf = pickle.load(f)

        from src.models.dnn_tfidf import DNNClassifier
        self.model = DNNClassifier(
            input_dim=TFIDF_MAX_FEATURES,
            hidden_dims=DNN_HIDDEN_DIMS,
            num_classes=NUM_CLASSES,
            dropout=DNN_DROPOUT,
        ).to(DEVICE)
        self.model.load_state_dict(
            torch.load(os.path.join(OUT_MODELS, "dnn_best.pt"), map_location=DEVICE)
        )
        self.model.eval()

    def predict(self, text: str) -> dict:
        _, normed = _preprocess_text(text)
        X = torch.tensor(
            self.tfidf.transform([normed]).toarray(), dtype=torch.float32
        ).to(DEVICE)
        with torch.no_grad():
            logits = self.model(X)
        return _logits_to_result(logits, self.classes)


# ── XLM-R predictor ───────────────────────────────────────────────────────────
class XLMRPredictor:
    def __init__(self):
        from transformers import AutoTokenizer
        from src.models.xlmr_model import XLMRClassifier

        self.meta    = _load_meta()
        self.classes = self.meta["classes"]

        tok_path = os.path.join(OUT_MODELS, "xlmr_tokenizer")
        self.tokenizer = AutoTokenizer.from_pretrained(
            tok_path if os.path.exists(tok_path) else XLMR_MODEL_NAME
        )
        self.model = XLMRClassifier(
            model_name=XLMR_MODEL_NAME, num_classes=NUM_CLASSES
        ).to(DEVICE)
        self.model.load_state_dict(
            torch.load(os.path.join(OUT_MODELS, "xlmr_best.pt"), map_location=DEVICE)
        )
        self.model.eval()

    def predict(self, text: str) -> dict:
        _, normed = _preprocess_text(text)
        enc = self.tokenizer(
            normed, max_length=XLMR_MAX_LEN, padding="max_length",
            truncation=True, return_tensors="pt"
        )
        ids  = enc["input_ids"].to(DEVICE)
        mask = enc["attention_mask"].to(DEVICE)
        with torch.no_grad():
            logits = self.model(ids, mask)
        return _logits_to_result(logits, self.classes)


# ── Fusion predictor ──────────────────────────────────────────────────────────
class FusionPredictor:
    def __init__(self):
        from transformers import AutoTokenizer
        from src.models.fusion_model import FusionEmotionModel

        self.meta    = _load_meta()
        self.classes = self.meta["classes"]

        tok_path = os.path.join(OUT_MODELS, "fusion_tokenizer")
        self.tokenizer = AutoTokenizer.from_pretrained(
            tok_path if os.path.exists(tok_path) else XLMR_MODEL_NAME
        )
        self.feat_names = FEATURE_NAMES
        num_feats = len(self.feat_names)

        self.model = FusionEmotionModel(
            xlmr_name=XLMR_MODEL_NAME,
            num_features=num_feats,
            ft_embed_dim=FT_EMBED_DIM,
            ft_depth=FT_DEPTH,
            ft_heads=FT_HEADS,
            ft_dropout=FT_DROPOUT,
            fusion_hidden=FUSION_HIDDEN,
            fusion_dropout=FUSION_DROPOUT,
            num_classes=NUM_CLASSES,
        ).to(DEVICE)
        self.model.load_state_dict(
            torch.load(os.path.join(OUT_MODELS, "fusion_best.pt"), map_location=DEVICE)
        )
        self.model.eval()

    def predict(self, text: str) -> dict:
        _, normed = _preprocess_text(text)
        feats = _get_social_feats(text, self.meta)

        enc = self.tokenizer(
            normed, max_length=XLMR_MAX_LEN, padding="max_length",
            truncation=True, return_tensors="pt"
        )
        ids    = enc["input_ids"].to(DEVICE)
        mask   = enc["attention_mask"].to(DEVICE)
        feats_t = torch.tensor(feats, dtype=torch.float32).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            logits = self.model(ids, mask, feats_t)
        return _logits_to_result(logits, self.classes)
