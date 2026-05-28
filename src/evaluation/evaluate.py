"""
evaluate.py — Evaluate all three models and produce comparison JSON.
"""
import os, sys, json, pickle, time
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.utils.config import (
    DATA_PROC, OUT_MODELS, OUT_LOGS, OUT_REPORTS,
    XLMR_MODEL_NAME, XLMR_MAX_LEN, XLMR_BATCH_SIZE,
    DEVICE, NUM_CLASSES,
)
from src.evaluation.metrics import compute_metrics
from src.preprocessing.social_features import FEATURE_NAMES


def _count_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ── DNN Evaluation ────────────────────────────────────────────────────────────
def eval_dnn(test_df: pd.DataFrame) -> dict:
    from torch.utils.data import TensorDataset, DataLoader
    from src.models.dnn_tfidf import DNNClassifier
    from src.utils.config import DNN_HIDDEN_DIMS, DNN_DROPOUT, TFIDF_MAX_FEATURES

    print("[Eval] Loading DNN …")
    with open(os.path.join(OUT_MODELS, "tfidf.pkl"), "rb") as f:
        tfidf = pickle.load(f)

    X = torch.tensor(tfidf.transform(test_df["text_norm"].fillna("")).toarray(), dtype=torch.float32)
    y = torch.tensor(test_df["label_enc"].values, dtype=torch.long)
    loader = DataLoader(TensorDataset(X, y), batch_size=128)

    model = DNNClassifier(
        input_dim=TFIDF_MAX_FEATURES,
        hidden_dims=DNN_HIDDEN_DIMS,
        num_classes=NUM_CLASSES,
        dropout=DNN_DROPOUT,
    ).to(DEVICE)
    model.load_state_dict(torch.load(os.path.join(OUT_MODELS, "dnn_best.pt"), map_location=DEVICE))
    model.eval()

    preds, labels = [], []
    t0 = time.time()
    with torch.no_grad():
        for Xb, yb in loader:
            preds.extend(model(Xb.to(DEVICE)).argmax(1).cpu().tolist())
            labels.extend(yb.tolist())
    inf_time = (time.time() - t0) / len(labels) * 1000   # ms/sample

    m = compute_metrics(labels, preds)
    m["inference_ms_per_sample"] = round(inf_time, 4)
    m["num_params"] = _count_params(model)
    return m


# ── XLM-R Evaluation ─────────────────────────────────────────────────────────
def eval_xlmr(test_df: pd.DataFrame) -> dict:
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer
    from src.models.xlmr_model import XLMRClassifier
    from src.training.train_xlmr import EmotionDataset

    print("[Eval] Loading XLM-R …")
    tok_path = os.path.join(OUT_MODELS, "xlmr_tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(
        tok_path if os.path.exists(tok_path) else XLMR_MODEL_NAME
    )
    loader = DataLoader(
        EmotionDataset(test_df, tokenizer, XLMR_MAX_LEN),
        batch_size=XLMR_BATCH_SIZE
    )

    model = XLMRClassifier(model_name=XLMR_MODEL_NAME, num_classes=NUM_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load(os.path.join(OUT_MODELS, "xlmr_best.pt"), map_location=DEVICE))
    model.eval()

    preds, labels = [], []
    t0 = time.time()
    with torch.no_grad():
        for batch in loader:
            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            preds.extend(model(ids, mask).argmax(1).cpu().tolist())
            labels.extend(batch["label"].tolist())
    inf_time = (time.time() - t0) / len(labels) * 1000

    m = compute_metrics(labels, preds)
    m["inference_ms_per_sample"] = round(inf_time, 4)
    m["num_params"] = _count_params(model)
    return m


# ── Fusion Evaluation ─────────────────────────────────────────────────────────
def eval_fusion(test_df: pd.DataFrame) -> dict:
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer
    from src.models.fusion_model import FusionEmotionModel
    from src.training.train_fusion import FusionDataset
    from src.utils.config import (
        FT_EMBED_DIM, FT_DEPTH, FT_HEADS, FT_DROPOUT,
        FUSION_HIDDEN, FUSION_DROPOUT, FUSION_BATCH_SIZE,
    )

    print("[Eval] Loading Fusion …")
    tok_path = os.path.join(OUT_MODELS, "fusion_tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(
        tok_path if os.path.exists(tok_path) else XLMR_MODEL_NAME
    )
    actual_feat_names = [n for n in FEATURE_NAMES if n in test_df.columns]
    num_feats = len(actual_feat_names)

    loader = DataLoader(
        FusionDataset(test_df, tokenizer, XLMR_MAX_LEN, actual_feat_names),
        batch_size=FUSION_BATCH_SIZE
    )

    model = FusionEmotionModel(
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
    model.load_state_dict(torch.load(os.path.join(OUT_MODELS, "fusion_best.pt"), map_location=DEVICE))
    model.eval()

    preds, labels = [], []
    t0 = time.time()
    with torch.no_grad():
        for batch in loader:
            ids   = batch["input_ids"].to(DEVICE)
            mask  = batch["attention_mask"].to(DEVICE)
            feats = batch["social_feats"].to(DEVICE)
            preds.extend(model(ids, mask, feats).argmax(1).cpu().tolist())
            labels.extend(batch["label"].tolist())
    inf_time = (time.time() - t0) / len(labels) * 1000

    m = compute_metrics(labels, preds)
    m["inference_ms_per_sample"] = round(inf_time, 4)
    m["num_params"] = _count_params(model)
    return m


def run_evaluation():
    os.makedirs(OUT_REPORTS, exist_ok=True)
    test_df = pd.read_csv(os.path.join(DATA_PROC, "test.csv"))

    results = {}
    for name, fn in [("DNN+TF-IDF", eval_dnn), ("XLM-R", eval_xlmr), ("Fusion", eval_fusion)]:
        try:
            r = fn(test_df)
            results[name] = r
            print(f"[{name}] accuracy={r['accuracy']:.4f}  f1={r['f1']:.4f}")
        except FileNotFoundError as e:
            print(f"[{name}] Model not found, skipping. ({e})")

    with open(os.path.join(OUT_REPORTS, "comparison.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("[Eval] Saved comparison.json")
    return results


if __name__ == "__main__":
    run_evaluation()
