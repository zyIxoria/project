"""
train_fusion.py — Train the proposed Fusion model:
  Teencode-normalised XLM-R + FT-Transformer(social features).
Supports RTX 5070 (sm_120, CUDA 12.x).
"""
import os, sys, json, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.utils.config import (
    DATA_PROC, OUT_MODELS, OUT_LOGS,
    XLMR_MODEL_NAME, XLMR_MAX_LEN,
    FT_EMBED_DIM, FT_DEPTH, FT_HEADS, FT_DROPOUT,
    FUSION_HIDDEN, FUSION_DROPOUT, FUSION_EPOCHS,
    FUSION_BATCH_SIZE, FUSION_LR,
    DEVICE, NUM_CLASSES, SOCIAL_FEATURE_DIM,
    EARLY_STOPPING_PATIENCE, XLMR_WEIGHT_DECAY, XLMR_WARMUP_RATIO,
)
from src.models.fusion_model import FusionEmotionModel
from src.preprocessing.social_features import FEATURE_NAMES
from src.utils.seed import set_seed


class FusionDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int, feat_names: list):
        self.texts  = df["text_norm"].fillna("").tolist()
        self.labels = df["label_enc"].tolist()
        self.feats  = df[feat_names].values.astype(np.float32)
        self.tok    = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tok(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "social_feats":   torch.tensor(self.feats[idx], dtype=torch.float32),
            "label":          torch.tensor(self.labels[idx], dtype=torch.long),
        }


def train_fusion():
    set_seed(42)
    os.makedirs(OUT_MODELS, exist_ok=True)
    os.makedirs(OUT_LOGS,   exist_ok=True)

    print(f"[Fusion] Loading tokenizer: {XLMR_MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(XLMR_MODEL_NAME)

    train_df = pd.read_csv(os.path.join(DATA_PROC, "train.csv"))
    val_df   = pd.read_csv(os.path.join(DATA_PROC, "val.csv"))
    test_df  = pd.read_csv(os.path.join(DATA_PROC, "test.csv"))

    # actual social feature count from dataset columns
    actual_feat_names = [n for n in FEATURE_NAMES if n in train_df.columns]
    num_feats = len(actual_feat_names)
    print(f"[Fusion] Using {num_feats} social features: {actual_feat_names}")

    train_loader = DataLoader(
        FusionDataset(train_df, tokenizer, XLMR_MAX_LEN, actual_feat_names),
        batch_size=FUSION_BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True
    )
    val_loader = DataLoader(
        FusionDataset(val_df, tokenizer, XLMR_MAX_LEN, actual_feat_names),
        batch_size=FUSION_BATCH_SIZE, num_workers=2
    )
    test_loader = DataLoader(
        FusionDataset(test_df, tokenizer, XLMR_MAX_LEN, actual_feat_names),
        batch_size=FUSION_BATCH_SIZE, num_workers=2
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

    criterion = nn.CrossEntropyLoss()
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=FUSION_LR, weight_decay=XLMR_WEIGHT_DECAY
    )
    total_steps  = len(train_loader) * FUSION_EPOCHS
    warmup_steps = int(total_steps * XLMR_WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimiser, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    patience_cnt  = 0
    t0 = time.time()

    print(f"[Fusion] Training on {DEVICE} …")

    for epoch in range(1, FUSION_EPOCHS + 1):
        model.train()
        t_loss, t_correct, t_total = 0.0, 0, 0
        for batch in train_loader:
            ids    = batch["input_ids"].to(DEVICE)
            mask   = batch["attention_mask"].to(DEVICE)
            feats  = batch["social_feats"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            optimiser.zero_grad()
            logits = model(ids, mask, feats)
            loss   = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            scheduler.step()

            t_loss    += loss.item() * labels.size(0)
            t_correct += (logits.argmax(1) == labels).sum().item()
            t_total   += labels.size(0)

        train_loss = t_loss / t_total
        train_acc  = t_correct / t_total

        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for batch in val_loader:
                ids    = batch["input_ids"].to(DEVICE)
                mask   = batch["attention_mask"].to(DEVICE)
                feats  = batch["social_feats"].to(DEVICE)
                labels = batch["label"].to(DEVICE)
                logits = model(ids, mask, feats)
                v_loss    += criterion(logits, labels).item() * labels.size(0)
                v_correct += (logits.argmax(1) == labels).sum().item()
                v_total   += labels.size(0)

        val_loss = v_loss / v_total
        val_acc  = v_correct / v_total

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(f"  Epoch {epoch:02d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}"
              f"  val_acc={val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(OUT_MODELS, "fusion_best.pt"))
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= EARLY_STOPPING_PATIENCE:
                print(f"  [EarlyStopping] Stopped at epoch {epoch}")
                break

    elapsed = time.time() - t0

    # ── Test ─────────────────────────────────────────────────────────────────
    model.load_state_dict(torch.load(os.path.join(OUT_MODELS, "fusion_best.pt"), map_location=DEVICE))
    model.eval()
    preds_all, labels_all = [], []
    with torch.no_grad():
        for batch in test_loader:
            ids    = batch["input_ids"].to(DEVICE)
            mask   = batch["attention_mask"].to(DEVICE)
            feats  = batch["social_feats"].to(DEVICE)
            labels = batch["label"]
            logits = model(ids, mask, feats)
            preds_all.extend(logits.argmax(1).cpu().tolist())
            labels_all.extend(labels.tolist())

    from sklearn.metrics import accuracy_score, classification_report
    acc = accuracy_score(labels_all, preds_all)
    print(f"[Fusion] Test Accuracy: {acc:.4f}")
    print(classification_report(labels_all, preds_all))

    history["test_acc"]      = float(acc)
    history["training_time"] = elapsed
    history["num_features"]  = num_feats

    with open(os.path.join(OUT_LOGS, "fusion_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    # Save tokenizer
    tokenizer.save_pretrained(os.path.join(OUT_MODELS, "fusion_tokenizer"))

    return history, model


if __name__ == "__main__":
    train_fusion()
