"""
train_xlmr.py — Fine-tune XLM-RoBERTa for Vietnamese emotion classification.
Supports RTX 5070 (sm_120, CUDA 12.x).
"""
import os, sys, json, time
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.utils.config import (
    DATA_PROC, OUT_MODELS, OUT_LOGS,
    XLMR_MODEL_NAME, XLMR_MAX_LEN, XLMR_BATCH_SIZE,
    XLMR_EPOCHS, XLMR_LR, XLMR_WARMUP_RATIO, XLMR_WEIGHT_DECAY,
    DEVICE, NUM_CLASSES, EARLY_STOPPING_PATIENCE,
)
from src.models.xlmr_model import XLMRClassifier
from src.utils.seed import set_seed


class EmotionDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int):
        self.texts  = df["text_norm"].fillna("").tolist()
        self.labels = df["label_enc"].tolist()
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
            "label":          torch.tensor(self.labels[idx], dtype=torch.long),
        }


def train_xlmr():
    set_seed(42)
    os.makedirs(OUT_MODELS, exist_ok=True)
    os.makedirs(OUT_LOGS,   exist_ok=True)

    print(f"[XLM-R] Loading tokenizer: {XLMR_MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(XLMR_MODEL_NAME)

    train_df = pd.read_csv(os.path.join(DATA_PROC, "train.csv"))
    val_df   = pd.read_csv(os.path.join(DATA_PROC, "val.csv"))
    test_df  = pd.read_csv(os.path.join(DATA_PROC, "test.csv"))

    train_loader = DataLoader(
        EmotionDataset(train_df, tokenizer, XLMR_MAX_LEN),
        batch_size=XLMR_BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True
    )
    val_loader = DataLoader(
        EmotionDataset(val_df, tokenizer, XLMR_MAX_LEN),
        batch_size=XLMR_BATCH_SIZE, num_workers=2
    )
    test_loader = DataLoader(
        EmotionDataset(test_df, tokenizer, XLMR_MAX_LEN),
        batch_size=XLMR_BATCH_SIZE, num_workers=2
    )

    model = XLMRClassifier(
        model_name=XLMR_MODEL_NAME,
        num_classes=NUM_CLASSES,
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=XLMR_LR, weight_decay=XLMR_WEIGHT_DECAY
    )
    total_steps   = len(train_loader) * XLMR_EPOCHS
    warmup_steps  = int(total_steps * XLMR_WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimiser, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    patience_cnt  = 0
    t0 = time.time()

    print(f"[XLM-R] Training on {DEVICE} …")

    for epoch in range(1, XLMR_EPOCHS + 1):
        model.train()
        t_loss, t_correct, t_total = 0.0, 0, 0
        for batch in train_loader:
            ids   = batch["input_ids"].to(DEVICE)
            mask  = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            optimiser.zero_grad()
            logits = model(ids, mask)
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

        # Validation
        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for batch in val_loader:
                ids    = batch["input_ids"].to(DEVICE)
                mask   = batch["attention_mask"].to(DEVICE)
                labels = batch["label"].to(DEVICE)
                logits = model(ids, mask)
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
            torch.save(model.state_dict(), os.path.join(OUT_MODELS, "xlmr_best.pt"))
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= EARLY_STOPPING_PATIENCE:
                print(f"  [EarlyStopping] Stopped at epoch {epoch}")
                break

    elapsed = time.time() - t0

    # ── Test evaluation ───────────────────────────────────────────────────────
    model.load_state_dict(torch.load(os.path.join(OUT_MODELS, "xlmr_best.pt"), map_location=DEVICE))
    model.eval()
    preds_all, labels_all = [], []
    with torch.no_grad():
        for batch in test_loader:
            ids    = batch["input_ids"].to(DEVICE)
            mask   = batch["attention_mask"].to(DEVICE)
            labels = batch["label"]
            logits = model(ids, mask)
            preds_all.extend(logits.argmax(1).cpu().tolist())
            labels_all.extend(labels.tolist())

    from sklearn.metrics import accuracy_score, classification_report
    acc = accuracy_score(labels_all, preds_all)
    print(f"[XLM-R] Test Accuracy: {acc:.4f}")
    print(classification_report(labels_all, preds_all))

    history["test_acc"]      = float(acc)
    history["training_time"] = elapsed

    with open(os.path.join(OUT_LOGS, "xlmr_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    # Save tokenizer alongside model
    tokenizer.save_pretrained(os.path.join(OUT_MODELS, "xlmr_tokenizer"))

    return history, model


if __name__ == "__main__":
    train_xlmr()
