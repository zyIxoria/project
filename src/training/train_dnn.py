"""
train_dnn.py — Train the TF-IDF → DNN baseline.
"""
import os, sys, json, pickle, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.utils.config import (
    DATA_PROC, OUT_MODELS, OUT_LOGS,
    TFIDF_MAX_FEATURES, TFIDF_NGRAM_RANGE,
    DNN_HIDDEN_DIMS, DNN_DROPOUT, DNN_EPOCHS,
    DNN_BATCH_SIZE, DNN_LR, DEVICE, NUM_CLASSES,
    EARLY_STOPPING_PATIENCE,
)
from src.models.dnn_tfidf import DNNClassifier
from src.utils.seed import set_seed

import pandas as pd


def _make_tensor_dataset(X_sparse, y_arr):
    X = torch.tensor(X_sparse.toarray(), dtype=torch.float32)
    y = torch.tensor(y_arr, dtype=torch.long)
    return TensorDataset(X, y)


def train_dnn():
    set_seed(42)
    os.makedirs(OUT_MODELS, exist_ok=True)
    os.makedirs(OUT_LOGS,   exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    train_df = pd.read_csv(os.path.join(DATA_PROC, "train.csv"))
    val_df   = pd.read_csv(os.path.join(DATA_PROC, "val.csv"))
    test_df  = pd.read_csv(os.path.join(DATA_PROC, "test.csv"))

    # ── TF-IDF ────────────────────────────────────────────────────────────────
    print("[DNN] Fitting TF-IDF …")
    tfidf = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        analyzer="word",
        sublinear_tf=True,
    )
    X_train = tfidf.fit_transform(train_df["text_norm"].fillna(""))
    X_val   = tfidf.transform(val_df["text_norm"].fillna(""))
    X_test  = tfidf.transform(test_df["text_norm"].fillna(""))

    y_train = train_df["label_enc"].values
    y_val   = val_df["label_enc"].values
    y_test  = test_df["label_enc"].values

    # Save vectoriser
    with open(os.path.join(OUT_MODELS, "tfidf.pkl"), "wb") as f:
        pickle.dump(tfidf, f)

    # ── DataLoaders ────────────────────────────────────────────────────────────
    train_ds = _make_tensor_dataset(X_train, y_train)
    val_ds   = _make_tensor_dataset(X_val,   y_val)
    test_ds  = _make_tensor_dataset(X_test,  y_test)

    train_loader = DataLoader(train_ds, batch_size=DNN_BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=DNN_BATCH_SIZE)
    test_loader  = DataLoader(test_ds,  batch_size=DNN_BATCH_SIZE)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = DNNClassifier(
        input_dim=X_train.shape[1],
        hidden_dims=DNN_HIDDEN_DIMS,
        num_classes=NUM_CLASSES,
        dropout=DNN_DROPOUT,
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimiser = torch.optim.AdamW(model.parameters(), lr=DNN_LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=DNN_EPOCHS)

    # ── Training loop ─────────────────────────────────────────────────────────
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    patience_cnt  = 0

    print(f"[DNN] Training for up to {DNN_EPOCHS} epochs on {DEVICE} …")
    t0 = time.time()

    for epoch in range(1, DNN_EPOCHS + 1):
        # Train
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
            optimiser.zero_grad()
            logits = model(Xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimiser.step()
            total_loss += loss.item() * yb.size(0)
            correct    += (logits.argmax(1) == yb).sum().item()
            total      += yb.size(0)
        train_loss = total_loss / total
        train_acc  = correct / total

        # Validate
        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for Xb, yb in val_loader:
                Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
                logits = model(Xb)
                v_loss    += criterion(logits, yb).item() * yb.size(0)
                v_correct += (logits.argmax(1) == yb).sum().item()
                v_total   += yb.size(0)
        val_loss = v_loss / v_total
        val_acc  = v_correct / v_total

        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(f"  Epoch {epoch:03d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}"
              f"  train_acc={train_acc:.4f}  val_acc={val_acc:.4f}")

        # Save best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(OUT_MODELS, "dnn_best.pt"))
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= EARLY_STOPPING_PATIENCE:
                print(f"  [EarlyStopping] No improvement for {EARLY_STOPPING_PATIENCE} epochs.")
                break

    elapsed = time.time() - t0
    print(f"[DNN] Training done in {elapsed:.1f}s")

    # ── Evaluate on test set ─────────────────────────────────────────────────
    model.load_state_dict(torch.load(os.path.join(OUT_MODELS, "dnn_best.pt"), map_location=DEVICE))
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for Xb, yb in test_loader:
            Xb = Xb.to(DEVICE)
            preds = model(Xb).argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(yb.numpy())

    from sklearn.metrics import accuracy_score, classification_report
    acc = accuracy_score(all_labels, all_preds)
    print(f"[DNN] Test Accuracy: {acc:.4f}")
    print(classification_report(all_labels, all_preds))

    # Save history + metadata
    history["test_acc"]      = float(acc)
    history["training_time"] = elapsed
    with open(os.path.join(OUT_LOGS, "dnn_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    return history, model


if __name__ == "__main__":
    train_dnn()
