"""
Central configuration for the Vietnamese Emotion Analysis project.
Supports RTX 5070 (CUDA 12.x, sm_120 Blackwell architecture).
"""
import os
import torch

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_RAW    = os.path.join(BASE_DIR, "data", "raw", "dataset.xlsx")
DATA_PROC   = os.path.join(BASE_DIR, "data", "processed")
OUT_MODELS  = os.path.join(BASE_DIR, "outputs", "models")
OUT_LOGS    = os.path.join(BASE_DIR, "outputs", "logs")
OUT_FIGURES = os.path.join(BASE_DIR, "outputs", "figures")
OUT_REPORTS = os.path.join(BASE_DIR, "outputs", "reports")

# ──────────────────────────────────────────────
# Dataset columns  (auto-detected from xlsx)
# ──────────────────────────────────────────────
TEXT_COL    = "Text"
LABEL_COL   = "Mã nhãn"     # short code: JOY, SAD, ANG, FEA, DIS, SUR, NEU
LABEL_FULL  = "Label"        # full Vietnamese label

EMOTION_LABELS = ["ANG", "DIS", "FEA", "JOY", "NEU", "SAD", "SUR"]
EMOTION_NAMES  = {
    "ANG": "Giận dữ",
    "DIS": "Ghê tởm",
    "FEA": "Sợ hãi",
    "JOY": "Hạnh phúc",
    "NEU": "Trung tính",
    "SAD": "Buồn bã",
    "SUR": "Ngạc nhiên",
}
NUM_CLASSES = len(EMOTION_LABELS)

# ──────────────────────────────────────────────
# Split ratios
# ──────────────────────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
RANDOM_SEED = 42

# ──────────────────────────────────────────────
# Device  (RTX 5070 = sm_120, CUDA 12.x)
# ──────────────────────────────────────────────
def get_device():
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        print(f"[Device] Using GPU: {name}")
        return torch.device("cuda")
    print("[Device] CUDA not available — using CPU")
    return torch.device("cpu")

DEVICE = get_device()

# ──────────────────────────────────────────────
# TF-IDF / DNN baseline
# ──────────────────────────────────────────────
TFIDF_MAX_FEATURES = 10868
TFIDF_NGRAM_RANGE  = (1, 2)

DNN_HIDDEN_DIMS  = [512, 256, 128]
DNN_DROPOUT      = 0.3
DNN_EPOCHS       = 30
DNN_BATCH_SIZE   = 64
DNN_LR           = 1e-3

# ──────────────────────────────────────────────
# XLM-R
# ──────────────────────────────────────────────
XLMR_MODEL_NAME  = "xlm-roberta-base"
XLMR_MAX_LEN     = 128
XLMR_BATCH_SIZE  = 16
XLMR_EPOCHS      = 10
XLMR_LR          = 2e-5
XLMR_WARMUP_RATIO = 0.1
XLMR_WEIGHT_DECAY = 0.01

# ──────────────────────────────────────────────
# FT-Transformer / Fusion
# ──────────────────────────────────────────────
SOCIAL_FEATURE_DIM = 7        # number of engineered features

FT_EMBED_DIM   = 64
FT_DEPTH       = 3
FT_HEADS       = 8
FT_DROPOUT     = 0.1

FUSION_HIDDEN  = 256
FUSION_DROPOUT = 0.3
FUSION_EPOCHS  = 10
FUSION_BATCH_SIZE = 16
FUSION_LR      = 2e-5

# ──────────────────────────────────────────────
# Early stopping
# ──────────────────────────────────────────────
EARLY_STOPPING_PATIENCE = 3
