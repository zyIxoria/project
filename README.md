# 🧠 Phân Tích Cảm Xúc Mạng Xã Hội — Deep Learning NLP

> **Ứng dụng học sâu trong phân tích cảm xúc của người dùng trên mạng xã hội**
> Tiếng Việt · PyTorch · XLM-RoBERTa · FT-Transformer · Streamlit

---

## 📋 Giới Thiệu

Hệ thống phân tích cảm xúc tiếng Việt từ văn bản mạng xã hội sử dụng 3 kiến trúc:

| Mô hình | Mô tả |
|---------|-------|
| **DNN + TF-IDF** | Baseline: TF-IDF (20K features) → DNN [512→256→128] |
| **XLM-R** | Fine-tune xlm-roberta-base cho phân loại cảm xúc |
| **Fusion (Đề xuất)** | Teencode Norm + XLM-R [CLS] ⊕ FT-Transformer(social features) |

**Dataset:** 2,726 mẫu · 7 nhãn cảm xúc · Tiếng Việt MXH (teencode/slang)

---

## 🏷️ Nhãn Cảm Xúc

| Mã | Tên | Emoji |
|----|-----|-------|
| ANG | Giận dữ | 😡 |
| DIS | Ghê tởm | 🤢 |
| FEA | Sợ hãi | 😱 |
| JOY | Hạnh phúc | 😄 |
| NEU | Trung tính | 😐 |
| SAD | Buồn bã | 😢 |
| SUR | Ngạc nhiên | 😲 |

---

## 🏗️ Kiến Trúc Mô Hình Đề Xuất (Fusion)

```
Input Text (tiếng Việt + teencode)
       ↓
Chuẩn hóa Teencode (80+ quy tắc)
       ↓                          Social Features (8 features)
XLM-R Encoder                           ↓
       ↓                   FT-Transformer (depth=3, heads=8)
[CLS] Embedding (768d)                  ↓
       ↓                    Tabular Embedding (64d)
       └────────── Concatenation (832d) ─┘
                         ↓
                   Dense(256) + GELU
                         ↓
                     Dropout(0.3)
                         ↓
                   Linear(7) → Softmax
```

---

## 🖥️ Yêu Cầu Hệ Thống

- **GPU:** NVIDIA RTX 5070 (sm_120, Blackwell) hoặc tốt hơn
- **CUDA:** 12.8+
- **RAM:** ≥ 16GB
- **Python:** 3.10+

---

## 🚀 Cài Đặt

### 1. Clone & tạo môi trường

```bash
git clone <repo>
cd project
python -m venv venv
source venv/bin/activate        # Linux/Mac
# hoặc: venv\Scripts\activate   # Windows
```

### 2. Cài PyTorch cho RTX 5070 (CUDA 12.8 / sm_120)

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

### 3. Cài các thư viện còn lại

```bash
pip install -r requirements.txt
```

### 4. Đặt dataset

```
data/raw/dataset.xlsx   ← file dataset đã upload
```

---

## 🏋️ Huấn Luyện

### Full pipeline (khuyến nghị)

```bash
python main.py all
```

Hoặc từng bước:

```bash
# Bước 1: Tiền xử lý
python main.py preprocess

# Bước 2: Huấn luyện
python main.py train dnn       # Baseline (~2 phút)
python main.py train xlmr      # XLM-R (~30 phút với GPU)
python main.py train fusion    # Fusion (~35 phút với GPU)

# Bước 3: Đánh giá
python main.py evaluate

# Bước 4: Tạo biểu đồ
python main.py visualize
```

---

## 🌐 Chạy Ứng Dụng Streamlit

```bash
streamlit run app.py
```

Truy cập: `http://localhost:8501`

---

## 📂 Cấu Trúc Dự Án

```
project/
├── data/
│   ├── raw/dataset.xlsx          ← Dataset gốc
│   └── processed/                ← CSV đã xử lý + meta.json
│
├── outputs/
│   ├── models/                   ← Checkpoint (*.pt, tfidf.pkl)
│   ├── logs/                     ← Training history (*.json)
│   ├── figures/                  ← Biểu đồ (*.png)
│   └── reports/                  ← comparison.json
│
├── src/
│   ├── preprocessing/
│   │   ├── clean_text.py         ← Làm sạch văn bản
│   │   ├── teencode_normalize.py ← Chuẩn hóa teencode (80+ từ)
│   │   ├── social_features.py    ← Trích xuất 8 đặc trưng XH
│   │   ├── preprocess.py         ← Pipeline tiền xử lý
│   │   └── split_dataset.py      ← Chia tập train/val/test
│   │
│   ├── models/
│   │   ├── dnn_tfidf.py          ← DNN Classifier
│   │   ├── xlmr_model.py         ← XLM-R wrapper
│   │   ├── ft_transformer.py     ← FT-Transformer (tabular)
│   │   └── fusion_model.py       ← Proposed Fusion Model
│   │
│   ├── training/
│   │   ├── train_dnn.py          ← Train DNN baseline
│   │   ├── train_xlmr.py         ← Fine-tune XLM-R
│   │   └── train_fusion.py       ← Train Fusion model
│   │
│   ├── evaluation/
│   │   ├── evaluate.py           ← Đánh giá 3 mô hình
│   │   ├── metrics.py            ← Accuracy/F1/Precision/Recall
│   │   └── visualization.py      ← Tạo biểu đồ
│   │
│   ├── inference/
│   │   └── predict.py            ← Inference pipelines
│   │
│   └── utils/
│       ├── config.py             ← Cấu hình tập trung
│       └── seed.py               ← Reproducibility
│
├── app.py                        ← Streamlit UI (5 trang)
├── main.py                       ← CLI entry point
├── requirements.txt
└── README.md
```

---

## 📊 Kết Quả Kỳ Vọng

| Mô hình | Accuracy | F1 | Thời gian |
|---------|----------|----|-----------|
| DNN + TF-IDF | ~65–70% | ~0.64 | ~2 min |
| XLM-R | ~80–85% | ~0.81 | ~30 min |
| **Fusion** | **~83–88%** | **~0.84** | ~35 min |

---

## 🔧 Cấu Hình Quan Trọng (`src/utils/config.py`)

```python
XLMR_MODEL_NAME = "xlm-roberta-base"
XLMR_MAX_LEN    = 128
XLMR_EPOCHS     = 10
FUSION_EPOCHS   = 10
DNN_EPOCHS      = 30
```

---

## 📝 Ghi Chú RTX 5070 (sm_120)

RTX 5070 dùng kiến trúc Blackwell (sm_120), yêu cầu:
- PyTorch ≥ 2.7.0 với CUDA 12.8
- `pip install torch --index-url https://download.pytorch.org/whl/cu128`
- `torch.cuda.is_available()` phải trả về `True`
- BF16 / TF32 precision tự động bật để tối ưu tốc độ
