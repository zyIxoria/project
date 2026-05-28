"""
app.py — Streamlit UI for Vietnamese Social Media Emotion Analysis.
Run: streamlit run app.py
"""
import os, sys, json, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns

# ── Project path ──────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.utils.config import (
    OUT_LOGS, OUT_REPORTS, OUT_FIGURES, DATA_PROC,
    EMOTION_LABELS, EMOTION_NAMES,
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Phân Tích Cảm Xúc MXH",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main-title {
        font-size: 2.4rem; font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .subtitle { color: #888; font-size: 1rem; margin-bottom: 1.5rem; }

    .metric-card {
        background: linear-gradient(135deg, #1e1e2e 0%, #2a2a3e 100%);
        border: 1px solid #3a3a5c;
        border-radius: 12px; padding: 1.2rem 1.5rem;
        text-align: center; margin-bottom: 0.5rem;
    }
    .metric-card .metric-value {
        font-size: 2rem; font-weight: 700; color: #a78bfa;
    }
    .metric-card .metric-label { color: #94a3b8; font-size: 0.85rem; margin-top: 0.2rem; }

    .emotion-badge {
        display: inline-block; padding: 0.35rem 0.9rem;
        border-radius: 999px; font-weight: 600; font-size: 0.95rem;
        margin: 0.2rem;
    }
    .info-box {
        background: rgba(99,102,241,0.1); border-left: 3px solid #6366f1;
        border-radius: 8px; padding: 1rem 1.2rem; margin: 0.8rem 0;
    }

    .stTabs [data-baseweb="tab"] { font-size: 0.95rem; font-weight: 500; }
    div[data-testid="stMetric"] { background: rgba(99,102,241,0.08);
        border-radius: 10px; padding: 0.8rem; border: 1px solid rgba(99,102,241,0.2); }
</style>
""", unsafe_allow_html=True)

# ── Emotion colours ───────────────────────────────────────────────────────────
EMOTION_COLOR = {
    "ANG": "#ef4444", "DIS": "#84cc16", "FEA": "#8b5cf6",
    "JOY": "#f59e0b", "NEU": "#64748b", "SAD": "#3b82f6", "SUR": "#06b6d4",
}
EMOTION_EMOJI = {
    "ANG": "😡", "DIS": "🤢", "FEA": "😱",
    "JOY": "😄", "NEU": "😐", "SAD": "😢", "SUR": "😲",
}

# ── Helper: load JSON log ─────────────────────────────────────────────────────
@st.cache_data
def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


@st.cache_data
def load_comparison():
    return load_json(os.path.join(OUT_REPORTS, "comparison.json"))


# ── Sidebar navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🧠 Phân Tích Cảm Xúc")
    st.markdown("---")
    page = st.radio(
        "Điều hướng",
        ["🏠 Trang Chủ", "🎯 Dự Đoán Cảm Xúc", "📊 So Sánh Mô Hình",
         "📈 Lịch Sử Huấn Luyện", "📖 Về Các Mô Hình"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("""
    <div style='color:#64748b;font-size:0.8rem'>
    <b>Dataset:</b> 2,726 mẫu<br>
    <b>Nhãn:</b> 7 cảm xúc<br>
    <b>Ngôn ngữ:</b> Tiếng Việt<br>
    <b>GPU:</b> RTX 5070 (sm_120)
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — HOME
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Trang Chủ":
    st.markdown('<div class="main-title">Phân Tích Cảm Xúc Mạng Xã Hội</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Ứng dụng Học Sâu trong Phân Tích Cảm Xúc Tiếng Việt trên Mạng Xã Hội</div>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown('<div class="metric-card"><div class="metric-value">2,726</div><div class="metric-label">Mẫu dữ liệu</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="metric-card"><div class="metric-value">7</div><div class="metric-label">Nhãn cảm xúc</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="metric-card"><div class="metric-value">3</div><div class="metric-label">Mô hình</div></div>', unsafe_allow_html=True)
    with col4:
        st.markdown('<div class="metric-card"><div class="metric-value">XLM-R</div><div class="metric-label">Backbone</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    col_l, col_r = st.columns([1.1, 0.9])

    with col_l:
        st.subheader("🎯 Kiến Trúc Các Mô Hình")
        tab1, tab2, tab3 = st.tabs(["DNN + TF-IDF", "XLM-R", "Fusion (Đề Xuất)"])
        with tab1:
            st.markdown("""
            <div class="info-box">
            <b>Mô hình cơ sở (Baseline)</b><br><br>
            <code>Văn bản → TF-IDF (20K features, bigram) → DNN [512→256→128] → Softmax</code><br><br>
            ✅ Đơn giản, huấn luyện nhanh<br>
            ✅ Không cần GPU mạnh<br>
            ❌ Không nắm được ngữ nghĩa sâu
            </div>
            """, unsafe_allow_html=True)
        with tab2:
            st.markdown("""
            <div class="info-box">
            <b>XLM-RoBERTa Fine-tuned</b><br><br>
            <code>Văn bản → XLM-R [CLS] → Dropout → Linear → Softmax</code><br><br>
            ✅ Hiểu ngữ nghĩa đa ngôn ngữ<br>
            ✅ Pre-trained trên 100 ngôn ngữ<br>
            ❌ Bỏ qua đặc trưng mạng xã hội
            </div>
            """, unsafe_allow_html=True)
        with tab3:
            st.markdown("""
            <div class="info-box">
            <b>🚀 Mô hình đề xuất (Proposed)</b><br><br>
            <code>Văn bản → Chuẩn hóa Teencode → XLM-R [CLS] (768d)</code><br>
            <code>Đặc trưng XH → FT-Transformer (64d)</code><br>
            <code>Concat [768+64] → Dense(256) → Softmax</code><br><br>
            ✅ Kết hợp ngữ nghĩa + đặc trưng XH<br>
            ✅ Chuẩn hóa teencode/slang<br>
            ✅ FT-Transformer xử lý dữ liệu dạng bảng
            </div>
            """, unsafe_allow_html=True)

    with col_r:
        st.subheader("🏷️ Các Nhãn Cảm Xúc")
        for code, name in EMOTION_NAMES.items():
            color = EMOTION_COLOR.get(code, "#888")
            emoji = EMOTION_EMOJI.get(code, "")
            st.markdown(
                f'<span class="emotion-badge" style="background:{color}22;color:{color};border:1px solid {color}88">'
                f'{emoji} {code} — {name}</span>',
                unsafe_allow_html=True
            )

        st.markdown("---")
        st.subheader("👥 Thông Tin Nhóm")
        st.markdown("""
        | Vai trò | Thông tin |
        |---------|-----------|
        | 🎓 Luận văn | Thạc sĩ / Đại học |
        | 📚 Chủ đề | NLP — Phân tích cảm xúc |
        | 🌐 Ngôn ngữ | Tiếng Việt MXH |
        | 🔧 Framework | PyTorch + HuggingFace |
        """)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — EMOTION PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🎯 Dự Đoán Cảm Xúc":
    st.markdown('<div class="main-title">🎯 Dự Đoán Cảm Xúc</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Nhập văn bản tiếng Việt từ mạng xã hội để phân tích cảm xúc</div>', unsafe_allow_html=True)

    model_choice = st.selectbox(
        "Chọn mô hình",
        ["DNN + TF-IDF (Nhanh)", "XLM-R", "Fusion Model (Đề Xuất)"],
    )
    text_input = st.text_area(
        "Nhập văn bản",
        placeholder="Ví dụ: Hôm nay tui vui vl, cuối cùng cũng dc nhận vào cty mơ ước rồi !!",
        height=120,
    )

    col_btn, col_ex = st.columns([1, 3])
    with col_btn:
        predict_btn = st.button("🔍 Phân tích", type="primary", use_container_width=True)
    with col_ex:
        examples = {
            "😄 Joy": "Đứa em vào đại học top, tự hào muốn khóc kkk cố gắng xứng đáng thật!!",
            "😢 Sad": "bị bỏ rơi rồi, cô đơn thật, sad af, ko ai hiểu mik hết",
            "😡 Angry": "Tức quá mấy người đó làm vậy, không dc rồi, vcl!!",
            "😱 Fear": "Sợ lắm, thi xong mà ko biết kết quả thế nào, lo quá mà ko ngủ đc",
        }
        ex_choice = st.selectbox("Ví dụ mẫu", ["— chọn ví dụ —"] + list(examples.keys()))
        if ex_choice != "— chọn ví dụ —":
            text_input = examples[ex_choice]

    if predict_btn and text_input.strip():
        with st.spinner("Đang phân tích …"):
            try:
                # Preprocessing preview
                from src.preprocessing.clean_text import clean_text
                from src.preprocessing.teencode_normalize import normalize_teencode
                cleaned = clean_text(text_input, remove_emoji=False)
                normed  = normalize_teencode(cleaned)

                # Model loading (cached in session_state)
                model_key = model_choice.split()[0]
                if f"predictor_{model_key}" not in st.session_state:
                    if "DNN" in model_choice:
                        from src.inference.predict import DNNPredictor
                        st.session_state[f"predictor_{model_key}"] = DNNPredictor()
                    elif "XLM-R" == model_choice:
                        from src.inference.predict import XLMRPredictor
                        st.session_state[f"predictor_{model_key}"] = XLMRPredictor()
                    else:
                        from src.inference.predict import FusionPredictor
                        st.session_state[f"predictor_{model_key}"] = FusionPredictor()

                predictor = st.session_state[f"predictor_{model_key}"]
                result    = predictor.predict(text_input)

                pred_code = result["predicted_label"]
                pred_name = result["predicted_name"]
                conf      = result["confidence"]
                probs     = result["probabilities"]
                color     = EMOTION_COLOR.get(pred_code, "#888")
                emoji     = EMOTION_EMOJI.get(pred_code, "")

                st.markdown("---")
                col1, col2 = st.columns([1, 1.4])
                with col1:
                    st.markdown(f"""
                    <div style="background:{color}18;border:2px solid {color};border-radius:14px;padding:1.5rem;text-align:center">
                        <div style="font-size:3.5rem">{emoji}</div>
                        <div style="font-size:1.6rem;font-weight:700;color:{color};margin:0.3rem 0">{pred_name}</div>
                        <div style="color:#94a3b8;font-size:0.9rem">{pred_code}</div>
                        <div style="font-size:1.1rem;font-weight:600;margin-top:0.8rem">
                            Độ tin cậy: <span style="color:{color}">{conf:.1%}</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    with st.expander("🔍 Xem tiền xử lý"):
                        st.write("**Gốc:**", text_input)
                        st.write("**Đã làm sạch:**", cleaned)
                        st.write("**Chuẩn hóa teencode:**", normed)

                with col2:
                    # Probability bar chart
                    fig, ax = plt.subplots(figsize=(6, 4))
                    codes  = list(probs.keys())
                    values = list(probs.values())
                    colors = [EMOTION_COLOR.get(c, "#888") for c in codes]
                    labels = [f"{EMOTION_EMOJI.get(c,'')} {EMOTION_NAMES.get(c,c)}" for c in codes]

                    bars = ax.barh(labels, values, color=colors, alpha=0.85, height=0.6)
                    ax.set_xlim(0, 1)
                    ax.set_xlabel("Xác suất", fontsize=10)
                    ax.set_title("Phân phối xác suất", fontsize=11, fontweight="bold")
                    for bar, val in zip(bars, values):
                        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                                f"{val:.3f}", va="center", fontsize=9)
                    fig.patch.set_alpha(0)
                    ax.set_facecolor("#0e0e1a")
                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

            except FileNotFoundError:
                st.warning("⚠️ Chưa tìm thấy model đã huấn luyện. Vui lòng chạy `python main.py train` trước.")
            except Exception as e:
                st.error(f"Lỗi: {e}")
                st.info("💡 Nếu model chưa được huấn luyện, hãy chạy `python main.py train` trước.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — MODEL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 So Sánh Mô Hình":
    st.markdown('<div class="main-title">📊 So Sánh Mô Hình</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Đánh giá và so sánh hiệu suất 3 mô hình trên tập kiểm tra</div>', unsafe_allow_html=True)

    results = load_comparison()

    if results is None:
        st.warning("⚠️ Chưa có kết quả đánh giá. Chạy `python main.py evaluate` để tạo.")
        st.markdown("""
        **Kết quả dự kiến sau huấn luyện:**
        | Mô hình | Accuracy | F1 | Tốc độ |
        |---------|----------|----|--------|
        | DNN + TF-IDF | ~65-70% | ~0.64 | ⚡ Rất nhanh |
        | XLM-R | ~80-85% | ~0.81 | 🔋 Trung bình |
        | Fusion (Đề xuất) | ~83-88% | ~0.84 | 🔋 Trung bình |
        """)
    else:
        model_names = list(results.keys())
        metrics = ["accuracy", "precision", "recall", "f1"]
        metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]

        # ── Summary metrics ───────────────────────────────────────────────────
        cols = st.columns(len(model_names))
        for col, name in zip(cols, model_names):
            r = results[name]
            with col:
                acc = r.get("accuracy", 0)
                f1  = r.get("f1", 0)
                st.metric(label=name, value=f"{acc:.3f}", delta=f"F1: {f1:.3f}")

        st.markdown("---")

        # ── Comparison bar chart ──────────────────────────────────────────────
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        colors = ["#4C72B0", "#DD8452", "#55A868"]
        x = np.arange(len(metrics))
        width = 0.25

        # Metrics comparison
        ax = axes[0]
        for i, (name, color) in enumerate(zip(model_names, colors)):
            vals = [results[name].get(m, 0) for m in metrics]
            bars = ax.bar(x + i * width, vals, width, label=name, color=color, alpha=0.88)
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x + width); ax.set_xticklabels(metric_labels)
        ax.set_ylim(0, 1.12); ax.set_title("Metrics Comparison", fontweight="bold")
        ax.legend()

        # Inference speed
        ax2 = axes[1]
        speeds = [results[n].get("inference_ms_per_sample", 0) for n in model_names]
        bars = ax2.bar(model_names, speeds, color=colors[:len(model_names)], alpha=0.88)
        for bar, val in zip(bars, speeds):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                     f"{val:.3f}ms", ha="center", va="bottom", fontsize=9)
        ax2.set_title("Inference Speed (ms/sample)", fontweight="bold")
        ax2.set_ylabel("Milliseconds")

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        # ── Per-class breakdown ────────────────────────────────────────────────
        st.markdown("---")
        st.subheader("📋 Bảng So Sánh Chi Tiết")
        table_data = []
        for name in model_names:
            r = results[name]
            table_data.append({
                "Mô hình": name,
                "Accuracy": f"{r.get('accuracy',0):.4f}",
                "Precision": f"{r.get('precision',0):.4f}",
                "Recall": f"{r.get('recall',0):.4f}",
                "F1-Score": f"{r.get('f1',0):.4f}",
                "Params": f"{r.get('num_params',0):,}",
                "Inf. (ms)": f"{r.get('inference_ms_per_sample',0):.3f}",
            })
        st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)

        # ── Confusion matrices ─────────────────────────────────────────────────
        st.markdown("---")
        st.subheader("🔲 Ma Trận Nhầm Lẫn")
        class_names = [f"{EMOTION_EMOJI.get(l,'')}{l}" for l in sorted(EMOTION_LABELS)]
        cm_cols = st.columns(len(model_names))
        for col, name in zip(cm_cols, model_names):
            r = results[name]
            if "confusion_matrix" in r:
                fig, ax = plt.subplots(figsize=(5, 4))
                sns.heatmap(
                    np.array(r["confusion_matrix"]), annot=True, fmt="d",
                    cmap="Blues", xticklabels=class_names,
                    yticklabels=class_names, ax=ax, cbar=False
                )
                ax.set_title(name, fontweight="bold", fontsize=10)
                ax.set_xlabel("Predicted", fontsize=8)
                ax.set_ylabel("True", fontsize=8)
                ax.tick_params(labelsize=7)
                fig.tight_layout()
                col.pyplot(fig)
                plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — TRAINING VISUALIZATION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Lịch Sử Huấn Luyện":
    st.markdown('<div class="main-title">📈 Lịch Sử Huấn Luyện</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Đường cong loss và accuracy trong quá trình huấn luyện</div>', unsafe_allow_html=True)

    model_tab = st.selectbox("Chọn mô hình", ["DNN + TF-IDF", "XLM-R", "Fusion"])
    fname_map = {
        "DNN + TF-IDF": "dnn_history.json",
        "XLM-R":        "xlmr_history.json",
        "Fusion":       "fusion_history.json",
    }
    history = load_json(os.path.join(OUT_LOGS, fname_map[model_tab]))

    if history is None:
        st.warning(f"⚠️ Chưa có log cho {model_tab}. Huấn luyện trước bằng `python main.py train`.")
    else:
        epochs = list(range(1, len(history["train_loss"]) + 1))

        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(epochs, history["train_loss"], "o-", label="Train", linewidth=2, markersize=4)
            ax.plot(epochs, history["val_loss"],   "s--", label="Val",  linewidth=2, markersize=4)
            ax.set_title(f"{model_tab} — Loss Curve", fontweight="bold")
            ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.legend()
            fig.tight_layout()
            st.pyplot(fig); plt.close(fig)
        with col2:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(epochs, history["train_acc"], "o-", label="Train", linewidth=2, markersize=4)
            ax.plot(epochs, history["val_acc"],   "s--", label="Val",  linewidth=2, markersize=4)
            ax.set_title(f"{model_tab} — Accuracy Curve", fontweight="bold")
            ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy"); ax.legend()
            ax.set_ylim(0, 1)
            fig.tight_layout()
            st.pyplot(fig); plt.close(fig)

        # Summary
        st.markdown("---")
        best_epoch = int(np.argmin(history["val_loss"])) + 1
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Epochs Trained", len(epochs))
        c2.metric("Best Val Loss",  f"{min(history['val_loss']):.4f}", f"Epoch {best_epoch}")
        c3.metric("Best Val Acc",   f"{max(history['val_acc']):.4f}")
        c4.metric("Test Accuracy",  f"{history.get('test_acc', 0):.4f}")

        # Epoch table
        with st.expander("📋 Bảng chi tiết từng epoch"):
            df_hist = pd.DataFrame({
                "Epoch":       epochs,
                "Train Loss":  [f"{v:.4f}" for v in history["train_loss"]],
                "Val Loss":    [f"{v:.4f}" for v in history["val_loss"]],
                "Train Acc":   [f"{v:.4f}" for v in history["train_acc"]],
                "Val Acc":     [f"{v:.4f}" for v in history["val_acc"]],
            })
            st.dataframe(df_hist, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — ABOUT MODELS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📖 Về Các Mô Hình":
    st.markdown('<div class="main-title">📖 Về Các Mô Hình</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Giải thích kiến trúc và phương pháp</div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "XLM-RoBERTa", "FT-Transformer", "Fusion Architecture",
        "Teencode", "Social Features"
    ])

    with tab1:
        st.subheader("🌐 XLM-RoBERTa (xlm-roberta-base)")
        st.markdown("""
        <div class="info-box">
        XLM-RoBERTa là mô hình transformer đa ngôn ngữ được huấn luyện trước trên 2.5TB dữ liệu từ 100 ngôn ngữ.
        Sử dụng kiến trúc RoBERTa (BERT cải tiến) với Masked Language Modeling.
        </div>
        """, unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            **Thông số mô hình:**
            - Parameters: ~279M
            - Hidden size: 768
            - Attention heads: 12
            - Transformer layers: 12
            - Max sequence length: 514
            - Vocabulary: 250,002 tokens
            """)
        with col2:
            st.markdown("""
            **Tại sao chọn XLM-R?**
            - ✅ Hỗ trợ tiếng Việt tốt
            - ✅ Pre-trained đa ngôn ngữ
            - ✅ Hiểu ngữ cảnh sâu
            - ✅ State-of-the-art NLP
            - ✅ HuggingFace tích hợp
            """)

    with tab2:
        st.subheader("🔢 FT-Transformer (Feature Tokenizer Transformer)")
        st.markdown("""
        <div class="info-box">
        FT-Transformer (Gorishniy et al., 2021) — kiến trúc transformer cho dữ liệu dạng bảng (tabular data).
        Mỗi feature số được nhúng thành token riêng biệt, sau đó xử lý qua self-attention.
        </div>
        """, unsafe_allow_html=True)
        st.markdown("""
        **Cơ chế hoạt động:**
        1. **Feature Tokenizer**: x_i → W_i × x_i + b_i (token riêng cho mỗi feature)
        2. **Multi-head Self-Attention**: Học mối quan hệ giữa các features
        3. **FFN + LayerNorm**: Mỗi token qua Feed-Forward Network
        4. **Mean Pooling**: Tổng hợp tất cả token → vector đại diện

        **Cấu hình trong dự án:**
        - `embed_dim = 64`, `depth = 3`, `heads = 8`
        - Input: 8 social features (chuẩn hóa min-max)
        - Output: vector 64 chiều
        """)

    with tab3:
        st.subheader("🔀 Fusion Architecture (Mô hình đề xuất)")
        st.markdown("""
        ```
        Input Text (tiếng Việt + teencode)
               ↓
        Chuẩn hóa Teencode
               ↓                    Input: Social Features (8 features)
        XLM-R Encoder                      ↓
               ↓               FT-Transformer (depth=3)
        [CLS] embedding (768d)             ↓
               ↓               Tabular Embedding (64d)
               └──────────── Concat ─────────┘
                                  ↓
                          Dense(256) + GELU
                                  ↓
                              Dropout(0.3)
                                  ↓
                          Linear(7 classes)
                                  ↓
                              Softmax
        ```
        **Lý do thiết kế:**
        - Văn bản thuần (XLM-R) + tín hiệu phi ngôn ngữ (FT-T) bổ sung cho nhau
        - Teencode normalization giúp XLM-R hiểu slang tiếng Việt tốt hơn
        - FT-Transformer xử lý social features hiệu quả hơn MLP thông thường
        """)

    with tab4:
        st.subheader("💬 Chuẩn Hóa Teencode")
        st.markdown("""
        <div class="info-box">
        Teencode là ngôn ngữ viết tắt, lệch chuẩn phổ biến trên mạng xã hội Việt Nam.
        Module teencode_normalize.py chứa từ điển 80+ từ phổ biến.
        </div>
        """, unsafe_allow_html=True)
        examples = {
            "ko / k / kg / hok": "không", "mik / mk": "mình",
            "dc / đc / dk": "được", "t": "tôi",
            "cx / cg": "cũng", "r / rui": "rồi",
            "j / gi": "gì", "vl": "vãi lắm",
            "kkk": "haha", "tym": "tim",
            "sad": "buồn", "af": "(xóa)",
        }
        df_ex = pd.DataFrame(
            [{"Teencode": k, "Chuẩn hóa": v} for k, v in examples.items()]
        )
        st.dataframe(df_ex, use_container_width=True, hide_index=True)

    with tab5:
        st.subheader("📊 Đặc Trưng Mạng Xã Hội (Social Features)")
        feat_info = [
            ("text_length",          "Độ dài văn bản (số ký tự)"),
            ("word_count",           "Số từ trong văn bản"),
            ("emoji_count",          "Số lượng emoji"),
            ("hashtag_count",        "Số hashtag (#tag)"),
            ("mention_count",        "Số mentions (@user)"),
            ("exclamation_count",    "Số dấu chấm than (!)"),
            ("uppercase_count",      "Số ký tự viết HOA"),
            ("repeated_char_count",  "Số ký tự lặp 3+ lần (vui ơiiiii)"),
        ]
        df_feat = pd.DataFrame(feat_info, columns=["Feature", "Mô tả"])
        st.dataframe(df_feat, use_container_width=True, hide_index=True)
        st.markdown("""
        > **Chuẩn hóa:** Min-Max scaling, fit trên tập train, áp dụng cho val/test.
        > Các features này phản ánh phong cách diễn đạt cảm xúc trên MXH (viết hoa = tức giận, nhiều ! = hào hứng, ...).
        """)
