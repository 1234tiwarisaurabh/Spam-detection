"""
streamlit_app.py
Streamlit frontend & inference engine for Spam Shield AI.
Deployable directly on Streamlit Community Cloud.

Run locally: streamlit run streamlit_app.py
"""

import os
import pickle
import streamlit as st
from train_model import main as train_pipeline

# ---------------------------------------------------------
# PAGE CONFIG & CUSTOM GLASSMORPHISM THEME
# ---------------------------------------------------------
st.set_page_config(
    page_title="Spam Shield AI | Spam Detection System",
    page_icon="🛡️",
    layout="centered",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif;
    }
    .stApp {
        background: radial-gradient(circle at 15% 15%, rgba(124, 58, 237, 0.25), transparent 40%),
                    radial-gradient(circle at 85% 85%, rgba(37, 99, 235, 0.25), transparent 40%),
                    #0b0f1a;
        color: #e8ecf7;
    }
    .hero-title {
        text-align: center;
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }
    .gradient-text {
        background: linear-gradient(90deg, #7c3aed, #2563eb, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-sub {
        text-align: center;
        color: #9aa3bd;
        font-size: 1rem;
        margin-bottom: 1.8rem;
    }
    .metric-box {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 14px;
        padding: 14px 10px;
        text-align: center;
    }
    .metric-val {
        font-size: 1.35rem;
        font-weight: 700;
        background: linear-gradient(90deg, #a78bfa, #60a5fa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-lbl {
        font-size: 0.8rem;
        color: #9aa3bd;
        margin-top: 2px;
    }
    .result-card-spam {
        background: rgba(239, 68, 68, 0.12);
        border: 1px solid rgba(239, 68, 68, 0.45);
        border-radius: 16px;
        padding: 20px;
        margin-top: 1rem;
    }
    .result-card-ham {
        background: rgba(34, 197, 94, 0.12);
        border: 1px solid rgba(34, 197, 94, 0.45);
        border-radius: 16px;
        padding: 20px;
        margin-top: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.pkl")
VEC_PATH = os.path.join(BASE_DIR, "model", "vectorizer.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "model", "metrics.pkl")


@st.cache_resource
def load_artifacts():
    # Auto-train if pickle files are missing or incompatible with the cloud Python/sklearn version
    if not (os.path.exists(MODEL_PATH) and os.path.exists(VEC_PATH)):
        train_pipeline()

    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        with open(VEC_PATH, "rb") as f:
            vectorizer = pickle.load(f)
    except Exception:
        train_pipeline()
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        with open(VEC_PATH, "rb") as f:
            vectorizer = pickle.load(f)

    metrics = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "rb") as f:
            metrics = pickle.load(f)

    return model, vectorizer, metrics


model, vectorizer, metrics = load_artifacts()

# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------
st.markdown(
    '<div class="hero-title">🛡️ <span class="gradient-text">Spam Shield AI</span></div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="hero-sub">Paste any SMS or Email text below and let the Naive Bayes + TF-IDF model classify it instantly.</div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# EXAMPLE CHIPS & SESSION STATE
# ---------------------------------------------------------
if "message_text" not in st.session_state:
    st.session_state.message_text = ""

col_ex1, col_ex2, col_clear = st.columns([1.3, 1.3, 0.8])
with col_ex1:
    if st.button("🚨 Try Spam Example", use_container_width=True):
        st.session_state.message_text = (
            "Congratulations! You have WON a $1000 gift card. Click here to claim now http://bit.ly/claim"
        )
with col_ex2:
    if st.button("✅ Try Ham Example", use_container_width=True):
        st.session_state.message_text = (
            "Hey, are we still meeting for lunch tomorrow at 6 PM?"
        )
with col_clear:
    if st.button("Clear", use_container_width=True):
        st.session_state.message_text = ""

message = st.text_area(
    "Message to analyze",
    key="message_text",
    height=140,
    placeholder="e.g. Congratulations! You have WON a free iPhone. Click here to claim now...",
    label_visibility="collapsed",
)

analyze_clicked = st.button("🔍 Analyze Message", type="primary", use_container_width=True)

# ---------------------------------------------------------
# PREDICTION
# ---------------------------------------------------------
if analyze_clicked:
    text = message.strip()
    if not text:
        st.warning("Please enter a message to analyze.")
    else:
        vec = vectorizer.transform([text])
        pred = model.predict(vec)[0]
        proba = model.predict_proba(vec)[0]
        classes = list(model.classes_)
        spam_idx = classes.index("spam")
        ham_idx = classes.index("ham")

        spam_prob = float(proba[spam_idx])
        ham_prob = float(proba[ham_idx])
        confidence = spam_prob if pred == "spam" else ham_prob

        if pred == "spam":
            st.markdown(
                f"""
                <div class="result-card-spam">
                    <h3 style="color:#ef4444; margin:0;">🚫 Spam Detected!</h3>
                    <p style="color:#fca5a5; margin:4px 0 0 0;">Model confidence: <b>{confidence * 100:.2f}%</b></p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="result-card-ham">
                    <h3 style="color:#22c55e; margin:0;">✅ Looks Safe (Ham)</h3>
                    <p style="color:#86efac; margin:4px 0 0 0;">Model confidence: <b>{confidence * 100:.2f}%</b></p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.write("")
        st.write(f"**Spam Probability:** {spam_prob * 100:.2f}%")
        st.progress(min(max(spam_prob, 0.0), 1.0))

        st.write(f"**Ham Probability:** {ham_prob * 100:.2f}%")
        st.progress(min(max(ham_prob, 0.0), 1.0))

# ---------------------------------------------------------
# MODEL METRICS GRID
# ---------------------------------------------------------
st.markdown("---")
st.markdown("#### 📊 Model Evaluation Metrics")
m1, m2, m3, m4 = st.columns(4)
metric_items = [
    ("Accuracy", metrics.get("accuracy", 0)),
    ("Precision", metrics.get("precision", 0)),
    ("Recall", metrics.get("recall", 0)),
    ("F1 Score", metrics.get("f1", 0)),
]
for col, (label, val) in zip([m1, m2, m3, m4], metric_items):
    with col:
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-val">{val * 100:.2f}%</div>
                <div class="metric-lbl">{label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown(
    '<p style="text-align:center; color:#9aa3bd; font-size:0.82rem; margin-top:2rem;">Built with Streamlit + Scikit-learn (TF-IDF + Multinomial Naive Bayes) · Made by Saurabh</p>',
    unsafe_allow_html=True,
)
