import hashlib
import io
import random
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

BASE = Path(__file__).parent
MODEL_FILES = {
    "MobileNetV2 (transfer learning)": BASE / "models" / "mobilenetv2.keras",
    "Custom CNN": BASE / "models" / "custom_cnn.keras",
}
CLASSES_FILE = BASE / "models" / "classes.txt"
RESULT_FILE = BASE / "results" / "hasil_perbandingan.csv"

IMG_SIZE = 224
MIN_CONF = 0.60  # di bawah ini dianggap gestur tidak jelas

# kelas model -> nama dan emoji di game
MOVES = {
    "fist": ("Batu", "✊"),
    "palm": ("Kertas", "✋"),
    "peace": ("Gunting", "✌️"),
}
BEATS = {"fist": "peace", "palm": "fist", "peace": "palm"}  # kunci menang lawan nilai

st.set_page_config(page_title="JankenPro AI", page_icon="✊", layout="centered")

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem; max-width: 760px;}
    .hero {text-align:center; padding: 1.2rem 1rem; border-radius: 18px;
           background: linear-gradient(135deg,#6366f1 0%,#ec4899 100%); color:white; margin-bottom:1rem;}
    .hero h1 {margin:0; font-size:2rem;}
    .hero p {margin:.3rem 0 0 0; opacity:.92;}
    .vs-card {text-align:center; border-radius:16px; padding:1rem .5rem;
              border:1px solid rgba(128,128,128,.3);}
    .vs-card .emoji {font-size:3.6rem; line-height:1.1;}
    .vs-card .label {font-weight:600; margin-top:.2rem;}
    .result {text-align:center; font-size:1.6rem; font-weight:700; padding:.8rem;
             border-radius:14px; margin:.8rem 0;}
    .win {background:#16a34a22; color:#16a34a;}
    .lose {background:#dc262622; color:#dc2626;}
    .draw {background:#ca8a0422; color:#ca8a04;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="hero"><h1>✊ JankenPro AI ✋</h1>'
    "<p>Main suit lawan komputer, tangan kamu dibaca langsung oleh model deep learning.</p></div>",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Memuat model...")
def load_model(path_str: str):
    import tensorflow as tf
    return tf.keras.models.load_model(path_str, compile=False)


@st.cache_data
def load_classes():
    return CLASSES_FILE.read_text().split()


def preprocess(img: Image.Image) -> np.ndarray:
    import tensorflow as tf
    arr = np.array(img.convert("RGB"), dtype=np.float32)
    arr = tf.image.resize(arr, (IMG_SIZE, IMG_SIZE)).numpy()  # sama seperti saat training
    return np.expand_dims(arr, 0)


def predict(model, img: Image.Image, classes):
    probs = model.predict(preprocess(img), verbose=0)[0]
    return probs, classes[int(np.argmax(probs))], float(np.max(probs))


def judge(player: str, comp: str) -> str:
    if player == comp:
        return "draw"
    return "win" if BEATS[player] == comp else "lose"


# ---------------- state ----------------
ss = st.session_state
ss.setdefault("score", {"win": 0, "lose": 0, "draw": 0})
ss.setdefault("last_hash", None)
ss.setdefault("last_round", None)
ss.setdefault("history", [])

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("⚙️ Pengaturan")
    model_name = st.selectbox("Model yang dipakai", list(MODEL_FILES.keys()))
    st.caption("Ganti model untuk membandingkan tebakannya pada gestur yang sama.")
    if st.button("🔄 Reset skor", use_container_width=True):
        ss.score = {"win": 0, "lose": 0, "draw": 0}
        ss.history = []
        ss.last_round = None
        ss.last_hash = None
        st.rerun()
    st.divider()
    st.markdown("**Skor**")
    c1, c2, c3 = st.columns(3)
    c1.metric("Menang", ss.score["win"])
    c2.metric("Kalah", ss.score["lose"])
    c3.metric("Seri", ss.score["draw"])

classes = load_classes()
model = load_model(str(MODEL_FILES[model_name]))

tab_game, tab_compare, tab_about = st.tabs(["🎮 Main", "📊 Perbandingan Model", "ℹ️ Tentang"])

# ---------------- GAME ----------------
with tab_game:
    st.write("Tunjukkan **batu** ✊, **kertas** ✋, atau **gunting** ✌️ ke kamera, lalu ambil foto.")
    mode = st.radio("Sumber gambar", ["📷 Kamera", "🖼️ Upload foto"], horizontal=True)
    if mode.startswith("📷"):
        shot = st.camera_input("Ambil foto tanganmu", label_visibility="collapsed")
    else:
        shot = st.file_uploader("Upload foto", type=["jpg", "jpeg", "png"],
                                label_visibility="collapsed")

    if shot is not None:
        data = shot.getvalue()
        h = hashlib.md5(data).hexdigest()
        img = Image.open(io.BytesIO(data))
        probs, player, conf = predict(model, img, classes)

        if h != ss.last_hash:  # hanya hitung skor sekali per foto
            ss.last_hash = h
            if conf < MIN_CONF:
                ss.last_round = {"valid": False, "probs": probs, "conf": conf, "model": model_name}
            else:
                comp = random.choice(list(MOVES.keys()))
                res = judge(player, comp)
                ss.score[res] += 1
                ss.last_round = {"valid": True, "player": player, "comp": comp, "res": res,
                                 "probs": probs, "conf": conf, "model": model_name}
                ss.history.insert(0, {
                    "Kamu": MOVES[player][0], "Komputer": MOVES[comp][0],
                    "Hasil": {"win": "Menang", "lose": "Kalah", "draw": "Seri"}[res],
                    "Keyakinan": f"{conf:.0%}", "Model": model_name.split(" (")[0],
                })
            st.rerun()

    r = ss.last_round
    if r:
        if not r["valid"]:
            st.warning(f"Gestur kurang jelas (keyakinan tertinggi hanya {r['conf']:.0%}). "
                       "Coba lagi: tangan dekat kamera, latar tidak ramai, cahaya cukup.")
        else:
            p_name, p_emoji = MOVES[r["player"]]
            c_name, c_emoji = MOVES[r["comp"]]
            a, b = st.columns(2)
            a.markdown(f'<div class="vs-card"><div class="emoji">{p_emoji}</div>'
                       f'<div class="label">Kamu: {p_name}</div></div>', unsafe_allow_html=True)
            b.markdown(f'<div class="vs-card"><div class="emoji">{c_emoji}</div>'
                       f'<div class="label">Komputer: {c_name}</div></div>', unsafe_allow_html=True)
            txt = {"win": "🎉 Kamu menang!", "lose": "😵 Kamu kalah!", "draw": "🤝 Seri!"}[r["res"]]
            st.markdown(f'<div class="result {r["res"]}">{txt}</div>', unsafe_allow_html=True)

        st.markdown(f"**Tebakan AI** ({r['model'].split(' (')[0]})")
        dfp = pd.DataFrame({
            "Gestur": [f"{MOVES[c][1]} {MOVES[c][0]}" for c in classes],
            "Probabilitas": r["probs"],
        }).set_index("Gestur")
        st.bar_chart(dfp, height=200)

    if ss.history:
        st.markdown("**Riwayat ronde**")
        st.dataframe(pd.DataFrame(ss.history).head(10), use_container_width=True, hide_index=True)

# ---------------- COMPARISON ----------------
with tab_compare:
    st.subheader("Custom CNN vs MobileNetV2")
    if RESULT_FILE.exists():
        df = pd.read_csv(RESULT_FILE)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.markdown("**Akurasi dan F1 (macro) pada data test**")
        st.bar_chart(df.set_index("Model")[["Akurasi", "F1 (macro)"]], height=260)
        st.caption("Data test: 900 gambar (300 per kelas), pembagian data dan augmentasi sama untuk kedua model.")
    else:
        st.info("File results/hasil_perbandingan.csv belum ditemukan.")

# ---------------- ABOUT ----------------
with tab_about:
    st.markdown(
        """
**JankenPro AI** mengenali gestur tangan (batu, kertas, gunting) dari foto dan memainkan suit melawan komputer.

- **Dataset:** HaGRID classification 512p (HuggingFace), 3 kelas: `fist`, `palm`, `peace`, 3.000 gambar per kelas.
- **Model:** Custom CNN (dari nol) dan MobileNetV2 (transfer learning + fine-tuning).
- **Cara kerja:** foto → resize 224×224 → model → probabilitas 3 kelas → gestur terpilih → dibandingkan dengan pilihan acak komputer.

**Keterbatasan:** model dilatih pada foto dari dataset, jadi hasil di kamera dan pencahayaan lain bisa berbeda.
Model hanya mengenal 3 gestur, sehingga gestur lain tetap dipaksa masuk ke salah satunya
(karena itu ada ambang keyakinan 60%).
        """
    )
