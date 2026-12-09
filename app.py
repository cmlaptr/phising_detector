import streamlit as st
import joblib
import pandas as pd
from url_features import ekstrak_fitur_url

st.set_page_config(page_title="Detektor Phishing & URL", page_icon="🛡️", layout="centered")

@st.cache_resource
def load_models():
    email_model = joblib.load("email_baseline_svm.pkl")
    url_model = joblib.load("url_model_tuned.pkl")
    return email_model, url_model

st.title("🛡️ Sistem Deteksi Email Phishing & URL Berbahaya")
st.caption("Prototipe Sistem Cerdas — Integrasi NLP & Analisis Leksikal URL")

try:
    email_model, url_model = load_models()
except FileNotFoundError:
    st.error("File model (.pkl) belum ditemukan! Pastikan `email_baseline_svm.pkl` dan `url_model.pkl` ada di folder yang sama dengan `app.py`.")
    st.stop()

tab1, tab2 = st.tabs(["📧 Analisis Teks Email", "🔗 Analisis Leksikal URL"])

with tab1:
    st.subheader("Deteksi Phishing pada Isi Email")
    email_input = st.text_area("Tempel isi teks email di sini:", height=200, placeholder="Contoh: Urgent! Your bank account has been suspended. Click here to verify immediately...")
    if st.button("Periksa Email", type="primary"):
        if email_input.strip():
            pred = email_model.predict([email_input])[0]
            proba = email_model.predict_proba([email_input])[0][1] * 100
            st.metric("Skor Risiko Phishing", f"{proba:.1f}%")
            st.progress(int(proba))
            if pred == 1:
                st.error("⚠️ Terindikasi PHISHING! Jangan klik tautan atau berikan data pribadi.")
            else:
                st.success("✅ Email terdeteksi AMAN.")
        else:
            st.warning("Masukkan teks email terlebih dahulu.")

with tab2:
    st.subheader("Deteksi URL Berbahaya (Analisis Leksikal)")
    url_input = st.text_input("Masukkan URL:", placeholder="Contoh: http://secure-login-verify-account.xyz/update?id=123")
    if st.button("Periksa URL", type="primary"):
        if url_input.strip():
            fitur = ekstrak_fitur_url(url_input)
            df_fitur = pd.DataFrame([fitur])
            pred_url = url_model.predict(df_fitur)[0]
            proba_url = url_model.predict_proba(df_fitur)[0][1] * 100

            st.metric("Skor Risiko URL", f"{proba_url:.1f}%")
            st.progress(int(proba_url))
            if pred_url == 1:
                st.error("⚠️ URL TERINDIKASI BERBAHAYA!")
            else:
                st.success("✅ URL TERDETEKSI AMAN.")

            with st.expander("Lihat Detail Fitur Leksikal yang Diekstrak"):
                st.json(fitur)
        else:
            st.warning("Masukkan URL terlebih dahulu.")