import streamlit as st
import re
import joblib
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from url_features import ekstrak_fitur_url


st.set_page_config(page_title="Detektor Phishing & URL", page_icon="🛡️", layout="centered")

@st.cache_resource
def load_models():
    email_svm = joblib.load("email_baseline_svm.pkl")
    url_model = joblib.load("url_model.pkl")
    
    # Ganti 'username_kamu' dengan username Hugging Face milikmu
    repo_id = "cmlaptr/distilbert-phishing-detector"
    tokenizer = AutoTokenizer.from_pretrained(repo_id)
    bert_model = AutoModelForSequenceClassification.from_pretrained(repo_id)
    bert_model.eval()
    
    return email_svm, url_model, tokenizer, bert_model

st.title("🛡️ Sistem Deteksi Email Phishing & URL Berbahaya")
st.caption("Prototipe Sistem Cerdas – Integrasi NLP & Analisis Leksikal URL")

try:
    email_svm, url_model, tokenizer, bert_model = load_models()
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

tab1, tab2 = st.tabs(["📧 Analisis Teks Email", "🔗 Analisis Leksikal URL"])

with tab1:
    st.subheader("Deteksi Phishing pada Isi Email")
    pilihan_model = st.selectbox(
        "Pilih Model AI:",
        ["DistilBERT (Deep Learning - Akurasi 99.6%)", "Linear SVM (Baseline Cepat)"]
    )
    email_input = st.text_area("Tempel isi teks email di sini:", height=200, placeholder="Contoh: Urgent! Your bank account has been suspended...")
    
    if st.button("Periksa Email", type="primary"):
        if email_input.strip():
            with st.spinner("Menganalisis pola bahasa email..."):
                if "DistilBERT" in pilihan_model:
                    inputs = tokenizer(email_input, return_tensors="pt", truncation=True, max_length=256)
                    with torch.no_grad():
                        outputs = bert_model(**inputs)
                        proba = torch.softmax(outputs.logits, dim=1)[0][1].item() * 100
                    pred = 1 if proba >= 50 else 0
                else:
                    pred = email_svm.predict([email_input])[0]
                    proba = email_svm.predict_proba([email_input])[0][1] * 100

                # --- Ganti bagian tampilan hasil di dalam if st.button("Periksa Email"): ---
                st.metric("Skor Risiko Phishing", f"{proba:.1f}%")
                st.progress(int(proba))

                # 1. Klasifikasi bertingkat agar False Positive tidak langsung divonis mutlak
                if proba >= 75:
                    st.error("⚠️ **Risiko Tinggi PHISHING!** Jangan klik tautan atau berikan data pribadi.")
                elif proba >= 50:
                    st.warning("🟡 **Mencurigakan (Perlu Verifikasi Manual).** Pola kalimat menyerupai phishing (seperti permintaan reset password/urgensi). Pastikan domain pengirim dan tautan benar-benar resmi.")
                else:
                    st.success("✅ **Email terdeteksi AMAN.**")

                # 2. Panel Penjelasan (Explainability / Alasan Deteksi)
            with st.expander("🔍 Lihat Analisis & Indikator Terdeteksi", expanded=True):
                alasan = []
                teks_lower = email_input.lower()

                # Deteksi kata kunci sensitif (Inggris & Indonesia)
                if any(k in teks_lower for k in ["password", "verify", "account", "login", "suspended", "verifikasi", "konfirmasi", "sandi", "akun"]):
                    alasan.append("• **Permintaan Kredensial/Verifikasi:** Terdapat kata kunci terkait akses atau verifikasi akun.")
                if any(k in teks_lower for k in ["urgent", "expire", "immediately", "30 minutes", "click here", "segera", "kedaluwarsa", "salin link", "tekan tombol"]):
                    alasan.append("• **Pemicu Tindakan/Urgensi:** Menggunakan frasa ajakan klik/salin tautan atau batas waktu.")
                
                # Deteksi URL & cek domain resmi populer
                urls_ditemukan = re.findall(r'https?://[^\s<>"]+|www\.[^\s<>"]+', email_input)
                domain_resmi = ["uniqlo.com", "flip.id", "google.com", "bca.co.id", "mandiri.co.id", "tokopedia.com", "shopee.co.id"]
                
                if urls_ditemukan:
                    url_pertama = urls_ditemukan[0]
                    alasan.append(f"• **Tautan Terdeteksi ({len(urls_ditemukan)} URL):** `{url_pertama}`")
                    if any(d in url_pertama.lower() for d in domain_resmi):
                        alasan.append("• **Catatan Domain:** Tautan mengarah ke domain resmi yang dikenal (`whitelist`). Risiko kemungkinan *False Positive*.")
                
                # Peringatan jika teks terdeteksi berbahasa Indonesia
                if any(k in teks_lower for k in ["yang", "untuk", "dengan", "atau", "jika", "kamu", "anda", "berikut"]):
                    alasan.append("• **Catatan Model (Bahasa):** Email terdeteksi berbahasa Indonesia, sedangkan model DistilBERT dilatih khusus pada korpus bahasa Inggris (`CEAS_08`), sehingga skor bisa bias.")

                if alasan:
                    for item in alasan:
                        st.markdown(item)
                else:
                    st.write("• Tidak ditemukan pola kata kunci sensitif atau tautan mencurigakan yang dominan.")
        else:
            st.warning("Silakan masukkan teks email terlebih dahulu.")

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