import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from url_features import ekstrak_fitur_url

# 1. Load dataset URL
df = pd.read_csv("CEAS_08.csv")
COL_URL = "body"
COL_TYPE = "label"

df = df[[COL_URL, COL_TYPE]].dropna()

# Cek isi asli label pada CSV
print("Isi kolom label asli di CSV:")
print(df[COL_TYPE].value_counts())

# 2. Ambil sampel 5.000 baris
#df = df.sample(n=min(5000, len(df)), random_state=42)

# Label biner: mengenali berbagai variasi label aman (benign/good/legitimate/safe/0)
label_aman = {"benign", "good", "legitimate", "safe", "0", "0.0"}
df["label"] = df[COL_TYPE].apply(lambda x: 0 if str(x).strip().lower() in label_aman else 1)

print("\nDistribusi label biner (0=Aman, 1=Berbahaya):")
print(df["label"].value_counts())

# Validasi agar tidak error jika CSV memang hanya punya 1 kelas
if df["label"].nunique() < 2:
    raise ValueError("Dataset hanya memiliki 1 jenis label! Pastikan CSV berisi gabungan URL aman dan berbahaya.")

# 3. Ekstrak fitur leksikal untuk setiap URL
fitur_list = [ekstrak_fitur_url(u) for u in df[COL_URL]]
X = pd.DataFrame(fitur_list)
y = df["label"]

# 4. Split & Latih Random Forest
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# 5. Evaluasi & Simpan Model
y_pred = model.predict(X_test)
print("\nHasil Evaluasi:")
print(classification_report(y_test, y_pred, labels=[0, 1], target_names=["Aman", "Berbahaya"]))

joblib.dump(model, "url_model.pkl")
print("Berhasil disimpan: url_model.pkl")