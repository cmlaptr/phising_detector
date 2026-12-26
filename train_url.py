import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from url_features import ekstrak_fitur_url

# 1. Load dataset URL utama
df = pd.read_csv("malicious_phish.csv")[["url", "type"]].dropna()

# Ambil sampel dulu agar proses training cepat di laptop (bisa dinaikkan ke 20000 / 50000)
df = df.sample(n=min(10000, len(df)), random_state=42)

# (Opsional) Jika sudah punya url_indonesia.csv, hapus tanda '#' pada 2 baris di bawah:
# df_id = pd.read_csv("url_indonesia.csv")[["url", "type"]].dropna()
# df = pd.concat([df, df_id], ignore_index=True)

# 2. Label biner: 0 = Aman, 1 = Berbahaya
label_aman = {"benign", "good", "legitimate", "safe", "0", "0.0"}
df["label"] = df["type"].apply(lambda x: 0 if str(x).strip().lower() in label_aman else 1)

print("Distribusi label (0=Aman, 1=Berbahaya):")
print(df["label"].value_counts())

# 3. Ekstrak 12 fitur leksikal
fitur_list = [ekstrak_fitur_url(u) for u in df["url"]]
X = pd.DataFrame(fitur_list)
y = df["label"]

# 4. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Hyperparameter Tuning Random Forest
param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [10, 20, None],
    "min_samples_split": [2, 5, 10],
    "class_weight": [None, "balanced"],
}

search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42, n_jobs=-1),
    param_distributions=param_grid,
    n_iter=10,
    cv=3,
    scoring="f1",
    random_state=42,
    n_jobs=-1,
)
search.fit(X_train, y_train)

print("\nParameter terbaik:", search.best_params_)
best_model = search.best_estimator_

# 6. Evaluasi & Simpan
y_pred = best_model.predict(X_test)
print("\nHasil Evaluasi:")
print(classification_report(y_test, y_pred, labels=[0, 1], target_names=["Aman", "Berbahaya"]))

joblib.dump(best_model, "url_model_tuned.pkl")
print("Berhasil disimpan: url_model_tuned.pkl")