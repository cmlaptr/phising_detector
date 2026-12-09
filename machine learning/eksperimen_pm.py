import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import time

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix
)
from xgboost import XGBClassifier
from url_features import ekstrak_fitur_url

# ==========================================================
# 1. LOAD DATASET PENUH & EKSTRAKSI FITUR LEKSIKAL
# ==========================================================
print("=== 1. MEMUAT DATASET PENUH & EKSTRAKSI FITUR ===")
df = pd.read_csv("CEAS_08.csv")[["body", "label"]].dropna()

label_aman = {"benign", "good", "legitimate", "safe", "0", "0.0"}
df["label"] = df["body"].index.map(
    lambda idx: 0 if str(df.loc[idx, "label"]).strip().lower() in label_aman else 1
)

print(f"Total data valid: {len(df)} baris")
print("Distribusi Kelas (0=Aman, 1=Berbahaya):")
print(df["label"].value_counts())

print("\nMengekstrak fitur leksikal (harap tunggu sebentar)...")
t0 = time.time()
fitur_list = [ekstrak_fitur_url(u) for u in df["body"]]
X = pd.DataFrame(fitur_list)
y = df["label"]
print(f"Ekstraksi selesai dalam {time.time() - t0:.2f} detik. Jumlah fitur: {X.shape[1]}")

# Stratified Train-Test Split (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ==========================================================
# 2. KOMPARASI 4 ALGORITMA BASELINE (DATA PENUH)
# ==========================================================
print("\n=== 2. KOMPARASI ALGORITMA BASELINE ===")
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest (Baseline)": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "XGBoost": XGBClassifier(n_estimators=100, random_state=42, eval_metric="logloss", n_jobs=-1)
}

hasil_komparasi = []
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for nama, clf in models.items():
    mulai = time.time()
    # 5-Fold Cross Validation pada data latih
    cv_f1 = cross_val_score(clf, X_train, y_train, cv=skf, scoring="f1", n_jobs=-1).mean()
    
    # Latih & Evaluasi di data uji
    clf.fit(X_train, y_train)
    durasi = time.time() - mulai
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]
    
    hasil_komparasi.append({
        "Algoritma": nama,
        "CV F1-Score (5-Fold)": round(cv_f1, 4),
        "Test Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred), 4),
        "Recall": round(recall_score(y_test, y_pred), 4),
        "F1-Score": round(f1_score(y_test, y_pred), 4),
        "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),
        "Waktu (detik)": round(durasi, 2)
    })

df_hasil = pd.DataFrame(hasil_komparasi)
print("\nTabel Perbandingan Performa Algoritma:")
print(df_hasil.to_string(index=False))

# ==========================================================
# 3. HYPERPARAMETER TUNING (RANDOMIZED SEARCH CV)
# ==========================================================
print("\n=== 3. HYPERPARAMETER TUNING PADA RANDOM FOREST ===")
param_dist = {
    "n_estimators": [100, 200, 300],
    "max_depth": [15, 25, 35, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2"]
}

rf_base = RandomForestClassifier(random_state=42, n_jobs=-1)
random_search = RandomizedSearchCV(
    estimator=rf_base,
    param_distributions=param_dist,
    n_iter=12,
    cv=3,
    scoring="f1",
    random_state=42,
    n_jobs=-1,
    verbose=1
)

random_search.fit(X_train, y_train)
best_rf = random_search.best_estimator_

print("\nParameter Terbaik Hasil Tuning:")
print(random_search.best_params_)

# Evaluasi Model Setelah Tuning
y_pred_tuned = best_rf.predict(X_test)
y_prob_tuned = best_rf.predict_proba(X_test)[:, 1]

print("\nClassification Report (Random Forest - Tuned):")
print(classification_report(y_test, y_pred_tuned, target_names=["Aman (0)", "Berbahaya (1)"]))
print(f"ROC-AUC Score (Tuned): {roc_auc_score(y_test, y_prob_tuned):.4f}")

# Simpan model hasil tuning sebagai model terbaik
joblib.dump(best_rf, "url_model_tuned.pkl")
print("Model terbaik disimpan ke: url_model_tuned.pkl")

# ==========================================================
# 4. VISUALISASI UNTUK LAPORAN (CONFUSION MATRIX & FEATURE IMPORTANCE)
# ==========================================================
print("\n=== 4. MEMBUAT GRAFIK EVALUASI ===")
plt.style.use("seaborn-v0_8-whitegrid")

# Grafik 1: Confusion Matrix
cm = confusion_matrix(y_test, y_pred_tuned)
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["Prediksi Aman (0)", "Prediksi Berbahaya (1)"],
    yticklabels=["Aktual Aman (0)", "Aktual Berbahaya (1)"]
)
plt.title("Confusion Matrix - Random Forest (Tuned)", fontsize=12, fontweight="bold")
plt.ylabel("Label Aktual")
plt.xlabel("Label Prediksi")
plt.tight_layout()
plt.savefig("grafik_confusion_matrix.png", dpi=300)
plt.close()

# Grafik 2: Feature Importance
importances = pd.Series(best_rf.feature_importances_, index=X.columns).sort_values(ascending=True)
plt.figure(figsize=(8, 5))
importances.plot(kind="barh", color="#2b5c8f")
plt.title("Tingkat Pengaruh Fitur Leksikal (Feature Importance)", fontsize=12, fontweight="bold")
plt.xlabel("Skor Importance (Gini Importance)")
plt.ylabel("Nama Fitur")
plt.tight_layout()
plt.savefig("grafik_feature_importance.png", dpi=300)
plt.close()

print("Grafik berhasil disimpan:")
print("- grafik_confusion_matrix.png")
print("- grafik_feature_importance.png")