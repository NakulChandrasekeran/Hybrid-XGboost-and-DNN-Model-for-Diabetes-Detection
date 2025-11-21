import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve, precision_recall_curve
)
from xgboost import XGBClassifier, DMatrix, Booster
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
import tensorflow as tf
tf.random.set_seed(42)
np.random.seed(42)

# -------------------------------------------------------
#  Load and preprocess data
# -------------------------------------------------------
df = pd.read_csv("diabetes.csv")

cols_to_fix = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
for c in cols_to_fix:
    df[c] = df[c].replace(0, np.nan)
    df[c] = df[c].fillna(df[c].median())

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)

# -------------------------------------------------------
#  Define models
# -------------------------------------------------------
print("[INFO] Training XGBoost...")
xgb = XGBClassifier(
    n_estimators=400, learning_rate=0.03, max_depth=4,
    subsample=0.9, colsample_bytree=0.9, gamma=0.1,
    eval_metric="logloss", use_label_encoder=False,
    random_state=42
)
xgb.fit(X_train, y_train)

print("[INFO] Training Deep Neural Network...")
def build_dnn(input_dim):
    model = Sequential([
        Dense(128, activation="relu", input_shape=(input_dim,)),
        BatchNormalization(),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer=Adam(0.001), loss="binary_crossentropy", metrics=["accuracy"])
    return model

dnn = build_dnn(X_train.shape[1])
dnn.fit(X_train, y_train, epochs=200, batch_size=16, validation_split=0.15, verbose=0)

# -------------------------------------------------------
#  Evaluate Hybrid Ensemble
# -------------------------------------------------------
p_xgb = xgb.predict_proba(X_test)[:, 1]
p_dnn = dnn.predict(X_test, verbose=0).ravel()

# weighted fusion (optimized weights)
weight_xgb, weight_dnn, threshold = 0.85, 0.15, 0.4
p_final = (weight_xgb * p_xgb + weight_dnn * p_dnn)
y_pred = (p_final >= threshold).astype(int)

# metrics
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, p_final)

print("\n=== TWO-MODEL HYBRID RESULTS ===")
print(f"Accuracy : {acc:.3f}")
print(f"Precision: {prec:.3f}")
print(f"Recall   : {rec:.3f}")
print(f"F1 Score : {f1:.3f}")
print(f"AUC      : {auc:.3f}")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -------------------------------------------------------
#  Visualization
# -------------------------------------------------------
# ROC Curve
fpr, tpr, _ = roc_curve(y_test, p_final)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}", color="blue", lw=2)
plt.plot([0, 1], [0, 1], "--", color="gray")
plt.title("ROC Curve - Hybrid XGB + DNN")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(True)
plt.savefig("roc_curve_hybrid.png", dpi=300, bbox_inches="tight")
plt.close()

# Precision-Recall Curve
precisions, recalls, _ = precision_recall_curve(y_test, p_final)
plt.figure(figsize=(6, 5))
plt.plot(recalls, precisions, color="green", lw=2)
plt.title("Precision-Recall Curve - Hybrid Model")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.grid(True)
plt.savefig("pr_curve_hybrid.png", dpi=300, bbox_inches="tight")
plt.close()

# Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
plt.title("Confusion Matrix - Hybrid XGB + DNN")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("confusion_matrix_hybrid.png", dpi=300, bbox_inches="tight")
plt.close()

# Feature Importance (XGBoost)
plt.figure(figsize=(8, 6))
xgb_importance = xgb.feature_importances_
sorted_idx = np.argsort(xgb_importance)
plt.barh(X.columns[sorted_idx], xgb_importance[sorted_idx], color="skyblue")
plt.title("Feature Importance (XGBoost)")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.savefig("feature_importance_xgb.png", dpi=300, bbox_inches="tight")
plt.close()

# -------------------------------------------------------
# Save models and results
# -------------------------------------------------------
import os
SAVE_DIR = "artifacts_two_hybrid"
os.makedirs(SAVE_DIR, exist_ok=True)

xgb.save_model(f"{SAVE_DIR}/xgb_model.json")
dnn.save(f"{SAVE_DIR}/dnn_model.h5")
joblib.dump(scaler, f"{SAVE_DIR}/scaler.pkl")

config = {
    "weight_xgb": weight_xgb,
    "weight_dnn": weight_dnn,
    "threshold": threshold,
    "accuracy": acc,
    "precision": prec,
    "recall": rec,
    "f1": f1,
    "auc": auc
}
with open(f"{SAVE_DIR}/config.json", "w") as f:
    json.dump(config, f, indent=4)

print("\n[INFO] All models, metrics, and plots saved successfully ✅")
print("[INFO] Files saved in:", SAVE_DIR)
print("\nGenerated Plots:")
print(" - roc_curve_hybrid.png")
print(" - pr_curve_hybrid.png")
print(" - confusion_matrix_hybrid.png")
print(" - feature_importance_xgb.png")
