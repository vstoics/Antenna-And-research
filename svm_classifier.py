"""
HAWK-EYE — SVM Baseline RF Classifier
========================================
Trains an SVM on the 12-D physics-aware feature vector.
Reproduces the 83% 3-class accuracy baseline (Gopika N + Vedha Shree R).

Classes:  0 = Drone-Control (FHSS)
          1 = Wi-Fi (OFDM)
          2 = Noise

Gopika N + Vedha Shree R — Sri Sairam Engineering College
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__) + "/../rf_pipeline")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (classification_report, confusion_matrix,
                              ConfusionMatrixDisplay, accuracy_score)
from sklearn.pipeline import Pipeline

from signal_generator import generate_dataset, CLASS_NAMES
from feature_extractor import extract_dataset_features, FEATURE_NAMES


# ──────────────────────────────────────────────────────────────────────────────
# 1. Data
# ──────────────────────────────────────────────────────────────────────────────

N_PER_CLASS = 200          # 200 × 3 = 600 samples total (like the desktop run)

print("=" * 60)
print("HAWK-EYE  |  SVM Baseline RF Classifier")
print("=" * 60)
print(f"\n[1/4] Generating IQ dataset  ({N_PER_CLASS} samples/class)...")
X_iq, y = generate_dataset(n_per_class=N_PER_CLASS, snr_range_db=(-5, 25))

print(f"[2/4] Extracting 12-D features...")
X = extract_dataset_features(X_iq, verbose=False)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

print(f"      Train: {len(X_train)}   Test: {len(X_test)}")


# ──────────────────────────────────────────────────────────────────────────────
# 2. Train SVM
# ──────────────────────────────────────────────────────────────────────────────

print("\n[3/4] Training SVM (RBF kernel, C=10, gamma=scale)...")

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("svm",    SVC(kernel="rbf", C=10, gamma="scale",
                   probability=True, random_state=42))
])
pipe.fit(X_train, y_train)

y_pred   = pipe.predict(X_test)
acc      = accuracy_score(y_test, y_pred)
cv_score = cross_val_score(pipe, X, y, cv=5, scoring="accuracy")

print(f"\n  Test Accuracy     : {acc*100:.1f}%")
print(f"  5-Fold CV Mean    : {cv_score.mean()*100:.1f}%  ± {cv_score.std()*100:.1f}%")
print(f"\n  Classification Report:")
print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=3))


# ──────────────────────────────────────────────────────────────────────────────
# 3. Plots
# ──────────────────────────────────────────────────────────────────────────────

print("[4/4] Saving plots...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("HAWK-EYE  |  SVM Baseline RF Classifier\nSri Sairam Engineering College",
             fontsize=13, fontweight="bold")

# — Confusion matrix —
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
            xticklabels=[n.split(" ")[0] for n in CLASS_NAMES],
            yticklabels=[n.split(" ")[0] for n in CLASS_NAMES],
            linewidths=0.5, linecolor="white")
axes[0].set_xlabel("Predicted", fontsize=11)
axes[0].set_ylabel("Actual", fontsize=11)
axes[0].set_title(f"Confusion Matrix  (Test Acc = {acc*100:.1f}%)", fontsize=11, fontweight="bold")

# — Feature importance (SVM coefs via linear proxy) —
# Use a linear SVM to get feature weights for visualisation
from sklearn.svm import LinearSVC
pipe_lin = Pipeline([("scaler", StandardScaler()),
                     ("svm", LinearSVC(C=1.0, max_iter=5000, random_state=42))])
pipe_lin.fit(X_train, y_train)
importances = np.mean(np.abs(pipe_lin.named_steps["svm"].coef_), axis=0)
importances /= importances.max()

colours = ["#2E75B6" if i >= 0.5 else "#B8CCE4" for i in importances]
axes[1].barh(range(12), importances[np.argsort(importances)],
             color=np.array(colours)[np.argsort(importances)])
axes[1].set_yticks(range(12))
axes[1].set_yticklabels(
    [FEATURE_NAMES[i] for i in np.argsort(importances)], fontsize=8)
axes[1].set_xlabel("Normalised Feature Importance", fontsize=10)
axes[1].set_title("12-D Feature Importance (Linear SVM Weights)", fontsize=11, fontweight="bold")
axes[1].axvline(0.5, color="red", linestyle="--", linewidth=1, alpha=0.7, label="Threshold")
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(r"C:\Users\capv1\Downloads\HAWK_EYE_Source_Code\hawk_eye_code\outputs/svm_results.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → outputs/svm_results.png")

# — Accuracy vs SNR curve —
snr_bins   = np.arange(-10, 26, 5)
accs_drone = []

rng2 = np.random.default_rng(99)

for snr in snr_bins:
    from signal_generator import generate_drone_fhss, generate_wifi_ofdm, generate_noise
    Xs, ys = [], []
    for _ in range(60):
        Xs.append(generate_drone_fhss(snr_db=float(snr)));  ys.append(0)
        Xs.append(generate_wifi_ofdm(snr_db=float(snr)));   ys.append(1)
        Xs.append(generate_noise());                          ys.append(2)
    Xf = extract_dataset_features(np.array(Xs), verbose=False)
    a  = accuracy_score(ys, pipe.predict(Xf))
    accs_drone.append(a * 100)

fig2, ax2 = plt.subplots(figsize=(8, 4))
ax2.plot(snr_bins, accs_drone, "o-", color="#2E75B6", linewidth=2,
         markersize=6, label="SVM 3-class accuracy")
ax2.axhline(83, color="gray", linestyle="--", linewidth=1, label="Baseline target (83%)")
ax2.axhline(85, color="green", linestyle="--", linewidth=1, label="1D-CNN target (85%)")
ax2.fill_between(snr_bins, 0, accs_drone, alpha=0.1, color="#2E75B6")
ax2.set_xlabel("SNR (dB)", fontsize=11)
ax2.set_ylabel("Accuracy (%)", fontsize=11)
ax2.set_ylim(0, 105)
ax2.set_title("SVM 3-Class Accuracy vs. SNR\nHAWK-EYE RF Classifier — SSEC", fontsize=12, fontweight="bold")
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r"C:\Users\capv1\Downloads\HAWK_EYE_Source_Code\hawk_eye_code\outputs\accuracy_vs_snr.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → outputs/accuracy_vs_snr.png")

print("\n✅  SVM Baseline training complete.")
print(f"    Final test accuracy: {acc*100:.1f}%")
