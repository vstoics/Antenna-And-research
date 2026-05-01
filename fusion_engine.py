"""
HAWK-EYE — Sensor Fusion Engine + Alert Tier Logic
====================================================
Random Forest (200 trees) late-fusion of RF and visual evidence.

Inputs per detection window (9 features):
  1. RF confidence score      (0.0–1.0)
  2. Visual confidence score  (0.0–1.0)
  3. RF SNR estimate (dB)
  4. Temporal persistence — RF    (# consecutive positive windows)
  5. Temporal persistence — Visual
  6. AoA estimate (degrees, 0–180)
  7. AoA variance (degrees²)
  8. Multi-sensor agreement flag (0/1)
  9. Time-of-day prior (0=night, 1=day)

Output: Composite threat confidence → 4-tier alert

Alert tiers:
  0 → NO THREAT
  1 → TENTATIVE TRACK
  2 → POSSIBLE DRONE
  3 → CONFIRMED DRONE

Krithika E + Nivashini S R — Sri Sairam Engineering College
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__) + "/../rf_pipeline")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (confusion_matrix, classification_report,
                              accuracy_score)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

OUT = r"C:\Users\capv1\Downloads\HAWK_EYE_Source_Code\hawk_eye_code\outputs"
RNG = np.random.default_rng(42)

# ──────────────────────────────────────────────────────────────────────────────
# 1. Synthetic fusion dataset generator
# ──────────────────────────────────────────────────────────────────────────────

FUSION_FEATURE_NAMES = [
    "RF Confidence",
    "Visual Confidence",
    "RF SNR (dB)",
    "RF Temporal Persistence",
    "Visual Temporal Persistence",
    "AoA Estimate (°)",
    "AoA Variance (°²)",
    "Multi-Sensor Agreement",
    "Time-of-Day Prior",
]

ALERT_NAMES = ["NO THREAT", "TENTATIVE TRACK", "POSSIBLE DRONE", "CONFIRMED DRONE"]


def _clip(v, lo, hi):
    return float(np.clip(v, lo, hi))


def _generate_sample(alert_class: int) -> np.ndarray:
    """Generate one synthetic fusion feature vector for a given alert class."""

    if alert_class == 0:     # NO THREAT
        rf_conf    = _clip(RNG.beta(1, 8), 0, 0.29)
        vis_conf   = _clip(RNG.beta(1, 8), 0, 0.29)
        rf_snr     = float(RNG.uniform(-20, 0))
        rf_pers    = int(RNG.integers(0, 2))
        vis_pers   = int(RNG.integers(0, 2))
        aoa        = float(RNG.uniform(0, 180))
        aoa_var    = float(RNG.uniform(20, 90))
        agreement  = 0
        tod        = int(RNG.integers(0, 2))

    elif alert_class == 1:   # TENTATIVE TRACK
        rf_conf    = _clip(RNG.beta(2, 3) * 0.5 + 0.3, 0.3, 0.49)
        vis_conf   = _clip(RNG.beta(1, 3), 0.0, 0.39)
        rf_snr     = float(RNG.uniform(-5, 10))
        rf_pers    = int(RNG.integers(2, 5))
        vis_pers   = int(RNG.integers(0, 4))
        aoa        = float(RNG.uniform(0, 180))
        aoa_var    = float(RNG.uniform(10, 40))
        agreement  = int(RNG.choice([0, 1], p=[0.6, 0.4]))
        tod        = int(RNG.integers(0, 2))

    elif alert_class == 2:   # POSSIBLE DRONE
        rf_conf    = _clip(RNG.beta(4, 2) * 0.3 + 0.5, 0.5, 0.74)
        vis_conf   = _clip(RNG.beta(3, 2) * 0.3 + 0.4, 0.4, 0.64)
        rf_snr     = float(RNG.uniform(5, 20))
        rf_pers    = int(RNG.integers(4, 7))
        vis_pers   = int(RNG.integers(4, 7))
        aoa        = float(RNG.uniform(20, 160))
        aoa_var    = float(RNG.uniform(2, 15))
        agreement  = 1
        tod        = int(RNG.integers(0, 2))

    else:                    # CONFIRMED DRONE
        rf_conf    = _clip(RNG.beta(8, 1) * 0.25 + 0.75, 0.75, 1.0)
        vis_conf   = _clip(RNG.beta(7, 1) * 0.35 + 0.65, 0.65, 1.0)
        rf_snr     = float(RNG.uniform(10, 35))
        rf_pers    = int(RNG.integers(6, 15))
        vis_pers   = int(RNG.integers(6, 15))
        aoa        = float(RNG.uniform(20, 160))
        aoa_var    = float(RNG.uniform(0.1, 5))
        agreement  = 1
        tod        = int(RNG.integers(0, 2))

    return np.array([rf_conf, vis_conf, rf_snr, rf_pers, vis_pers,
                     aoa, aoa_var, agreement, tod], dtype=np.float32)


def generate_fusion_dataset(n_per_class: int = 600) -> tuple:
    X, y = [], []
    for cls in range(4):
        for _ in range(n_per_class):
            X.append(_generate_sample(cls))
            y.append(cls)
    return np.array(X), np.array(y)


# ──────────────────────────────────────────────────────────────────────────────
# 2. Alert Tier Logic (deterministic gating — runs on top of RF model)
# ──────────────────────────────────────────────────────────────────────────────

def apply_alert_tier(rf_conf: float,
                     vis_conf: float,
                     rf_persist: int,
                     vis_persist: int) -> int:
    """
    Deterministic tiered gating (no ML — hard thresholds with temporal gate).
    Returns alert tier integer 0-3.
    """
    # NO THREAT
    if rf_conf < 0.3 and vis_conf < 0.3:
        return 0

    # TENTATIVE TRACK — at least one sensor above 0.3 AND ≥2 consecutive windows
    if (rf_conf >= 0.3 or vis_conf >= 0.3):
        if rf_persist >= 2 or vis_persist >= 2:
            if rf_conf < 0.5 or vis_conf < 0.4:
                return 1

    # POSSIBLE DRONE
    if rf_conf >= 0.5 and vis_conf >= 0.4:
        if rf_persist >= 4 and vis_persist >= 4:
            if rf_conf < 0.75 or vis_conf < 0.65:
                return 2

    # CONFIRMED DRONE
    if rf_conf >= 0.75 and vis_conf >= 0.65:
        if rf_persist >= 6 and vis_persist >= 6:
            return 3

    return 1   # default: tentative if above 0.3 but thresholds not fully met


# ──────────────────────────────────────────────────────────────────────────────
# 3. Explainability Rule Engine
# ──────────────────────────────────────────────────────────────────────────────

def explain_alert(rf_conf: float,
                  vis_conf: float,
                  rf_snr: float,
                  rf_persist: int,
                  vis_persist: int,
                  aoa_deg: float,
                  alert_tier: int) -> str:
    """
    Generate a plain-English reason code for the alert.
    This is what appears in the HAWK-EYE operator dashboard.
    """
    parts = []

    if rf_conf >= 0.75:
        parts.append(f"RF 2.4 GHz FHSS burst (confidence {rf_conf:.2f})")
    elif rf_conf >= 0.5:
        parts.append(f"Possible RF drone signal (confidence {rf_conf:.2f})")
    elif rf_conf >= 0.3:
        parts.append(f"Weak RF signature (confidence {rf_conf:.2f})")

    if vis_conf >= 0.65:
        parts.append(f"visual track {vis_persist} consecutive frames")
    elif vis_conf >= 0.4:
        parts.append(f"possible visual target ({vis_persist} frames)")

    if rf_snr > 10:
        parts.append(f"RF SNR {rf_snr:.0f} dB (strong)")
    elif rf_snr > 0:
        parts.append(f"RF SNR {rf_snr:.0f} dB (moderate)")

    if aoa_deg is not None and 0 < aoa_deg < 180:
        parts.append(f"AoA stable at {aoa_deg:.0f}°")

    tier_word = ALERT_NAMES[alert_tier]
    if not parts:
        return f"[{tier_word}] Insufficient evidence — routine monitoring."
    return f"[{tier_word}] " + " + ".join(parts) + f" → {tier_word}"


# ──────────────────────────────────────────────────────────────────────────────
# 4. Train Random Forest
# ──────────────────────────────────────────────────────────────────────────────

def train_fusion_engine(n_per_class: int = 600) -> tuple:
    print("=" * 60)
    print("HAWK-EYE  |  Random Forest Fusion Engine")
    print("=" * 60)

    print(f"\n[1/3] Generating fusion dataset ({n_per_class} samples/class)...")
    X, y = generate_fusion_dataset(n_per_class=n_per_class)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42)

    print(f"[2/3] Training Random Forest (200 trees)...")
    rf = RandomForestClassifier(n_estimators=200, max_depth=None,
                                min_samples_split=4, random_state=42,
                                n_jobs=-1)
    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    proba  = rf.predict_proba(X_test)

    print(f"\n  Test Accuracy: {acc*100:.1f}%")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=ALERT_NAMES, digits=3))

    # FPR reduction vs single-sensor baseline
    # Single sensor baseline: RF-only → classifies only by rf_conf threshold
    y_rf_only = np.where(X_test[:, 0] >= 0.75, 3,
                np.where(X_test[:, 0] >= 0.5,  2,
                np.where(X_test[:, 0] >= 0.3,  1, 0)))
    fp_single = np.sum((y_rf_only >= 2) & (y_test < 2))
    fp_fusion = np.sum((y_pred   >= 2) & (y_test < 2))
    fpr_reduction = (fp_single - fp_fusion) / (fp_single + 1e-9) * 100
    print(f"\n  False Positives — Single-sensor RF-only : {fp_single}")
    print(f"  False Positives — Fusion engine         : {fp_fusion}")
    print(f"  FPR Reduction                           : {fpr_reduction:.1f}%  (target ≥ 50%)")

    print(f"\n[3/3] Saving plots...")
    _plot_fusion_results(y_test, y_pred, rf, fpr_reduction, X_test)

    return rf, acc, fpr_reduction


def _plot_fusion_results(y_test, y_pred, rf, fpr_reduction, X_test):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("HAWK-EYE  |  Random Forest Fusion Engine\nSri Sairam Engineering College",
                 fontsize=13, fontweight="bold")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=["NO", "TENT.", "POSS.", "CONF."],
                yticklabels=["NO", "TENT.", "POSS.", "CONF."],
                linewidths=0.5, linecolor="white")
    axes[0].set_xlabel("Predicted", fontsize=10)
    axes[0].set_ylabel("Actual", fontsize=10)
    axes[0].set_title(f"Confusion Matrix\n4-Tier Alert Classification", fontsize=10, fontweight="bold")

    # Feature importances
    importances = rf.feature_importances_
    idx = np.argsort(importances)
    colours = ["#2E75B6" if i >= 0.08 else "#B8CCE4" for i in importances[idx]]
    axes[1].barh(range(9), importances[idx], color=colours, edgecolor="white")
    axes[1].set_yticks(range(9))
    axes[1].set_yticklabels([FUSION_FEATURE_NAMES[i] for i in idx], fontsize=8)
    axes[1].set_xlabel("Feature Importance (Gini)", fontsize=10)
    axes[1].set_title("Fusion Feature Importances\n(Random Forest — 200 trees)", fontsize=10, fontweight="bold")
    axes[1].grid(True, alpha=0.3, axis="x")

    # FPR comparison
    cats   = ["RF-only\n(single sensor)", "HAWK-EYE\nFusion Engine"]
    fp_s   = len(np.where((np.where(X_test[:,0]>=0.75,3,
                            np.where(X_test[:,0]>=0.5,2,
                            np.where(X_test[:,0]>=0.3,1,0)))>=2)
                           & (y_test<2))[0])
    fp_f   = len(np.where((rf.predict(X_test)>=2) & (y_test<2))[0])
    bars   = axes[2].bar(cats, [fp_s, fp_f],
                         color=["#ED7D31", "#2E75B6"], edgecolor="white", linewidth=0.5)
    axes[2].set_ylabel("False Positives (Alert Level ≥ POSSIBLE)", fontsize=9)
    axes[2].set_title(f"FPR Reduction: {fpr_reduction:.0f}%\n(Target ≥ 50%)", fontsize=10, fontweight="bold")
    for bar, val in zip(bars, [fp_s, fp_f]):
        axes[2].text(bar.get_x() + bar.get_width()/2, val + 0.3,
                     str(val), ha="center", va="bottom", fontsize=11, fontweight="bold")
    axes[2].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(f"{OUT}/fusion_engine_results.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved → outputs/fusion_engine_results.png")


# ──────────────────────────────────────────────────────────────────────────────
# 5. Live inference demo (shows explainability)
# ──────────────────────────────────────────────────────────────────────────────

def demo_inference(rf_model):
    print("\n" + "=" * 60)
    print("DEMO — Live Alert Inference with Explainability")
    print("=" * 60)

    scenarios = [
        ("Confirmed Drone Attack",  0.88, 0.91, 22.0, 9, 10, 127.0),
        ("Possible Drone",          0.62, 0.55, 12.0, 5,  5,  45.0),
        ("Tentative / Wi-Fi noise", 0.38, 0.22,  3.0, 2,  1,  90.0),
        ("No Threat (background)",  0.10, 0.05, -8.0, 0,  0, 999.0),
    ]

    for name, rf_c, vis_c, snr, rf_p, vis_p, aoa in scenarios:
        feat = np.array([[rf_c, vis_c, snr, rf_p, vis_p,
                          aoa if aoa < 180 else 90, 2.0, 1, 1]])
        tier = int(rf_model.predict(feat)[0])
        conf = float(rf_model.predict_proba(feat)[0][tier])
        reason = explain_alert(rf_c, vis_c, snr, rf_p, vis_p,
                               aoa if aoa < 180 else None, tier)
        print(f"\n  Scenario : {name}")
        print(f"  Inputs   : RF={rf_c:.2f} | Vis={vis_c:.2f} | SNR={snr:.0f}dB | "
              f"Persist({rf_p},{vis_p}) | AoA={aoa:.0f}°")
        print(f"  Tier     : [{tier}] {ALERT_NAMES[tier]}  (model confidence {conf:.1%})")
        print(f"  Reason   : {reason}")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    rf_model, acc, fpr = train_fusion_engine(n_per_class=600)
    demo_inference(rf_model)
    print(f"\n✅  Fusion engine complete.  Accuracy: {acc*100:.1f}%  |  FPR reduction: {fpr:.0f}%")
