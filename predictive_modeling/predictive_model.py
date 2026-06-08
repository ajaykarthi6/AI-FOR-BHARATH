"""
Predictive Modeling Using Machine Learning
==========================================
Key Features:
- Apply algorithms: Linear Regression, Decision Trees, Random Forest
- Train and test models for accuracy
- Visualize performance using Confusion Matrices and ROC Curves

Expected Outcome: Gain experience in supervised learning and model evaluation
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_curve, auc, ConfusionMatrixDisplay
)

warnings.filterwarnings("ignore")
os.makedirs("results", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA PREPARATION
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("  PREDICTIVE MODELING USING MACHINE LEARNING")
print("=" * 60)

data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

print(f"\n[Dataset] Breast Cancer Wisconsin")
print(f"  Samples  : {X.shape[0]}")
print(f"  Features : {X.shape[1]}")
print(f"  Classes  : {list(data.target_names)}")
print(f"  Class distribution:\n{y.value_counts().to_string()}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. SPLIT & SCALE
# ─────────────────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"\n[Split] Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. MODEL DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────
models = {
    "Linear Regression (Logistic)": {
        "model": LogisticRegression(max_iter=10000, random_state=42),
        "scaled": True,
    },
    "Decision Tree": {
        "model": DecisionTreeClassifier(max_depth=5, random_state=42),
        "scaled": False,
    },
    "Random Forest": {
        "model": RandomForestClassifier(n_estimators=100, random_state=42),
        "scaled": False,
    },
}

results = {}

# ─────────────────────────────────────────────────────────────────────────────
# 4. TRAIN & EVALUATE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "-" * 60)
print("  TRAINING & EVALUATION")
print("-" * 60)

for name, cfg in models.items():
    clf = cfg["model"]
    Xtr = X_train_sc if cfg["scaled"] else X_train
    Xte = X_test_sc  if cfg["scaled"] else X_test

    clf.fit(Xtr, y_train)
    y_pred = clf.predict(Xte)
    y_prob = clf.predict_proba(Xte)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    cv   = cross_val_score(clf, Xtr, y_train, cv=5, scoring="accuracy")
    cm   = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    results[name] = {
        "model": clf, "y_pred": y_pred, "y_prob": y_prob,
        "accuracy": acc, "cv_mean": cv.mean(), "cv_std": cv.std(),
        "cm": cm, "fpr": fpr, "tpr": tpr, "auc": roc_auc,
    }

    print(f"\n  [{name}]")
    print(f"    Test Accuracy   : {acc:.4f}")
    print(f"    CV Accuracy     : {cv.mean():.4f} +/- {cv.std():.4f}")
    print(f"    ROC-AUC         : {roc_auc:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=data.target_names)}")

# ─────────────────────────────────────────────────────────────────────────────
# 5. CONFUSION MATRICES
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Confusion Matrices - All Models", fontsize=16, fontweight="bold", y=1.02)

colors = ["Blues", "Greens", "Oranges"]
for ax, (name, res), cmap in zip(axes, results.items(), colors):
    disp = ConfusionMatrixDisplay(confusion_matrix=res["cm"],
                                  display_labels=data.target_names)
    disp.plot(ax=ax, cmap=cmap, colorbar=False)
    ax.set_title(name, fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

plt.tight_layout()
plt.savefig("results/confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n[Saved] results/confusion_matrices.png")

# ─────────────────────────────────────────────────────────────────────────────
# 6. ROC CURVES
# ─────────────────────────────────────────────────────────────────────────────
plt.figure(figsize=(9, 7))
line_styles = ["-", "--", "-."]
line_colors = ["#1f77b4", "#2ca02c", "#d62728"]

for (name, res), ls, lc in zip(results.items(), line_styles, line_colors):
    plt.plot(res["fpr"], res["tpr"], lw=2, linestyle=ls, color=lc,
             label=f"{name}  (AUC = {res['auc']:.3f})")

plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier (AUC = 0.500)")
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel("False Positive Rate", fontsize=12)
plt.ylabel("True Positive Rate", fontsize=12)
plt.title("ROC Curves - Model Comparison", fontsize=14, fontweight="bold")
plt.legend(loc="lower right", fontsize=10)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/roc_curves.png", dpi=150, bbox_inches="tight")
plt.close()
print("[Saved] results/roc_curves.png")

# ─────────────────────────────────────────────────────────────────────────────
# 7. ACCURACY & AUC COMPARISON
# ─────────────────────────────────────────────────────────────────────────────
names  = list(results.keys())
accs   = [r["accuracy"] for r in results.values()]
cv_m   = [r["cv_mean"]  for r in results.values()]
cv_s   = [r["cv_std"]   for r in results.values()]
aucs   = [r["auc"]      for r in results.values()]

x = np.arange(len(names))
width = 0.35

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Model Performance Summary", fontsize=15, fontweight="bold")

bars1 = ax1.bar(x - width/2, accs, width, label="Test Accuracy",
                color=["#4C72B0", "#55A868", "#C44E52"], alpha=0.85)
bars2 = ax1.bar(x + width/2, cv_m, width, yerr=cv_s, capsize=5,
                label="CV Accuracy (5-fold)", color=["#4C72B0", "#55A868", "#C44E52"],
                alpha=0.45, hatch="//")

ax1.set_ylabel("Accuracy", fontsize=12)
ax1.set_title("Accuracy Comparison", fontsize=12)
ax1.set_xticks(x)
ax1.set_xticklabels([n.split("(")[0].strip() for n in names], fontsize=9)
ax1.set_ylim(0.85, 1.01)
ax1.legend(fontsize=9)
ax1.bar_label(bars1, fmt="%.3f", padding=3, fontsize=9)
ax1.grid(axis="y", alpha=0.3)

bars3 = ax2.bar(names, aucs, color=["#4C72B0", "#55A868", "#C44E52"], alpha=0.85)
ax2.set_ylabel("ROC-AUC Score", fontsize=12)
ax2.set_title("ROC-AUC Comparison", fontsize=12)
ax2.set_xticks(range(len(names)))
ax2.set_xticklabels([n.split("(")[0].strip() for n in names], fontsize=9)
ax2.set_ylim(0.95, 1.005)
ax2.bar_label(bars3, fmt="%.3f", padding=3, fontsize=9)
ax2.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("results/model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("[Saved] results/model_comparison.png")

# ─────────────────────────────────────────────────────────────────────────────
# 8. FEATURE IMPORTANCE (Random Forest)
# ─────────────────────────────────────────────────────────────────────────────
rf = results["Random Forest"]["model"]
importances = pd.Series(rf.feature_importances_, index=X.columns)
top15 = importances.nlargest(15).sort_values()

plt.figure(figsize=(10, 7))
colors_bar = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(top15)))
top15.plot(kind="barh", color=colors_bar)
plt.xlabel("Feature Importance Score", fontsize=12)
plt.title("Top 15 Feature Importances - Random Forest", fontsize=13, fontweight="bold")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig("results/feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("[Saved] results/feature_importance.png")

# ─────────────────────────────────────────────────────────────────────────────
# 9. FINAL SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  FINAL SUMMARY")
print("=" * 60)
summary_df = pd.DataFrame({
    "Model"    : names,
    "Test Acc" : [f"{r['accuracy']:.4f}" for r in results.values()],
    "CV Acc"   : [f"{r['cv_mean']:.4f} +/- {r['cv_std']:.4f}" for r in results.values()],
    "ROC-AUC"  : [f"{r['auc']:.4f}" for r in results.values()],
})
print(summary_df.to_string(index=False))

best = max(results, key=lambda k: results[k]["auc"])
print(f"\n  Best Model (by AUC): {best}")
print(f"  AUC Score          : {results[best]['auc']:.4f}")
print("\n  Output files saved in: results/")
print("=" * 60)
