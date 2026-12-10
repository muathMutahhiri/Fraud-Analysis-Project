"""
Step 2 - SVM (SVC) for Exam-Cheating detection.
Pipeline (everything fitted inside each CV fold -> no leakage):
    StandardScaler -> PCA -> SMOTE (train folds only) -> SVC
Usage:  python 02_svc.py            (needs features_train.npz from step 1)
Install: pip install scikit-learn imbalanced-learn matplotlib pandas numpy joblib
"""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import (recall_score, precision_score, f1_score, accuracy_score,
                             average_precision_score, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay, precision_recall_curve, roc_curve)
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

SEED = 42
d = np.load("features_train.npz", allow_pickle=True)
X, y, label5 = d["X"], d["y"], d["label5"]

# ------------------------------------------------------------------ split
# The provided test/ folder has NO labels, so we hold out 20% of the labelled
# train folder as the final test set (stratified, fixed seed, used ONCE at the end).
# ** All team members must use the SAME split -> it is saved to split_indices.npz **
idx = np.arange(len(y))
tr, te = train_test_split(idx, test_size=0.20, stratify=label5, random_state=SEED)
np.savez("split_indices.npz", train=tr, test=te)
Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
print(f"train={len(tr)} (fraud {ytr.mean():.1%}) | test={len(te)} (fraud {yte.mean():.1%})")

# ------------------------------------------------------------------ pipeline
pipe = Pipeline([
    ("scale", StandardScaler()),
    ("pca", PCA(random_state=SEED)),
    ("smote", SMOTE(random_state=SEED)),      # applied ONLY on training part of each fold
    ("svc", SVC(random_state=SEED)),
])
grid = [
    {"pca__n_components": [64, 128, 256],
     "svc__kernel": ["rbf"],
     "svc__C": [0.1, 1, 10, 100],
     "svc__gamma": ["scale", 1e-3, 1e-2]},
    {"pca__n_components": [64, 128, 256],
     "svc__kernel": ["linear"],
     "svc__C": [0.01, 0.1, 1, 10]},
]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
gs = GridSearchCV(pipe, grid, cv=cv, n_jobs=-1, verbose=1, refit=True,
                  scoring={"auprc": "average_precision", "roc_auc": "roc_auc",
                           "recall": "recall", "precision": "precision"},
                  )
# refit on AUPRC (primary metric for fraud)
gs.refit = "auprc"
gs.fit(Xtr, ytr)

cvr = pd.DataFrame(gs.cv_results_).sort_values("rank_test_auprc")
cvr[["params", "mean_test_auprc", "mean_test_roc_auc", "mean_test_recall",
     "mean_test_precision"]].to_csv("svc_cv_results.csv", index=False)
print("Best params:", gs.best_params_, "| CV AUPRC = %.4f" % gs.best_score_)

# ------------------------------------------------------------------ final test (once)
best = gs.best_estimator_
score = best.decision_function(Xte)           # ranking score for AUPRC / ROC-AUC
pred = best.predict(Xte)                      # default threshold (score > 0)
res = {
    "Model": "SVM (SVC)",
    "Accuracy": accuracy_score(yte, pred),
    "Recall": recall_score(yte, pred),
    "Precision": precision_score(yte, pred),
    "F1": f1_score(yte, pred),
    "AUPRC": average_precision_score(yte, score),
    "ROC-AUC": roc_auc_score(yte, score),
    "Baseline AUPRC (= fraud share)": yte.mean(),
}
pd.DataFrame([res]).round(4).to_csv("svc_test_metrics.csv", index=False)
json.dump({"best_params": {k: str(v) for k, v in gs.best_params_.items()},
           "cv_auprc": gs.best_score_, **res}, open("svc_summary.json", "w"), indent=2, default=float)
print(pd.DataFrame([res]).round(4).T)

# save scores so the team can overlay all models' curves later
np.savez("svc_test_scores.npz", y_true=yte, score=score, pred=pred)

# ------------------------------------------------------------------ plots
cm = confusion_matrix(yte, pred)
ConfusionMatrixDisplay(cm, display_labels=["Normal (0)", "Fraud (1)"]).plot(cmap="Blues", values_format="d")
plt.title("SVM - Confusion Matrix (test)"); plt.tight_layout(); plt.savefig("svc_confusion_matrix.png", dpi=200); plt.close()

p, r, _ = precision_recall_curve(yte, score)
plt.plot(r, p, label=f"SVM (AUPRC={res['AUPRC']:.3f})")
plt.axhline(yte.mean(), ls="--", c="gray", label="No-skill")
plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall curve"); plt.legend()
plt.tight_layout(); plt.savefig("svc_pr_curve.png", dpi=200); plt.close()

fpr, tpr, _ = roc_curve(yte, score)
plt.plot(fpr, tpr, label=f"SVM (AUC={res['ROC-AUC']:.3f})"); plt.plot([0, 1], [0, 1], "--", c="gray")
plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title("ROC curve"); plt.legend()
plt.tight_layout(); plt.savefig("svc_roc_curve.png", dpi=200); plt.close()

# per-category recall: which kinds of cheating does the model miss?
sub = pd.DataFrame({"label5": label5[te], "pred": pred})
print("\nFraud-detection rate per original category:")
print(sub.assign(flagged=sub.pred).groupby("label5")["flagged"].agg(["mean", "count"]).round(3))
sub.groupby("label5")["pred"].agg(["mean", "count"]).round(3).to_csv("svc_per_category.csv")
