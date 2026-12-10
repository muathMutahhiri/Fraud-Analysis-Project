"""
Step 3 - Model shootout on the SAME features and the SAME split as 02_svc.py.
Pipeline for every model (all fitted inside each CV fold -> no leakage):
    StandardScaler -> PCA(128) -> SMOTE (training part of the fold only) -> classifier
Tuning: stratified 5-fold CV on the training split only, refit on AUPRC.
The test split is used once, at the end.

Needs (same folder): features_train.npz  (from 01_extract_features.py)
                     split_indices.npz   (created by 02_svc.py)
Usage:  python 03_shootout.py            # full run
        python 03_shootout.py --fast     # 1 value per grid, quick smoke test
Install: pip install scikit-learn imbalanced-learn matplotlib pandas numpy
         pip install xgboost lightgbm     (optional: adds 2 more models)
"""
import argparse, warnings
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (recall_score, precision_score, f1_score, accuracy_score,
                             average_precision_score, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay, precision_recall_curve, roc_curve)
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

ap = argparse.ArgumentParser()
ap.add_argument("--fast", action="store_true")
args = ap.parse_args()
SEED = 42
warnings.filterwarnings("ignore")

d = np.load("features_train.npz", allow_pickle=True)
X, y, label5 = d["X"], d["y"], d["label5"]
s = np.load("split_indices.npz")
tr, te = s["train"], s["test"]
Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
print(f"train={len(tr)} (fraud {ytr.mean():.1%}) | test={len(te)} (fraud {yte.mean():.1%})")

# ---------------------------------------------------------------- models + grids
models = {
    "Logistic Regression": (LogisticRegression(max_iter=5000, random_state=SEED),
                            {"clf__C": [0.01, 0.1, 1, 10]}),
    "KNN": (KNeighborsClassifier(),
            {"clf__n_neighbors": [3, 5, 11, 21], "clf__weights": ["uniform", "distance"]}),
    "Decision Tree": (DecisionTreeClassifier(random_state=SEED),
                      {"clf__max_depth": [3, 5, 10, None], "clf__min_samples_leaf": [1, 5]}),
    "SVM": (SVC(kernel="rbf", random_state=SEED),
            {"clf__C": [1, 10, 100], "clf__gamma": ["scale", 1e-3]}),
    "Random Forest": (RandomForestClassifier(random_state=SEED, n_jobs=-1),
                      {"clf__n_estimators": [200, 500], "clf__max_depth": [10, None],
                       "clf__min_samples_leaf": [1, 3]}),
    "Gaussian NB": (GaussianNB(),
                    {"clf__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1]}),
    "AdaBoost": (AdaBoostClassifier(random_state=SEED),
                 {"clf__n_estimators": [50, 200], "clf__learning_rate": [0.1, 0.5, 1.0]}),
    "MLP": (MLPClassifier(max_iter=500, early_stopping=True, random_state=SEED),
            {"clf__hidden_layer_sizes": [(64,), (128,)], "clf__alpha": [1e-4, 1e-2]}),
}
try:
    from xgboost import XGBClassifier
    models["XGBoost"] = (XGBClassifier(n_estimators=200, eval_metric="logloss",
                                       random_state=SEED, n_jobs=-1),
                         {"clf__max_depth": [3, 5], "clf__learning_rate": [0.05, 0.1]})
except ImportError:
    print("xgboost not installed - skipped")
try:
    from lightgbm import LGBMClassifier
    models["LightGBM"] = (LGBMClassifier(n_estimators=200, random_state=SEED, verbose=-1, n_jobs=-1),
                          {"clf__num_leaves": [15, 31], "clf__learning_rate": [0.05, 0.1]})
except ImportError:
    print("lightgbm not installed - skipped")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rows, scores = [], {}
for name, (clf, grid) in models.items():
    if args.fast:
        grid = {k: v[:1] for k, v in grid.items()}
    print(f"\nTuning: {name}", flush=True)
    pipe = Pipeline([("scale", StandardScaler()), ("pca", PCA(128, random_state=SEED)),
                     ("smote", SMOTE(random_state=SEED)), ("clf", clf)])
    gs = GridSearchCV(pipe, grid, scoring="average_precision", cv=cv, n_jobs=-1, refit=True)
    gs.fit(Xtr, ytr)
    best = gs.best_estimator_
    if hasattr(best, "decision_function"):
        score = best.decision_function(Xte)
    else:
        score = best.predict_proba(Xte)[:, 1]
    pred = best.predict(Xte)
    scores[name] = (score, pred)
    rows.append({"Model": name,
                 "CV AUPRC": gs.best_score_,
                 "Accuracy": accuracy_score(yte, pred),
                 "Recall": recall_score(yte, pred),
                 "Precision": precision_score(yte, pred, zero_division=0),
                 "F1": f1_score(yte, pred),
                 "AUPRC": average_precision_score(yte, score),
                 "ROC-AUC": roc_auc_score(yte, score),
                 "Best params": str({k.replace("clf__", ""): v for k, v in gs.best_params_.items()})})
    print(f"  CV AUPRC={gs.best_score_:.4f} | test AUPRC={rows[-1]['AUPRC']:.4f} "
          f"recall={rows[-1]['Recall']:.3f} precision={rows[-1]['Precision']:.3f}", flush=True)

df = pd.DataFrame(rows).sort_values("CV AUPRC", ascending=False)   # selection by CV, not test
df.round(4).to_csv("model_comparison.csv", index=False)
print("\n", df.drop(columns="Best params").round(4).to_string(index=False))
best_name = df.iloc[0]["Model"]
print("\nBest model (by CV AUPRC):", best_name)

# ---------------------------------------------------------------- plots
fig, ax = plt.subplots(figsize=(7, 5))
for n, (sc, _) in scores.items():
    p, r, _ = precision_recall_curve(yte, sc)
    ax.plot(r, p, label=f"{n} ({average_precision_score(yte, sc):.3f})")
ax.axhline(yte.mean(), ls="--", c="gray", label="No-skill")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision-Recall curves (test)")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig("all_pr_curves.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 5))
for n, (sc, _) in scores.items():
    f, t, _ = roc_curve(yte, sc)
    ax.plot(f, t, label=f"{n} ({roc_auc_score(yte, sc):.3f})")
ax.plot([0, 1], [0, 1], "--", c="gray")
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_title("ROC curves (test)")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig("all_roc_curves.png", dpi=200); plt.close(fig)

pred_b = scores[best_name][1]
ConfusionMatrixDisplay(confusion_matrix(yte, pred_b), display_labels=["Normal (0)", "Fraud (1)"]
                       ).plot(cmap="Blues", values_format="d")
plt.title(f"{best_name} - Confusion Matrix (test)"); plt.tight_layout()
plt.savefig("best_model_confusion_matrix.png", dpi=200); plt.close()

sub = pd.DataFrame({"label5": label5[te], "flagged": pred_b})
pc = sub.groupby("label5")["flagged"].agg(["mean", "sum", "count"]).round(3)
pc.to_csv("best_model_per_category.csv"); print("\nFlagged as fraud per original class:\n", pc)
