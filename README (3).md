# Behavioral Intelligence for Academic Misconduct Detection

Course 624: Fraud Analysis – Mini-Project

Binary classification (Normal = 0, Misconduct/Fraud = 1) of exam-room images using
pretrained CNN embeddings and a shootout of machine-learning models.

**Team:**

| Student | ID |
|---|---|
| Fawaz Mohammed Alfifi | 202609660 |
| Asim Mohammed Dhahwi | 202609540 |
| Muath Mohammed Mutahhiri | 202609803 |

## Dataset

Exam Cheating Dataset (Kaggle). Download it and place it so that the folders look like this:

```
<project folder>/
├── train/train/{normal act, looking friend, giving code, giving object, cheating}/
└── test/test/images/        (496 images, NO labels)
```

The dataset is not stored in this repository (size). Link: [ExamCheating_Dataset on Kaggle](https://www.kaggle.com/datasets/ardutraagiginting/exam-cheating-dataset)

| Class | Images |
|---|---|
| Normal | 640 |
| Looking at Friend | 624 |
| Giving Code | 271 |
| Passing Objects | 15 |
| Direct Cheating | 12 |

Binary target: Normal = 0 (640 images), all other classes = 1 (922 images, 59.0%).

## Pipeline

1. **Features:** ResNet50 (ImageNet weights), 2048-d embedding per image.
2. **Split:** the provided `test/` folder has no labels, so 20% of the labelled training
   folder is held out as the final test set (stratified on the 5 classes, seed 42:
   1,249 train / 313 test). Indices are saved in `split_indices.npz`.
3. **Per-fold pipeline (no leakage):** StandardScaler → PCA → SMOTE → classifier.
   SMOTE is applied only to the training part of each fold; the test set keeps its
   original distribution.
4. **Tuning:** grid search, stratified 5-fold CV on the training split only, refit on AUPRC.
5. **Evaluation:** Recall, Precision, F1, AUPRC, ROC-AUC, confusion matrix, on the test set once.

## Quick run (no dataset download needed)

The pre-computed ResNet50 features and the shared split are included in this repository, so the
models can be re-run directly without the images:

| File | Content |
|---|---|
| `features_train.npz` | 1,562 × 2048 ResNet50 embeddings, binary labels, 5-class labels |
| `split_indices.npz` | train/test indices (80/20, stratified, seed 42) |
| `features_test_unlabeled.npz` | embeddings of the 496 unlabelled official test images |

```bash
pip install numpy pandas scikit-learn imbalanced-learn matplotlib
python 02_svc.py       # reads features_train.npz from the same folder
```

To rebuild the features from the images instead, download the dataset and run `01_extract_features.py`.

## How to run

```bash
pip install numpy pandas pillow tqdm scikit-learn scikit-image imbalanced-learn matplotlib
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # for ResNet50

# 1) edit TRAIN_DIR / TEST_DIR at the top of the script, then:
python 01_extract_features.py              # -> features_train.npz (run once)
python 01_extract_features.py --backend hog   # alternative without torch

# 2) SVM
python 02_svc.py
```

`python 03_shootout.py` trains and compares all 10 models (Logistic Regression, KNN, Decision Tree, SVM, Random Forest, Gaussian NB, AdaBoost, MLP, XGBoost, LightGBM). Optional: `pip install xgboost lightgbm`.

## Repository structure

01_extract_features.py           # Feature extraction (ResNet50 / HOG)
02_svc.py                        # Tuned SVM pipeline, evaluation, and plots
03_shootout.py                   # 10-model comparison pipeline
features_train.npz               # Extracted training features and labels
features_test_unlabeled.npz      # Extracted unlabeled test features
split_indices.npz                # Shared stratified train/test split indices
svc_cv_results.csv               # SVM cross-validation results
svc_test_metrics.csv             # SVM held-out test metrics
svc_per_category.csv             # SVM per-category results
svc_summary.json                 # SVM summary and best parameters
svc_test_scores.npz              # SVM test prediction scores
svc_confusion_matrix.png         # SVM confusion matrix plot
svc_pr_curve.png                 # SVM precision-recall curve
svc_roc_curve.png                # SVM ROC curve
model_comparison.csv             # 10-model comparison table
best_model_per_category.csv      # Best model per-category results
all_pr_curves.png                # Precision-recall curves across models
all_roc_curves.png               # ROC curves across models
best_model_confusion_matrix.png  # Best model confusion matrix plot
gitignore                        # Git ignore rules
README.md                        # Project overview, setup, results, and contributions


## Results (held-out test set, 313 images; models ordered by cross-validated AUPRC)

| Model | CV AUPRC | Recall | Precision | F1 | AUPRC | ROC-AUC |
|---|---|---|---|---|---|---|
| **SVM (RBF, C=100, gamma=0.001, PCA=128)** | 0.9987 | 0.9459 | 0.9943 | 0.9695 | 0.9966 | 0.9932 |
| LightGBM | 0.9971 | 0.9622 | 0.9834 | 0.9727 | 0.9975 | 0.9959 |
| Random Forest | 0.9967 | 0.9514 | 0.9778 | 0.9644 | 0.9963 | 0.9945 |
| XGBoost | 0.9956 | 0.9514 | 0.9778 | 0.9644 | 0.9960 | 0.9933 |
| KNN | 0.9913 | 0.9297 | 0.9829 | 0.9556 | 0.9918 | 0.9879 |
| AdaBoost | 0.9905 | 0.9622 | 0.9674 | 0.9648 | 0.9911 | 0.9843 |
| MLP | 0.9897 | 0.9514 | 0.9724 | 0.9617 | 0.9927 | 0.9861 |
| Logistic Regression | 0.9876 | 0.9622 | 0.9727 | 0.9674 | 0.9819 | 0.9741 |
| Gaussian NB | 0.9324 | 0.9676 | 0.6965 | 0.8100 | 0.9319 | 0.8977 |
| Decision Tree | 0.9118 | 0.9243 | 0.9396 | 0.9319 | 0.9455 | 0.9487 |

No-skill AUPRC = 0.591. Best model (by CV AUPRC): SVM. Its confusion matrix: TN 127, FP 1, FN 10, TP 175.
Full output of `03_shootout.py`: `model_comparison.csv`, `all_pr_curves.png`, `all_roc_curves.png`.

## Notes and limitations

- Normal is the minority class in this copy of the data (41%); SMOTE therefore oversamples Normal.
- Passing Objects (15) and Direct Cheating (12) are very rare, so per-class results are unstable.
- Test set is small; near-perfect scores may not carry over to new rooms or cameras.
- Model output is decision support only: every alert needs human review.

## Contributions

| Member | Contribution |
|---|---|
| Fawaz Mohammed Alfifi | Built the 10-model comparison pipeline (`03_shootout.py`), generated model comparison metrics (`model_comparison.csv`, `best_model_per_category.csv`), and produced ROC, PR, and confusion matrix visualizations (`all_pr_curves.png`, `all_roc_curves.png`, `best_model_confusion_matrix.png`). |
| Asim Mohammed Dhahwi | Set up repository configuration and documentation (`gitignore`, `README.md`, and contributions table updates) and prepared unlabeled test feature embeddings (`features_test_unlabeled.npz`). |
| Muath Mohammed Mutahhiri | Implemented feature extraction (`01_extract_features.py`) and the tuned SVM pipeline (`02_svc.py`), saved extracted training features and the shared stratified split (`features_train.npz`, `split_indices.npz`), and generated SVM evaluation outputs and plots. |

