# Behavioral Intelligence for Academic Misconduct Detection

Course 624: Fraud Analysis – Mini-Project (Jazan University)

Binary classification (Normal = 0, Misconduct/Fraud = 1) of exam-room images using
pretrained CNN embeddings and a shootout of 10 machine-learning models.

**Team:**

| Student | ID |
|---|---|
| Fawaz Mohammed Alfifi | 202609660 |
| Asim Mohammed Dhahwi | 202609540 |
| Muath Mohammed Mutahhiri | 202609803 |

## Dataset

Exam Cheating Dataset (Kaggle): [ExamCheating_Dataset](https://www.kaggle.com/datasets/ardutraagiginting/exam-cheating-dataset).
The images are not stored in this repository (size). To rebuild the features, place them like this:

```
<project folder>/
├── train/train/{normal act, looking friend, giving code, giving object, cheating}/
└── test/test/images/        (496 images, NO labels)
```

| Class | Images |
|---|---|
| Normal | 640 |
| Looking at Friend | 624 |
| Giving Code | 271 |
| Passing Objects | 15 |
| Direct Cheating | 12 |

Binary target: Normal = 0 (640 images, 41%), all other classes = 1 (922 images, 59%).

## Pipeline

1. **Features:** ResNet50 (ImageNet weights), 2048-d embedding per image.
2. **Split:** the provided `test/` folder has no labels, so 20% of the labelled training
   folder is held out as the final test set (stratified on the 5 classes, seed 42:
   1,249 train / 313 test). Indices are saved in `split_indices.npz`.
3. **Per-fold pipeline:** StandardScaler → PCA(128) → SMOTE → classifier, all fitted inside
   each cross-validation fold. SMOTE touches only the training part of a fold; the test set
   keeps its original distribution.
4. **Tuning:** grid search, stratified 5-fold CV on the training split only, refit on AUPRC.
   The best model is chosen by CV AUPRC, not by test results.
5. **Evaluation:** Recall, Precision, F1, AUPRC, ROC-AUC and confusion matrix on the test set, once.

## Quick run (no image download needed)

The pre-computed features and the shared split are included, so the models can be re-run without the images.

| File | Content |
|---|---|
| `features_train.npz` | 1,562 × 2048 ResNet50 embeddings, binary labels, 5-class labels |
| `split_indices.npz` | train/test indices (80/20, stratified, seed 42) |
| `features_test_unlabeled.npz` | embeddings of the 496 unlabelled official test images |

```bash
pip install numpy pandas scipy scikit-learn imbalanced-learn matplotlib xgboost lightgbm
python 02_svc.py         # SVM; also (re)creates split_indices.npz
python 03_shootout.py    # 10-model comparison (add --fast for a quick smoke test)
python 04_checks.py      # SMOTE on/off and similar-image checks
```

## Rebuilding the features from the images

```bash
pip install pillow tqdm torch torchvision scikit-image
python 01_extract_features.py                 # ResNet50 -> features_train.npz
python 01_extract_features.py --backend hog   # alternative without torch
```

Use `--train_dir` and `--test_dir` if your folders are elsewhere.

## Repository structure

```
01_extract_features.py   feature extraction (ResNet50 or HOG)
02_svc.py                SVM: tuning, test evaluation, plots
03_shootout.py           10-model comparison on the same features and split
04_checks.py             SMOTE on/off and similar-image (leakage) checks
model_comparison.csv     metrics of all 10 models
all_pr_curves.png, all_roc_curves.png, best_model_confusion_matrix.png
svc_*.csv / svc_*.json / svc_*.png   SVM-specific outputs
```

## Results (held-out test set, 313 images; ordered by cross-validated AUPRC)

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

No-skill AUPRC = 0.591. Best model by CV AUPRC: SVM. Confusion matrix: TN 127, FP 1, FN 10, TP 175.

## Notes and limitations

- **The test scores are probably optimistic.** 249 of the 313 test images have a training image with
  cosine similarity ≥ 0.97 in feature space (near-duplicate frames). When near-identical images are kept
  in the same fold (5-fold, same SVM settings), recall is 0.843, precision 0.891, AUPRC 0.882. See `04_checks.py`.
- SMOTE changed little: for the best SVM, CV recall/precision/AUPRC were 0.963 / 0.986 / 0.999 with SMOTE
  and 0.966 / 0.984 / 0.999 without.
- Normal is the minority class in this copy of the data (41%), so SMOTE oversamples Normal.
- Passing Objects (15) and Direct Cheating (12) are very rare, so per-class results are unstable.
- Model output is decision support only: every alert needs human review.

## Contributions

| Member | Contribution |
|---|---|
| Fawaz Mohammed Alfifi | 10-model shootout (`03_shootout.py`), comparison results and plots |
| Asim Mohammed Dhahwi | [fill in] |
| Muath Mohammed Mutahhiri | Feature extraction, shared split, SVM tuning (`01_extract_features.py`, `02_svc.py`) |
