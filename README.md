# IF3070 G14 - 6 November

Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial 2026/2027: supervised learning on two Kaggle tasks.

| Task | Data | Target | Kaggle metric | Models (from scratch) |
|---|---|---|---|---|
| Classification | Phishing websites (URL structure, page content, external services) | `target`: 1 = phishing, 0 = legitimate | ROC AUC | K-Nearest Neighbors, Decision Tree (CART), Naive Bayes |
| Regression | Football players (profile, technical and goalkeeper attributes) | `target`: overall rating | RMSE | Linear Regression (gradient descent, L1 and L2) |

The models in `src/models/` only use NumPy for their computations. `scikit-learn` is used for the train/validation split, cross-validation folds, metrics, and the comparison with the from-scratch models.

## Repository structure

```text
.
├── data/
│   ├── classification/            # train.csv, test.csv, sample_submission.csv (not in Git)
│   └── regression/                # train.csv, test.csv, sample_submission.csv (not in Git)
├── docs/                          # report (PDF)
├── output/
│   ├── classification/            # submissions, saved models, confusion matrices, tree and Naive Bayes graph images
│   └── regression/                # submission and saved models
├── src/
│   ├── models/
│   │   ├── base.py                # BaseModel: save() and load() with pickle
│   │   ├── knn.py                 # KNN (Euclidean, Manhattan, Minkowski; uniform or distance-weighted vote)
│   │   ├── dtl_cart.py            # CART decision tree (numeric, categorical, missing values)
│   │   ├── naive_bayes.py         # Naive Bayes (categorical counts with Laplace smoothing, Gaussian)
│   │   ├── linear_regression.py   # Linear Regression (batch / mini-batch GD, L1 with soft-thresholding, L2, normal equation)
│   │   └── metrics.py             # MAE, MSE, RMSE, R²
│   ├── preprocessing.py           # preparation steps with fit/transform, and Pipeline
│   ├── visualization.py           # tree plot (top-N levels) and Naive Bayes graph
│   ├── notebook_klasifikasi.ipynb # classification notebook
│   └── notebook_regresi.ipynb     # regression notebook
├── requirements.txt
└── README.md
```

## Setup

1. Use Python 3.10 or newer and install the packages:

   ```bash
   pip install -r requirements.txt
   ```

2. Download the data of both Kaggle competitions and put `train.csv`, `test.csv`, and `sample_submission.csv` in `data/classification/` and `data/regression/`.

## Run

Open the notebooks in Jupyter or VS Code and run all cells from top to bottom:

- `src/notebook_klasifikasi.ipynb`
- `src/notebook_regresi.ipynb`

Each notebook finds the repository root (the folder with this README), adds `src/` to the import path, reads `data/`, and writes to `output/`. Every random step uses seed 42, so a new run gives the same submission files.

| Output | File |
|---|---|
| Classification submission (model with the highest validation ROC AUC) | `output/classification/submission_classification.csv` |
| Classification submission per model | `output/classification/submission_knn.csv`, `submission_cart.csv`, `submission_naive_bayes.csv` |
| Regression submission | `output/regression/submission_regression.csv` |
| Saved models | `output/classification/models/`, `output/regression/models/` |
| CART tree (top 3 levels), Naive Bayes graph | `output/classification/cart_tree_top3.png`, `naive_bayes_graph.png` |
| Confusion matrices | `output/classification/knn_confusion_matrix.png`, `cart_confusion_matrix.png`, `naive_bayes_confusion_matrix.png` |

## Team

| Name | NIM | Tasks |
|---|---|---|
| Salma Az Zahra | 18224015 | K-Nearest Neighbors (Implementation, Optimization, Reports), Kaggle |
| Ahmad Aditya Ar Rasyid | 18224023 | Decision Tree CART (Implementation, Optimization, Reports), model comparison reports, Kaggle, audit & evaluation report |
| Rezky Muhammad Hafiz Batubara | 18224033 | Linear Regression (Implementation, Optimization, Reports), bonus parts, repository finalization, Kaggle |
| Belva Charissa Putri Have | 18224051 | Data understanding, data preparation and preprocessing (Implementation & Reports), Kaggle |
| Sherry Eunike | 18224075 | Naive Bayes (Implementation, Optimization, Reports), Kaggle |
