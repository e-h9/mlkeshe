# Breast Cancer Classification — ML Pipeline

A complete machine learning pipeline for classifying breast tumors as malignant or benign, built using the Wisconsin Breast Cancer dataset. This project covers the full ML workflow — from data exploration to model comparison and unsupervised clustering — using Python and scikit-learn.

## Overview

This pipeline applies multiple supervised and unsupervised learning techniques to a real-world medical dataset (569 patient samples, 30 features). It compares three classification algorithms, performs feature selection, dimensionality reduction, and clustering to validate model performance.

## Dataset

- **Source**: `sklearn.datasets.load_breast_cancer`
- **Samples**: 569 patients
- **Features**: 30 numeric features (cell nucleus measurements)
- **Target**: Malignant (212 cases) or Benign (357 cases)

## Pipeline Steps

1. **Data Exploration** — class distribution, missing value checks, basic statistics
2. **Feature Selection** — SelectKBest (statistical scoring) to select the top 10 most informative features
3. **Model Training** — Logistic Regression, Random Forest, and SVM, each evaluated with 5-fold cross-validation
4. **Model Comparison** — accuracy, precision, recall, F1-score, and AUC across all three models
5. **Feature Importance** — Random Forest importance scores to identify the most predictive features
6. **PCA** — dimensionality reduction to 2 components for visualization
7. **KMeans Clustering** — unsupervised validation that natural patient groupings align with diagnosis labels

## Results

| Model | Accuracy | AUC |
|---|---|---|
| Logistic Regression | 95.78% | 0.998 |
| Random Forest | 94.90% | 0.995 |
| SVM | 94.90% | 0.998 |

**Best model**: Logistic Regression — selected automatically based on F1-score.

**Top predictive features**: `worst concave points`, `mean concave points`, `worst area`, `worst perimeter`, `worst radius`

**Unsupervised validation**: KMeans clustering achieved an Adjusted Rand Index of 0.69, confirming the malignant/benign groups emerge naturally from the data without using labels.

![Results Summary](results_summary.png)

## How to Run

Clone the repository and install dependencies:

```bash
git clone https://github.com/SumitSharmaHp/breast-cancer-ml-classifier.git
cd breast-cancer-ml-classifier
pip install pandas numpy scikit-learn matplotlib seaborn
```

Run the pipeline:

```bash
python3 breast_cancer_ml_pipeline.py
```

This generates a console summary of all metrics and saves `results_summary.png` — a 6-panel dashboard with class distribution, model comparison, ROC curves, feature importance, PCA visualization, and the confusion matrix.

## Tech Stack

- Python 3
- scikit-learn
- pandas, numpy
- matplotlib, seaborn

## Author

Sumit Sharma — MSc Bioinformatics, Centre for Computational Biology and Bioinformatics, Central University of Himachal Pradesh
