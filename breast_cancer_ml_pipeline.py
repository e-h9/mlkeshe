"""
Breast Cancer Classification — Complete ML Pipeline
=====================================================
A complete machine learning pipeline applied to the
Wisconsin Breast Cancer dataset, covering data exploration,
preprocessing, feature selection, supervised classification,
unsupervised clustering, and model comparison.

Author : Sumit
Dataset: sklearn.datasets.load_breast_cancer (569 patients, 30 features)
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
	confusion_matrix, classification_report,
	roc_curve, auc, adjusted_rand_score, silhouette_score
)


# ════════════════════════════════════════════════════════════
# STEP 1 — LOAD AND EXPLORE DATA
# ════════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 1 — DATA LOADING & EXPLORATION")
print("=" * 60)

data = load_breast_cancer()
df   = pd.DataFrame(data.data, columns=data.feature_names)
df['diagnosis'] = data.target  # 0 = Malignant, 1 = Benign

n_malignant = (df['diagnosis'] == 0).sum()
n_benign    = (df['diagnosis'] == 1).sum()

print(f"Total samples   : {df.shape[0]}")
print(f"Total features  : {df.shape[1] - 1}")
print(f"Malignant cases  : {n_malignant}")
print(f"Benign cases     : {n_benign}")
print(f"Missing values   : {df.isnull().sum().sum()}")


# ════════════════════════════════════════════════════════════
# STEP 2 — FEATURE SELECTION
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 2 — FEATURE SELECTION")
print("=" * 60)

X_all = df.drop('diagnosis', axis=1)
y     = df['diagnosis']

# SelectKBest — statistical scoring of every feature
selector   = SelectKBest(score_func=f_classif, k=10)
selector.fit(X_all, y)
top_features = X_all.columns[selector.get_support()].tolist()

print(f"Selected top {len(top_features)} features (out of 30):")
for feat in top_features:
	print(f"  - {feat}")

X = df[top_features]


# ════════════════════════════════════════════════════════════
# STEP 3 — TRAIN-TEST SPLIT
# ════════════════════════════════════════════════════════════
X_train, X_test, y_train, y_test = train_test_split(
	X, y, test_size=0.2, random_state=42)

kf = KFold(n_splits=5, shuffle=True, random_state=42)


# ════════════════════════════════════════════════════════════
# STEP 4 — TRAIN & COMPARE MULTIPLE MODELS
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 3 — MODEL TRAINING & CROSS-VALIDATION")
print("=" * 60)

models = {
	'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
	'Random Forest'      : RandomForestClassifier(n_estimators=100, random_state=42),
	'SVM'                : SVC(probability=True, random_state=42)
}

cv_results = {}
roc_data   = {}

for name, model in models.items():
	pipe = Pipeline([
		('scaler', StandardScaler()),
		('model',  model)
	])

	# 5-fold cross-validation across multiple metrics
	scores = {}
	for metric in ['accuracy', 'precision', 'recall', 'f1']:
		s = cross_val_score(pipe, X, y, cv=kf, scoring=metric)
		scores[metric] = s.mean()
	cv_results[name] = scores

	print(f"\n{name}:")
	for metric, val in scores.items():
		print(f"  {metric:<12}: {val:.4f}")

	# fit on train split for ROC curve and final report
	pipe.fit(X_train, y_train)
	y_proba = pipe.predict_proba(X_test)[:, 1]
	fpr, tpr, _ = roc_curve(y_test, y_proba)
	roc_data[name] = (fpr, tpr, auc(fpr, tpr))

# pick best model by F1 score
best_model_name = max(cv_results, key=lambda m: cv_results[m]['f1'])
print(f"\nBest model (by F1 score): {best_model_name}")

best_pipe = Pipeline([
	('scaler', StandardScaler()),
	('model',  models[best_model_name])
])
best_pipe.fit(X_train, y_train)
y_pred = best_pipe.predict(X_test)

print(f"\nClassification report — {best_model_name}:")
print(classification_report(y_test, y_pred, target_names=['Malignant', 'Benign']))

tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
print(f"Missed cancers (False Negatives): {fn}")


# ════════════════════════════════════════════════════════════
# STEP 5 — FEATURE IMPORTANCE (RANDOM FOREST)
# ════════════════════════════════════════════════════════════
rf_pipe = Pipeline([
	('scaler', StandardScaler()),
	('rf',     RandomForestClassifier(n_estimators=100, random_state=42))
])
rf_pipe.fit(X_train, y_train)

importance = pd.Series(
	rf_pipe['rf'].feature_importances_,
	index=top_features
).sort_values(ascending=False)


# ════════════════════════════════════════════════════════════
# STEP 6 — PCA (DIMENSIONALITY REDUCTION)
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 4 — PCA & UNSUPERVISED CLUSTERING")
print("=" * 60)

pca_pipe = Pipeline([
	('scaler', StandardScaler()),
	('pca',    PCA(n_components=2))
])
X_pca = pca_pipe.fit_transform(X)
var1, var2 = pca_pipe['pca'].explained_variance_ratio_ * 100
print(f"PCA — PC1: {var1:.1f}% variance, PC2: {var2:.1f}% variance")


# ════════════════════════════════════════════════════════════
# STEP 7 — KMEANS CLUSTERING (UNSUPERVISED CHECK)
# ════════════════════════════════════════════════════════════
km_pipe = Pipeline([
	('scaler', StandardScaler()),
	('kmeans', KMeans(n_clusters=2, random_state=42, n_init=10))
])
km_pipe.fit(X)
clusters = km_pipe.predict(X)

ari = adjusted_rand_score(y, clusters)
sil = silhouette_score(km_pipe['scaler'].transform(X), clusters)
print(f"KMeans — Adjusted Rand Index: {ari:.4f}, Silhouette Score: {sil:.4f}")


# ════════════════════════════════════════════════════════════
# STEP 8 — VISUALIZATIONS
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 5 — GENERATING VISUALIZATIONS")
print("=" * 60)

colors = ['#E8593C', '#1D9E75', '#7F77DD']
fig = plt.figure(figsize=(16, 10))

# Plot 1 — class distribution
ax1 = plt.subplot(2, 3, 1)
sns.countplot(x='diagnosis', data=df, palette=['#E8593C', '#1D9E75'], ax=ax1)
ax1.set_xticklabels(['Malignant', 'Benign'])
ax1.set(title='Class Distribution', xlabel='Diagnosis', ylabel='Count')

# Plot 2 — model accuracy comparison
ax2 = plt.subplot(2, 3, 2)
names    = list(cv_results.keys())
accuracy = [cv_results[n]['accuracy'] for n in names]
ax2.bar(names, accuracy, color=colors, alpha=0.8, edgecolor='white')
ax2.set(title='Model Accuracy (5-fold CV)', ylabel='Accuracy', ylim=(0.85, 1.0))
ax2.set_xticklabels(names, rotation=15, ha='right')

# Plot 3 — ROC curves
ax3 = plt.subplot(2, 3, 3)
for (name, (fpr, tpr, roc_auc)), color in zip(roc_data.items(), colors):
	ax3.plot(fpr, tpr, color=color, lw=2, label=f'{name} ({roc_auc:.3f})')
ax3.plot([0, 1], [0, 1], 'gray', linestyle='--')
ax3.set(title='ROC Curves', xlabel='False Positive Rate', ylabel='True Positive Rate')
ax3.legend(fontsize=8)

# Plot 4 — feature importance
ax4 = plt.subplot(2, 3, 4)
importance.plot(kind='barh', ax=ax4, color='#1D9E75', alpha=0.8, edgecolor='white')
ax4.set(title='Feature Importance (Random Forest)', xlabel='Importance')
ax4.invert_yaxis()

# Plot 5 — PCA scatter
ax5 = plt.subplot(2, 3, 5)
class_colors = {0: '#E8593C', 1: '#1D9E75'}
class_labels = {0: 'Malignant', 1: 'Benign'}
for cls in [0, 1]:
	mask = y == cls
	ax5.scatter(X_pca[mask, 0], X_pca[mask, 1],
		c=class_colors[cls], label=class_labels[cls],
		alpha=0.6, s=25, edgecolors='none')
ax5.set(title='PCA — 2D Visualization',
	xlabel=f'PC1 ({var1:.1f}%)', ylabel=f'PC2 ({var2:.1f}%)')
ax5.legend()

# Plot 6 — confusion matrix for best model
ax6 = plt.subplot(2, 3, 6)
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d',
	cmap='Blues', xticklabels=['Malignant', 'Benign'],
	yticklabels=['Malignant', 'Benign'], ax=ax6)
ax6.set(title=f'Confusion Matrix — {best_model_name}',
	xlabel='Predicted', ylabel='Actual')

plt.tight_layout()
plt.savefig('results_summary.png', dpi=150)
plt.close()
print("Saved: results_summary.png")


# ════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("PIPELINE SUMMARY")
print("=" * 60)
print(f"Dataset              : {df.shape[0]} samples, {len(top_features)} selected features")
print(f"Best model            : {best_model_name}")
print(f"Best model accuracy   : {cv_results[best_model_name]['accuracy']*100:.2f}%")
print(f"Best model AUC         : {roc_data[best_model_name][2]:.4f}")
print(f"Missed cancers (FN)    : {fn}")
print(f"PCA variance (2 comp.) : {var1+var2:.1f}%")
print(f"Clustering ARI         : {ari:.4f}")
print("=" * 60)

#111111111111111111111111