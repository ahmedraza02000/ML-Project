# Rainfall Prediction: Comparative Analysis of ML Models for Next-Day Rain Forecasting

## Problem

Predict whether it will rain tomorrow (RainTomorrow) from today's weather measurements. Binary, imbalanced classification.

## Project questions

1. Can today's weather measurements predict whether it will rain tomorrow?
2. Which model performs best overall?
3. Which weather features matter most?

## How to run

1. `pip install -r Code/requirements.txt`
2. Download `weatherAUS.csv` (link in `Links.txt`) into `Dataset/`
3. Open `Code/ML_Project.ipynb` and run all cells (Restart & Run All)

## Method summary

- Cleaning: drop rows without target, drop duplicates, sort by date, add Month
- EDA: target/missing/histograms/box plots/correlation/feature-vs-target
- Split: chronological 70% train / 30% test (time-based, explained in notebook)
- Preprocessing inside sklearn Pipelines (imputation, one-hot, scaling) fit on train only
- Models: Majority baseline, Logistic Regression, Decision Tree, Random Forest, KNN, Naive Bayes, Gradient Boosting, XGBoost (if installed)
- Tuning: RandomizedSearchCV + TimeSeriesSplit (Random Forest, Gradient Boosting), scoring PR-AUC
- Metrics: Accuracy, Precision, Recall, Specificity, F1, ROC-AUC, PR-AUC, confusion matrices, ROC/PR curves
- Interpretation: permutation importance, error analysis by month/location
- Random seed: 42

## Results

See the notebook output and `Report/`.
