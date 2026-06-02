# Machine Learning: Housing Price Regression & Titanic Survival Classification

Two supervised-learning problems built end to end with scikit-learn: predicting California house prices (regression) and Titanic passenger survival (classification). Originally a university coursework (COMP1816), reworked into a clean, reproducible portfolio project.

## Highlights

- **Regression — California Housing:** multivariate Linear Regression reaches **R² ≈ 0.68 / RMSE ≈ $62k** on held-out data, up from **R² ≈ 0.51** for a single-feature (income-only) baseline. Random Forest matches it and confirms `median_income` and location as the dominant price drivers.
- **Classification — Titanic Survival:** Logistic Regression and tree ensembles reach **~79–82% 5-fold cross-validated accuracy**, with `Sex` and `Pclass` the strongest survival signals.
- Proper ML hygiene throughout: `Pipeline`-based scaling (no leakage), median/mode imputation, fixed seeds, and 5-fold cross-validation.

## Results

### Regression (test set)

| Model | R² | MAE | RMSE |
|---|---|---|---|
| Linear Regression (all features) | 0.68 | ~$46k | ~$62k |
| Random Forest | 0.68 | ~$45k | ~$62k |
| SVR (rbf, untuned) | ~0.00 | ~$83k | ~$112k |
| *Single-feature baseline (income only)* | *0.51* | – | – |

### Classification (5-fold CV)

| Model | CV Accuracy |
|---|---|
| Logistic Regression | ~0.79 |
| SVM (linear) | ~0.79 |
| Decision Tree | ~0.82 |
| Random Forest | ~0.82 |

Numbers were computed with a fixed seed (`random_state=42`) on this dataset; the untuned RBF SVR is included to show that not every off-the-shelf model is competitive without scaling/tuning. Run the notebook to regenerate the full tables and plots.

## What I improved over the original coursework

The original submission had several issues that this version fixes:

1. **Regression trained on only one feature.** Despite one-hot encoding every column, all three regressors were fit on `iloc[:, 7]` (median income) alone. This version uses the full feature matrix — the single biggest accuracy gain.
2. **RMSE was computed incorrectly** as `sqrt(MAE)`. Fixed to `sqrt(MSE)`.
3. **`fillna(0)` on Age** created fictional zero-year-old passengers. Replaced with median imputation; categoricals use mode imputation.
4. **`C=1000` logistic regression** meant essentially no regularization (overfitting). Set to a sensible `C=1.0`.
5. **No fixed seed and no cross-validation**, so reported scores were unstable. Added `random_state=42` and 5-fold CV.
6. **Scaling fit on the full dataset** risked leakage. Now done inside a `Pipeline` so the scaler only sees training folds.

## Project structure

```
portfolio_ml-housing-titanic/
├── notebooks/
│   └── ml_portfolio.ipynb     # full analysis: EDA, modeling, evaluation
├── data/
│   ├── Regression_Dataset.csv
│   └── Classification_Dataset.csv
├── requirements.txt
└── README.md
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/ml_portfolio.ipynb
```

Run all cells top to bottom (≈1 minute) to reproduce every figure and table.

## Methods

EDA (distributions, correlations, class balance), median/mode imputation, one-hot encoding, `StandardScaler` inside pipelines, train/test split with stratification for classification, and 5-fold cross-validation. Models: Linear Regression, SVR, Random Forest (regression); Logistic Regression, linear SVM, Decision Tree, Random Forest (classification).

## Next steps

Feature engineering (family size, title extraction, fare-per-person), gradient boosting (XGBoost / HistGradientBoosting), and SHAP for model explainability.

## Tech stack

Python · pandas · NumPy · scikit-learn · matplotlib · seaborn
