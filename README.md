# Heart Disease Prediction: Logistic Regression

Binary classifier (0 = no disease, 1 = disease present) trained on the UCI Cleveland heart disease dataset (`processed_cleveland.csv`, 303 rows, 13 features).

## Structure

```
heart_disease_logreg/
├── heart_model/
│   ├── data.py        # loading, '?' handling, target binarization, duplicate removal
│   └── model.py       # preprocessing + logistic regression pipeline
├── train.py           # split, tune C via repeated stratified CV, fit, save artifacts
├── evaluate.py        # test metrics with CIs, calibration, threshold sweep, full-data CV
├── predict.py         # score new patients from a CSV
├── requirements.txt
└── artifacts/         # generated: model, reports, cleaned data, test split
```

## Pipeline

1. **Cleaning:** `?` treated as missing; binary target from `num`; exact duplicates removed (none found).
2. **Preprocessing (inside the model, fitted per fold):** median imputation and standardization for numeric features; most-frequent imputation and one-hot encoding (drop first level) for `cp`, `restecg`, `slope`, `thal`.
3. **Model:** logistic regression, L2 regularization, `C` tuned over {0.01 … 10} with 5×5 repeated stratified CV on the training set (ROC-AUC).
4. **Split:** 80/20 stratified, `random_state=42`.

## Usage

```bash
pip install -r requirements.txt
python train.py --data path/to/processed_cleveland.csv
python evaluate.py --data path/to/processed_cleveland.csv
python predict.py new_patients.csv --threshold 0.4
```

`predict.py` expects the 13 original columns (`age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal`). Preprocessing is inside the saved model, so raw values can be passed directly.

## Results (held-out test set, n = 61)

| Metric | Value | 95% CI |
|---|---|---|
| ROC-AUC | 0.957 | 0.895 – 0.996 |
| Accuracy (t=0.5) | 0.852 | 0.754 – 0.934 |
| Recall (t=0.5) | 0.893 | 0.760 – 1.000 |
| PR-AUC | 0.940 | – |
| Brier score | 0.086 | – |

Full-data 5×5 cross-validation: ROC-AUC 0.912 ± 0.034, recall 0.791 ± 0.080. The cross-validated recall is lower than the test-set figure, so the test split is likely optimistic.

## Limitations

- Small dataset (303 rows, single-site). Estimates carry substantial uncertainty.
- Predicted probabilities are reasonable at the extremes but less reliable in the middle range.
- Associations, not causal effects.
- Not validated for clinical use. Any decision should involve a clinician.
