# Loan Prediction Studio

A learning-focused machine-learning application with two independent tasks:

1. **Loan approval classification** — predicts the `Loan_Status` label (Approved / Rejected).
2. **Loan sanction amount regression** — estimates the numeric `Loan_Sanction_Amount`.

The Streamlit app brings both estimates together. These are separate models because classification and regression answer different questions.

> **Important:** The bundled generator creates synthetic, rule-based examples for software demonstrations only. Scores from this data are not evidence of real-world lending accuracy, fairness, or approval probability. Never use this demo to make credit decisions.

## Requirements

- Python 3.10+
- Packages listed in `requirements.txt`

## Run locally

```bash
pip install -r requirements.txt
python data/generate_sample_data.py
python src/train_approval.py
python src/train.py
streamlit run src/app_streamlit.py
```

The Streamlit app can also train a missing model automatically. Running the scripts explicitly first is recommended so you can inspect training metrics.

## Data schema

The sample generator writes `data/loan_data.csv`.

| Column | Purpose |
|---|---|
| `Credit_Score` | Numeric applicant credit score |
| `Property_Price` | Numeric property value |
| `Loan_Amount_Requested` | Requested amount |
| `Number_of_Defaults` | Historical default count |
| `Income` | Applicant annual income |
| `Property_Location` | Categorical property location (regression) |
| `Applicant_Location` | Categorical applicant location (regression) |
| `Loan_Status` | Approval target: Approved / Rejected (classification) |
| `Loan_Sanction_Amount` | Numeric regression target |

For the classification pipeline, the feature set deliberately excludes location columns so that geography is not used as a direct credit-decision proxy. This does not by itself establish fairness.

To use your own data, replace the local CSV with an authorized, representative dataset that includes both target columns and the required input columns. The classification trainer accepts `Approved` / `Rejected` and common Y/N or yes/no labels.

## Model training and evaluation

### Approval classification

Run `python src/train_approval.py`.

- Compares Logistic Regression and Random Forest.
- Uses a stratified train/test split and stratified cross-validation.
- Selects by mean cross-validated ROC-AUC.
- Reports holdout ROC-AUC, accuracy, precision, recall, F1, confusion matrix, and classification report.
- Saves `models/approval_pipeline.joblib` and `models/approval_metrics.json`.

### Sanction amount regression

Run `python src/train.py`.

- Compares Linear Regression, Decision Tree, and Random Forest.
- Fits imputation, scaling, and categorical encoding within each pipeline.
- Selects by mean cross-validated MAE.
- Reports holdout MAE, RMSE, and R².
- Saves `models/best_pipeline.joblib` and `models/training_metrics.json`.

Generated CSV data and model artifacts are excluded from Git by `.gitignore`.

## Responsible use and next steps

A real lending application needs lawfully obtained, representative and sufficiently large data; leakage and out-of-time validation; subgroup performance and fairness testing; calibrated and explainable outputs; security and privacy controls; monitoring for drift; human review; and a documented appeal process. Approval scores must not be presented as calibrated probabilities unless calibration has been evaluated on representative held-out data.

This repository is an educational prototype, not a credit underwriting product.
