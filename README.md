# Loan Amount Prediction App

A small machine-learning project that estimates a loan sanction amount using regression models and a Streamlit interface.

> **Important:** This project currently predicts a numeric sanction amount. It does not classify an application as approved or rejected. The included sample-data generator creates synthetic data for learning and software testing only; model scores on that data are not evidence of real-world lending accuracy.

## Requirements

- Python 3.10 or newer
- Dependencies in `requirements.txt`

## Run locally

1. Clone the repository.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Generate sample data (optional, for a demo only):

   ```bash
   python data/generate_sample_data.py
   ```

   For meaningful evaluation, replace `data/loan_data.csv` with an authorized, representative dataset using the same column names and target definition.

4. Train and evaluate:

   ```bash
   python src/train.py
   ```

5. Start the app:

   ```bash
   streamlit run src/app_streamlit.py
   ```

## Training and evaluation

The training script:
- Validates required columns and target values.
- Splits data into training and holdout test sets.
- Fits preprocessing inside each model pipeline to avoid preprocessing leakage.
- Compares Linear Regression, Decision Tree, and Random Forest using shuffled cross-validation.
- Selects the model by mean cross-validated MAE and reports holdout MAE, RMSE, and R².
- Saves the fitted pipeline to `models/best_pipeline.joblib` and metrics to `models/training_metrics.json`.

Generated model artifacts and the local CSV are ignored by Git.

## Dataset schema

Features: `Credit_Score`, `Property_Price`, `Loan_Amount_Requested`, `Number_of_Defaults`, `Income`, `Property_Location`, and `Applicant_Location`.

Target: `Loan_Sanction_Amount`.

## Responsible use

Do not use this demo to make actual credit, eligibility, or lending decisions. A production lending system requires representative and lawfully obtained data, rigorous out-of-time and subgroup validation, fairness and compliance review, explainability, monitoring, security controls, and human oversight. Predictions are estimates, not lender commitments.
