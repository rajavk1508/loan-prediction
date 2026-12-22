"""Streamlit interface for loan approval classification and amount regression."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE / "models"
APPROVAL_MODEL = MODEL_DIR / "approval_pipeline.joblib"
AMOUNT_MODEL = MODEL_DIR / "best_pipeline.joblib"
APPROVAL_TRAINER = BASE / "src" / "train_approval.py"
AMOUNT_TRAINER = BASE / "src" / "train.py"

st.set_page_config(page_title="Loan Prediction Studio", page_icon="🏦", layout="wide")
st.title("🏦 Loan Prediction Studio")
st.write(
    "Explore two separate machine-learning estimates: an approval classification "
    "and a possible sanction amount."
)
st.warning(
    "Educational demo only. Outputs are not credit decisions, lender offers, or "
    "reliable estimates of actual approval odds. The included data and approval "
    "labels are synthetic. Do not use this app for real lending decisions."
)


def ensure_model(path: Path, script: Path, label: str):
    """Load a model or train it once when its artifact is absent."""
    if not path.exists():
        with st.spinner(f"Training {label} model..."):
            result = subprocess.run(
                [sys.executable, str(script)],
                cwd=BASE,
                capture_output=True,
                text=True,
                check=False,
            )
        if result.returncode != 0:
            st.error(f"{label} training failed.")
            st.code(result.stderr or result.stdout)
            st.stop()
    try:
        return joblib.load(path)
    except Exception as exc:
        st.error(f"Could not load {label} model: {exc}")
        st.stop()


with st.sidebar:
    st.header("Applicant details")
    credit_score = st.slider("Credit score", 300, 850, 650)
    income = st.number_input("Annual income (INR)", min_value=0, value=600_000, step=10_000)
    property_price = st.number_input(
        "Property price (INR)", min_value=1, value=5_000_000, step=50_000
    )
    loan_requested = st.number_input(
        "Loan amount requested (INR)", min_value=1, value=2_000_000, step=50_000
    )
    num_defaults = st.number_input("Previous defaults", min_value=0, value=0, step=1)
    property_location = st.selectbox(
        "Property location", ["Urban", "Semi-Urban", "Rural"]
    )
    applicant_location = st.selectbox(
        "Applicant location", ["CityA", "CityB", "CityC", "CityD"]
    )
    run_prediction = st.button("Run both predictions", type="primary", use_container_width=True)

input_row = pd.DataFrame([{
    "Credit_Score": int(credit_score),
    "Property_Price": int(property_price),
    "Loan_Amount_Requested": int(loan_requested),
    "Number_of_Defaults": int(num_defaults),
    "Income": int(income),
    "Property_Location": property_location,
    "Applicant_Location": applicant_location,
}])

approval_tab, amount_tab, about_tab = st.tabs(
    ["Approval prediction", "Sanction amount", "About & limitations"]
)

if run_prediction:
    approval_model = ensure_model(APPROVAL_MODEL, APPROVAL_TRAINER, "approval")
    amount_model = ensure_model(AMOUNT_MODEL, AMOUNT_TRAINER, "amount")
    approval_input = input_row.drop(
        columns=["Property_Location", "Applicant_Location"]
    )
    predicted_class = int(approval_model.predict(approval_input)[0])
    classes = list(approval_model.named_steps["classifier"].classes_)
    positive_index = classes.index(1)
    model_score = float(approval_model.predict_proba(approval_input)[0][positive_index])
    amount_prediction = max(0.0, float(amount_model.predict(input_row)[0]))

    with approval_tab:
        st.subheader("Approval classification")
        st.metric("Model-estimated approval score", f"{model_score:.1%}")
        if predicted_class == 1:
            st.success("The model classifies this example as: Approved")
        else:
            st.error("The model classifies this example as: Rejected")
        st.caption(
            "This score is an uncalibrated model output from synthetic training data, "
            "not a real-world probability or a lender decision."
        )

    with amount_tab:
        st.subheader("Estimated sanction amount")
        st.metric("Predicted amount", f"₹{amount_prediction:,.0f}")
        st.caption(
            "Regression estimate only. Actual sanctioned amounts depend on lender "
            "underwriting, verified documents, policy, and applicable law."
        )

    with about_tab:
        st.write("Both outputs were generated from the same applicant inputs.")
        st.json({
            "classification": "Approved" if predicted_class == 1 else "Rejected",
            "model_score": round(model_score, 4),
            "estimated_sanction_amount_inr": round(amount_prediction, 2),
        })
else:
    with approval_tab:
        st.info("Enter applicant details in the sidebar and select **Run both predictions**.")
    with amount_tab:
        st.info("The sanction amount estimate will appear here after prediction.")
    with about_tab:
        st.markdown(
            """
            **Two separate tasks**
            - Classification: predicts the synthetic `Loan_Status` label.
            - Regression: estimates `Loan_Sanction_Amount`.

            **Training data**
            The demo generator creates illustrative, rule-based synthetic records.
            Replace these with an authorized, representative dataset before conducting
            meaningful research. Never infer lending fairness or real-world performance
            from synthetic scores.

            **Responsible use**
            Credit decisions can have serious consequences. A real deployment requires
            legal and compliance review, representative and consented data, subgroup
            performance and fairness testing, explainability, security, monitoring,
            human review, and an appeal process.
            """
        )
