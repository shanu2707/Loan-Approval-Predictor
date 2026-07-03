import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Set up page configurations
st.set_page_config(page_title="AI Loan Approval Predictor", layout="centered")

st.title("AI Loan Approval Predictor Dashboard")
st.write("Enter the applicant's details below to get an instant machine learning risk assessment decision.")

# Define paths to our saved assets
MODEL_PATH = '../models/best_loan_model.pkl'
SCALER_PATH = '../models/scaler.pkl'
COLUMNS_PATH = '../models/feature_columns.pkl'

# Load the saved components safely
if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH) and os.path.exists(COLUMNS_PATH):
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    feature_columns = joblib.load(COLUMNS_PATH)
else:
    st.error("Model files not found! Make sure you ran your Jupyter Notebook cells successfully first.")
    st.stop()

st.header("Applicant Profile Data Inputs")

# Create two columns on the web dashboard layout
col1, col2 = st.columns(2)

with col1:
    no_of_dependents = st.number_input("Number of Dependents", min_value=0, max_value=20, value=0, step=1)
    education = st.selectbox("Education Level", options=["Graduate", "Not Graduate"])
    self_employed = st.selectbox("Self Employed?", options=["Yes", "No"])
    income_annum = st.number_input("Annual Income ($)", min_value=0, value=50000, step=5000)
    loan_amount = st.number_input("Requested Loan Amount ($)", min_value=0, value=100000, step=5000)

with col2:
    loan_term = st.number_input("Loan Term (In Months)", min_value=12, max_value=480, value=360, step=12)
    cibil_score = st.slider("CIBIL / Credit Score", min_value=300, max_value=900, value=650)
    residential_assets = st.number_input("Residential Asset Value ($)", min_value=0, value=100000, step=5000)
    commercial_assets = st.number_input("Commercial Asset Value ($)", min_value=0, value=50000, step=5000)
    luxury_assets = st.number_input("Luxury Asset Value ($)", min_value=0, value=20000, step=5000)
    bank_asset_value = st.number_input("Bank Liquidity Asset Value ($)", min_value=0, value=15000, step=5000)

# Process assessment when button is triggered
if st.button("Analyze Loan Application Risk", use_container_width=True):
    # Construct raw data matching training template
    input_data = pd.DataFrame([{
        'no_of_dependents': no_of_dependents,
        'education': 1 if education == "Graduate" else 0,
        'self_employed': 1 if self_employed == "Yes" else 0,
        'income_annum': income_annum,
        'loan_amount': loan_amount,
        'loan_term': loan_term,
        'cibil_score': cibil_score,
        'residential_assets_value': residential_assets,
        'commercial_assets_value': commercial_assets,
        'luxury_assets_value': luxury_assets,
        'bank_asset_value': bank_asset_value
    }])
    
    # Ensure correct feature alignment order
    input_data = input_data[feature_columns]
    
    # Scale variables
    scaled_input = scaler.transform(input_data)
    
    # Make live prediction
    prediction = model.predict(scaled_input)[0]
    probabilities = model.predict_proba(scaled_input)[0]
    
    st.markdown("---")
    st.subheader("System Risk Assessment Assessment Result")
    
    # Render interactive outputs
    if prediction == 0:  # 0 maps to Approved alphabetically in label encoding
        st.success(f"**LOAN APPROVED** — Confidence Score: {probabilities[0]*100:.2f}%")
        st.balloons()
    else:
        st.error(f"**LOAN REJECTED / HIGH RISK** — Risk Probability: {probabilities[1]*100:.2f}%")