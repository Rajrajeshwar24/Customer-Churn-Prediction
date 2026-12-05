import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

@st.cache_resource
def load_model():

    model_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "models",
        "churn_model.pkl"
    )

    return joblib.load(model_path)


model = load_model()

st.title("Customer Churn Prediction")

st.success("Model loaded successfully!")

# Customer inputs
st.sidebar.header("Customer Information")

gender = st.sidebar.selectbox(
    "Gender", ["Male", "Female"]
)

senior = st.sidebar.selectbox(
    "Senior Citizen", [0, 1]
)

partner = st.sidebar.selectbox(
    "Partner", ["Yes", "No"]
)

dependents = st.sidebar.selectbox(
    "Dependents", ["Yes", "No"]
)

tenure = st.sidebar.slider(
    "Tenure (Months)", 0, 72, 12
)

phone = st.sidebar.selectbox(
    "Phone Service", ["Yes", "No"]
)

multiple = st.sidebar.selectbox(
    "Multiple Lines", ["Yes", "No", "No phone service"]
)

internet = st.sidebar.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

online_security = st.sidebar.selectbox(
    "Online Security",
    ["Yes", "No", "No internet service"]
)

online_backup = st.sidebar.selectbox(
    "Online Backup",
    ["Yes", "No", "No internet service"]
)

device_protection = st.sidebar.selectbox(
    "Device Protection",
    ["Yes", "No", "No internet service"]
)

tech_support = st.sidebar.selectbox(
    "Tech Support",
    ["Yes", "No", "No internet service"]
)

streaming_tv = st.sidebar.selectbox(
    "Streaming TV",
    ["Yes", "No", "No internet service"]
)

streaming_movies = st.sidebar.selectbox(
    "Streaming Movies",
    ["Yes", "No", "No internet service"]
)

contract = st.sidebar.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)

paperless = st.sidebar.selectbox(
    "Paperless Billing", ["Yes", "No"]
)

payment = st.sidebar.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

monthly = st.sidebar.number_input(
    "Monthly Charges",
    min_value=0.0,
    value=70.0
)

total = st.sidebar.number_input(
    "Total Charges",
    min_value=0.0,
    value=840.0
)

# Create input dataframe
input_data = pd.DataFrame([{
    "gender": gender,
    "SeniorCitizen": senior,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone,
    "MultipleLines": multiple,
    "InternetService": internet,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment,
    "MonthlyCharges": monthly,
    "TotalCharges": total
}])

if st.button("Predict Churn"):

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    st.metric(
        "Churn Probability",
        f"{probability:.2%}"
    )

    if prediction == 1:
        st.error("Customer is likely to churn!")
    else:
        st.success("Customer is likely to stay.")

    st.progress(float(probability))
