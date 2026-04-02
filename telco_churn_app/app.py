import streamlit as st
import pandas as pd
import joblib

# Page config
st.set_page_config(
    page_title="Telco Churn Predictor",
    page_icon="📊",
    layout="centered"
)


# Load model and columns
model = joblib.load("churn_model.pkl")
model_columns = joblib.load("model_columns.pkl")

# Title
st.title("📞 Telco Customer Churn Prediction")
st.write(
    "This app predicts whether a customer is likely to **churn** based on their account and service details."
)

st.divider()

# ========== SIDEBAR ==========
st.sidebar.header("🔧 Customer Details")

tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12)
monthly_charges = st.sidebar.number_input(
    "Monthly Charges", min_value=0.0, value=70.0
)
total_charges = st.sidebar.number_input(
    "Total Charges", min_value=0.0, value=1000.0
)

contract = st.sidebar.selectbox(
    "Contract Type",
    ["Month-to-month", "One year", "Two year"]
)

internet_service = st.sidebar.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

payment_method = st.sidebar.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

# ========== INPUT PREPARATION ==========
input_dict = {
    "tenure": tenure,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
    f"Contract_{contract}": 1,
    f"InternetService_{internet_service}": 1,
    f"PaymentMethod_{payment_method}": 1
}

input_df = pd.DataFrame([input_dict])

# Add missing columns
for col in model_columns:
    if col not in input_df.columns:
        input_df[col] = 0

input_df = input_df[model_columns]

# ========== PREDICTION ==========
st.subheader("📊 Prediction Result")

if st.button("🔮 Predict Churn"):
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    if prediction == "Yes":
        st.error(f"⚠️ Customer is **likely to churn**")
    else:
        st.success(f"✅ Customer is **likely to stay**")

    st.metric(
        label="Churn Probability",
        value=f"{probability*100:.2f} %"
    )

    if probability > 0.7:
        st.warning("🚨 High risk customer – immediate action recommended")
    elif probability > 0.4:
        st.info("ℹ️ Medium risk – monitor customer")
    else:
        st.success("🟢 Low churn risk")
