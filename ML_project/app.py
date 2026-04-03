import streamlit as st
import joblib
import pandas as pd

# Load the saved model and training columns
model = joblib.load("fraud_xgb_model.pkl")
model_columns = joblib.load("model_columns.pkl")

st.title("Insurance Fraud Detection App")

st.write("Enter claim details below to predict if it's fraud or not:")

# Example input fields (you can expand with more features later)
incident_severity = st.selectbox("Incident Severity", ["Minor", "Major", "Severe"])
incident_type = st.selectbox("Incident Type", ["Single Vehicle Collision", "Parked Car", "Vehicle Theft"])
auto_make = st.selectbox("Auto Make", ["Honda", "Toyota", "Audi", "Ford", "BMW", "Other"])
insured_hobbies = st.selectbox("Insured Hobbies", [
    "chess", "cross-fit", "video-games", "board-games", "dancing", "polo", "yachting", "hiking", "movies", "other"
])

if st.button("Predict Fraud"):
    # Step 1: Create DataFrame from user input
    input_data = pd.DataFrame({
        "incident_severity": [incident_severity],
        "incident_type": [incident_type],
        "auto_make": [auto_make],
        "insured_hobbies": [insured_hobbies]
    })

    # Step 2: Apply same preprocessing (dummy encoding)
    input_data = pd.get_dummies(input_data)

    # Step 3: Align with training columns
    input_data = input_data.reindex(columns=model_columns, fill_value=0)

    # Step 4: Predict
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)[0][1]

    # Step 5: Show result
    st.write("Fraud Prediction:", "🚨 Fraud" if prediction[0] == 1 else "✅ Not Fraud")
    st.write(f"Fraud Probability: {probability:.2f}")