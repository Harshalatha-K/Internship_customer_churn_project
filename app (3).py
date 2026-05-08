
import streamlit as st
import pandas as pd
import joblib

model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

st.title("Customer Churn Prediction")

CreditScore = st.number_input("Credit Score")
Age = st.number_input("Age")
Balance = st.number_input("Balance")
EstimatedSalary = st.number_input("Estimated Salary")

input_data = pd.DataFrame({
    'CreditScore': [CreditScore],
    'Age': [Age],
    'Balance': [Balance],
    'EstimatedSalary': [EstimatedSalary]
})

input_scaled = scaler.transform(input_data)

prediction = model.predict(input_scaled)

if st.button("Predict"):
    if prediction[0] == 1:
        st.error("Customer likely to churn")
    else:
        st.success("Customer likely to stay")
