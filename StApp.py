import streamlit as st
import pandas as pd
import joblib

#load models
model_class = joblib.load("classification_model.pkl")
model_reg = joblib.load("regression_model.pkl")

#load feature lists
class_cols = joblib.load("class_features.pkl")
reg_cols = joblib.load("reg_features.pkl")

st.set_page_config(page_title="Real Estate Prediction", layout="centered")

st.title("House Investment Prediction App")
st.write("Enter the following details to predict house prices:")

# create input dict
input_data ={}

st.sidebar.header("Input Features")
for col in class_cols:
    input_data[col] = st.sidebar.number_input(col, value=0.0)

#convert to dataframe
input_df=pd.DataFrame([input_data])

st.subheader("Model Predictions")

if st.button("Predict"):
  # Prediction 1:  Binary Classification
  class_pred = model_class.predict(input_df)[0]

  if class_pred == 1:
    st.sucess("Good Investment")
  else:
    st.error("! Not a Good Investment")

  #prediction 2: Regression
  # Match features for regression model
  reg_input_df = input_df[reg_cols]

  future_price = model_reg.predict(reg_input_df)[0]
  st.write(f"Predicted Future Price (After 5 years): **${future_price:.2f} Lakhs**")
