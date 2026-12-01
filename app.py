
import streamlit as st
import pandas as pd
import pickle
import os

# Page Settings
st.set_page_config(
    page_title="Air Quality Prediction",
    page_icon="🌍"
)

st.title("Air Quality Prediction System")
st.write("Machine Learning Based Air Quality Prediction")

# Load Dataset
if not os.path.exists("air_quality.csv"):
    st.error("Dataset file not found!")
    st.stop()

data = pd.read_csv("air_quality.csv")

# Load Model
if not os.path.exists("air_quality_model.pkl"):
    st.error("Model not found. Run train_model.py first.")
    st.stop()

with open("air_quality_model.pkl", "rb") as file:
    saved_data = pickle.load(file)

if isinstance(saved_data, dict):
    model = saved_data["model"]
    columns = saved_data["columns"]
else:
    model = saved_data

    if hasattr(model, "feature_names_in_"):
        columns = list(model.feature_names_in_)
    else:
        st.error("Feature names not found in the model.")
        st.stop()

# Dashboard
st.header("Enter Air Quality Details")

input_values = {}

for col in columns:
    if col not in data.columns:
        st.error(f"Column '{col}' not found in dataset!")
        st.stop()

    value = pd.to_numeric(data[col], errors="coerce")
    value = value.replace(-200, float("nan"))
    default = float(value.median())

    if pd.isna(default):
        default = 0.0

    input_values[col] = st.number_input(
        col,
        value=default
    )

# Prediction
if st.button("Predict Air Quality"):

    input_df = pd.DataFrame([input_values])

    prediction = model.predict(input_df)

    st.success("Prediction Completed!")

    st.metric(
        "Predicted CO(GT)",
        round(float(prediction[0]), 2)
    )

# Dataset Display
st.header("Air Quality Dataset")

st.dataframe(data.head(10))

st.write("Total Records:", len(data))
st.write("Total Columns:", len(data.columns))
