
import streamlit as st
import pandas as pd
import joblib
import json

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="wide")

model = joblib.load("student_performance_model.pkl")

with open("metadata.json") as f:
    metadata = json.load(f)

st.title("🎓 Student Performance Prediction")
st.write("Machine Learning Based Student Result Prediction")

st.divider()

st.subheader("Enter Student Details")

values = {}

with st.form("student_form"):
    cols = st.columns(2)

    for i, (name, info) in enumerate(metadata.items()):
        with cols[i % 2]:
            if info["type"] == "category":
                values[name] = st.selectbox(name, info["options"])
            else:
                values[name] = st.number_input(
                    name,
                    min_value=info["min"],
                    max_value=info["max"],
                    value=info["default"]
                )

    submitted = st.form_submit_button("Predict Result")

if submitted:
    input_data = pd.DataFrame([values])
    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.success("PASS - Student is predicted to pass.")
    else:
        st.error("FAIL - Student may need additional academic support.")
