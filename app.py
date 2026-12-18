
import streamlit as st
import pandas as pd
import joblib
import json

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

# Load model and metadata
model = joblib.load("student_performance_model.pkl")

with open("metadata.json") as f:
    metadata = json.load(f)

# Custom styling
st.markdown("""
<style>
    .block-container {
        max-width: 900px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    .main-title {
        text-align: center;
        font-size: 34px;
        font-weight: 750;
    }
    .sub-title {
        text-align: center;
        color: gray;
        margin-bottom: 25px;
    }
    div.stButton > button,
    div.stFormSubmitButton > button {
        width: 100%;
        height: 48px;
        border-radius: 10px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown(
    '<div class="main-title">🎓 Student Performance Predictor</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="sub-title">AI-powered student academic result prediction</div>',
    unsafe_allow_html=True
)

st.divider()

st.info(
    "Enter the student's details below to predict the likely academic result."
)

# Input form
values = {}

with st.form("student_form"):

    st.subheader("👤 Student Information")

    cols = st.columns(2)

    for i, (name, info) in enumerate(metadata.items()):
        with cols[i % 2]:
            if info["type"] == "category":
                values[name] = st.selectbox(
                    name.replace("_", " ").title(),
                    info["options"]
                )
            else:
                values[name] = st.number_input(
                    name.replace("_", " ").title(),
                    min_value=info["min"],
                    max_value=info["max"],
                    value=info["default"]
                )

    st.divider()

    submitted = st.form_submit_button(
        "🔍 Predict Student Result",
        type="primary"
    )

# Prediction
if submitted:

    input_data = pd.DataFrame([values])

    prediction = model.predict(input_data)[0]

    st.divider()
    st.subheader("📊 Prediction Result")

    if prediction == 1:
        st.success("### PASS\nThe student is predicted to pass.")
    else:
        st.error(
            "### FAIL\nThe student may need additional academic support."
        )

    st.caption(
        "Note: This is an ML-based prediction, not a guaranteed academic result."
    )

st.divider()

st.caption("Student Performance Prediction | Machine Learning Project")
