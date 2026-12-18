
import streamlit as st
import pandas as pd
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

# Load model safely using app.py folder path
@st.cache_resource
def load_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(
        base_dir,
        "student_performance_model.pkl"
    )
    return joblib.load(model_path)

model = load_model()

# Custom styling
st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
h1 {
    text-align: center;
    color: #173b68;
}
.stButton button {
    width: 100%;
    background-color: #1769aa;
    color: white;
    font-weight: bold;
    border-radius: 10px;
    height: 48px;
}
</style>
""", unsafe_allow_html=True)

# Header
st.title("🎓 Student Performance Predictor")

st.markdown(
    "<p style='text-align:center;color:gray;'>"
    "Predict student academic performance using Machine Learning"
    "</p>",
    unsafe_allow_html=True
)

st.divider()

st.subheader("Enter Student Details")

# Five input fields
age = st.number_input(
    "1. Student Age",
    min_value=15,
    max_value=22,
    value=17
)

studytime = st.number_input(
    "2. Study Time (Scale 1–4)",
    min_value=1,
    max_value=4,
    value=2
)

failures = st.number_input(
    "3. Past Class Failures",
    min_value=0,
    max_value=3,
    value=0
)

absences = st.number_input(
    "4. Number of Absences",
    min_value=0,
    max_value=93,
    value=0
)

previous_marks = st.number_input(
    "5. Previous Marks (Out of 100)",
    min_value=1,
    max_value=100,
    value=50
)

st.divider()

# Prediction
if st.button("Predict Student Performance"):

    input_data = pd.DataFrame([{
        "age": age,
        "studytime": studytime,
        "failures": failures,
        "absences": absences,
        "Previous_Marks": previous_marks
    }])

    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("PASS 🎉")
        st.write("The model predicts that the student may pass.")
    else:
        st.error("FAIL")
        st.write("The model predicts that the student may not pass.")

st.divider()

st.caption(
    "Powered by Machine Learning | Student Performance Prediction"
)

