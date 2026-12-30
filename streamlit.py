import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="Student Dropout Regression Predictor", page_icon="🎓")
st.title("🎓 Student Dropout Risk — Regression")
st.write("Enter academic details to estimate a continuous dropout score (0 = lower risk, 1 = higher risk).")
with st.form("prediction_form"):
    GPA = st.number_input("GPA", 0.0, 10.0, 6.0, 0.1)
    Semester_GPA = st.number_input("Semester GPA", 0.0, 10.0, 6.0, 0.1)
    CGPA = st.number_input("CGPA", 0.0, 10.0, 6.0, 0.1)
    Stress_Index = st.number_input("Stress Index", 0.0, 100.0, 50.0, 1.0)
    Attendance_Rate = st.number_input("Attendance Rate (%)", 0.0, 100.0, 75.0, 1.0)
    Assignment_Delay_Days = st.number_input("Assignment Delay (days)", 0.0, 365.0, 2.0, 1.0)
    submit = st.form_submit_button("Predict Dropout Score")
if submit:
    payload = locals()
    payload = {k: payload[k] for k in ["GPA", "Semester_GPA", "CGPA", "Stress_Index", "Attendance_Rate", "Assignment_Delay_Days"]}
    try:
        r = requests.post(f"{API_URL.rstrip('/')}/predict", json=payload, timeout=30); r.raise_for_status()
        result = r.json(); score = result["prediction"]
        st.metric("Predicted Dropout Score", f"{score:.3f}")
        st.progress(min(max(score, 0.0), 1.0))
        st.info(result["interpretation"])
        st.caption(f"Regression · MAE {result['metrics']['MAE']:.3f} · RMSE {result['metrics']['RMSE']:.3f} · R² {result['metrics']['R2']:.3f}")
    except requests.RequestException as e: st.error(f"API connection failed: {e}")