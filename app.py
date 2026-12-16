from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
artifact = joblib.load(BASE / "health_risk_pipeline.joblib")
model = artifact["model"]
threshold = float(artifact["threshold"])

st.set_page_config(page_title="Environmental Health Risk Explorer", page_icon="🧪", layout="centered")
st.title("🧪 Environmental Exposure & Asthma-History Explorer")
st.caption("Educational ML demonstration using NHANES 2021–2023 metals biomarkers.")
st.warning("Research demonstration only — not a medical diagnosis, screening test, or substitute for professional care.")

st.subheader("Enter participant features")
with st.form("prediction_form"):
    age = st.slider("Age (years)", min_value=1, max_value=80, value=35)
    gender_label = st.selectbox("Sex", ["Male", "Female"])
    gender = 1.0 if gender_label == "Male" else 2.0
    st.markdown("**Blood metal measurements**")
    st.caption("Enter values in the same units/ranges as the NHANES source data. For a demonstration, use approximate values when exact measurements are unavailable.")
    c1, c2 = st.columns(2)
    with c1:
        lead = st.number_input("Blood lead (LBXBPB)", min_value=0.0, value=0.5, step=0.01, format="%.3f")
        cadmium = st.number_input("Blood cadmium (LBXBCD)", min_value=0.0, value=0.1, step=0.01, format="%.3f")
        mercury = st.number_input("Blood mercury (LBXTHG)", min_value=0.0, value=0.2, step=0.01, format="%.3f")
    with c2:
        manganese = st.number_input("Blood manganese (LBXBMN)", min_value=0.0, value=9.0, step=0.1, format="%.2f")
        selenium = st.number_input("Blood selenium (LBXBSE)", min_value=0.0, value=170.0, step=0.1, format="%.2f")
    submitted = st.form_submit_button("Estimate model score", type="primary")

if submitted:
    row = pd.DataFrame([{
        "RIDAGEYR": float(age), "RIAGENDR": gender,
        "LBXBPB": lead, "LBXBCD": cadmium, "LBXTHG": mercury,
        "LBXBMN": manganese, "LBXBSE": selenium
    }])
    probability = float(model.predict_proba(row)[0, 1])
    st.metric("Model-estimated probability score", f"{probability:.1%}")
    st.caption(f"Classification threshold used: {threshold:.3f}")
    if probability >= threshold:
        st.error("Model output: positive class (history of asthma)")
    else:
        st.success("Model output: negative class (no reported asthma history)")
    st.info("This is a statistical model output, not an individual's actual diagnosis or a causal estimate of metal exposure effects.")

with st.expander("About this project and its limitations"):
    st.markdown("""
    - Outcome: NHANES MCQ010, whether a health professional has ever told the participant they have asthma.
    - Predictors: age, sex, blood lead, cadmium, mercury, manganese, and selenium.
    - PM2.5/PM10 are **not** part of the current dataset/model.
    - Model validation showed weak discrimination (ROC-AUC around 0.60 in the notebook results) and low positive-class precision.
    - The model should not be used for diagnosis, treatment, or individual health decisions.
    """)

st.caption("Dataset: NHANES 2021–2023. Feature values and output are for demonstration only.")
