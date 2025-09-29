import joblib
import streamlit as st
import numpy as np
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="Heart Disease Risk", page_icon="❤️", layout="centered")

MODEL_PATH = Path('/content/Heart_Disease_Project/models/final_model.pkl')
pipe = joblib.load(MODEL_PATH)

st.title("Heart Disease Risk Predictor ❤️")
st.write("Enter patient data and get a risk prediction. (Cleveland 14-feature subset)")

# Inputs
age      = st.number_input("Age (years)", 18, 100, 54)
sex      = st.selectbox("Sex", ["female (0)","male (1)"])
cp       = st.selectbox("Chest pain type (cp)", ["1: typical angina","2: atypical angina","3: non-anginal pain","4: asymptomatic"])
trestbps = st.number_input("Resting blood pressure (mm Hg)", 80, 220, 130)
chol     = st.number_input("Serum cholestoral (mg/dl)", 100, 600, 250)
fbs      = st.selectbox("Fasting blood sugar > 120 mg/dl (fbs)", ["0: False","1: True"])
restecg  = st.selectbox("Resting ECG (restecg)", ["0: normal","1: ST-T abnormality","2: LVH by Estes"])
thalach  = st.number_input("Max heart rate achieved (thalach)", 60, 220, 150)
exang    = st.selectbox("Exercise induced angina (exang)", ["0: No","1: Yes"])
oldpeak  = st.number_input("ST depression (oldpeak)", 0.0, 7.0, 1.0, step=0.1)
slope    = st.selectbox("Slope of peak ST (slope)", ["1: upsloping","2: flat","3: downsloping"])
ca       = st.number_input("Number of major vessels (ca)", 0, 3, 0)
thal     = st.selectbox("Thal", ["3: normal","6: fixed defect","7: reversible defect"])

# Convert UI to model input row
row = {
    "age": age,
    "sex": 1 if "male" in sex else 0,
    "cp": int(cp.split(":")[0]),
    "trestbps": trestbps,
    "chol": chol,
    "fbs": int(fbs.split(":")[0]),
    "restecg": int(restecg.split(":")[0]),
    "thalach": thalach,
    "exang": int(exang.split(":")[0]),
    "oldpeak": float(oldpeak),
    "slope": int(slope.split(":")[0]),
    "ca": int(ca),
    "thal": int(thal.split(":")[0])
}
X = pd.DataFrame([row])

if st.button("Predict"):
    proba = pipe.predict_proba(X)[0,1]
    pred  = pipe.predict(X)[0]
    st.subheader(f"Risk Probability: {proba:.2%}")
    st.write("Prediction:", "🔴 Disease Present" if pred==1 else "🟢 No Disease")
    st.caption("Model trained on UCI Cleveland dataset subset. Not medical advice.")
