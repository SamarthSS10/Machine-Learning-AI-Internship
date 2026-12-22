import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# -------------------------------------------------
# HeartCare AI - Heart disease prediction interface
# -------------------------------------------------
st.set_page_config(
    page_title="HeartCare | Heart Health Assessment",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Clean, clinical visual style
st.markdown("""
<style>
    .stApp { background: #f4f7fb; }
    .block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem; }
    header[data-testid="stHeader"] { background: transparent; }
    .topline {
        color: #167c80; font-size: .78rem; font-weight: 750;
        letter-spacing: .13em; text-transform: uppercase; margin-bottom: .45rem;
    }
    .hero {
        background: linear-gradient(120deg, #102f48 0%, #176477 100%);
        border-radius: 20px; padding: 2rem 2.1rem; color: #fff;
        margin: .4rem 0 1.4rem 0;
    }
    .hero h1 { color: #fff; font-size: 2.35rem; margin: 0 0 .45rem 0; }
    .hero p { color: #dcecf1; font-size: 1.02rem; margin: 0; }
    .section-card {
        background: #fff; border: 1px solid #e2e9f0;
        border-radius: 15px; padding: 1.1rem 1.2rem;
        margin: .4rem 0 1rem 0;
    }
    .section-heading { color: #18364b; font-size: 1.08rem; font-weight: 720; }
    .section-help { color: #718294; font-size: .88rem; margin-top: .2rem; }
    .result {
        background: #fff; border: 1px solid #dce6ee; border-radius: 18px;
        padding: 1.6rem; margin-top: 1rem;
    }
    .result.good { border-top: 5px solid #16866b; }
    .result.attention { border-top: 5px solid #c47a19; }
    .result-label { color: #647789; font-size: .85rem; font-weight: 650;
                    text-transform: uppercase; letter-spacing: .08em; }
    .result-value { color: #18364b; font-size: 1.65rem; font-weight: 760;
                    margin: .35rem 0; }
    .result-note { color: #647789; font-size: .92rem; }
    div[data-testid="stMetric"] {
        background: #fff; border: 1px solid #e1e8ef;
        border-radius: 13px; padding: .9rem 1rem;
    }
    div[data-testid="stFormSubmitButton"] button {
        min-height: 3rem; border-radius: 11px; font-weight: 700;
    }
    .footnote {
        color: #718294; font-size: .82rem; padding-top: .8rem;
        border-top: 1px solid #e1e8ef; margin-top: 1.6rem;
    }
    [data-testid="stExpander"] { background: #fff; border-radius: 12px; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    model_path = Path(__file__).with_name("heart_disease_model.pkl")
    return joblib.load(model_path)


try:
    model = load_model()
except Exception as error:
    st.error("Unable to load the prediction model.")
    st.write("Check that `heart_disease_model.pkl` is in the same folder as `app.py` and that the scikit-learn versions are compatible.")
    st.exception(error)
    st.stop()


# Header
st.markdown("""
<div class="topline">HEART HEALTH • MACHINE LEARNING</div>
<div class="hero">
    <h1>HeartCare</h1>
    <p>Heart disease prediction from selected health measurements</p>
</div>
""", unsafe_allow_html=True)

st.markdown("### Patient information")
st.caption("Enter the available measurements below. Fields should reflect the patient's recorded values.")

with st.form("heart_assessment_form"):
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">01 &nbsp; Personal and symptom information</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-help">Basic details and reported chest-pain category.</div>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    with a:
        age = st.number_input("Age (years)", min_value=1, max_value=120, value=45, step=1)
    with b:
        sex = st.selectbox("Sex", ["Male", "Female"])
    with c:
        cp = st.selectbox("Chest pain type", [
            "typical angina", "atypical angina", "non-anginal", "asymptomatic"
        ])
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">02 &nbsp; Blood pressure and blood test</div>', unsafe_allow_html=True)
    st.markdown("<div class=\"section-help\">Enter values from the patient's clinical record.</div>", unsafe_allow_html=True)
    a, b, c = st.columns(3)
    with a:
        trestbps = st.number_input("Resting blood pressure (mm Hg)", min_value=50.0, max_value=300.0, value=120.0, step=1.0)
    with b:
        chol = st.number_input("Cholesterol (mg/dl)", min_value=50.0, max_value=700.0, value=200.0, step=1.0)
    with c:
        fbs = st.selectbox("Fasting blood sugar above 120 mg/dl?", [False, True], format_func=lambda x: "Yes" if x else "No")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">03 &nbsp; ECG and exercise measurements</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-help">Choose the recorded ECG and exercise-test findings.</div>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    with a:
        restecg = st.selectbox("Resting ECG", ["normal", "st-t abnormality", "lv hypertrophy"])
    with b:
        thalch = st.number_input("Maximum heart rate (bpm)", min_value=50.0, max_value=300.0, value=150.0, step=1.0)
    with c:
        exang = st.selectbox("Exercise-induced angina?", [False, True], format_func=lambda x: "Yes" if x else "No")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">04 &nbsp; Additional clinical measurements</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-help">Use the categories and measurements from the source record.</div>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    with a:
        oldpeak = st.number_input("Oldpeak", min_value=-5.0, max_value=15.0, value=1.0, step=0.1,
                                  help="ST depression induced by exercise relative to rest.")
    with b:
        slope = st.selectbox("ST slope", ["upsloping", "flat", "downsloping"])
    with c:
        ca = st.number_input("Major vessels (ca)", min_value=0.0, max_value=4.0, value=0.0, step=1.0)
    thal = st.selectbox("Thal", ["normal", "fixed defect", "reversable defect"])
    st.markdown('</div>', unsafe_allow_html=True)

    submitted = st.form_submit_button("Generate prediction", type="primary", use_container_width=True)


if submitted:
    patient = pd.DataFrame([{
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps,
        "chol": chol, "fbs": fbs, "restecg": restecg, "thalch": thalch,
        "exang": exang, "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal
    }])

    try:
        predicted = model.predict(patient)[0]
        probability = None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(patient)[0]
            model_classes = list(model.classes_)
            if 1 in model_classes:
                probability = float(probs[model_classes.index(1)])

        st.markdown("### Prediction")
        if int(predicted) == 1:
            st.markdown("""
            <div class="result attention">
                <div class="result-label">Prediction outcome</div>
                <div class="result-value">Heart disease predicted</div>
                <div class="result-note">The model's output indicates the disease-present category for the information entered.</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="result good">
                <div class="result-label">Prediction outcome</div>
                <div class="result-value">No heart disease predicted</div>
                <div class="result-note">The model's output indicates the no-disease category for the information entered.</div>
            </div>
            """, unsafe_allow_html=True)

        if probability is not None:
            st.metric("Model-estimated probability of the disease-present category", f"{probability * 100:.1f}%")
            st.progress(probability)

        with st.expander("View the information submitted"):
            st.dataframe(patient, use_container_width=True, hide_index=True)

        st.caption("The prediction is a machine-learning estimate, not a confirmed diagnosis. A qualified healthcare professional should interpret symptoms and test results.")

    except Exception as error:
        st.error("The prediction could not be generated. Check the entered categories and model compatibility.")
        st.exception(error)


st.markdown("""
<div class="footnote">
    HeartCare is an informational machine-learning project. It has not been established
    as a clinically validated medical device or diagnostic system.
</div>
""", unsafe_allow_html=True)
