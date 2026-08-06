import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from Style import load_css

# =====================================
# Page Configuration
# =====================================

st.set_page_config(
    page_title="Prediction | Loan Approval Prediction",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_css()

# =====================================
# Project Paths
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
MODEL_BUNDLE_PATH = MODELS_DIR / "model_bundle.pkl"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
COMPARISON_PATH = MODELS_DIR / "model_comparison.json"
FEATURES_PATH = MODELS_DIR / "selected_features.json"

DEFAULT_FEATURES = [
    "Credit_History",
    "TotalIncome",
    "Loan_Income_Ratio",
    "LoanAmount",
    "Property_Area_Semiurban",
    "Property_Area_Urban",
    "Education",
    "Married",
    "Dependents",
    "Self_Employed",
]

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "Random Forest": "random_forest.pkl",
    "KNN": "knn.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "SVM": "svm.pkl",
    "Neural Network": "neural_network.pkl",
}

# =====================================
# Load Models and Metadata
# =====================================


@st.cache_resource
def load_models():
    if MODEL_BUNDLE_PATH.exists():
        bundle = joblib.load(MODEL_BUNDLE_PATH)
        if isinstance(bundle, dict):
            models = bundle.get("models", {})
            scaler = bundle.get("scaler")
            selected_features = bundle.get("selected_features", DEFAULT_FEATURES)
            best_model_name = bundle.get("best_model_name", "Best Model")
            return models, scaler, selected_features, best_model_name

    loaded_models = {}
    for display_name, file_name in MODEL_FILES.items():
        path = MODELS_DIR / file_name
        if path.exists():
            loaded_models[display_name] = joblib.load(path)

    scaler = joblib.load(SCALER_PATH) if SCALER_PATH.exists() else None

    if FEATURES_PATH.exists():
        with FEATURES_PATH.open(encoding="utf-8") as handle:
            selected_features = json.load(handle)
    else:
        selected_features = DEFAULT_FEATURES

    best_model_name = next(iter(loaded_models), "Best Model")
    return loaded_models, scaler, selected_features, best_model_name


@st.cache_data
def load_model_comparison():
    if not COMPARISON_PATH.exists():
        return pd.DataFrame(columns=["Model", "Accuracy", "Precision", "Recall", "F1 Score"]), "Best Model"

    with COMPARISON_PATH.open(encoding="utf-8") as handle:
        payload = json.load(handle)

    if isinstance(payload, dict):
        comparison_df = pd.DataFrame(payload.get("comparison", []))
        best_model_name = payload.get("best_model", "Best Model")
    else:
        comparison_df = pd.DataFrame(payload)
        best_model_name = "Best Model"

    if comparison_df.empty:
        return comparison_df, best_model_name

    comparison_df = comparison_df.sort_values(by="Accuracy", ascending=False).reset_index(drop=True)
    return comparison_df, best_model_name


models, scaler, selected_features, best_model_name = load_models()
comparison_df, comparison_best_model = load_model_comparison()

if not models:
    st.error("❌ No trained model files were found in the models folder.")
    st.stop()

model_names = list(models.keys())
if best_model_name not in model_names:
    best_model_name = model_names[0]

# =====================================
# Page Header
# =====================================

st.title("🤖 Loan Approval Prediction")

st.markdown(
    f"""
Enter the applicant's information below.

Choose the model you want to use for the prediction.
The current default is **{best_model_name}**.
"""
)

if not comparison_df.empty:
    st.subheader("📈 Model Accuracy Comparison")
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)

st.divider()

# =====================================
# Input Form
# =====================================

st.subheader("📝 Applicant Information")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        selected_model_name = st.selectbox(
            "Select Model",
            options=model_names,
            index=model_names.index(best_model_name),
        )

        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = st.selectbox("Self Employed", ["No", "Yes"])
        applicant_income = st.number_input("Applicant Income", min_value=0, value=5000)

    with col2:
        coapplicant_income = st.number_input("Coapplicant Income", min_value=0, value=1500)
        loan_amount = st.number_input("Loan Amount", min_value=1, value=120)
        loan_term = st.selectbox(
            "Loan Amount Term",
            [12, 36, 60, 84, 120, 180, 240, 300, 360, 480],
        )
        credit_history = st.selectbox("Credit History", [1, 0])
        property_area = st.selectbox("Property Area", ["Rural", "Semiurban", "Urban"])

    submitted = st.form_submit_button("🔮 Predict Loan Status")

# =====================================
# Feature Engineering
# =====================================


def prepare_input():
    total_income = applicant_income + coapplicant_income
    loan_income_ratio = loan_amount / total_income if total_income > 0 else 0
    dependents_num = 3 if dependents == "3+" else int(dependents)

    feature_values = {
        "Credit_History": [credit_history],
        "TotalIncome": [total_income],
        "Loan_Income_Ratio": [loan_income_ratio],
        "LoanAmount": [loan_amount],
        "Property_Area_Semiurban": [1 if property_area == "Semiurban" else 0],
        "Property_Area_Urban": [1 if property_area == "Urban" else 0],
        "Education": [1 if education == "Graduate" else 0],
        "Married": [1 if married == "Yes" else 0],
        "Dependents": [dependents_num],
        "Self_Employed": [1 if self_employed == "Yes" else 0],
    }

    input_df = pd.DataFrame(feature_values)
    return input_df[selected_features]


# =====================================
# Prediction
# =====================================

if submitted:
    try:
        input_df = prepare_input()
        model = models[selected_model_name]

        features = input_df
        if scaler is not None and selected_model_name in {"Logistic Regression", "KNN", "SVM", "Neural Network", "Neural Network (Tuned)"}:
            features = scaler.transform(input_df)

        prediction = int(model.predict(features)[0])

        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(features)
            if probability.shape[1] >= 2:
                rejection_probability = probability[0][0] * 100
                approval_probability = probability[0][1] * 100
            else:
                approval_probability = probability[0][0] * 100
                rejection_probability = 100 - approval_probability
        else:
            approval_probability = 100.0 if prediction == 1 else 0.0
            rejection_probability = 100.0 if prediction == 0 else 0.0

        st.divider()
        st.subheader("📊 Prediction Result")

        col1, col2 = st.columns([2, 1])

        with col1:
            if prediction == 1:
                st.success("✅ Loan Approved")
                st.markdown(
                    f"""
                    <div class="custom-card">
                    <h2>Approval Probability</h2>
                    <h1>{approval_probability:.2f}%</h1>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.error("❌ Loan Rejected")
                st.markdown(
                    f"""
                    <div class="custom-card">
                    <h2>Rejection Probability</h2>
                    <h1>{rejection_probability:.2f}%</h1>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with col2:
            st.metric("Prediction", "Approved" if prediction == 1 else "Rejected")
            st.metric("Confidence", f"{max(approval_probability, rejection_probability):.2f}%")
            st.metric("Model", selected_model_name)

        st.divider()

        # =====================================
        # Applicant Summary
        # =====================================

        st.subheader("📋 Applicant Summary")
        summary = pd.DataFrame(
            {
                "Feature": [
                    "Gender",
                    "Married",
                    "Dependents",
                    "Education",
                    "Self Employed",
                    "Applicant Income",
                    "Coapplicant Income",
                    "Loan Amount",
                    "Loan Term",
                    "Credit History",
                    "Property Area",
                    "Total Income",
                    "Loan / Income Ratio",
                ],
                "Value": [
                    gender,
                    married,
                    dependents,
                    education,
                    self_employed,
                    applicant_income,
                    coapplicant_income,
                    loan_amount,
                    loan_term,
                    credit_history,
                    property_area,
                    applicant_income + coapplicant_income,
                    round(loan_amount / (applicant_income + coapplicant_income), 4) if applicant_income + coapplicant_income else 0,
                ],
            }
        )

        st.dataframe(summary, use_container_width=True, hide_index=True)
        st.divider()

        # =====================================
        # Recommendations
        # =====================================

        st.subheader("💡 Recommendations")
        tips = []

        if credit_history == 0:
            tips.append("Improve your credit history. It is the most important feature affecting loan approval.")

        if (loan_amount / (applicant_income + coapplicant_income)) > 0.05 if applicant_income + coapplicant_income else False:
            tips.append("Consider requesting a smaller loan amount compared to your total income.")

        if applicant_income + coapplicant_income < 4000:
            tips.append("Increasing your total household income may improve your approval chances.")

        if self_employed == "Yes":
            tips.append("Provide complete proof of business income to strengthen your application.")

        if not tips:
            st.success("Your application satisfies most of the important conditions used by the model.")
        else:
            for tip in tips:
                st.info(tip)

    except Exception as exc:
        st.error("Prediction Failed")
        st.exception(exc)

# =====================================
# Model Information
# =====================================

st.divider()
st.subheader("🧠 Model Information")

c1, c2, c3, c4 = st.columns(4)

selected_row = comparison_df[comparison_df["Model"].astype(str).str.contains(selected_model_name, case=False, na=False)]
accuracy_value = "N/A"
if not selected_row.empty:
    accuracy_value = f"{float(selected_row.iloc[0]['Accuracy']) * 100:.2f}%"

c1.metric("Selected Model", selected_model_name)
c2.metric("Accuracy", accuracy_value)
c3.metric("Selected Features", len(selected_features))
c4.metric("Models Available", len(models))

# =====================================
# Footer
# =====================================

st.divider()
st.markdown(
    """
<div class="footer">

Loan Approval Prediction Project<br>

Developed by <b>Abdelrhman Tamer</b> 💻

</div>
""",
    unsafe_allow_html=True,
)