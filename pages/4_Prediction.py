import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from Style import load_css

# =====================================
# Page Configuration
# =====================================

st.set_page_config(
    page_title="Prediction | Loan Approval Prediction",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

load_css()

# =====================================
# Project Paths
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"

# =====================================
# Load Model
# =====================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():

    st.error("❌ best_model.pkl was not found.")

    st.stop()


model = load_model()

# =====================================
# Page Header
# =====================================

st.title("🤖 Loan Approval Prediction")

st.markdown("""
Enter the applicant's information below.

The trained **Random Forest** model will predict whether
the loan application is likely to be approved or rejected.
""")

st.divider()

# =====================================
# Input Form
# =====================================

st.subheader("📝 Applicant Information")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        married = st.selectbox(
            "Married",
            ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Dependents",
            ["0", "1", "2", "3+"]
        )

        education = st.selectbox(
            "Education",
            ["Graduate", "Not Graduate"]
        )

        self_employed = st.selectbox(
            "Self Employed",
            ["No", "Yes"]
        )

        applicant_income = st.number_input(
            "Applicant Income",
            min_value=0,
            value=5000
        )

    with col2:

        coapplicant_income = st.number_input(
            "Coapplicant Income",
            min_value=0,
            value=1500
        )

        loan_amount = st.number_input(
            "Loan Amount",
            min_value=1,
            value=120
        )

        loan_term = st.selectbox(
            "Loan Amount Term",
            [12, 36, 60, 84, 120, 180, 240, 300, 360, 480]
        )

        credit_history = st.selectbox(
            "Credit History",
            [1, 0]
        )

        property_area = st.selectbox(
            "Property Area",
            ["Rural", "Semiurban", "Urban"]
        )

    submitted = st.form_submit_button(
        "🔮 Predict Loan Status"
    )

# =====================================
# Feature Engineering
# =====================================

def prepare_input():

    total_income = applicant_income + coapplicant_income

    loan_income_ratio = loan_amount / total_income

    dependents_num = (
        3 if dependents == "3+"
        else int(dependents)
    )

    input_df = pd.DataFrame({

        "Credit_History": [credit_history],

        "TotalIncome": [total_income],

        "Loan_Income_Ratio": [loan_income_ratio],

        "LoanAmount": [loan_amount],

        "Property_Area_Semiurban": [
            1 if property_area == "Semiurban" else 0
        ],

        "Property_Area_Urban": [
            1 if property_area == "Urban" else 0
        ],

        "Education": [
            1 if education == "Graduate" else 0
        ],

        "Married": [
            1 if married == "Yes" else 0
        ],

        "Dependents": [
            dependents_num
        ],

        "Self_Employed": [
            1 if self_employed == "Yes" else 0
        ]

    })

    feature_order = [

        "Credit_History",

        "TotalIncome",

        "Loan_Income_Ratio",

        "LoanAmount",

        "Property_Area_Semiurban",

        "Property_Area_Urban",

        "Education",

        "Married",

        "Dependents",

        "Self_Employed"

    ]

    input_df = input_df[feature_order]

    return input_df
  # =====================================
# Prediction
# =====================================

if submitted:

    try:

        input_df = prepare_input()

        # ==============================
        # Prediction
        # ==============================

        prediction = model.predict(input_df)[0]

        probability = model.predict_proba(input_df)

        if probability.shape[1] == 2:

            rejection_probability = probability[0][0] * 100
            approval_probability = probability[0][1] * 100

        else:

            approval_probability = probability[0][0] * 100
            rejection_probability = 100 - approval_probability

        st.divider()

        st.subheader("📊 Prediction Result")

        col1, col2 = st.columns([2,1])

        with col1:

            if prediction == 1:

                st.success("✅ Loan Approved")

                st.markdown(f"""
                <div class="custom-card">

                <h2>Approval Probability</h2>

                <h1>{approval_probability:.2f}%</h1>

                </div>
                """, unsafe_allow_html=True)

            else:

                st.error("❌ Loan Rejected")

                st.markdown(f"""
                <div class="custom-card">

                <h2>Rejection Probability</h2>

                <h1>{rejection_probability:.2f}%</h1>

                </div>
                """, unsafe_allow_html=True)

        with col2:

            st.metric(
                "Prediction",
                "Approved" if prediction == 1 else "Rejected"
            )

            st.metric(
                "Confidence",
                f"{max(approval_probability,rejection_probability):.2f}%"
            )

            st.metric(
                "Model",
                "Random Forest"
            )

        st.divider()

        # =====================================
        # Applicant Summary
        # =====================================

        st.subheader("📋 Applicant Summary")

        summary = pd.DataFrame({

            "Feature":[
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
                "Loan / Income Ratio"
            ],

            "Value":[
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
                round(
                    loan_amount /
                    (applicant_income + coapplicant_income),
                    4
                )
            ]

        })

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # =====================================
        # Recommendations
        # =====================================

        st.subheader("💡 Recommendations")

        tips = []

        if credit_history == 0:

            tips.append(
                "Improve your credit history. It is the most important feature affecting loan approval."
            )

        if (loan_amount / (applicant_income + coapplicant_income)) > 0.05:

            tips.append(
                "Consider requesting a smaller loan amount compared to your total income."
            )

        if applicant_income + coapplicant_income < 4000:

            tips.append(
                "Increasing your total household income may improve your approval chances."
            )

        if self_employed == "Yes":

            tips.append(
                "Provide complete proof of business income to strengthen your application."
            )

        if len(tips) == 0:

            st.success(
                "Your application satisfies most of the important conditions used by the model."
            )

        else:

            for tip in tips:

                st.info(tip)

    except Exception as e:

        st.error("Prediction Failed")

        st.exception(e)

# =====================================
# Model Information
# =====================================

st.divider()

st.subheader("🧠 Model Information")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Best Model",
    "Random Forest"
)

c2.metric(
    "Accuracy",
    "86.18%"
)

c3.metric(
    "Selected Features",
    "10"
)

c4.metric(
    "Hyperparameter Tuning",
    "Completed"
)

# =====================================
# Footer
# =====================================

st.divider()

st.markdown("""
<div class="footer">

Loan Approval Prediction Project<br>

Developed by <b>Abdelrhman Tamer</b> 💻

</div>
""", unsafe_allow_html=True)