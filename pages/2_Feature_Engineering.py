import streamlit as st
import pandas as pd
from pathlib import Path
from Style import load_css

# =====================================
# Page Configuration
# =====================================

st.set_page_config(
    page_title="Feature Engineering | Loan Approval Prediction",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

load_css()

# =====================================
# Load Dataset
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

data_path = BASE_DIR / "data" / "train_u6lujuX_CVtuZ9i.csv"


@st.cache_data
def load_data():
    return pd.read_csv(data_path)


if not data_path.exists():

    st.error("❌ Dataset file was not found.")

    st.code(str(data_path))

    st.stop()

df = load_data()

# =====================================
# Page Header
# =====================================

st.title("⚙️ Feature Engineering")

st.markdown("""
Feature Engineering is one of the most important stages in a Machine Learning project.

In this project, new features were created and categorical variables were encoded
to improve the performance of the Loan Approval Prediction model.
""")

st.divider()

# =====================================
# Engineering Pipeline
# =====================================

st.subheader("🎯 Feature Engineering Pipeline")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Original Features",
    12
)

col2.metric(
    "Engineered Features",
    7
)

col3.metric(
    "Selected Features",
    10
)

col4.metric(
    "Target",
    "Loan_Status"
)

st.divider()

df_engineered = df.copy()

# =====================================
# 1. Total Income
# =====================================

st.subheader("1️⃣ Total Income")

st.markdown("""
A new feature called **TotalIncome** was created by adding
ApplicantIncome and CoapplicantIncome together.
""")

df_engineered["TotalIncome"] = (
    df_engineered["ApplicantIncome"] +
    df_engineered["CoapplicantIncome"]
)

st.dataframe(
    df_engineered[
        [
            "ApplicantIncome",
            "CoapplicantIncome",
            "TotalIncome"
        ]
    ].head(10),
    use_container_width=True,
    hide_index=True
)

st.divider()

# =====================================
# 2. EMI
# =====================================

st.subheader("2️⃣ EMI (Estimated Monthly Installment)")

st.markdown("""
EMI was calculated to estimate the monthly payment
required for the requested loan.
""")

df_engineered["EMI"] = (
    df_engineered["LoanAmount"] /
    df_engineered["Loan_Amount_Term"]
) * 1000

st.dataframe(
    df_engineered[
        [
            "LoanAmount",
            "Loan_Amount_Term",
            "EMI"
        ]
    ].head(10),
    use_container_width=True,
    hide_index=True
)

st.divider()

# =====================================
# 3. Loan Income Ratio
# =====================================

st.subheader("3️⃣ Loan Income Ratio")

st.markdown("""
This feature measures how large the requested loan is
compared to the applicant's total income.
""")

df_engineered["Loan_Income_Ratio"] = (
    df_engineered["LoanAmount"] /
    df_engineered["TotalIncome"]
)

st.dataframe(
    df_engineered[
        [
            "LoanAmount",
            "TotalIncome",
            "Loan_Income_Ratio"
        ]
    ].head(10),
    use_container_width=True,
    hide_index=True
)

st.divider()

# =====================================
# 4. Income Per Person
# =====================================

st.subheader("4️⃣ Income Per Person")

st.markdown("""
Income per household member was calculated using
the number of dependents.
""")

dependents = (
    df_engineered["Dependents"]
    .replace("3+", 3)
    .astype(float)
)

df_engineered["Income_per_Person"] = (
    df_engineered["TotalIncome"] /
    (dependents + 1)
)

st.dataframe(
    df_engineered[
        [
            "TotalIncome",
            "Dependents",
            "Income_per_Person"
        ]
    ].head(10),
    use_container_width=True,
    hide_index=True
)

st.divider()
# =====================================
# 5. Log Transformation
# =====================================

st.subheader("5️⃣ Log Transformation")

st.markdown("""
Log Transformation was applied to reduce skewness in highly
right-skewed numerical features.
""")

import numpy as np

df_engineered["ApplicantIncome_Log"] = np.log1p(
    df_engineered["ApplicantIncome"]
)

df_engineered["CoapplicantIncome_Log"] = np.log1p(
    df_engineered["CoapplicantIncome"]
)

df_engineered["LoanAmount_Log"] = np.log1p(
    df_engineered["LoanAmount"]
)

st.dataframe(
    df_engineered[
        [
            "ApplicantIncome",
            "ApplicantIncome_Log",
            "CoapplicantIncome",
            "CoapplicantIncome_Log",
            "LoanAmount",
            "LoanAmount_Log"
        ]
    ].head(10),
    use_container_width=True,
    hide_index=True
)

st.divider()

# =====================================
# 6. Encoding
# =====================================

st.subheader("6️⃣ Categorical Encoding")

st.markdown("""
Categorical variables were converted into numerical values
before training the Machine Learning models.
""")

col1, col2 = st.columns(2)

with col1:

    st.markdown("### Label Encoding")

    st.code("""
Gender
Male   → 1
Female → 0

Married
Yes → 1
No  → 0

Education
Graduate     → 1
Not Graduate → 0

Self_Employed
Yes → 1
No  → 0

Loan_Status
Y → 1
N → 0
""")

with col2:

    st.markdown("### One-Hot Encoding")

    st.code("""
Property_Area

Rural       → 0
Semiurban   → Property_Area_Semiurban
Urban       → Property_Area_Urban
""")

st.divider()

# =====================================
# Feature Selection
# =====================================

st.subheader("7️⃣ Feature Selection")

st.markdown("""
After Correlation Analysis and Feature Selection,
the following features achieved the best performance
with the Random Forest model.
""")

selected_features = [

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

feature_df = pd.DataFrame({

    "Feature Number":
    range(
        1,
        len(selected_features)+1
    ),

    "Selected Feature":
    selected_features

})

st.dataframe(
    feature_df,
    use_container_width=True,
    hide_index=True
)

st.divider()

# =====================================
# Engineering Summary
# =====================================

st.subheader("✅ Feature Engineering Summary")

st.success("""
The dataset was successfully transformed using:

• Total Income Feature

• EMI Feature

• Loan Income Ratio

• Income Per Person

• Log Transformation

• Label Encoding

• One-Hot Encoding

• Feature Selection

Finally, the top 10 most important features
were selected to train the Machine Learning models.
""")

st.divider()

# =====================================
# Final Model
# =====================================

st.subheader("🏆 Final Model")

st.info("""
Best Model: **Random Forest (Hyperparameter Tuned)**

Final Accuracy: **86.18%**

The selected features were used to train several Machine Learning
models including Logistic Regression, Decision Tree, and
Random Forest. After Hyperparameter Tuning, the Random Forest
model achieved the highest prediction accuracy.
""")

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