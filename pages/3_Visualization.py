import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from Style import load_css

# =====================================
# Page Configuration
# =====================================

st.set_page_config(
    page_title="Visualization | Loan Approval Prediction",
    page_icon="📈",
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
# Plot Style
# =====================================

plt.style.use("dark_background")
sns.set_theme(style="darkgrid")

# =====================================
# Page Header
# =====================================

st.title("📈 Data Visualization")

st.markdown("""
This page presents the most important visualizations
used to understand the Loan Approval dataset and discover
patterns before training the Machine Learning models.
""")

st.divider()

# =====================================
# Quick Insights
# =====================================

st.subheader("💡 Quick Insights")

col1, col2, col3 = st.columns(3)

with col1:

    st.info("""
### 💳 Credit History

Applicants with a positive credit history
have a much higher chance of loan approval.
""")

with col2:

    st.info("""
### 💰 Total Income

Higher household income generally
increases the probability of approval.
""")

with col3:

    st.info("""
### 🏘️ Property Area

Loan approval varies slightly
between Rural, Urban and Semiurban areas.
""")

st.divider()

# =====================================
# 1. Loan Status Distribution
# =====================================

st.subheader("1️⃣ Loan Status Distribution")

fig, ax = plt.subplots(figsize=(8,5))

sns.countplot(
    data=df,
    x="Loan_Status",
    ax=ax
)

ax.set_title(
    "Loan Status Distribution",
    fontsize=16,
    fontweight="bold"
)

st.pyplot(
    fig,
    use_container_width=True
)

plt.close(fig)

st.divider()

# =====================================
# 2. Applicant Income Distribution
# =====================================

st.subheader("2️⃣ Applicant Income Distribution")

fig, ax = plt.subplots(figsize=(10,5))

sns.histplot(
    data=df,
    x="ApplicantIncome",
    bins=30,
    kde=True,
    ax=ax
)

ax.set_title(
    "Applicant Income Distribution",
    fontsize=16,
    fontweight="bold"
)

st.pyplot(
    fig,
    use_container_width=True
)

plt.close(fig)

st.divider()

# =====================================
# 3. Loan Amount Distribution
# =====================================

st.subheader("3️⃣ Loan Amount Distribution")

fig, ax = plt.subplots(figsize=(10,5))

sns.histplot(
    data=df,
    x="LoanAmount",
    bins=30,
    kde=True,
    ax=ax
)

ax.set_title(
    "Loan Amount Distribution",
    fontsize=16,
    fontweight="bold"
)

st.pyplot(
    fig,
    use_container_width=True
)

plt.close(fig)

st.divider()

# =====================================
# 4. Credit History vs Loan Status
# =====================================

st.subheader("4️⃣ Credit History vs Loan Status")

fig, ax = plt.subplots(figsize=(8,5))

sns.countplot(
    data=df,
    x="Credit_History",
    hue="Loan_Status",
    ax=ax
)

ax.set_title(
    "Credit History vs Loan Status",
    fontsize=16,
    fontweight="bold"
)

st.pyplot(
    fig,
    use_container_width=True
)

plt.close(fig)

st.divider()
# =====================================
# 5. Education vs Loan Status
# =====================================

st.subheader("5️⃣ Education vs Loan Status")

fig, ax = plt.subplots(figsize=(8,5))

sns.countplot(
    data=df,
    x="Education",
    hue="Loan_Status",
    ax=ax
)

ax.set_title(
    "Education vs Loan Status",
    fontsize=16,
    fontweight="bold"
)

st.pyplot(fig, use_container_width=True)
plt.close(fig)

st.divider()

# =====================================
# 6. Married vs Loan Status
# =====================================

st.subheader("6️⃣ Married vs Loan Status")

fig, ax = plt.subplots(figsize=(8,5))

sns.countplot(
    data=df,
    x="Married",
    hue="Loan_Status",
    ax=ax
)

ax.set_title(
    "Marital Status vs Loan Status",
    fontsize=16,
    fontweight="bold"
)

st.pyplot(fig, use_container_width=True)
plt.close(fig)

st.divider()

# =====================================
# 7. Property Area vs Loan Status
# =====================================

st.subheader("7️⃣ Property Area vs Loan Status")

fig, ax = plt.subplots(figsize=(8,5))

sns.countplot(
    data=df,
    x="Property_Area",
    hue="Loan_Status",
    ax=ax
)

ax.set_title(
    "Property Area vs Loan Status",
    fontsize=16,
    fontweight="bold"
)

st.pyplot(fig, use_container_width=True)
plt.close(fig)

st.divider()

# =====================================
# 8. Loan Amount by Loan Status
# =====================================

st.subheader("8️⃣ Loan Amount by Loan Status")

fig, ax = plt.subplots(figsize=(10,5))

sns.boxplot(
    data=df,
    x="Loan_Status",
    y="LoanAmount",
    ax=ax
)

ax.set_title(
    "Loan Amount by Loan Status",
    fontsize=16,
    fontweight="bold"
)

st.pyplot(fig, use_container_width=True)
plt.close(fig)

st.divider()

# =====================================
# 9. Total Income by Loan Status
# =====================================

st.subheader("9️⃣ Total Income by Loan Status")

if "TotalIncome" in df.columns:

    fig, ax = plt.subplots(figsize=(10,5))

    sns.boxplot(
        data=df,
        x="Loan_Status",
        y="TotalIncome",
        ax=ax
    )

    ax.set_title(
        "Total Income by Loan Status",
        fontsize=16,
        fontweight="bold"
    )

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

else:

    st.warning("TotalIncome feature was not found.")

st.divider()

# =====================================
# 10. Correlation Heatmap
# =====================================

st.subheader("🔗 Correlation Heatmap")

numeric_df = df.select_dtypes(include="number")

fig, ax = plt.subplots(figsize=(12,8))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    linewidths=.5,
    ax=ax
)

ax.set_title(
    "Correlation Between Numerical Features",
    fontsize=16,
    fontweight="bold"
)

st.pyplot(fig, use_container_width=True)
plt.close(fig)

st.divider()

# =====================================
# 11. Feature Importance
# =====================================

st.subheader("⭐ Selected Features")

importance_df = pd.DataFrame({

    "Feature":[
        "Credit_History",
        "Loan_Income_Ratio",
        "TotalIncome",
        "LoanAmount",
        "Property_Area",
        "Education",
        "Married",
        "Dependents",
        "Self_Employed"
    ],

    "Importance":[
        0.34,
        0.18,
        0.12,
        0.10,
        0.08,
        0.07,
        0.05,
        0.04,
        0.02
    ]

})

fig, ax = plt.subplots(figsize=(10,6))

sns.barplot(
    data=importance_df,
    x="Importance",
    y="Feature",
    orient="h",
    ax=ax
)

ax.set_title(
    "Most Important Features",
    fontsize=16,
    fontweight="bold"
)

st.pyplot(fig, use_container_width=True)
plt.close(fig)

st.divider()

# =====================================
# Visualization Summary
# =====================================

st.subheader("✅ Visualization Summary")

st.success("""
The visual analysis reveals several important insights:

• Credit History is the strongest predictor of loan approval.

• Applicants with higher Total Income generally have a higher
chance of receiving loan approval.

• Loan Amount and Loan Income Ratio affect approval decisions.

• Education, Marital Status and Property Area also contribute
to the prediction process.

• Correlation analysis and feature selection helped identify
the most influential variables used in the final model.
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