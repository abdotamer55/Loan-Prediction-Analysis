import streamlit as st
import pandas as pd
from pathlib import Path
from Style import load_css

# =====================================
# Page Configuration
# =====================================

st.set_page_config(
    page_title="EDA | Loan Approval Prediction",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load CSS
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

st.title("🏦 Exploratory Data Analysis")

st.markdown("""
This page provides an overview of the **Loan Approval Prediction**
dataset before building Machine Learning models.

The dashboard summarizes:

- Dataset shape
- Data types
- Missing values
- Duplicate records
- Statistical summary
- Loan Status distribution
- Memory usage
""")

st.divider()

# =====================================
# Dataset Overview
# =====================================

st.subheader("📌 Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Rows",
    f"{df.shape[0]:,}"
)

col2.metric(
    "Columns",
    df.shape[1]
)

col3.metric(
    "Missing Values",
    int(df.isnull().sum().sum())
)

col4.metric(
    "Duplicate Rows",
    int(df.duplicated().sum())
)

st.divider()

# =====================================
# Dataset Preview
# =====================================

st.subheader("🔍 First Five Rows")

st.dataframe(
    df.head(),
    use_container_width=True
)

st.divider()

st.subheader("🔍 Last Five Rows")

st.dataframe(
    df.tail(),
    use_container_width=True
)

st.divider()

# =====================================
# Dataset Information
# =====================================

st.subheader("📂 Dataset Information")

left, right = st.columns(2)

with left:

    st.markdown("### Columns & Data Types")

    info_df = pd.DataFrame({

        "Column": df.columns,

        "Data Type": df.dtypes.astype(str)

    })

    st.dataframe(
        info_df,
        use_container_width=True,
        hide_index=True
    )

with right:

    st.markdown("### Missing Values")

    missing_df = pd.DataFrame({

        "Column": df.columns,

        "Missing Values": df.isnull().sum().values,

        "Percentage (%)": (
            df.isnull().sum()/len(df)*100
        ).round(2)

    })

    st.dataframe(
        missing_df,
        use_container_width=True,
        hide_index=True
    )

st.divider()

# =====================================
# Statistical Summary
# =====================================

st.subheader("📈 Statistical Summary")

st.dataframe(
    df.describe().T,
    use_container_width=True
)

st.divider()

# =====================================
# Categorical Summary
# =====================================

st.subheader("📝 Categorical Features")

categorical_columns = df.select_dtypes(
    include="object"
).columns

cat_df = pd.DataFrame({

    "Feature": categorical_columns,

    "Unique Values": [
        df[col].nunique()
        for col in categorical_columns
    ]

})

st.dataframe(
    cat_df,
    use_container_width=True,
    hide_index=True
)

st.divider()
# =====================================
# Loan Status Distribution
# =====================================

st.subheader("🎯 Loan Status Distribution")

if "Loan_Status" in df.columns:

    loan_counts = df["Loan_Status"].value_counts()

    col1, col2 = st.columns([1, 2])

    with col1:

        st.dataframe(
            loan_counts.rename_axis("Loan Status").reset_index(name="Count"),
            use_container_width=True,
            hide_index=True
        )

    with col2:

        st.bar_chart(loan_counts)

else:

    st.info("Loan_Status column was not found in the dataset.")

st.divider()

# =====================================
# Data Types Summary
# =====================================

st.subheader("📂 Data Types Summary")

dtype_df = (
    df.dtypes
    .astype(str)
    .value_counts()
    .reset_index()
)

dtype_df.columns = [
    "Data Type",
    "Count"
]

st.dataframe(
    dtype_df,
    use_container_width=True,
    hide_index=True
)

st.divider()

# =====================================
# Memory Usage
# =====================================

st.subheader("💾 Dataset Memory Usage")

memory = df.memory_usage(
    deep=True
).sum() / 1024**2

st.metric(
    "Memory Usage (MB)",
    f"{memory:.2f}"
)

st.divider()

# =====================================
# Data Quality Check
# =====================================

st.subheader("🧹 Data Quality Check")

q1, q2 = st.columns(2)

with q1:

    if df.isnull().sum().sum() == 0:

        st.success(
            "✅ No Missing Values Found"
        )

    else:

        st.warning(
            f"⚠️ {int(df.isnull().sum().sum())} Missing Values Found"
        )

with q2:

    duplicates = int(df.duplicated().sum())

    if duplicates == 0:

        st.success(
            "✅ No Duplicate Rows Found"
        )

    else:

        st.warning(
            f"⚠️ {duplicates} Duplicate Rows Found"
        )

st.divider()

# =====================================
# Dataset Notes
# =====================================

st.subheader("📋 Dataset Notes")

st.info("""
The dataset contains customer demographic and financial
information used to predict whether a loan application
will be approved or rejected.

Target Variable:
• Loan_Status

Main Numerical Features:
• ApplicantIncome
• CoapplicantIncome
• LoanAmount
• Loan_Amount_Term

Main Categorical Features:
• Gender
• Married
• Dependents
• Education
• Self_Employed
• Property_Area
• Credit_History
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