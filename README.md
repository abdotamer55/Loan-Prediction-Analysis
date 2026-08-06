# 🏦 Loan Approval Prediction using Machine Learning

<p align="center">

![Python](https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-black?style=for-the-badge&logo=pandas)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?style=for-the-badge&logo=scikitlearn)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red?style=for-the-badge&logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

</p>

---

# 📌 Project Overview

This project predicts whether a loan application will be **Approved** or **Rejected** using Machine Learning algorithms.

The project covers the complete Machine Learning workflow:

- Data Cleaning
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Feature Selection
- Model Training
- Hyperparameter Tuning
- Cross Validation
- Model Evaluation
- Deployment using Streamlit

---

# 📂 Dataset

The dataset contains information about loan applicants including:

- Gender
- Married
- Dependents
- Education
- Self Employed
- Applicant Income
- Coapplicant Income
- Loan Amount
- Loan Amount Term
- Credit History
- Property Area

Target:

- Loan Status (Approved / Rejected)

---

# ⚙️ Data Preprocessing

The following preprocessing steps were applied:

- Handling Missing Values
- Outlier Detection & Treatment
- Feature Engineering
- Feature Selection
- One-Hot Encoding
- Label Encoding
- Min-Max Scaling (Logistic Regression only)

---

# 🛠 Feature Engineering

New features created:

- TotalIncome
- Loan_Income_Ratio

---

# 📊 Exploratory Data Analysis

EDA includes:

- Dataset Overview
- Missing Values Analysis
- Data Types
- Statistical Summary
- Target Distribution
- Feature Distribution
- Correlation Matrix
- Boxplots
- Histograms
- Countplots

---

# 🎯 Selected Features

The final model uses the following features:

- Credit_History
- TotalIncome
- Loan_Income_Ratio
- LoanAmount
- Property_Area_Semiurban
- Property_Area_Urban
- Education
- Married
- Dependents
- Self_Employed

---

# 🤖 Machine Learning Models

The following algorithms were trained:

- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)
- Naive Bayes (GaussianNB)
- Support Vector Machine (SVM)
- Neural Network (Multi-Layer Perceptron / MLPClassifier)

---

# 🔍 Hyperparameter Tuning

GridSearchCV was applied to optimize models including Decision Tree, Random Forest, SVM, and Neural Network.

Parameters tuned include:

- **Random Forest**: `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`
- **Decision Tree**: `criterion`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`
- **Neural Network**: `hidden_layer_sizes`, `activation`, `alpha`, `learning_rate_init`
- **SVM**: `C`, `kernel`, `gamma`
- **KNN**: `n_neighbors` (K cross-validation tuning)

---

# 📈 Model Evaluation

Evaluation metrics:

- Accuracy
- Precision
- Recall
- F1 Score
- Cross Validation Score
- Confusion Matrix
- Classification Report

---

# 🏆 Best Model

Random Forest Classifier

Accuracy:

**86.18%**

---

# 💻 Streamlit Application

The application contains multiple pages:

### 🏠 Home

Project introduction and workflow.

### 📊 EDA

Interactive exploration of the dataset.

### ⚙️ Feature Engineering

Explanation of feature creation and selection.

### 📈 Visualization

Interactive charts and insights.

### 🤖 Prediction

Users can enter applicant information to predict loan approval.

---

# 🚀 Project Structure

```text
Loan-Prediction-Analysis
│
├── data
│
├── models
│   ├── best_model.pkl
│
├── notebook
│
├── pages
│   ├── 2_EDA.py
│   ├── 3_Feature_Engineering.py
│   ├── 4_Visualization.py
│   └── 5_Prediction.py
│
├── Style.py
├── Home.py
├── requirements.txt
└── README.md
```

---

# 📦 Installation

Clone the repository

```bash
git clone https://github.com/YourUsername/Loan-Prediction-Analysis.git
```

Go to the project

```bash
cd Loan-Prediction-Analysis
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run Streamlit

```bash
streamlit run Home.py
```

---

# 📚 Libraries Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- Streamlit
- Joblib

---

# 📸 Application Preview

You can add screenshots here.

Example:

- Home Page
- EDA Page
- Visualization Page
- Prediction Page

---

# 👨‍💻 Author

**Abdelrhman Tamer**

Machine Learning Engineer

GitHub:
<https://github.com/abdotamer55>

---

# ⭐ If you like this project

Please consider giving it a ⭐ on GitHub.
