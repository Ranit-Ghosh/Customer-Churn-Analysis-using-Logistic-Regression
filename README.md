# Customer Churn Analysis & Prediction Using Logistic Regression

### 👥 Team: Neural Nexus
1. **Ranit Ghosh**
2. **Rittik Das**
3. **Soumyadeep Das**
4. **Vivek Majumder**

---

## 📌 Project Overview
This repository contains an end-to-end industry-grade Data Science and Machine Learning project for predicting customer churn in the telecommunications sector. 

Customer churn poses a significant economic threat to recurring subscription businesses. Because customer acquisition costs are 5 to 7 times higher than retention costs, accurately predicting churn risks enables proactive customer relationship management, personalized incentives, and revenue protection.

---

## 📂 Project Structure

```
Customer-Churn-Analysis-using-Logistic-Regression/
│
├── data/
│   ├── processed/                     <- Merged & cleaned analysis-ready data
│   │   └── telecom_churn_cleaned.csv  <- 7,032 verified rows × 21 columns
│   └── raw/                           <- Original datasets (immutable)
│       ├── churn_data.csv
│       ├── customer_data.csv
│       ├── internet_data.csv
│       └── Telecom_Churn_Data_Dictionary.csv
│
├── models/                            <- Serialized model artifacts (.joblib)
│   └── customer_churn_logistic_regression.joblib   <- Exported model, scaler, threshold & metadata
│
├── notebooks/                         <- Two distinct, production-quality notebooks
│   ├── 01_exploratory_data_analysis.ipynb          <- Comprehensive EDA & statistical profiling
│   └── 02_feature_engineering_and_modeling.ipynb  <- Preprocessing, RFE/VIF, modeling & evaluation
│
├── references/                        <- Project reference materials
│   ├── problem_statement.md           <- Detailed business problem specification
│   └── reference_notebook_from_themanhattanproject.ipynb  <- Reference classroom notebook
│
├── reports/                           <- Deliverables & presentation materials
│   ├── figures/                       <- High-resolution plots for reports/slides
│   │   ├── eda/                       <- 10 visualizations from Exploratory Data Analysis
│   │   └── modeling/                  <- 5 visualizations from ROC, Threshold, Confusion Matrix & Odds Ratios
│   └── presentation/                  <- Executive presentation materials
│       └── Customer_Churn_Presentation.pdf         <- Final presentation deck
│
├── .gitignore                         <- Git ignore rules for virtual environment & cache
├── requirements.txt                   <- Python environment dependencies
└── README.md                          <- Project overview and documentation
```
---

## Environment Setup & Execution

```powershell
# 1. Create the virtual environment
python -m venv .venv

# 2. Activate it
.\.venv\Scripts\Activate.ps1

# 3. Upgrade packaging tools
python -m pip install --upgrade pip setuptools wheel

# 4. Install project dependencies
python -m pip install -r requirements.txt
```
> **Windows Path-Length Tip:** If `pip` fails while installing `jupyter`/`jedi` due to the 260-character path limit, enable Windows Long Paths once in an Administrator PowerShell (`New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force`) and restart.

---

## 🎯 Deliverables Architecture
1. **Notebook 1**: [`01_exploratory_data_analysis.ipynb`](notebooks/01_exploratory_data_analysis.ipynb) — Focused purely on data auditing, hygiene checks, statistical distributions, demographic trends, service utilization impacts, and business retention drivers (50 cells, executed with all visual outputs and saved to `reports/figures/eda/`).
2. **Notebook 2**: [`02_feature_engineering_and_modeling.ipynb`](notebooks/02_feature_engineering_and_modeling.ipynb) — Handles data preprocessing, leak-proof train/test splitting, RFE (top 15) + iterative VIF multicollinearity pruning (pruned to 13 features with VIF ≤ 5.0), Logistic Regression modeling, probability threshold optimization (0.30 cut-off), held-out test evaluation, odds ratio feature importance, and model export (57 cells, executed with all visual outputs and saved to `reports/figures/modeling/`).
3. **Serialized Model Artifact**: [`models/customer_churn_logistic_regression.joblib`](models/customer_churn_logistic_regression.joblib) — Self-contained pipeline artifact with model, scaler, feature list, and optimal decision threshold (verified with reload test).
4. **Executive Presentation**: [`reports/presentation/Customer_Churn_Presentation.pdf`](reports/presentation/Customer_Churn_Presentation.pdf) — Business-oriented slide deck translating technical findings into strategic retention initiatives.

---

## 📊 Key Modeling Results (Held-Out Test Set)

| Evaluation Metric | Value | Business Impact |
|-------------------|-------|-----------------|
| **Decision Threshold** | **0.30** | Optimized on training set to prioritize churn capture over false alarms |
| **ROC-AUC Score** | **0.8416** | Excellent discriminative power (Train AUC: 0.8461; gap < 0.01 proves zero overfitting) |
| **Sensitivity (Recall)** | **75.76%** | Successfully catches 425 out of 561 at-risk churners |
| **Specificity** | **77.60%** | Accurately retains 1,202 out of 1,549 loyal subscribers |
| **Overall Accuracy** | **77.11%** | Balanced classification accuracy across classes |
| **Precision** | **55.05%** | High retention campaign ROI targeting high-risk cohort |
| **F1-Score** | **63.77%** | Strong harmonic balance between precision and recall |

---

## 🔍 Top Predictive Features (Odds Ratios)

| Feature | Odds Ratio | Impact on Churn |
|---------|------------|-----------------|
| **Fiber Optic Internet** | **2.53x** | Strong risk factor (+153% odds); premium price sensitivity |
| **Streaming Movies** | **1.44x** | Higher churn odds without long-term commitment |
| **Paperless Billing** | **1.42x** | Digitally active subscribers compare competitors |
| **Electronic Check** | **1.38x** | Manual payment method correlated with churn |
| **Tenure** | **0.43x** | Strong protective factor (-57% odds per SD increase) |
| **One-Year Contract** | **0.52x** | Significant retention anchor (-48% churn odds) |
| **Two-Year Contract** | **0.22x** | Strongest retention anchor (-78% churn odds) |
| **Tech Support & Online Security** | **~0.65x** | Protective value-add features that create product stickiness |
