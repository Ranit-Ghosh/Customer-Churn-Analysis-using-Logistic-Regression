# Problem Statement: Customer Churn Analysis & Prediction Using Logistic Regression

## 1. Problem Definition
The **Customer Churn Prediction** task is a supervised binary classification problem aimed at identifying telecom subscribers who are at risk of canceling their service or switching to a competitor (`Churn = 1` for "Will Churn", `Churn = 0` for "Will Not Churn").

Acquiring a new customer is significantly more expensive (5 to 7 times higher) than retaining an existing one. The primary business objective is to leverage historical customer data—spanning demographics, service options, contractual terms, and billing metrics—to build a predictive model. This enables the company to transition from a reactive state to a proactive retention strategy using targeted offers, proactive support, and service optimizations.

---

## 2. Concepts Used
1. **Supervised Binary Classification**: Mapping customer demographics, product usages, and financial metrics to a discrete target variable (`0` or `1`).
2. **Logistic Regression Modeling**: Fitting a probabilistic linear classifier to estimate the log-odds of customer churn.
3. **Exploratory Data Analysis (EDA)**: Profiling continuous metrics (`Tenure`, `MonthlyCharges`, `TotalCharges`) and categorical options to identify behavioral clues and churn indicators.
4. **Data Preprocessing & Feature Engineering**: Handling unique identifiers (`customerID`), encoding categorical fields, managing missing values, scaling numeric variables, and encoding binary target labels.
5. **ROC Curve & Threshold Optimization**: Evaluating the Receiver Operating Characteristic (ROC) curve and determining the optimal probability cutoff threshold to balance precision and recall based on business costs.
6. **Feature Importance & Model Interpretability**: Quantifying log-odds coefficients and odds ratios to determine the positive and negative impact of each feature on overall churn probability.

---

## 3. Tech Stack
- **Language**: Python 3.13
- **Data Manipulation & Analysis**: `pandas`, `numpy`
- **Data Visualization**: `matplotlib`, `seaborn`
- **Machine Learning & Evaluation**: `scikit-learn` (`LogisticRegression`, `train_test_split`, `roc_curve`, `auc`, `classification_report`, `confusion_matrix`, `StandardScaler`, `RFE`)
- **Statistical Modeling**: `statsmodels` (`GLM`, `variance_inflation_factor`)
- **Model Serialization**: `joblib`
- **Development Environment**: Jupyter Notebook / VS Code

---

## 4. Implementation Workflow & Two-Notebook Architecture
### Notebook 1: Exploratory Data Analysis (`notebooks/01_exploratory_data_analysis.ipynb`)
- Data loading, inspection, and merging of 3 relational datasets on `customerID`.
- Data cleaning (detection of hidden whitespace values in `TotalCharges`).
- Univariate analysis (target distribution, categorical frequencies, numerical distributions).
- Bivariate & multivariate analysis (churn rates by contract, tenure cohorts, payment method, internet type, add-on bundles).
- Key business takeaways and hypotheses for modeling.

### Notebook 2: Modeling, Evaluation & Interpretability (`notebooks/02_churn_prediction_modeling.ipynb`)
- Preprocessing & leak-proof train/test splitting (70:30).
- One-hot encoding and standardization (`StandardScaler`).
- Feature selection combining **RFE** (Recursive Feature Elimination) and **VIF** (Variance Inflation Factor) with p-value pruning.
- Model training via scikit-learn & statsmodels.
- Probability threshold tuning (Sensitivity-Specificity trade-off & Precision-Recall optimization).
- Comprehensive test set evaluation (Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix).
- Model interpretability: Coefficients, Odds Ratios ($e^\beta$), and business impact analysis.
- Model serialization to `models/churn_logistic_regression_pipeline.joblib`.

---

## 5. Dataset Architecture
- **churn_data.csv** (7,043 rows, 9 columns): `customerID`, `tenure`, `PhoneService`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`, `Churn`.
- **customer_data.csv** (7,043 rows, 5 columns): `customerID`, `gender`, `SeniorCitizen`, `Partner`, `Dependents`.
- **internet_data.csv** (7,043 rows, 9 columns): `customerID`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`.
- **Merged Shape**: 7,043 rows, 21 columns (Target: `Churn`).
