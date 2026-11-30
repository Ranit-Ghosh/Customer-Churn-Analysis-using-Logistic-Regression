# Customer Churn Analysis Using Logistic Regression
![Project Workflow](project_workflow.png)
## 1. Problem Definition

The Customer Churn Prediction task is a supervised binary classification problem aimed at identifying telecom subscribers who are at risk of canceling their service or switching to a competitor (Churn: 1 for "Will Churn", 0 for "Will Not Churn").

Because acquiring a new customer is significantly more expensive (often 5 to 7 times higher) than retaining an existing one, the business objective is to leverage historical customer data—spanning demographics, service options, contractual terms, and billing metrics—to build a predictive model. This enables the company to transition from a reactive state to a proactive retention strategy using targeted offers, proactive support, and service optimizations.

## 2. Concepts Used

- **Supervised Binary Classification:** Mapping customer demographics, product usages, and financial metrics to a discrete target variable (1 or 0).
- **Logistic Regression Modeling:** Fitting a probabilistic linear classifier to estimate the log-odds of customer churn.
- **Exploratory Data Analysis (EDA):** Profiling continuous metrics (Tenure, MonthlyCharges, TotalCharges) and categorical options to identify behavioral clues and churn indicators.
- **Data Preprocessing & Feature Engineering:** Handling unique identifiers (CustomerID), encoding categorical fields, managing missing values, scaling numeric variables, and encoding binary target labels.
- **ROC Curve & Threshold Optimization:** Evaluating the Receiver Operating Characteristic (ROC) curve and determining the optimal probability cutoff threshold to balance precision and recall based on business costs.
- **Feature Importance & Model Interpretability:** Quantifying log-odds coefficients to determine the positive and negative impact of each feature on overall churn probability.

## 3. Tech Stack Used

- **Language:** Python
- **Data Manipulation & Analysis:** pandas, numpy
- **Data Visualization:** matplotlib, seaborn
- **Machine Learning & Evaluation:** scikit-learn (LogisticRegression, train_test_split, roc_curve, auc, classification_report, confusion_matrix, StandardScaler)
- **Development Environment:** Jupyter Notebook / Google Colab

## 4. Implementation Workflow

1. **Import Necessary Libraries:** Load core modules for data manipulation (pandas, numpy), visualization (matplotlib, seaborn), and machine learning (scikit-learn).

2. **Import the Dataset:** Read subscriber data containing demographics, account details, active services, financial metrics, and the target variable (Churn).

3. **Exploratory Data Analysis (EDA):** Analyze distributions and relationships across feature categories:

   - **Demographics:** Gender, SeniorCitizen, Partner, Dependents.
   - **Account & Contract:** Tenure, Contract (Month-to-month vs. long-term), PaperlessBilling, PaymentMethod.
   - **Core & Add-on Services:** PhoneService, MultipleLines, InternetService (DSL, Fiber Optic), OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies.
   - **Financial Metrics:** MonthlyCharges, TotalCharges.

4. **Data Preprocessing & Feature Engineering:**
   - Set CustomerID as dataframe index or drop it to avoid overfitting on arbitrary keys.
   - Clean and cast numeric variables (e.g., handling missing values in TotalCharges).
   - One-hot or label encode categorical variables (Contract, PaymentMethod, InternetService, etc.).
   - Scale continuous features (Tenure, MonthlyCharges, TotalCharges) using standardization.
   - Split data into training and testing sets.

5. **Model Building:** Train a baseline LogisticRegression model on the processed training set.

6. **ROC Curve & Optimal Cutoff:** Plot the Receiver Operating Characteristic (ROC) curve, compute the Area Under the Curve (AUC), and tune the decision threshold cutoff to maximize proactive retention accuracy.

7. **Making Predictions on Test Set:** Apply the optimized model to unseen test data to generate churn probabilities and binary predictions.

## 5. Dataset Description

### A. Identity & Core Demographics

These features capture the static baseline attributes of the individual customer.

- **CustomerID:** A unique alphanumeric identifier for each subscriber. This should be set as the dataframe index or dropped entirely before training to prevent the model from memorizing random keys.
- **Gender:** Categorical variable (Male/Female). Generally exhibits low direct correlation with churn but useful for demographic slicing.
- **SeniorCitizen:** A binary indicator (1/0 or Yes/No) specifying if the customer belongs to an older demographic. Older populations often have vastly different tech-support needs and plan stickiness.
- **Partner & Dependents:** Binary relationship status variables. Customers with families, partners, or dependents typically display higher account stability and lower churn rates compared to single accounts.

### B. Customer Account Lifecycle & Contractual Terms

These features outline the legal and operational relationship between the business and the consumer. They are typically massive predictors of churn risk.

- **Tenure:** A continuous numeric feature representing the total duration (usually in months) the customer has stayed with the company.

  **Modeling Note:** Churn probability typically exhibits a steep exponential decay relative to tenure; new customers churn fast, while long-term customers rarely leave.

- **Contract:** The structural type of billing commitment (e.g., Month-to-month, One-year, Two-year). Month-to-month accounts are your highest risk zone.
- **PaperlessBilling:** Binary indicator of whether bills are sent digitally.
- **PaymentMethod:** How transactions are cleared (e.g., Electronic Check, Mailed Check, Bank Transfer, Credit Card). Accounts tied to automated payment methods (credit cards/direct debit) showcase significantly lower churn than manual payment methods like checks.

### C. Core Product & Infrastructure Subscriptions

These columns document the foundational utilities the customer utilizes.

- **PhoneService:** Binary indicator showing if a traditional landline is active on the profile.
- **MultipleLines:** Tracks if the customer has multiple connections, indicating higher reliance on the company's ecosystem.
- **InternetService:** Specifies the underlying network infrastructure technology selected by the user (e.g., DSL, Fiber Optic, or No Internet).

**Final Model:** Formulate the finalized classification pipeline and report comprehensive evaluation metrics (Accuracy, Precision, Recall, F1-Score, Confusion Matrix).

**Determining the Impact of Each Feature on Churn Rate:** Extract and interpret the trained logistic regression coefficients to pinpoint top positive risk drivers (e.g., month-to-month contracts, fiber optic service, high monthly charges) and protective factors (e.g., high tenure, two-year contracts, multiple value-added add-ons).

### D. Value-Added Add-on Services

A cluster of binary features tracking secondary features attached to the core internet plan. In telecom analytics, the more add-ons a customer activates, the more "sticky" they become, drastically lowering churn odds.

- **OnlineSecurity:** Anti-malware / security shields.
- **OnlineBackup:** Cloud storage options.
- **DeviceProtection:** Hardware insurance policies.
- **TechSupport:** Premium technical assistance access.
- **StreamingTV & StreamingMovies:** Entertainment bandwidth consumption flags.

### E. Financial Risk Metrics & Target

The numeric economic footprints and the objective variable.

- **MonthlyCharges:** The recurring financial commitment due every month. High relative monthly costs without corresponding add-on utilization are a core trigger for competitive churn.
- **TotalCharges:** The cumulative historical revenue generated by this account.
- **Churn (The Target Variable):** The primary binary indicator (1 or Yes if the customer left the company; 0 or No if the customer stayed). This is the objective label your machine learning pipeline will seek to map and predict.