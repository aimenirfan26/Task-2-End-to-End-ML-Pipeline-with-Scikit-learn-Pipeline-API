# Task 2: End-to-End ML Pipeline with Scikit-learn Pipeline API

**Intern Name:** Aimen Irfan  

## Description
This project implements a complete machine learning pipeline to predict customer churn 
using the Telco Customer Churn dataset. The pipeline handles data preprocessing, model training, 
hyperparameter tuning, evaluation, and export for future use. Both Logistic Regression and 
Random Forest models are evaluated, and the best-performing pipeline is saved using `joblib`.

## Dataset
- **Source:** Kaggle - [Telco Customer Churn](https://www.kaggle.com/blastchar/telco-customer-churn)
- **Features:** 20+ customer-related features (numerical and categorical)
- **Target:** `Churn` (Yes/No)

## Methodology
1. **Data Preprocessing**
   - Numerical features scaled using `StandardScaler`
   - Categorical features encoded using `OneHotEncoder`
   - Missing values handled with `SimpleImputer`
2. **Pipeline Construction**
   - Two pipelines: Logistic Regression and Random Forest
   - Preprocessing + model combined using `scikit-learn` Pipeline
3. **Hyperparameter Tuning**
   - `GridSearchCV` with cross-validation used to find optimal parameters
4. **Evaluation**
