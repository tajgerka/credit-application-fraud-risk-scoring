# Credit Application Fraud Risk Scoring

## Project Overview

This project explores application fraud detection using the Feedzai Behavioral Biometrics dataset. The objective is to identify fraudulent credit applications using domain-driven feature engineering and machine learning models evaluated under a realistic temporal validation framework.

The project covers the complete workflow:
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Missing value handling
- Temporal train-validation-test split
- Baseline Logistic Regression
- CatBoost modeling
- Model comparison
- Feature importance analysis
- SHAP explainability

## Dataset
- Source: Feedzai Behavioral Biometrics Dataset
- Observations: 1,000,000 applications
- Target: fraud_bool
- Class imbalance: approximately 1% fraudulent applications

The dataset contains:
- Identity consistency features
- Customer demographics
- Account history
- Velocity statistics
- Device characteristics
- Credit-related information

## Problem Statement
The goal is to predict whether a credit application is fraudulent while minimizing information leakage and preserving realistic evaluation conditions.

A temporal split is used:
- Train: months 0–5
- Validation: month 6
- Test: month 7

This setup simulates a production environment where future information is unavailable during training.

## Feature Engineering
Domain-inspired features were created, including:

### Identity and behavioral features
- sim_low
- sim_medium
- sim_high
- addr_change_ratio
- short_bank_rel
- device_suspicious
- session_fast
- session_long

### Credit-related features
- credit_risk_bucket
- income_high
- emp_risk

### Behavioral velocity features
- low_velocity_flag
- velocity_ratio_24h_6h

### Interaction features
- email_low_sim_free
- no_bank_history
- device_many_emails
- high_risk_low_velocity

### Missing-value indicators
Special negative values used by the dataset were converted to missing values and corresponding indicator features were added.

## Models
### Baseline: Logistic Regression
Provides an interpretable linear baseline.
Validation ROC-AUC ≈ 0.883

### Final Model: CatBoost
CatBoost was selected due to:
- native handling of categorical variables;
- ability to capture nonlinear interactions;
- stable validation and test performance.

| Dataset | ROC-AUC |
|---|---:|
| Train | 0.916 |
| Validation | 0.893 |
| Test | 0.895 |

## Model Comparison
| Model | Validation ROC-AUC | Test ROC-AUC |
|---|---:|---:|
| Logistic Regression | 0.883 | 0.891 |
| LightGBM* | 0.837 | 0.841 |
| XGBoost* | 0.893 | 0.891 |
| CatBoost | 0.893 | 0.895 |

*LightGBM and *XGBoost were evaluated during experimentation, but their implementations are omitted for brevity.

## Explainability
Model interpretation was performed using:
- CatBoost Feature Importance
- SHAP values

The most influential variables are related to:
- credit risk
- account history
- identity consistency
- customer behavior
- missing-value patterns

SHAP explanations confirmed that the model relies on meaningful fraud-related signals rather than artifacts.

## Key Takeaways
- Domain-driven feature engineering provided valuable predictive signals.
- Temporal validation helped avoid information leakage.
- CatBoost consistently outperformed the linear baseline.
- Feature importance and SHAP explanations support model interpretability.
- Missing-value indicators themselves contain useful fraud-related information.

## Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- CatBoost

