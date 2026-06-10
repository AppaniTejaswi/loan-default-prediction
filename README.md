# Loan Default Prediction

This project uses Machine Learning to predict whether a borrower is likely to default on a loan. The analysis includes data cleaning, exploratory data analysis (EDA), feature engineering, model training, evaluation, and feature importance analysis.

## Objective
To identify key factors influencing loan defaults and build a predictive model that helps financial institutions assess credit risk.

## Tools & Technologies
- Python
- Pandas
- Matplotlib
- Scikit-Learn
- Random Forest Classifier

## Key Insights
- Younger borrowers showed higher default rates.
- Lower income was associated with increased default risk.
- Higher interest rates increased the likelihood of default.
- Loan amount and credit score significantly influenced loan repayment behavior.

## Model Performance
- Accuracy: 89%
- Algorithm: Random Forest Classifier

## Dataset
- 255,347 loan records
- 18 features including Age, Income, Credit Score, Loan Amount, Interest Rate, Employment Type, Education, and Loan Purpose.

  ## Model File

The trained Random Forest model file is not included due to GitHub file size limitations. The model can be recreated by running:

```python
python loan_default_prediction.py
