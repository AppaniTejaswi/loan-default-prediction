import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# =========================
# LOAD DATASET
# =========================

df = pd.read_csv("Loan_default.csv")

print("Dataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

# =========================
# EDA
# =========================

print("\nDefault Counts:")
print(df['Default'].value_counts())

print("\nDefault Percentage:")
print(df['Default'].value_counts(normalize=True) * 100)

print("\nSummary Statistics:")
print(df.describe())

print("\nAverage Credit Score by Default:")
print(df.groupby('Default')['CreditScore'].mean())

print("\nAverage Income by Default:")
print(df.groupby('Default')['Income'].mean())

print("\nAverage Loan Amount by Default:")
print(df.groupby('Default')['LoanAmount'].mean())

print("\nAverage Interest Rate by Default:")
print(df.groupby('Default')['InterestRate'].mean())

print("\nAverage Age by Default:")
print(df.groupby('Default')['Age'].mean())

# =========================
# ENCODE CATEGORICAL COLUMNS
# =========================

le = LabelEncoder()

text_cols = [
    'Education',
    'EmploymentType',
    'MaritalStatus',
    'HasMortgage',
    'HasDependents',
    'LoanPurpose',
    'HasCoSigner'
]

for col in text_cols:
    df[col] = le.fit_transform(df[col])

# =========================
# FEATURES AND TARGET
# =========================

X = df.drop(['LoanID', 'Default'], axis=1)
y = df['Default']

# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Shape:")
print(X_train.shape)

print("\nTesting Shape:")
print(X_test.shape)

# =========================
# RANDOM FOREST MODEL
# =========================

model = RandomForestClassifier(
    random_state=42
)

model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

# =========================
# PREDICTIONS
# =========================

y_pred = model.predict(X_test)

# =========================
# ACCURACY
# =========================

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:")
print(accuracy)

# =========================
# CONFUSION MATRIX
# =========================

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

plt.imshow(cm)
plt.title("Confusion Matrix")
plt.colorbar()
plt.show()

# =========================
# CLASSIFICATION REPORT
# =========================

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# =========================
# FEATURE IMPORTANCE
# =========================

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nFeature Importance:")
print(importance)

importance.plot(kind='bar')
plt.title("Feature Importance")
plt.ylabel("Importance Score")
plt.show()

# =========================
# SAVE MODEL
# =========================

joblib.dump(
    model,
    'loan_default_model.pkl'
)

print("\nModel Saved Successfully!")