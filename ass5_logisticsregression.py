# ============================================================
# Logistic Regression on Social_Network_Ads Dataset
# ============================================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score

# ============================================================
# Load Dataset
# ============================================================

df = pd.read_csv("Social_Network_Ads.csv")

print("===================================================")
print("First 5 Rows")
print("===================================================\n")

print(df.head())

# ============================================================
# Dataset Columns
# ============================================================

print("\n===================================================")
print("Columns in Dataset")
print("===================================================\n")

print(df.columns)

# ============================================================
# Features and Target Variable
# ============================================================

# Usually dataset contains:
# User ID, Gender, Age, EstimatedSalary, Purchased

# Selecting useful numerical features
X = df[['Age', 'EstimatedSalary']]

# Target variable
y = df['Purchased']

# ============================================================
# Split Dataset
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

# ============================================================
# Feature Scaling
# ============================================================

sc = StandardScaler()

X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# ============================================================
# Logistic Regression Model
# ============================================================

model = LogisticRegression()

model.fit(X_train, y_train)

# ============================================================
# Prediction
# ============================================================

y_pred = model.predict(X_test)

# ============================================================
# Confusion Matrix
# ============================================================

cm = confusion_matrix(y_test, y_pred)

print("\n===================================================")
print("Confusion Matrix")
print("===================================================\n")

print(cm)

# ============================================================
# Extract TN, FP, FN, TP
# ============================================================

TN, FP, FN, TP = cm.ravel()

print("\n===================================================")
print("TP, FP, TN, FN")
print("===================================================\n")

print("True Positive  (TP) :", TP)
print("False Positive (FP) :", FP)
print("True Negative  (TN) :", TN)
print("False Negative (FN) :", FN)

# ============================================================
# Accuracy
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy :", accuracy)

# ============================================================
# Error Rate
# ============================================================

error_rate = 1 - accuracy

print("Error Rate :", error_rate)

# ============================================================
# Precision
# ============================================================

precision = precision_score(y_test, y_pred)

print("Precision :", precision)

# ============================================================
# Recall
# ============================================================

recall = recall_score(y_test, y_pred)

print("Recall :", recall)

# ============================================================
# Inference
# ============================================================

print("\n===================================================")
print("Inference")
print("===================================================\n")

print("1. Logistic Regression is used for binary classification.")
print("2. Feature scaling improves model performance.")
print("3. Confusion matrix helps evaluate classification results.")
print("4. Higher accuracy indicates better prediction performance.")