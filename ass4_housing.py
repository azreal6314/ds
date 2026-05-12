# ============================================================
# Linear Regression using Boston Housing Dataset
# Corrected Version (Handles NaN Values)
# ============================================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# ============================================================
# Load Dataset
# ============================================================

df = pd.read_csv("BostonHousing.csv")

print("===================================================")
print("First 5 Rows")
print("===================================================\n")

print(df.head())

# ============================================================
# Check Missing Values
# ============================================================

print("\n===================================================")
print("Missing Values")
print("===================================================\n")

print(df.isnull().sum())

# ============================================================
# Remove Missing Values
# ============================================================

df = df.dropna()

print("\nDataset Shape After Removing Missing Values:")
print(df.shape)

# ============================================================
# Features and Target Variable
# ============================================================

# Target column
y = df['medv']

# Feature columns
X = df.drop('medv', axis=1)

# ============================================================
# Split Dataset
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ============================================================
# Create Linear Regression Model
# ============================================================

model = LinearRegression()

# Train Model
model.fit(X_train, y_train)

# ============================================================
# Prediction
# ============================================================

y_pred = model.predict(X_test)

# ============================================================
# Model Evaluation
# ============================================================

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\n===================================================")
print("Model Evaluation")
print("===================================================\n")

print("Mean Absolute Error (MAE) :", mae)

print("Mean Squared Error (MSE) :", mse)

print("Root Mean Squared Error (RMSE) :", rmse)

print("R2 Score :", r2)

# ============================================================
# Actual vs Predicted Values
# ============================================================

results = pd.DataFrame({
    'Actual Price': y_test,
    'Predicted Price': y_pred
})

print("\n===================================================")
print("Actual vs Predicted Prices")
print("===================================================\n")

print(results.head(10))

# ============================================================
# Inference
# ============================================================

print("\n===================================================")
print("Inference")
print("===================================================\n")

print("1. Missing values were removed using dropna().")
print("2. Linear Regression predicts house prices.")
print("3. Lower RMSE indicates better performance.")
print("4. Higher R2 score means the model fits the data well.")