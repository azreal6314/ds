

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import MinMaxScaler


df = pd.read_csv("student_dataset.csv")

print("===================================================")
print("First 5 Rows")
print("===================================================\n")

print(df.head())


print("\n===================================================")
print("Dataset Information")
print("===================================================\n")

print(df.info())

print("\n===================================================")
print("Missing Values")
print("===================================================\n")

print(df.isnull().sum())


numeric_columns = df.select_dtypes(include=np.number).columns

for col in numeric_columns:
    
    df[col] = df[col].fillna(df[col].mean())


categorical_columns = df.select_dtypes(include='object').columns

for col in categorical_columns:
    
    df[col] = df[col].fillna(df[col].mode()[0])

print("\n===================================================")
print("Missing Values After Treatment")
print("===================================================\n")

print(df.isnull().sum())


print("\n===================================================")
print("Outlier Detection")
print("===================================================\n")

for col in numeric_columns:

    # Quartiles
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    # IQR
    IQR = Q3 - Q1

    # Limits
    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    # Outliers
    outliers = df[
        (df[col] < lower_limit) |
        (df[col] > upper_limit)
    ]

    print(f"{col}")
    print("Number of Outliers :", len(outliers))

   
    df[col] = np.where(
        df[col] > upper_limit,
        upper_limit,
        df[col]
    )

    df[col] = np.where(
        df[col] < lower_limit,
        lower_limit,
        df[col]
    )

    print("-----------------------------------")

for col in numeric_columns:

    plt.figure(figsize=(5,4))

    sns.boxplot(y=df[col])

    plt.title(f"Boxplot of {col}")

    plt.show()


# Select a numeric column
column_name = numeric_columns[0]

# Apply log transformation
df[f"{column_name}_log"] = np.log1p(df[column_name])

print("\n===================================================")
print("Data Transformation")
print("===================================================\n")

print(f"Log Transformation applied on : {column_name}")


plt.figure(figsize=(10,4))

# Original Distribution
plt.subplot(1,2,1)

sns.histplot(df[column_name], kde=True)

plt.title(f"Original {column_name}")

# Transformed Distribution
plt.subplot(1,2,2)

sns.histplot(df[f"{column_name}_log"], kde=True)

plt.title(f"Log Transformed {column_name}")

plt.show()

print("\n===================================================")
print("Final Processed Dataset")
print("===================================================\n")

print(df.head())