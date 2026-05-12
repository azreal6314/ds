
import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MinMaxScaler


df = pd.read_csv("Placement_data_full_class.csv")

print("===================================================")
print("First 5 Rows of Dataset")
print("===================================================\n")

print(df.head())


print("\n===================================================")
print("Dataset Information")
print("===================================================\n")

print(df.info())

print("\n===================================================")
print("Missing Values")

print("\n===================================================")
print("Statistical Summary")
print("===================================================\n")

print(df.describe())


print("\n===================================================")
print("Dimensions of Dataset")
print("===================================================\n")

print("Rows and Columns :", df.shape)



print("\n===================================================")
print("Variable Data Types")
print("===================================================\n")

print(df.dtypes)


numeric_columns = df.select_dtypes(include=np.number).columns

categorical_columns = df.select_dtypes(include='object').columns

print("\nNumeric Columns :")
print(numeric_columns)

print("\nCategorical Columns :")
print(categorical_columns)



for col in numeric_columns:
    df[col] = df[col].fillna(df[col].mean())


for col in categorical_columns:
    df[col] = df[col].fillna(df[col].mode()[0])


scaler = MinMaxScaler()

df[numeric_columns] = scaler.fit_transform(
    df[numeric_columns]
)

print("\n===================================================")
print("Normalized Numerical Data")
print("===================================================\n")

print(df[numeric_columns].head())


encoder = LabelEncoder()

for col in categorical_columns:
    
    df[col] = encoder.fit_transform(
        df[col].astype(str)
    )

print("\n===================================================")
print("Categorical Variables Converted to Numerical")
print("===================================================\n")

print(df.head())



print("\n===================================================")
print("Final Dataset")
print("===================================================\n")

print(df.head())