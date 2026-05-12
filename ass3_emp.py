import pandas as pd
import numpy as np

df = pd.read_csv("Employee.csv")

print("===================================================")
print("First 5 Rows")
print("===================================================\n")

print(df.head())

print("\n===================================================")
print("Column Names")
print("===================================================\n")

print(df.columns)

categorical_columns = df.select_dtypes(include='object').columns

numeric_columns = df.select_dtypes(include=np.number).columns
print("\nCategorical Columns :")
print(categorical_columns)

print("\nNumeric Columns :")
print(numeric_columns)


# First categorical column
cat_col = categorical_columns[0]

# First numeric column
num_col = numeric_columns[0]

print("\nUsing Categorical Column :", cat_col)
print("Using Numeric Column :", num_col)

grouped = df.groupby(cat_col)[num_col]
summary = grouped.agg([
    'mean',
    'median',
    'min',
    'max',
    'std'
])

print("\n===================================================")
print("Summary Statistics")
print("===================================================\n")

print(summary)

value_list = grouped.apply(list)

print("\n===================================================")
print("Numeric Values grouped by Category")
print("===================================================\n")

print(value_list)