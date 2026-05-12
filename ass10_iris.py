

import pandas as pd
import matplotlib.pyplot as plt

# Load Dataset
df = pd.read_csv("Iris.csv")



print("===================================================")
print("Features and their Data Types")
print("===================================================\n")

print(df.dtypes)

print("\n===================================================")
print("Feature Type Inference")
print("===================================================\n")

for column in df.columns:
    
    if df[column].dtype == 'object':
        print(column, "-> Nominal / Categorical")
    else:
        print(column, "-> Numeric")

=

numeric_columns = df.select_dtypes(include=['int64', 'float64']).columns

for column in numeric_columns:
    
    plt.figure(figsize=(6,4))
    plt.hist(df[column], bins=15)
    
    plt.title(f"Histogram of {column}")
    plt.xlabel(column)
    plt.ylabel("Frequency")
    
    plt.grid(True)
    plt.show()



for column in numeric_columns:
    
    plt.figure(figsize=(5,4))
    plt.boxplot(df[column])
    
    plt.title(f"Box Plot of {column}")
    plt.ylabel(column)
    
    plt.grid(True)
    plt.show()



print("\n===================================================")
print("Outlier Detection using IQR Method")
print("===================================================\n")

for column in numeric_columns:
    
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    
    IQR = Q3 - Q1
    
    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR
    
    outliers = df[
        (df[column] < lower_limit) |
        (df[column] > upper_limit)
    ]
    
    print(f"{column}")
    print("Lower Limit :", lower_limit)
    print("Upper Limit :", upper_limit)
    print("Number of Outliers :", len(outliers))
    print("-----------------------------------")



print("\n===================================================")
print("Inference")
print("===================================================\n")

print("1. Sepal and Petal measurements are numeric features.")
print("2. Species is a categorical (nominal) feature.")
print("3. Histograms show that most features are approximately normally distributed.")
print("4. Box plots help visualize spread and possible outliers.")
print("5. PetalWidthCm and SepalWidthCm may contain some outliers.")