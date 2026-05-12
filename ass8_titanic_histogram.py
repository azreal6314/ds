# ============================================================
# Titanic Dataset Analysis using Seaborn
# ============================================================

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load Titanic dataset
df = pd.read_csv("titanic_data.csv")

# Display first 5 rows
print("===================================================")
print("First 5 Rows of Dataset")
print("===================================================\n")

print(df.head())

# ============================================================
# Dataset Information
# ============================================================

print("\n===================================================")
print("Dataset Information")
print("===================================================\n")

print(df.info())

# ============================================================
# 1. Count Plot of Survival
# ============================================================

plt.figure(figsize=(6,4))

sns.countplot(x='Survived', data=df)

plt.title("Count of Survived vs Not Survived")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Count")

plt.show()

# ============================================================
# 2. Survival based on Gender
# ============================================================

plt.figure(figsize=(6,4))

sns.countplot(x='Sex', hue='Survived', data=df)

plt.title("Survival Count based on Gender")
plt.xlabel("Gender")
plt.ylabel("Count")

plt.show()

# ============================================================
# 3. Passenger Class Distribution
# ============================================================

plt.figure(figsize=(6,4))

sns.countplot(x='Pclass', hue='Survived', data=df)

plt.title("Passenger Class vs Survival")
plt.xlabel("Passenger Class")
plt.ylabel("Count")

plt.show()

# ============================================================
# 4. Age Distribution
# ============================================================

plt.figure(figsize=(8,5))

sns.histplot(df['Age'].dropna(), bins=30, kde=True)

plt.title("Age Distribution of Passengers")
plt.xlabel("Age")
plt.ylabel("Frequency")

plt.show()

# ============================================================
# 5. Fare Distribution Histogram
# ============================================================

plt.figure(figsize=(8,5))

sns.histplot(df['Fare'], bins=30, kde=True)

plt.title("Fare Distribution")
plt.xlabel("Fare")
plt.ylabel("Frequency")

plt.show()

# ============================================================
# Inference
# ============================================================

print("\n===================================================")
print("Observations / Inference")
print("===================================================\n")

print("1. Female passengers had a higher survival rate.")
print("2. First-class passengers survived more frequently.")
print("3. Most passengers were between age 20 and 40.")
print("4. Fare distribution is positively skewed.")
print("5. Many passengers purchased lower-priced tickets.")
print("6. A few passengers paid extremely high fares (outliers).")