
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("titanic_data.csv")

print(df.columns)

plt.figure(figsize=(10,6))

sns.boxplot(
    x='Sex',
    y='Age',
    hue='Survived',
    data=df
)

plt.title("Age Distribution by Gender and Survival Status")
plt.xlabel("Gender")
plt.ylabel("Age")

plt.grid(True)

plt.show()

print("\n===================================================")
print("Summary Statistics")
print("===================================================\n")

summary = df.groupby(['Sex', 'Survived'])['Age'].describe()

print(summary)

print("\n===================================================")
print("Observations / Inference")
print("===================================================\n")

print("1. Female passengers had a higher survival rate.")
print("2. Male passengers had more deaths compared to females.")
print("3. Children and younger passengers were more likely to survive.")
print("4. Boxplot shows some age outliers in both genders.")
print("5. Age distribution among males is wider than females.")