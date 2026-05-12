import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sn

# Read dataset
df = pd.read_csv(r"C:\Users\adhis\Downloads\final_dsbda_assigment_solutions\dsbdal_PR\weatherAUS.csv")

# Display dataset info
print(df.head())
print(df.shape)
print(df.info())

# Check null values
print(df.isnull().sum())

# Remove null values
df = df.dropna()

print("After removing null values:")
print(df.isnull().sum())

# Encode all categorical columns
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = le.fit_transform(df[col])

print(df.head())

# Heatmap
sn.set(rc={'figure.figsize': (14, 12)})

hm = sn.heatmap(
    data=df.corr(),
    annot=True,
    annot_kws={'size': 6}
)

plt.show()

# Features and target
X = df.drop('RainTomorrow', axis=1)
Y = df['RainTomorrow']

print(X.head())

# Train test split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=10
)

# Feature Scaling
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# SVM Linear Kernel
from sklearn import svm
from sklearn import metrics

clf = svm.SVC(kernel='linear')

clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

print("Linear Kernel Accuracy:",
      metrics.accuracy_score(y_test, y_pred))

# SVM Polynomial Kernel
model = svm.SVC(kernel='poly')

model.fit(X_train, y_train)

y_pred2 = model.predict(X_test)

print("Polynomial Kernel Accuracy:",
      metrics.accuracy_score(y_test, y_pred2))