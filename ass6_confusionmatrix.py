
# Naive Bayes Classification on Iris Dataset

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score


df = pd.read_csv("Iris.csv")

print("===================================================")
print("First 5 Rows")
print("===================================================\n")

print(df.head())


# Drop Id column if present
if 'Id' in df.columns:
    df = df.drop('Id', axis=1)

# Input Features
X = df.drop('Species', axis=1)

# Target Variable
y = df['Species']


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

model = GaussianNB()

model.fit(X_train, y_train)


y_pred = model.predict(X_test)


cm = confusion_matrix(y_test, y_pred)

print("\n===================================================")
print("Confusion Matrix")
print("===================================================\n")

print(cm)



accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy :", accuracy)

error_rate = 1 - accuracy

print("Error Rate :", error_rate)


precision = precision_score(
    y_test,
    y_pred,
    average='macro'
)

print("Precision :", precision)



recall = recall_score(
    y_test,
    y_pred,
    average='macro'
)

print("Recall :", recall)



print("\n===================================================")
print("TP, FP, TN, FN for each class")
print("===================================================\n")

classes = np.unique(y)

for i in range(len(classes)):

    TP = cm[i, i]

    FP = cm[:, i].sum() - TP

    FN = cm[i, :].sum() - TP

    TN = cm.sum() - (TP + FP + FN)

    print("Class :", classes[i])

    print("TP =", TP)
    print("FP =", FP)
    print("FN =", FN)
    print("TN =", TN)

    print("-----------------------------------")