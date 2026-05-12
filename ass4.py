import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error


# Function to detect and remove outliers
def DetectOutlier(df, var):

    Q1 = df[var].quantile(0.25)
    Q3 = df[var].quantile(0.75)

    IQR = Q3 - Q1

    high = Q3 + 1.5 * IQR
    low = Q1 - 1.5 * IQR

    print("Highest allowed value in", var, ":", high)
    print("Lowest allowed value in", var, ":", low)

    count = df[(df[var] > high) | (df[var] < low)][var].count()

    print("Total outliers in", var, ":", count)

    df = df[(df[var] >= low) & (df[var] <= high)]

    print("Outliers removed in", var)

    return df


# Function to draw boxplot
def DrawBoxPlot(df, msg):

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    fig.suptitle(msg)

    sns.boxplot(data=df, x='rm', ax=axes[0])
    sns.boxplot(data=df, x='lstat', ax=axes[1])

    plt.tight_layout()
    plt.show()


# Load dataset
df = pd.read_csv("BostonHousing.csv")

print("Boston Housing Dataset Loaded Successfully")

choice = 1

while(choice != 9):

    print("\n----------- MENU -----------")
    print("1. Display dataset information")
    print("2. Find missing values")
    print("3. Detect and remove outliers")
    print("4. Encoding using label encoder")
    print("5. Find correlation matrix")
    print("6. Train and test Linear Regression model")
    print("7. Predict housing price")
    print("8. Reload dataset")
    print("9. Exit")

    choice = int(input("Enter your choice: "))

    # Display dataset
    if(choice == 1):

        print(df.head())
        print("\nColumns:")
        print(df.columns)

    # Missing values
    elif(choice == 2):

        print(df.isnull().sum())

    # Remove outliers
    elif(choice == 3):

        DrawBoxPlot(df, "Before Removing Outliers")

        column_names = ['rm', 'lstat']

        for var in column_names:
            df = DetectOutlier(df, var)

        DrawBoxPlot(df, "After Removing Outliers")

    # Encoding
    elif(choice == 4):

        df['medv'] = df['medv'].astype('category')

        print(df.dtypes)

        df['medv'] = df['medv'].cat.codes

        print(df.head())

    # Correlation matrix
    elif(choice == 5):

        plt.figure(figsize=(12, 8))

        sns.heatmap(df.corr(), annot=True)

        plt.show()

    # Train model
    elif(choice == 6):

        # Remove missing values
        df = df.dropna()

        X = df[['rm', 'lstat']]
        y = df['medv']

        # Split dataset
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=0
        )

        # Create model
        model = LinearRegression()

        # Train model
        model.fit(X_train, y_train)

        # Prediction
        y_pred = model.predict(X_test)

        print("\nPredicted Values:")
        print(y_pred)

        print("\nActual Values:")
        print(y_test.values)

        # Accuracy
        print("\nMAE:", mean_absolute_error(y_test, y_pred))

        print("Model Score:", model.score(X_test, y_test))

    # Predict housing price
    elif(choice == 7):

        df = df.dropna()

        X = df[['rm', 'lstat']]
        y = df['medv']

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=0
        )

        model = LinearRegression()

        model.fit(X_train, y_train)

        print("\nEnter values for prediction")

        rm = float(input("Enter average number of rooms (rm): "))
        lstat = float(input("Enter lstat value: "))

        features = np.array([[rm, lstat]])

        prediction = model.predict(features)

        print("\nPredicted Housing Price:", prediction[0])

    # Reload dataset
    elif(choice == 8):

        df = pd.read_csv("BostonHousing.csv")

        print("Dataset Reloaded Successfully")

    # Exit
    elif(choice == 9):

        print("Program Ended")

    else:

        print("Invalid Choice")