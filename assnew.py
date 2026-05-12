# ============================================================
# Practical 2:
# Statistical Details of Iris Species
# ============================================================

import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("Iris.csv")

# Display first 5 rows
print("First 5 Rows:\n")
print(df.head())

# Get unique species
species_list = df['Species'].unique()

# Loop through each species
for species in species_list:

    print("\n===================================================")
    print("Species :", species)
    print("===================================================\n")

    # Filter data for current species
    species_data = df[df['Species'] == species]

    # Remove non-numeric columns
    numeric_data = species_data.drop(columns=['Species'])

    # Mean
    print("Mean:\n")
    print(numeric_data.mean())

    # Standard Deviation
    print("\nStandard Deviation:\n")
    print(numeric_data.std())

    # Percentiles
    print("\nPercentiles:\n")
    print(numeric_data.quantile([0.25, 0.50, 0.75]))

    # Minimum Values
    print("\nMinimum Values:\n")
    print(numeric_data.min())

    # Maximum Values
    print("\nMaximum Values:\n")
    print(numeric_data.max())