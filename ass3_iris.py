# ============================================================
# Iris Dataset Statistical Analysis
# ============================================================

import pandas as pd
import numpy as np

# ============================================================
# Load Dataset
# ============================================================

df = pd.read_csv("Iris.csv")

print("===================================================")
print("First 5 Rows")
print("===================================================\n")

print(df.head())

# ============================================================
# Unique Species
# ============================================================

species_list = df['Species'].unique()

# ============================================================
# Statistical Details for Each Species
# ============================================================

for species in species_list:

    print("\n===================================================")
    print("Species :", species)
    print("===================================================\n")

    # Filter species data
    species_data = df[df['Species'] == species]

    # Remove categorical column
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