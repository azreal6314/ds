

import pandas as pd

# Load dataset
df = pd.read_csv("weatherAUS.csv")

# Display first 5 rows
print("===================================================")
print("First 5 Rows of Dataset")
print("===================================================\n")

print(df.head())



print("\n===================================================")
print("Column Names")
print("===================================================\n")

print(df.columns)



# Using MinTemp and MaxTemp columns
avg_min_temp = df['MinTemp'].mean()
avg_max_temp = df['MaxTemp'].mean()

print("\n===================================================")
print("Average Temperature")
print("===================================================\n")

print("Average Minimum Temperature :", avg_min_temp)
print("Average Maximum Temperature :", avg_max_temp)


# If Dew Point column exists
if 'DewPoint' in df.columns:
    
    avg_dew = df['DewPoint'].mean()
    
    print("\n===================================================")
    print("Average Dew Point")
    print("===================================================\n")
    
    print("Average Dew Point :", avg_dew)

else:
    print("\nDew Point column not found in dataset.")



# Using WindSpeed9am and WindSpeed3pm
avg_wind_9am = df['WindSpeed9am'].mean()
avg_wind_3pm = df['WindSpeed3pm'].mean()

print("\n===================================================")
print("Average Wind Speed")
print("===================================================\n")

print("Average Wind Speed at 9AM :", avg_wind_9am)
print("Average Wind Speed at 3PM :", avg_wind_3pm)



print("\n===================================================")
print("Inference")
print("===================================================\n")

print("1. Average minimum and maximum temperatures are calculated.")
print("2. Average wind speed is calculated using morning and afternoon values.")
print("3. Dew Point average is calculated only if the column exists.")