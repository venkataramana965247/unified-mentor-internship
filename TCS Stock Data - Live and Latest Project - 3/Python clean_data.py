import pandas as pd

# Load the merged CSV file
df = pd.read_csv("TCS_stock_history_full.csv")

# Convert Date column to proper date format
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

# Drop rows with missing Date
df = df.dropna(subset=['Date'])

# Drop duplicate dates
df = df.drop_duplicates(subset=['Date'])

# Fill missing numeric values with previous day’s value
df = df.fillna(method='ffill')

# Save cleaned dataset
df.to_csv("TCS_stock_history_clean.csv", index=False)

print("Cleaned file saved as TCS_stock_history_clean.csv")