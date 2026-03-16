import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("TCS_stock_history_clean.csv")

print(df.head())
print(df.info())
print(df.describe())

plt.figure(figsize=(12,6))
plt.plot(df['Date'], df['Close'])
plt.title("TCS Closing Price Over Time")
plt.xlabel("Date")
plt.ylabel("Close Price")
plt.show()

plt.figure(figsize=(12,6))
plt.plot(df['Date'], df['Volume'])
plt.title("TCS Trading Volume Over Time")
plt.xlabel("Date")
plt.ylabel("Volume")
plt.show()