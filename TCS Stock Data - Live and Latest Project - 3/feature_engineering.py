import pandas as pd
df = pd.read_csv("TCS_stock_history_clean.csv")

df['MA_10'] = df['Close'].rolling(window=10).mean()
df['MA_50'] = df['Close'].rolling(window=50).mean()

df['Daily_Return'] = df['Close'].pct_change()

df['Volatility_10'] = df['Daily_Return'].rolling(window=10).std()


df.to_csv("TCS_stock_features.csv", index=False)
print("Feature engineered dataset saved as TCS_stock_features.csv")


df.to_csv("TCS_stock_features.csv", index=False)
print("Feature engineered dataset saved as TCS_stock_features.csv")

