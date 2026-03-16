import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

df = pd.read_csv("TCS_stock_features.csv")

X = df[['MA_10', 'MA_50', 'Daily_Return', 'Volatility_10']].fillna(0)
y = df['Close']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)


model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

results = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
results.to_csv("TCS_predictions.csv", index=False)
print("Predictions saved as TCS_predictions.csv")

