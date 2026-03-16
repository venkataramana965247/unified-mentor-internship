"""
Project: Coca-Cola Stock Price Prediction
Internship: Unified Mentor
Author: KADUMULA VENKATA RAMANA from Date Science Domain
Objective: Predict next day's closing stock price using Machine Learning
"""


import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 1. Download Coca-Cola stock data
data = yf.download("KO", start="2015-01-01", end="2023-12-31")

# 2. Create Moving Averages
data['MA10'] = data['Close'].rolling(10).mean()
data['MA20'] = data['Close'].rolling(20).mean()
data['MA50'] = data['Close'].rolling(50).mean()

data['Daily_Return'] = data['Close'].pct_change()
data['Volatility'] = data['Close'].rolling(10).std()



# 3. Create Target (Next Day Close)
data['Target'] = data['Close'].shift(-1)

data.dropna(inplace=True)

# 4. Select Features
features = [
    'Open','High','Low','Volume',
    'MA10','MA20','MA50',
    'Daily_Return','Volatility'
]

X = data[features]
y = data['Target']

# 5. Split Data (80% train, 20% test)
split = int(len(data)*0.8)

X_train = X[:split]
X_test = X[split:]
y_train = y[:split]
y_test = y[split:]

# 6. Train Model

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)


# 7. Predict
y_pred = model.predict(X_test)

# 8. Check Error
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print("Model Evaluation Results:")
print("MAE :", round(mae, 2))
print("MSE :", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))


# 9. Plot Graph
plt.figure(figsize=(12,6))
plt.plot(y_test.index, y_test, label="Actual Price")
plt.plot(y_test.index, y_pred, label="Predicted Price")

plt.title("Actual vs Predicted Stock Price")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.grid(True)

plt.show()

# Predict next day's closing price
latest_data = X.tail(1)
next_day_prediction = model.predict(latest_data)

print("Predicted Next Day Closing Price:", round(next_day_prediction[0], 2))


print("\nProject Completed Successfully!")
print("This model predicts next day stock price using historical data.")
