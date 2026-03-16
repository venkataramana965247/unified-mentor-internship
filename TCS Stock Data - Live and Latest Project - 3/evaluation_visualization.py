import pandas as pd
import matplotlib.pyplot as plt

results = pd.read_csv("TCS_predictions.csv")

from sklearn.metrics import mean_squared_error, r2_score

mse = mean_squared_error(results['Actual'], results['Predicted'])
r2 = r2_score(results['Actual'], results['Predicted'])

print("Mean Squared Error:", mse)
print("R² Score:", r2)


plt.figure(figsize=(12,6))
plt.plot(results['Actual'].values, label="Actual")
plt.plot(results['Predicted'].values, label="Predicted")
plt.title("Actual vs Predicted Closing Prices")
plt.xlabel("Index")
plt.ylabel("Close Price")
plt.legend()
plt.show()

