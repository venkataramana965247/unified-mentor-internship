import pandas as pd

# Step 2: Load dataset
file_path = "Data Science Job Salaries.csv"
data = pd.read_csv(file_path)


data.to_csv("cleaned_job_salaries.csv", index=False)


# Step 3: Data Cleaning
# Drop unnecessary columns
data.drop(['salary', 'salary_currency'], axis=1, inplace=True)

# Remove duplicates
print(data.duplicated().sum())
data.drop_duplicates(inplace=True)

# Handle missing values
print(data.isnull().sum())
data['salary_in_usd'].fillna(data['salary_in_usd'].median(), inplace=True)
data['company_size'].fillna('Unknown', inplace=True)

# Standardize categorical values
data['job_title'] = data['job_title'].str.lower()
data['company_size'] = data['company_size'].map({'S':'Small','M':'Medium','L':'Large'})

# Check cleaned data
print(data.head())

data['experience_level'] = data['experience_level'].map({'EN':0, 'MI':1, 'SE':2, 'EX':3})
data['employment_type'] = data['employment_type'].map({'PT':0, 'FT':1, 'CT':2, 'FL':3})

data['salary_ratio'] = data['salary_in_usd'] / data['salary_in_usd']

grouped_salary = data.groupby('company_size')['salary_in_usd'].mean()
print(grouped_salary)

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(10,6))
sns.histplot(data['salary_in_usd'], bins=30, kde=True, color='blue')
plt.title('Salary Distribution (USD)')
plt.xlabel('Salary in USD')
plt.ylabel('Frequency')
plt.show()

plt.figure(figsize=(12,6))
sns.boxplot(x='experience_level', y='salary_in_usd', data=data)
plt.title('Salary by Experience Level')
plt.xlabel('Experience Level')
plt.ylabel('Salary in USD')
plt.show()

plt.figure(figsize=(12,6))
sns.barplot(x='remote_ratio', y='salary_in_usd', data=data)
plt.title('Salary by Remote Ratio')
plt.xlabel('Remote Ratio')
plt.ylabel('Salary in USD')
plt.show()


from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import pandas as pd

# --- Select features and target ---
features = ['experience_level', 'employment_type', 'remote_ratio', 
            'company_size', 'job_title', 'company_location', 'employee_residence']
target = 'salary_in_usd'

# Convert categorical columns into numeric (dummy variables)
data = pd.get_dummies(data, columns=features, drop_first=True)

# Define X and y
X = data.drop(columns=['salary_in_usd', 'work_year'])
y = data['salary_in_usd']

# --- Split data ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Train model ---
model = LinearRegression()
model.fit(X_train, y_train)

# --- Predict and evaluate ---
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"Mean Squared Error: {mse}")
print(f"Mean Absolute Error: {mae}")



from sklearn.ensemble import RandomForestRegressor

rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_mse = mean_squared_error(y_test, rf_pred)
rf_mae = mean_absolute_error(y_test, rf_pred)

print(f"Random Forest MSE: {rf_mse}")
print(f"Random Forest MAE: {rf_mae}")