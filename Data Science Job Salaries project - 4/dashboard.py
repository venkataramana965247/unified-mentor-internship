import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Load cleaned dataset
data = pd.read_csv("cleaned_job_salaries.csv")

st.title("Data Science Job Salaries Dashboard")

# --- User inputs ---
experience = st.selectbox("Experience Level", data['experience_level'].unique())
employment = st.selectbox("Employment Type", data['employment_type'].unique())
company_size = st.selectbox("Company Size", data['company_size'].unique())
remote_ratio = st.slider("Remote Ratio", 0, 100, 50)

# --- Prepare data for model ---
features = ['experience_level', 'employment_type', 'company_size', 'remote_ratio']
X = pd.get_dummies(data[features], drop_first=True)
y = data['salary_in_usd']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

# --- Build input row ---
input_data = pd.DataFrame([[experience, employment, company_size, remote_ratio]],
                          columns=features)
input_data = pd.get_dummies(input_data, drop_first=True)

# Align with training columns
input_data = input_data.reindex(columns=X.columns, fill_value=0)

# --- Predict ---
prediction = model.predict(input_data)[0]
st.write(f"Predicted Salary (USD): {prediction:,.2f}")

import seaborn as sns
import matplotlib.pyplot as plt

st.subheader("Salary Distribution")
fig, ax = plt.subplots()
sns.histplot(data['salary_in_usd'], bins=30, kde=True, ax=ax)
st.pyplot(fig)

st.subheader("Average Salary by Company Size")
avg_salary = data.groupby('company_size')['salary_in_usd'].mean()
st.bar_chart(avg_salary)

st.subheader("Average Salary by Company Size")
avg_salary = data.groupby('company_size')['salary_in_usd'].mean()
st.bar_chart(avg_salary)

st.subheader("Average Salary by Experience Level")
avg_exp = data.groupby('experience_level')['salary_in_usd'].mean()
st.bar_chart(avg_exp)

import seaborn as sns
import matplotlib.pyplot as plt

st.subheader("Salary Spread by Company Size")
fig, ax = plt.subplots()
sns.boxplot(x='company_size', y='salary_in_usd', data=data, ax=ax)
st.pyplot(fig)

