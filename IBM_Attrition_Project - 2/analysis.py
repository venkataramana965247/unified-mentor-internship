import pandas as pd

# load dataset
df = pd.read_csv("employee_attrition.csv")

# first 5 rows
print("First 5 rows:")
print(df.head())

# number of rows and columns
print("\nShape of dataset:")
print(df.shape)

# column names
print("\nColumn names:")
print(df.columns)

# dataset information
print("\nDataset info:")
print(df.info())

# check missing values
print("\nMissing values in each column:")
print(df.isnull().sum())

# check duplicate rows
print("\nDuplicate rows:")
print(df.duplicated().sum())

# attrition count
print("\nAttrition Count:")
print(df["Attrition"].value_counts())

# attrition percentage
print("\nAttrition Percentage:")
print(df["Attrition"].value_counts(normalize=True) * 100)

# Attrition vs OverTime
print("\nAttrition vs OverTime:")
print(pd.crosstab(df["OverTime"], df["Attrition"]))

# Attrition by Department
print("\nAttrition by Department:")
print(pd.crosstab(df["Department"], df["Attrition"]))


import matplotlib.pyplot as plt

# attrition count chart
df["Attrition"].value_counts().plot(kind="bar")

plt.title("Employee Attrition Count")
plt.xlabel("Attrition")
plt.ylabel("Number of Employees")

plt.show()

# OverTime vs Attrition chart
pd.crosstab(df["OverTime"], df["Attrition"]).plot(kind="bar")

plt.title("OverTime vs Attrition")
plt.xlabel("OverTime")
plt.ylabel("Number of Employees")

plt.show()

# Department distribution
df["Department"].value_counts().plot(kind="bar")

plt.title("Employees by Department")
plt.xlabel("Department")
plt.ylabel("Number of Employees")

plt.show()