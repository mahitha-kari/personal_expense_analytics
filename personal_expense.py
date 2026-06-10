import pandas as pd
import matplotlib.pyplot as plt

# Load Dataset
df = pd.read_csv(r"C:\Users\JC\OneDrive\Desktop\Summer internship\Project-3\personal_expense.csv")

# --------------------
# DATA CLEANING
# --------------------

df = df.dropna()
df = df.drop_duplicates()

print("Dataset Preview:")
print(df.head())

# --------------------
# ANALYSIS
# --------------------

print("\n----- ANALYSIS -----")

print("Total Expenses:", df['Amount'].sum())

print("Average Expense:", df['Amount'].mean())

print("Highest Expense:", df['Amount'].max())

print("Lowest Expense:", df['Amount'].min())

print("\nMost Spending Category:")
print(df.groupby('Category')['Amount'].sum().idxmax())

print("\nMost Used Payment Method:")
print(df['Payment'].mode()[0])

# --------------------
# VISUALIZATION
# --------------------

# Monthly Expenses Trend
monthly_expense = df.groupby('Month')['Amount'].sum()

monthly_expense.plot(kind='line', marker='o')

plt.title("Monthly Expense Trend")
plt.xlabel("Month")
plt.ylabel("Amount")

plt.show()

# Category Wise Expenses
category_expense = df.groupby('Category')['Amount'].sum()

category_expense.plot(kind='bar')

plt.title("Category Wise Expenses")
plt.xlabel("Category")
plt.ylabel("Amount")

plt.show()

# Payment Method Distribution
payment_count = df['Payment'].value_counts()

payment_count.plot(kind='pie', autopct='%1.1f%%')

plt.title("Payment Method Distribution")
plt.ylabel("")

plt.show()

# Expense Distribution
df['Amount'].plot(kind='hist', bins=10)

plt.title("Expense Distribution")
plt.xlabel("Amount")

plt.show()

# --------------------
# SIMPLE PREDICTION
# --------------------

prediction = monthly_expense.mean()

print("\n----- PREDICTION -----")

print("Predicted Next Month Expense:", prediction)

# --------------------
# DASHBOARD
# --------------------

print("\n----- DASHBOARD -----")

print("Total Expenses:", df['Amount'].sum())

print("Average Expense:", round(df['Amount'].mean(), 2))

print("Highest Expense:", df['Amount'].max())

print("Top Category:", df.groupby('Category')['Amount'].sum().idxmax())

print("Predicted Next Month Expense:", round(prediction, 2))