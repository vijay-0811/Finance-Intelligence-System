import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression


df = pd.read_csv("transactions.csv")
print(df)

total_income = df[df['Amount'] > 0]['Amount'].sum()
print("total_income: ", total_income)

total_expenses = df[df['Amount'] < 0]['Amount'].sum()
print("total_expenses : ", total_expenses)


net_balance = total_income + total_expenses
print("net_balance: ", net_balance)


# category
def catagory(description):
    # description.lower()
    if "Swiggy" in description or "Restaurant" in description:
        return "Food"
    elif "Uber" in description:
        return "Transport"
    elif "Elecricity" in description:
        return "Bills"
    elif "Amazon" in description:
        return "Shopping"
    elif "Netflixe" in description:
        return "Entertainment"
    elif "Salary" in description or "Freelance" in description:
        return "Income"
    elif "Investment" in description:
        return "Investment"
    else:
        return "other"


df["Type"] = df["Amount"].apply(lambda x: "Income" if x > 0 else "Expense")
df["Category"] = df["Description"].apply(catagory)  # fix spelling here too

expenses_df = df[df["Type"] == "Expense"]
category_expense = expenses_df.groupby("Category")["Amount"].sum()

a = df.groupby("Category")["Amount"].sum()
print(a)


# Financial Health Report
income = total_income
print("Total_Income = ", income)
print("Total_Expenses = ", total_expenses)

savings = total_income + total_expenses
print("Total Savings = ", savings)

savings_rate = (savings / income) * 100
print("saving Rate = ", savings_rate)

# Financial Advice
if savings_rate > 30:
    print("Your saving rate is excellent. Keep it up!")
elif savings_rate > 21 and savings_rate < 29:
    print("Good")
elif savings_rate > 10 and savings_rate < 20:
    print("Average")
elif savings_rate < 10:
    print("Risky spending")

# ploting charts
plt.bar(a.index, a.values)
plt.xlabel('Category')
plt.ylabel('Amount')
plt.show()


print("\n--- Overspending Analysis ---")

# Filter only expense categories (ignore income)
# expenses_df is already defined above

total_expense = expenses_df["Amount"].sum()

category_expense = expenses_df.groupby("Category")["Amount"].sum()

for category, amount in category_expense.items():
    percentage = (amount / total_expense) * 100

    print(f"{category}: {percentage:.2f}% of total expenses")

    if percentage > 30:
        print(f"⚠️ Warning: High spending detected in {category}!")


print("\n--- Monthly Spending Trend ---")

# Convert Date column to datetime
df["Date"] = pd.to_datetime(df["Date"])

# Filter only expenses
expenses_df = df[df["Type"] == "Expense"]

# Extract month
expenses_df["Month"] = expenses_df["Date"].dt.to_period("M")

# Group by month
monthly_expense = expenses_df.groupby("Month")["Amount"].sum().abs()

print(monthly_expense)

# Plot trend
plt.figure()
monthly_expense.plot(kind="line", marker="o")
plt.title("Monthly Expense Trend")
plt.xlabel("Month")
plt.ylabel("Expense Amount")
plt.show()


print("\n--- Expenses Prediction Model ---")

monthly_expense_df = monthly_expense.reset_index()

monthly_expense_df["Month_Index"] = np.arange(len(monthly_expense_df))

x = monthly_expense_df["Month_Index"]
y = monthly_expense_df["Amount"]

model = LinearRegression()  # create an instance
# sklearn expects 2D array for features
model.fit(x.values.reshape(-1, 1), y)

next_month = np.array([[len(monthly_expense_df)]])  # already 2D
prediction = model.predict(next_month)

print("Predict Next Month Expenses = ", round(prediction[0], 2))



print("\n--- AI Financial Insights ---")

# Highest spending category
highest_spend = category_expense.abs().idxmax()
highest_amount = category_expense.abs().max()

print(f"You spend the most on: {highest_spend} ({highest_amount})")

# Savings insight
if savings_rate > 30:
    print("Excellent financial health! Keep saving.")
elif savings_rate > 20:
    print("Good savings habit, but can improve.")
elif savings_rate > 10:
    print("Average savings. Try reducing expenses.")
else:
    print("Warning: Very low savings rate!")