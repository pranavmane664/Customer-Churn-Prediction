
import sqlite3
import pandas as pd

# Load CSV dataset
df = pd.read_csv("data/customer_churn.csv")

# Connect to SQLite database
conn = sqlite3.connect("customer_churn.db")

# Store dataset in database
df.to_sql(
    "customers",
    conn,
    if_exists="replace",
    index=False
)

print("Database created successfully!")

# SQL Queries

queries = {
    "Total Customers":
        "SELECT COUNT(*) AS Total_Customers FROM customers",

    "Churned Customers":
        "SELECT COUNT(*) AS Churned_Customers FROM customers WHERE Churn = 'Yes'",

    "Retained Customers":
        "SELECT COUNT(*) AS Retained_Customers FROM customers WHERE Churn = 'No'",

    "Churn by Contract":
        """
        SELECT Contract, COUNT(*) AS Total_Customers
        FROM customers
        WHERE Churn = 'Yes'
        GROUP BY Contract
        """,

    "Average Monthly Charges":
        """
        SELECT Churn, ROUND(AVG(MonthlyCharges), 2)
        AS Average_Charges
        FROM customers
        GROUP BY Churn
        """
}

for title, query in queries.items():
    print("\n", title)
    result = pd.read_sql_query(query, conn)
    print(result)

conn.close()

print("\nSQL Analysis Completed!")
