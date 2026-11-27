
import pandas as pd
import numpy as np

np.random.seed(42)

n = 1000

df = pd.DataFrame({
    "CustomerID": range(1001, 1001 + n),
    "Gender": np.random.choice(["Male", "Female"], n),
    "SeniorCitizen": np.random.choice([0, 1], n, p=[0.85, 0.15]),
    "Tenure": np.random.randint(1, 73, n),
    "MonthlyCharges": np.random.uniform(20, 120, n).round(2),
    "Contract": np.random.choice(
        ["Month-to-month", "One year", "Two year"], n,
        p=[0.55, 0.25, 0.20]
    ),
    "InternetService": np.random.choice(
        ["DSL", "Fiber optic", "No"], n
    ),
    "PaymentMethod": np.random.choice(
        ["Electronic check", "Credit card", "Bank transfer"], n
    )
})

df["TotalCharges"] = (
    df["Tenure"] * df["MonthlyCharges"]
).round(2)

# Create realistic churn probabilities
prob = np.full(n, 0.08)

prob += (df["Contract"] == "Month-to-month") * 0.25
prob += (df["Tenure"] < 12) * 0.18
prob += (df["InternetService"] == "Fiber optic") * 0.06
prob += (df["PaymentMethod"] == "Electronic check") * 0.08
prob += (df["MonthlyCharges"] > 80) * 0.05

prob = np.clip(prob, 0.02, 0.90)

df["Churn"] = np.where(
    np.random.random(n) < prob, "Yes", "No"
)

df.to_csv("data/customer_churn.csv", index=False)

print("Updated Dataset created successfully!")
print("Dataset Shape:", df.shape)
print("\nChurn Distribution:")
print(df["Churn"].value_counts())
print("\nDataset Preview:")
print(df.head())
