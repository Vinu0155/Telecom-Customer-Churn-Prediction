
import pandas as pd
import matplotlib.pyplot as plt
import os

# Load dataset
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Basic dataset information
print("Dataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())


# Check blank spaces in TotalCharges
print("Blank TotalCharges:")
print((df["TotalCharges"].str.strip() == "").sum())

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Check missing values again
print("\nMissing Values After Conversion:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Check data types
print("\nUpdated Data Types:")
print(df.dtypes)


# Check customers with missing TotalCharges
missing_customers = df[df["TotalCharges"].isnull()]

print("Customers with Missing TotalCharges:")
print(missing_customers[
    ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]
])

print("\nTenure Values:")
print(missing_customers["tenure"].value_counts())


# Fill missing TotalCharges with 0
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Verify missing values
print("Missing Values After Cleaning:")
print(df.isnull().sum())

# Final dataset shape
print("\nFinal Dataset Shape:")
print(df.shape)

# Verify TotalCharges
print("\nTotalCharges Data Type:")
print(df["TotalCharges"].dtype)


# Churn Analysis

print("Churn Count:")
print(df["Churn"].value_counts())

print("\nChurn Percentage:")
print(
    (df["Churn"].value_counts(normalize=True) * 100).round(2)
)

# Numerical Summary
print("\nNumerical Data Summary:")
print(df[["tenure", "MonthlyCharges", "TotalCharges"]].describe())

# Save cleaned dataset
df.to_csv("Telecom_Cleaned_Data.csv", index=False)
print("\nCleaned dataset saved successfully!")


# Contract-wise Churn Analysis

contract_churn = pd.crosstab(
    df["Contract"],
    df["Churn"],
    normalize="index"
) * 100

print("Contract-wise Churn Percentage:")
print(contract_churn.round(2))

# Churn count by contract
print("\nContract-wise Churn Count:")
print(pd.crosstab(df["Contract"], df["Churn"]))


# Create tenure groups
df["TenureGroup"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["0-12 Months", "13-24 Months",
            "25-48 Months", "49-72 Months"]
)

# Tenure-wise churn percentage
tenure_churn = pd.crosstab(
    df["TenureGroup"],
    df["Churn"],
    normalize="index"
) * 100

print("Tenure-wise Churn Percentage:")
print(tenure_churn.round(2))

# Tenure-wise churn count
print("\nTenure-wise Churn Count:")
print(pd.crosstab(df["TenureGroup"], df["Churn"]))


# Internet Service-wise Churn Analysis

internet_churn = pd.crosstab(
    df["InternetService"],
    df["Churn"],
    normalize="index"
) * 100

print("Internet Service-wise Churn Percentage:")
print(internet_churn.round(2))

print("\nInternet Service-wise Churn Count:")
print(pd.crosstab(df["InternetService"], df["Churn"]))


# Payment Method-wise Churn Analysis

payment_churn = pd.crosstab(
    df["PaymentMethod"],
    df["Churn"],
    normalize="index"
) * 100

print("Payment Method-wise Churn Percentage:")
print(payment_churn.round(2))

print("\nPayment Method-wise Churn Count:")
print(pd.crosstab(df["PaymentMethod"], df["Churn"]))


# Monthly Charges Analysis

monthly_analysis = df.groupby("Churn")[
    "MonthlyCharges"
].agg(["mean", "min", "max"])

print("Monthly Charges by Churn:")
print(monthly_analysis.round(2))

# Average Total Charges
print("\nAverage Total Charges by Churn:")
print(
    df.groupby("Churn")["TotalCharges"]
    .mean()
    .round(2)
)
print("Monthly Charges by Churn:")
print(
    df.groupby("Churn")["MonthlyCharges"]
    .mean()
    .round(2)
)



os.makedirs("Charts", exist_ok=True)

# Chart 1: Customer Churn Distribution
churn_counts = df["Churn"].value_counts()

plt.figure(figsize=(7, 5))
plt.bar(churn_counts.index, churn_counts.values)
plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.savefig("Charts/Churn_Distribution.png")
plt.show()

# Chart 2: Contract-wise Churn Rate
contract_rate = (
    df.groupby("Contract", observed=False)["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
)

plt.figure(figsize=(8, 5))
plt.bar(contract_rate.index, contract_rate.values)
plt.title("Contract-wise Churn Rate")
plt.xlabel("Contract Type")
plt.ylabel("Churn Rate (%)")
plt.savefig("Charts/Contract_Churn.png")
plt.show()

# Chart 3: Tenure-wise Churn Rate
tenure_rate = (
    df.groupby("TenureGroup", observed=False)["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
)

plt.figure(figsize=(8, 5))
plt.bar(tenure_rate.index.astype(str), tenure_rate.values)
plt.title("Tenure-wise Churn Rate")
plt.xlabel("Customer Tenure")
plt.ylabel("Churn Rate (%)")
plt.savefig("Charts/Tenure_Churn.png")
plt.show()

print("All charts saved successfully!")
