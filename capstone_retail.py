
"""
ISM2411 Capstone — Retail Store Sales Analysis
Author: Your Name

AI Disclosure:
AI assistance used for Python syntax,
debugging, and project organization.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD DATA ─────────────────────────────

DATA_FILE = "data/capstone_retail.csv"

df = pd.read_csv(DATA_FILE)

print("Dataset shape:", df.shape)

print("\nFirst five rows:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nDescriptive statistics:")
print(df.describe())

# Additional data quality inspection

print("\nProduct Categories:")
print(df["Product Category"].value_counts())

print("\nRegions:")
print(df["Region"].value_counts(dropna=False))

print("\nUnit Price examples:")
print(df["Unit Price"].head(20))

print("\nQuantity Sold distribution:")
print(df["Quantity Sold"].describe())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nOrder Date examples:")
print(df["Order Date"].sample(15))

# Additional inspection before cleaning

print("\nNegative Unit Prices:")
print(df[df["Unit Price"].str.contains("-", na=False)])

print("\nUnusual Quantities (greater than 100):")
print(df[df["Quantity Sold"] > 100])

print("\nZero Quantities:")
print(df[df["Quantity Sold"] == 0])

print("\nInvalid Dates:")
dates = pd.to_datetime(df["Order Date"], errors="coerce")
print(df[dates.isna()])

print("\nCategory values after removing extra spaces:")
print(df["Product Category"].str.strip().str.title().value_counts())
print("\nFull negative Unit Price records:")
print(df[df["Unit Price"].str.contains("-", na=False)].to_string(index=False))

print("\nFull records with Quantity Sold over 100:")
print(df[df["Quantity Sold"] > 100].to_string(index=False))

print("\nDistinct negative Unit Price values:")
print(
    df.loc[
        df["Unit Price"].str.contains("-", na=False),
        "Unit Price"
    ].value_counts()
)

print("\nDistinct invalid Order Date values:")
invalid_dates = pd.to_datetime(df["Order Date"], errors="coerce").isna()
print(df.loc[invalid_dates, "Order Date"].value_counts(dropna=False))

# ==========================================
# DATA CLEANING
# ==========================================

# Make a working copy of the original dataset
clean_df = df.copy()

# 1. Standardize column names
clean_df.columns = (
    clean_df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

# 2. Clean product categories
clean_df["product_category"] = (
    clean_df["product_category"]
    .str.strip()
    .str.title()
)

# Correct known spelling errors
clean_df["product_category"] = clean_df["product_category"].replace({
    "Electronix": "Electronics",
    "Furnitu Re": "Furniture"
})

# 3. Clean region values
clean_df["region"] = clean_df["region"].str.strip().str.title()
clean_df["region"] = clean_df["region"].fillna("Unknown")

# 4. Convert unit prices into numeric values
clean_df["unit_price"] = (
    clean_df["unit_price"]
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
)

clean_df["unit_price"] = pd.to_numeric(
    clean_df["unit_price"],
    errors="coerce"
)

# 5. Convert order dates
clean_df["order_date"] = pd.to_datetime(
    clean_df["order_date"],
    format="mixed",
    errors="coerce"
)

# 6. Remove exact duplicate records
clean_df = clean_df.drop_duplicates()

# 7. Flag unusually large quantities
clean_df["quantity_flag"] = (
    clean_df["quantity_sold"] > 100
)

# 8. Display cleaning results
print("\n========== CLEANING RESULTS ==========")

print("\nCleaned dataset shape:")
print(clean_df.shape)

print("\nCleaned column names:")
print(clean_df.columns.tolist())

print("\nMissing values after cleaning:")
print(clean_df.isnull().sum())

print("\nCleaned product categories:")
print(clean_df["product_category"].value_counts())

print("\nNegative unit prices retained:")
print((clean_df["unit_price"] < 0).sum())

print("\nSuspicious quantities flagged:")
print(clean_df["quantity_flag"].sum())

# ==========================================
# INVESTIGATE MISSING AND UNUSUAL QUANTITIES
# ==========================================

print("\n========== QUANTITY INVESTIGATION ==========")

print("\nRecords with missing quantities:")
print(
    clean_df[clean_df["quantity_sold"].isna()]
    .to_string(index=False)
)

print("\nRecords with suspicious quantities:")
print(
    clean_df[clean_df["quantity_flag"]]
    .to_string(index=False)
)
print("\nQuantity summary excluding missing values:")
print(clean_df["quantity_sold"].describe())

print("\nQuantity frequency for values above 100:")
print(
    clean_df.loc[
        clean_df["quantity_sold"] > 100,
        "quantity_sold"
    ].value_counts()
)
# ==========================================
# PREPARE DATA FOR ANALYSIS
# ==========================================

# Calculate sales amount for each transaction
clean_df["sales_amount"] = (
    clean_df["unit_price"] * clean_df["quantity_sold"]
)

# Extract month from order date
clean_df["order_month"] = clean_df["order_date"].dt.month

# Display the new columns
print("\n========== DATA PREPARATION ==========")

print(clean_df[
    ["order_date", "product_category", "unit_price",
     "quantity_sold", "sales_amount", "order_month"]
].head(10))

print("\nSales amount summary:")
print(clean_df["sales_amount"].describe())

print("\nMissing sales amounts:")
print(clean_df["sales_amount"].isna().sum())

# Save updated cleaned dataset
clean_df.to_csv("data/retail_cleaned.csv", index=False)

print("\nUpdated cleaned dataset saved!")
# ==========================================
# EXPLORATORY DATA ANALYSIS
# ==========================================

# Sales by product category
category_sales = (
    clean_df.groupby("product_category")["sales_amount"]
    .sum()
    .sort_values(ascending=False)
)

print("\n========== SALES BY PRODUCT CATEGORY ==========")
print(category_sales)
import matplotlib.pyplot as plt

# Bar chart: Sales by Product Category
plt.figure(figsize=(10, 6))

category_sales.plot(kind="bar")

plt.title("Total Sales by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Total Sales ($)")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("charts/sales_by_category.png")
plt.show()

# EXPLORATORY DATA ANALYSIS

# 1. Calculate total sales by product category
category_sales = (
    clean_df.groupby("product_category")["sales_amount"]
    .sum()
    .sort_values(ascending=False)
)

print("\n========== SALES BY PRODUCT CATEGORY ==========")
print(category_sales)

# 2. Create a bar chart
plt.figure(figsize=(10, 6))
category_sales.plot(kind="bar")

plt.title("Total Sales by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Total Sales ($)")
plt.xticks(rotation=45)
plt.tight_layout()

# 3. Save the chart
plt.savefig("charts/sales_by_category.png")
plt.show()

# 4. Investigate high-quantity records

print("\n========== HIGH-QUANTITY SALES ==========")

print(
    clean_df.loc[
        clean_df["quantity_flag"],
        ["product_category", "region", "unit_price",
         "quantity_sold", "sales_amount"]
    ].to_string(index=False)
)

# ==========================================
# COMPARE SALES WITHOUT SUSPICIOUS QUANTITIES
# ==========================================

analysis_df = clean_df[clean_df["quantity_flag"] == False].copy()

category_sales_without_outliers = (
    analysis_df.groupby("product_category")["sales_amount"]
    .sum()
    .sort_values(ascending=False)
)

print("\n========== SALES WITHOUT SUSPICIOUS QUANTITIES ==========")
print(category_sales_without_outliers)

# Create corrected product category chart
plt.figure(figsize=(10, 6))

category_sales_without_outliers.plot(kind="bar")

plt.title("Total Sales by Product Category (Excluding Suspicious Quantities)")
plt.xlabel("Product Category")
plt.ylabel("Total Sales ($)")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("charts/sales_by_category.png")
plt.show()

# ==========================================
# SALES BY REGION
# ==========================================

region_sales = (
    analysis_df.groupby("region")["sales_amount"]
    .sum()
    .sort_values(ascending=False)
)

print("\n========== SALES BY REGION ==========")
print(region_sales)

# Create regional sales chart
plt.figure(figsize=(8, 5))
region_sales.plot(kind="bar")

plt.title("Total Sales by Region (Excluding Suspicious Quantities)")
plt.xlabel("Region")
plt.ylabel("Total Sales ($)")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("charts/sales_by_region.png")
plt.show()

# ==========================================
# SALES BY CUSTOMER SEGMENT
# ==========================================

segment_sales = (
    analysis_df.groupby("customer_segment")["sales_amount"]
    .sum()
    .sort_values(ascending=False)
)

print("\n========== SALES BY CUSTOMER SEGMENT ==========")
print(segment_sales)

# Create customer segment chart
plt.figure(figsize=(8, 5))
segment_sales.plot(kind="bar")

plt.title("Total Sales by Customer Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Total Sales ($)")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("charts/sales_by_segment.png")
plt.show()

# ==========================================
# MONTHLY SALES ANALYSIS
# ==========================================

monthly_sales = (
    analysis_df.groupby("order_month")["sales_amount"]
    .sum()
    .sort_index()
)

print("\n========== MONTHLY SALES ==========")
print(monthly_sales)

# Create monthly sales chart
plt.figure(figsize=(10, 5))
monthly_sales.plot(kind="line", marker="o")

plt.title("Monthly Sales (Excluding Suspicious Quantities)")
plt.xlabel("Month")
plt.ylabel("Total Sales ($)")
plt.xticks(range(1, 13))
plt.grid(True)
plt.tight_layout()

plt.savefig("charts/monthly_sales.png")
plt.show()

# ==========================================
# FINAL CLEANING CHECK
# ==========================================

print("\n========== FINAL CLEANING CHECK ==========")

print("Original rows:", len(df))
print("Rows after removing duplicates:", len(clean_df))

print("Missing quantities:", clean_df["quantity_sold"].isna().sum())
print("Missing dates:", clean_df["order_date"].isna().sum())
print("Unknown regions:", (clean_df["region"] == "Unknown").sum())
print("Flagged quantities:", clean_df["quantity_flag"].sum())

# Save cleaned dataset
clean_df.to_csv("data/retail_cleaned.csv", index=False)

print("\nCleaned dataset saved to data/retail_cleaned.csv")
