import numpy as np
import pandas as pd

# Load raw datasets
subscribers = pd.read_csv("data/raw/subscribers.csv")
recharges = pd.read_csv("data/raw/recharges.csv")
plans = pd.read_csv("data/raw/plans.csv")

print('\nBefore removing duplicates:')
print('Original subscriber data:', subscribers.shape)
print('Original recharge data:', recharges.shape)
print("Plans:", plans.shape)

# Remove duplicate subscriber rows
subscribers = subscribers.drop_duplicates()

# Remove duplicate recharge rows
recharges = recharges.drop_duplicates()

print('\nAfter removing duplicates:')
print('Subscribers:', subscribers.shape)
print('Recharges:', recharges.shape)
print("Plans:", plans.shape)

# --- CLEANING SUBSCRIBERS DATA ---

# Standardize city names
subscribers["city"] = (subscribers["city"].str.strip().str.lower())

city_mapping = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
    "new delhi": "Delhi",
    "hyd": "Hyderabad"
}

subscribers["city"] = (subscribers["city"].replace(city_mapping).str.title())

print('\nCity counts after cleaning:')
print(subscribers["city"].value_counts())

# Standardize auto-renew values
subscribers["auto_renew"] = (subscribers["auto_renew"].str.strip().str.lower())

auto_renew_mapping = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No"
}

subscribers["auto_renew"] = (subscribers["auto_renew"].replace(auto_renew_mapping))

print("\nAuto-renew counts after cleaning:")
print(subscribers["auto_renew"].value_counts(dropna=False))

# Convert age to numeric and handle invalid ages
subscribers["age"] = pd.to_numeric(subscribers["age"],errors="coerce")

subscribers.loc[(subscribers["age"] < 10) | (subscribers["age"] > 100), "age"] = np.nan

print("\nMissing ages after cleaning:")
print(subscribers["age"].isna().sum())


# --- CLEANING RECHARGES DATA ---

# Remove recharge rows whose subscriber does not exist
valid_subscriber_ids = subscribers["subscriber_id"]

before_orphan_removal = len(recharges)

recharges = recharges[recharges["subscriber_id"].isin(valid_subscriber_ids)].copy()

print("\nOrphan recharge rows removed:",before_orphan_removal - len(recharges))
print("Recharges remaining:", len(recharges))


# Convert recharge amounts to numeric
recharges["amount_inr"] = (recharges["amount_inr"].astype("string").str.strip())

recharges["amount_inr"] = pd.to_numeric(recharges["amount_inr"],errors="coerce")

# Rebuild invalid amounts using monthly recharge amount
invalid_amounts = recharges["amount_inr"].isna()

monthly_recharge = subscribers.set_index("subscriber_id")["monthly_recharge_inr"]

recharges.loc[invalid_amounts, "amount_inr"] = (recharges.loc[invalid_amounts, "subscriber_id"].map(monthly_recharge))

print("\nRecharge amounts rebuilt:", invalid_amounts.sum())
print("Invalid amounts remaining:",recharges["amount_inr"].isna().sum())
print("Recharge amount data type:",recharges["amount_inr"].dtype)


# Standardize recharge status values
recharges["status"] = (recharges["status"].str.strip().str.lower())

print("\nRecharge status counts after cleaning:")
print(recharges["status"].value_counts(dropna=False))


# Parse recharge dates
recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"],errors="coerce")

print("\nInvalid recharge dates:",recharges["recharge_date"].isna().sum())


# FINAL DATA QUALITY CHECKS

print("\n--- FINAL CLEANING CHECKS ---")

print("Subscriber rows:", len(subscribers))
print("Unique subscribers:", subscribers["subscriber_id"].nunique())
print("Missing ages:", subscribers["age"].isna().sum())
print("Missing payment modes:", subscribers["payment_mode"].isna().sum())
print("Churned subscribers:", subscribers["churned"].sum())

print("Recharge rows:", len(recharges))
print("Successful recharges:",(recharges["status"] == "success").sum())
print("Failed recharges:",(recharges["status"] == "failed").sum())
print("Pending recharges:",(recharges["status"] == "pending").sum())
print("Total successful recharge amount:",recharges.loc[recharges["status"] == "success","amount_inr"].sum())


# SAVE CLEANED DATASETS

subscribers.to_csv("data/clean/subscribers.csv",index=False)
recharges.to_csv("data/clean/recharges.csv",index=False)
# Plans copied unchanged
plans.to_csv("data/clean/plans.csv",index=False)

print("\nCleaned datasets saved successfully")


# VERIFY CLEANED DATASETS

print("\n--- CLEANED DATA VERIFICATION ---")
print("Subscribers:", pd.read_csv("data/clean/subscribers.csv").shape)
print("Recharges:", pd.read_csv("data/clean/recharges.csv").shape)
print("Plans:", pd.read_csv("data/clean/plans.csv").shape)
print("\nData cleaning completed!")