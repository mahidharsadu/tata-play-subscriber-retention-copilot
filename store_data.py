import sqlite3
import pandas as pd

# Load cleaned datasets
subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")

# Connect to SQLite database
connection = sqlite3.connect("data/tataplay.db")

# Store datasets as database tables
subscribers.to_sql("subscribers", connection, if_exists="replace", index=False)

recharges.to_sql("recharges", connection, if_exists="replace", index=False)

plans.to_sql("plans", connection, if_exists="replace", index=False)

print("Data stored successfully!")

# Verify database tables
cursor = connection.cursor()

cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")

print("\nDatabase tables:")
print(cursor.fetchall())

# Check row counts
for table in ["subscribers", "recharges", "plans"]:
    cursor.execute(f"SELECT COUNT(*) FROM {table}")
    print(table, ":", cursor.fetchone()[0])

# Close database connection
connection.close()

print("\nDatabase creation completed!")
