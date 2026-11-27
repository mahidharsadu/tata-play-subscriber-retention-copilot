import numpy as np
import pandas as pd
import re
subscribers =  pd.read_csv('data/raw/subscribers.csv')
recharges = pd.read_csv('data/raw/recharges.csv')
def audit_table(df,name):
    print(f'\n{'='*65}')
    print(f'AUDIT TABLE: {name}')
    print(f'{'='*65}')
    
    print(f'Shape: {df.shape}')
    print('\nData Types:')
    print(df.dtypes)

    print('\nMissing Values:')
    for column in df.columns:
        missing_count = df[column].isnull().sum()
        print(f'{column}: {missing_count} ({missing_count / len(df) * 100:.2f}%)')

audit_table(subscribers,'subscribers')
audit_table(recharges,'recharges')

print(f'\n{'='*65}')
print('ADDITIONAL AUDIT CHECKS')
print(f'{'='*65}')
print(f'\nSUBSCRIBERS TABLE\n')
age = pd.to_numeric(subscribers["age"], errors="coerce")

print("Duplicate rows:", subscribers.duplicated().sum())
print("Unique subscribers:", subscribers["subscriber_id"].nunique())
print("Blank ages:", subscribers["age"].isna().sum())
print("Invalid ages:", ((age < 10) | (age > 100)).sum())
print("Blank payment modes:", subscribers["payment_mode"].isna().sum())
print("Unique city spellings:", subscribers["city"].nunique())
print("Unique auto-renew spellings:", subscribers["auto_renew"].nunique())
print("Blank next-cycle recharge:", subscribers["next_cycle_recharge_inr"].isna().sum())

print(f'\nRECHARGES TABLE\n')
amounts = pd.to_numeric(recharges["amount_inr"], errors="coerce")

print("Duplicate rows:", recharges.duplicated().sum())
print("Unique recharge IDs:", recharges["recharge_id"].nunique())
print("Invalid recharge amounts:", amounts.isna().sum())
print("Unique status spellings:", recharges["status"].nunique())
print("Orphan recharge rows:", (~recharges["subscriber_id"].isin(subscribers["subscriber_id"])).sum())

print('\nAUDIT COMPLETED')