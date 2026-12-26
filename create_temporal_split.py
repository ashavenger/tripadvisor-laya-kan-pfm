import pandas as pd
import numpy as np

print("Creating strict temporal split (chronologically ordered by review date)...")
df1 = pd.read_parquet('data/train.parquet')
df2 = pd.read_parquet('data/val.parquet')
df3 = pd.read_parquet('data/test.parquet')
full_df = pd.concat([df1, df2, df3], ignore_index=True)

# Parse dates and sort chronologically
full_df['parsed_date'] = pd.to_datetime(full_df['date'], errors='coerce')
full_df = full_df.sort_values('parsed_date', ascending=True).reset_index(drop=True)

n = len(full_df)
n_train = int(0.80 * n)
n_val = int(0.10 * n)

train_temporal = full_df.iloc[:n_train].drop(columns=['parsed_date'])
val_temporal = full_df.iloc[n_train:n_train+n_val].drop(columns=['parsed_date'])
test_temporal = full_df.iloc[n_train+n_val:].drop(columns=['parsed_date'])

print(f"Total: {n:,}")
print(f"Train (temporal 80%): {len(train_temporal):,} (Dates: {full_df['parsed_date'].iloc[0].date()} to {full_df['parsed_date'].iloc[n_train-1].date()})")
print(f"Val   (temporal 10%): {len(val_temporal):,} (Dates: {full_df['parsed_date'].iloc[n_train].date()} to {full_df['parsed_date'].iloc[n_train+n_val-1].date()})")
print(f"Test  (temporal 10%): {len(test_temporal):,} (Dates: {full_df['parsed_date'].iloc[n_train+n_val].date()} to {full_df['parsed_date'].iloc[-1].date()})")

train_temporal.to_parquet('data/train_temporal.parquet')
val_temporal.to_parquet('data/val_temporal.parquet')
test_temporal.to_parquet('data/test_temporal.parquet')
print("Temporal parquet datasets saved successfully.")
