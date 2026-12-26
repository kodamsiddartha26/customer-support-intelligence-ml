
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "customer_support_tickets.csv"

df = pd.read_csv(DATA_PATH)

df["First Response Time"] = pd.to_datetime(
    df["First Response Time"], errors="coerce"
)

df["Time to Resolution"] = pd.to_datetime(
    df["Time to Resolution"], errors="coerce"
)

valid = (
    df["First Response Time"].notna()
    & df["Time to Resolution"].notna()
    & (df["Time to Resolution"] >= df["First Response Time"])
)

valid_df = df.loc[valid].copy()

valid_df["Response to Resolution Hours"] = (
    valid_df["Time to Resolution"]
    - valid_df["First Response Time"]
).dt.total_seconds() / 3600

print("Original records:", len(df))
print("Valid records:", len(valid_df))
print("Invalid or missing records:", len(df) - len(valid_df))

print("\nINTERVAL STATISTICS")
print(valid_df["Response to Resolution Hours"].describe().round(2))

print("\nFIRST 10 VALID RECORDS")
print(
    valid_df[
        ["First Response Time", "Time to Resolution",
         "Response to Resolution Hours"]
    ].head(10)
)

output_path = BASE_DIR / "dataset" / "valid_resolution_records.csv"
valid_df.to_csv(output_path, index=False)

print("\nSaved:", output_path)
