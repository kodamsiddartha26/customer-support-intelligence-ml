
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "customer_support_tickets.csv"

OUTPUT_PATH = BASE_DIR / "dataset" / "cleaned_customer_support_tickets.csv"


def preprocess_data():

    print("Loading dataset...")

    df = pd.read_csv(DATA_PATH)

    df.columns = df.columns.str.strip()

    # Remove duplicates
    df = df.drop_duplicates()

    # Convert purchase date
    if "Date of Purchase" in df.columns:
        df["Date of Purchase"] = pd.to_datetime(
            df["Date of Purchase"],
            errors="coerce"
        )

    # Convert numeric columns
    for col in [
        "Customer Age",
        "Customer Satisfaction Rating"
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col], errors="coerce"
            )

    # Convert timestamps correctly
    timestamp_columns = [
        "First Response Time",
        "Time to Resolution"
    ]

    for col in timestamp_columns:
        if col in df.columns:
            df[col] = pd.to_datetime(
                df[col], errors="coerce"
            )

    # Calculate elapsed time between response and resolution
    if all(col in df.columns for col in timestamp_columns):

        df["Response to Resolution Hours"] = (
            df["Time to Resolution"]
            - df["First Response Time"]
        ).dt.total_seconds() / 3600

        df.loc[
            df["Response to Resolution Hours"] < 0,
            "Response to Resolution Hours"
        ] = np.nan

    # Fill missing categorical values
    for col in df.select_dtypes(
        include=["object", "str"]
    ).columns:

        df[col] = df[col].fillna("Unknown")

    # Fill missing numeric input values only
    numeric_columns = [
        col for col in df.select_dtypes(
            include=["number"]
        ).columns
        if col not in [
            "Customer Satisfaction Rating",
            "Response to Resolution Hours"
        ]
    ]

    for col in numeric_columns:
        if df[col].notna().any():
            df[col] = df[col].fillna(
                df[col].median()
            )

    # Save cleaned dataset
    OUTPUT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    df.to_csv(OUTPUT_PATH, index=False)

    print("\nPreprocessing completed!")

    print("Dataset shape:", df.shape)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nSaved to:", OUTPUT_PATH)


if __name__ == "__main__":
    preprocess_data()
