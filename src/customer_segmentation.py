
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "cleaned_customer_support_tickets.csv"
MODEL_PATH = BASE_DIR / "models" / "customer_segmentation_model.pkl"
OUTPUT_PATH = BASE_DIR / "dataset" / "customer_segments.csv"


def perform_customer_segmentation():

    print("Loading dataset...")

    df = pd.read_csv(DATA_PATH)

    # Select customer-related features
    features = [
        "Customer Age",
        "Ticket Type",
        "Ticket Priority",
        "Ticket Channel",
        "Product Purchased"
    ]

    df = df.dropna(subset=["Customer Email"])

    # Create customer-level data
    customer_data = df.groupby("Customer Email").agg(
        Customer_Age=("Customer Age", "first"),
        Total_Tickets=("Ticket ID", "count"),
        Ticket_Types=("Ticket Type", "nunique"),
        Priority_Types=("Ticket Priority", "nunique"),
        Channel_Types=("Ticket Channel", "nunique"),
        Products=("Product Purchased", "nunique")
    ).reset_index()

    print("Customer records:", len(customer_data))

    # Prepare numerical features
    X = customer_data[
        [
            "Customer_Age",
            "Total_Tickets",
            "Ticket_Types",
            "Priority_Types",
            "Channel_Types",
            "Products"
        ]
    ]

    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X)

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    # Apply K-Means clustering
    kmeans = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    customer_data["Cluster"] = kmeans.fit_predict(X_scaled)

    # Identify cluster levels based on average ticket count
    cluster_order = (
        customer_data.groupby("Cluster")["Total_Tickets"]
        .mean()
        .sort_values()
    )

    labels = {
        cluster_order.index[0]: "Low Engagement",
        cluster_order.index[1]: "Medium Engagement",
        cluster_order.index[2]: "High Engagement"
    }

    customer_data["Customer Segment"] = (
        customer_data["Cluster"].map(labels)
    )

    # Display results
    print("\nCUSTOMER SEGMENTATION RESULTS")

    print(
        customer_data["Customer Segment"]
        .value_counts()
    )

    print("\nSEGMENT ANALYSIS")

    print(
        customer_data.groupby("Customer Segment")[
            ["Customer_Age", "Total_Tickets",
             "Ticket_Types", "Priority_Types",
             "Channel_Types", "Products"]
        ].mean().round(2)
    )

    # Save results
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    customer_data.to_csv(OUTPUT_PATH, index=False)

    joblib.dump(
        {
            "model": kmeans,
            "scaler": scaler,
            "imputer": imputer,
            "features": X.columns.tolist()
        },
        MODEL_PATH
    )

    print("\nCustomer segmentation completed!")
    print("Results saved to:", OUTPUT_PATH)
    print("Model saved to:", MODEL_PATH)


if __name__ == "__main__":
    perform_customer_segmentation()
