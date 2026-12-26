
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Dataset path
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "dataset" / "customer_support_tickets.csv"

# Load dataset
df = pd.read_csv(DATA_PATH)

# Basic information
print("Dataset Shape:", df.shape)

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe(include="all"))

print("\nMissing Values:")
print(df.isnull().sum())

# Set visualization style
sns.set_theme(style="whitegrid")

# 1. Ticket Status Distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Ticket Status")
plt.title("Ticket Status Distribution")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# 2. Ticket Priority Distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Ticket Priority")
plt.title("Ticket Priority Distribution")
plt.tight_layout()
plt.show()

# 3. Ticket Channel Distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Ticket Channel")
plt.title("Ticket Channel Distribution")
plt.tight_layout()
plt.show()

# 4. Customer Satisfaction Distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Customer Satisfaction Rating")
plt.title("Customer Satisfaction Distribution")
plt.tight_layout()
plt.show()

print("\nEDA completed successfully!")
