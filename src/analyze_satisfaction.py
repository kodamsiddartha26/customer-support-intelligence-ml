
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "dataset" / "customer_support_tickets.csv"

df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()

target = "Customer Satisfaction Rating"

df[target] = pd.to_numeric(df[target], errors="coerce")
df = df.dropna(subset=[target])

features = [
    "Customer Age",
    "Customer Gender",
    "Product Purchased",
    "Ticket Type",
    "Ticket Priority",
    "Ticket Channel",
    "Ticket Status"
]

print("\nSATISFACTION AVERAGE BY FEATURE")

for col in features:
    print(f"\n--- {col} ---")
    print(df.groupby(col, dropna=False)[target].agg(
        ["count", "mean"]
    ).round(2))

print("\nSATISFACTION DISTRIBUTION")
print(df[target].value_counts().sort_index())

from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

X = df[["Customer Age"]].copy()
y = df[target].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

predictions = baseline.predict(X_test)

print("\nBASELINE MODEL ACCURACY:")
print(round(accuracy_score(y_test, predictions) * 100, 2), "%")
