
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "dataset" / "customer_support_tickets.csv"
MODEL_PATH = BASE_DIR / "models" / "satisfaction_logistic_model.pkl"


def train_model():
    print("Loading dataset...")

    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()

    target = "Customer Satisfaction Rating"

    numeric_features = ["Customer Age"]

    categorical_features = [
        "Customer Gender",
        "Product Purchased",
        "Ticket Type",
        "Ticket Priority",
        "Ticket Channel"
    ]

    text_features = ["Ticket Subject", "Ticket Description"]

    features = numeric_features + categorical_features + text_features

    df[target] = pd.to_numeric(df[target], errors="coerce")
    df = df.dropna(subset=[target]).copy()
    df = df[df[target].between(1, 5)]
    df[target] = df[target].astype(int)

    X = df[features].copy()
    y = df[target]

    for col in text_features:
        X[col] = X[col].fillna("").astype(str)

    X["Customer Age"] = pd.to_numeric(
        X["Customer Age"], errors="coerce"
    )

    preprocessor = ColumnTransformer([
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_features
        ),
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_features
        ),
        (
            "subject",
            TfidfVectorizer(max_features=2000, ngram_range=(1, 2)),
            "Ticket Subject"
        ),
        (
            "description",
            TfidfVectorizer(max_features=3000, ngram_range=(1, 2)),
            "Ticket Description"
        )
    ])

    model = Pipeline([
        ("preprocessing", preprocessor),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                C=1.0
            )
        )
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nTraining Logistic Regression...")

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("\n========== MODEL EVALUATION ==========")
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print(
        "Accuracy:",
        round(accuracy_score(y_test, predictions) * 100, 2),
        "%"
    )

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print("\nModel saved successfully!")
    print("Location:", MODEL_PATH)


if __name__ == "__main__":
    train_model()
