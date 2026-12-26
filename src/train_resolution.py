
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "valid_resolution_records.csv"
MODEL_PATH = BASE_DIR / "models" / "resolution_model.pkl"


def train_model():

    print("Loading valid resolution records...")

    df = pd.read_csv(DATA_PATH)

    target = "Response to Resolution Hours"

    numeric_features = ["Customer Age"]

    categorical_features = [
        "Customer Gender",
        "Product Purchased",
        "Ticket Type",
        "Ticket Priority",
        "Ticket Channel"
    ]

    text_features = [
        "Ticket Subject",
        "Ticket Description"
    ]

    features = (
        numeric_features
        + categorical_features
        + text_features
    )

    df[target] = pd.to_numeric(df[target], errors="coerce")
    df = df.dropna(subset=[target]).copy()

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
            TfidfVectorizer(max_features=2000),
            "Ticket Subject"
        ),
        (
            "description",
            TfidfVectorizer(max_features=3000),
            "Ticket Description"
        )
    ])

    model = Pipeline([
        ("preprocessing", preprocessor),
        ("regressor", Ridge(alpha=1.0))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    print("\nTraining Ridge Regression...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    baseline = DummyRegressor(strategy="median")
    baseline.fit(X_train, y_train)
    baseline_predictions = baseline.predict(X_test)

    print("\n========== MODEL EVALUATION ==========")

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    print("\nRidge Regression:")
    print("MAE:", round(mean_absolute_error(y_test, predictions), 2), "hours")
    print("RMSE:", round(mean_squared_error(y_test, predictions) ** 0.5, 2), "hours")
    print("R2 Score:", round(r2_score(y_test, predictions), 3))

    print("\nMedian Baseline:")
    print("MAE:", round(mean_absolute_error(y_test, baseline_predictions), 2), "hours")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print("\nModel saved successfully!")
    print("Location:", MODEL_PATH)


if __name__ == "__main__":
    train_model()
