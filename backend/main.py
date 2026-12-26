
import pandas as pd
import joblib

from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "dataset"


# Load trained models
satisfaction_path = MODEL_DIR / "satisfaction_logistic_model.pkl"

if not satisfaction_path.exists():
    satisfaction_path = MODEL_DIR / "satisfaction_model.pkl"

resolution_path = MODEL_DIR / "resolution_model.pkl"
segmentation_path = MODEL_DIR / "customer_segmentation_model.pkl"

try:
    satisfaction_model = joblib.load(satisfaction_path)
    resolution_model = joblib.load(resolution_path)
    segmentation_data = joblib.load(segmentation_path)

    segmentation_model = segmentation_data["model"]

except Exception as error:
    raise RuntimeError(
        f"Unable to load ML models: {error}"
    )


# Create FastAPI application
app = FastAPI(
    title="Customer Support Intelligence API",
    description="Machine Learning API for customer support analytics",
    version="1.0.0"
)


# Allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Input schema
class SatisfactionInput(BaseModel):
    age: int = Field(ge=1, le=120)
    ticket_type: str
    priority: str


class ResolutionInput(BaseModel):
    age: int = Field(ge=1, le=120)
    priority: str


# Prepare model input
def prepare_input(age, ticket_type, priority):

    return pd.DataFrame([{
        "Customer Age": age,
        "Customer Gender": "Unknown",
        "Product Purchased": "Unknown",
        "Ticket Type": ticket_type,
        "Ticket Priority": priority,
        "Ticket Channel": "Email",
        "Ticket Subject": "Customer support request",
        "Ticket Description": "Customer requires support."
    }])


# Home endpoint
@app.get("/")
def home():

    return {
        "message": "Customer Support Intelligence API is running",
        "status": "success"
    }


# Health endpoint
@app.get("/health")
def health():

    return {
        "status": "healthy",
        "satisfaction_model": satisfaction_path.name,
        "resolution_model": resolution_path.name
    }


# Customer satisfaction prediction
@app.post("/predict/satisfaction")
def predict_satisfaction(data: SatisfactionInput):

    try:
        input_data = prepare_input(
            data.age,
            data.ticket_type,
            data.priority
        )

        prediction = satisfaction_model.predict(input_data)[0]

        return {
            "prediction": int(prediction),
            "message": "Customer satisfaction prediction generated"
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Satisfaction prediction failed: {error}"
        )


# Resolution interval prediction
@app.post("/predict/resolution")
def predict_resolution(data: ResolutionInput):

    try:
        input_data = prepare_input(
            data.age,
            "Billing",
            data.priority
        )

        prediction = resolution_model.predict(input_data)[0]

        prediction = max(0, float(prediction))

        return {
            "prediction": round(prediction, 2),
            "unit": "hours",
            "message": "Estimated response-to-resolution interval generated"
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Resolution prediction failed: {error}"
        )


# Customer segmentation summary
@app.get("/segments")
def get_segments():

    try:
        file_path = DATA_DIR / "customer_segments.csv"

        if not file_path.exists():
            raise HTTPException(
                status_code=404,
                detail="Customer segmentation results not found"
            )

        df = pd.read_csv(file_path)

        counts = (
            df["Customer Segment"]
            .value_counts()
            .to_dict()
        )

        return {
            "total_customers": len(df),
            "segments": counts
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to retrieve segments: {error}"
        )
