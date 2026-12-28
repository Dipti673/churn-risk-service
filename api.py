import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Customer Churn Prediction API")
model = joblib.load("model.joblib")

class CustomerData(BaseModel):
    tenure: int
    MonthlyCharges: float
    TotalCharges: float
    Contract: str
    InternetService: str

@app.get("/")
def home():
    return {"status": "online", "docs": "Go to /docs to test predictions"}

@app.post("/predict")
def predict_churn(data: CustomerData):
    df = pd.DataFrame([data.model_dump()])
    prob = model.predict_proba(df)[0][1]
    prediction = "Churn" if prob >= 0.5 else "Stay"
    return {
        "prediction": prediction,
        "churn_probability": round(float(prob), 4)
    }