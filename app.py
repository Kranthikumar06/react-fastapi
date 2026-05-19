from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI()

# Load trained model
model = joblib.load("model.pkl")
class Customer(BaseModel):
    Height: int
    Weight: int

@app.post("/predict")
def predict_cluster(data: Customer):
    df = pd.DataFrame([{
        "Height": data.Height,
        "Weight": data.Weight
    }])

    cluster = model.predict(df)[0]
    return {"cluster": int(cluster)}