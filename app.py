import pandas as pd 
from fastapi import FastAPI
from pydantic import BaseModel 
import joblib


app = FastAPI(title="Energy prediction API")

model = joblib.load("model.joblib")

class EnergyData(BaseModel):
    Building_Type: str 
    Day_of_Week: str
    Square_Footage: int
    Number_of_Occupants: int
    Appliances_Used: int
    Average_Temperature: float


@app.get("/")
def home():
    return {"message: Welcome to Energy prediction API"}


@app.post("/predict")
def predict(data: EnergyData):

    df = pd.DataFrame([[
        data.Building_Type,
        data.Day_of_Week,
        data.Square_Footage,
        data.Number_of_Occupants,
        data.Appliances_Used,
        data.Average_Temperature
    ]],columns=["Building Type","Day of Week","Square Footage",
               "Number of Occupants", "Appliances Used", "Average Temperature"])

    prediction = model.predict(df)[0]

    return {"Prediction":f"{prediction}"}