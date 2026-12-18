from typing import Optional
import joblib 
import pandas as pd 
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Framingham CHD Risk API")
model = joblib.load("models/chd_model.joblib")

class PatientData(BaseModel):
    male: int
    age: int
    education: Optional[float] = None
    currentSmoker: int 
    cigsPerDay: Optional[float] = None
    BPMeds: Optional[float] = None 
    prevalentStroke: int
    prevalentHyp: int
    diabetes: int
    totChol: Optional[float] = None
    sysBP: float
    diaBP: float
    BMI: Optional[float] = None
    heartRate: Optional[float] = None
    glucose: Optional[float] = None 

@app.post("/predict")
def predict_chd_risk(patient: PatientData):
    patient_df = pd.DataFrame([patient.model_dump()])
    prob = float(model.predict_proba(patient_df)[0, 1])
    risk = "HIGH" if prob >= 0.5 else "LOW"
    return{
        "ten_year_chd_probability": round(prob, 4),
        "risk_level": risk 
    }