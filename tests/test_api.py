import pytest 
from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)

@pytest.fixture 
def valid_patient_payload():
    return {
        "male": 1,
        "age": 55,
        "education": 2,
        "currentSmoker": 1,
        "cigsPerDay": 20,
        "BPMeds": 0,
        "prevalentStroke": 0,
        "prevalentHyp": 1,
        "diabetes": 0,
        "totChol": 240,
        "sysBP": 145,
        "diaBP": 90,
        "BMI": 28.5,
        "heartRate": 75,
        "glucose": 105,
        }

def test_predict_valid_patient(valid_patient_payload):
    response = client.post("/predict", json=valid_patient_payload)
    assert response.status_code == 200
    data = response.json()
    assert 0 <= data["ten_year_chd_probability"] <= 1
    assert data["risk_level"] in ("LOW", "HIGH")

def test_predict_handles_null_labs(valid_patient_payload):
    valid_patient_payload["glucose"] = None  
    valid_patient_payload["BMI"] = None 
    response = client.post("/predict", json=valid_patient_payload)
    assert response.status_code == 200
    assert 0.0 <= response.json()["ten_year_chd_probability"] <= 1.0

def test_predict_reject_invalid_payload(valid_patient_payload):
    valid_patient_payload["age"] = "twenty"
    response = client.post("/predict", json=valid_patient_payload)
    assert response.status_code == 422

