import pytest 
from pydantic import ValidationError
from src.api import PatientData

def test_valid_patient_data(): 
    patient = PatientData(
        male=1, 
        age=45,
        currentSmoker=0,
        prevalentStroke=0, 
        prevalentHyp=0,
        diabetes=0, 
        sysBP=120.0,
        diaBP=80.0,
        glucose=95.0,
    )
    assert patient.age == 45
    assert patient.glucose == 95

def test_missing_optional_labs_default_to_none():
    patient = PatientData(
        male=0, 
        age=52,
        currentSmoker=1, 
        prevalentStroke=0,
        prevalentHyp=1,
        diabetes=0,
        sysBP=145.0,
        diaBP=92.0
    )
    assert patient.glucose is None 
    assert patient.BMI is None 

def test_age_type_rejected():
    with pytest.raises(ValidationError): 
        PatientData(
            male=1,
            age="twenty",
            currentSmoker=0, 
            prevalentStroke=0,
            prevalentHyp=0,
            diabetes=0,
            sysBP=120.0,
            diaBP=80.0
        )



        