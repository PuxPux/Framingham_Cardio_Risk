# Framingham Cardio Risk Predictor

End-to-end clinical ML pipeline and containerized REST API predicting 10-year Coronary Heart Disease (CHD) risk using the Framingham Heart Study dataset.

## Model Evaluation (Stratified 80/20 Split)
- **RandomForestClassifier (Winner):** `0.6718` ROC-AUC
- **XGBClassifier:** `0.6688` ROC-AUC
- Missing clinical values handled leak-free via `SimpleImputer(strategy="median")` inside a Scikit-Learn `Pipeline`.

## Run with Docker
```bash
docker build -t framingham-api .
docker run -p 8000:8000 framingham-api
```
Then open `http://127.0.0.1:8000/docs` to test `POST /predict`.
