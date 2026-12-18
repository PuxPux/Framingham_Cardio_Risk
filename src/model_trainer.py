import logging
import joblib
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier 
from sklearn.metrics import roc_auc_score

logging.basicConfig(level=logging.INFO)

def train_and_select_model(X_train, X_test, y_train, y_test): 
    neg_to_pos = float((y_train == 0).sum() / (y_train == 1).sum())

    candidates = {
        "RandomForest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(n_estimators=200, max_depth=6, class_weight="balanced", random_state=42))
        ]), 
        "XGBoost": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", XGBClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, scale_pos_weight=neg_to_pos, random_state=42))
        ])
    }
    
    best_score = 0.0
    best_name = ""
    best_model = None
    
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1] 
        score = roc_auc_score(y_test, probs)
        logging.info(f"{name} ROC-AUC: {score:.4f}")

        if score > best_score: 
            best_score = score
            best_name = name 
            best_model = pipe 

    joblib.dump(best_model, "models/chd_model.joblib")
    logging.info(f"Saved winner: {best_name} (ROC-AUC: {best_score:.4f})")
    return best_model

if __name__ == "__main__":
    from data_loader import load_and_split_data
    X_train, X_test, y_train, y_test = load_and_split_data("data/framingham.csv")
    train_and_select_model(X_train, X_test, y_train, y_test)