# house_prices/inference.py
import numpy as np
import pandas as pd
from .preprocess import load_object, transform_features


def make_predictions(input_data: pd.DataFrame) -> np.ndarray:
    """
    Load persisted preprocessors and model,
    transform input_data,
    and return predictions.

    No fitting occurs here; this function is for inference only.
    """
    numeric_cols = load_object("numeric_cols.joblib")
    categorical_cols = load_object("categorical_cols.joblib")
    num_imputer = load_object("num_imputer.joblib")
    scaler = load_object("scaler.joblib")
    cat_imputer = load_object("cat_imputer.joblib")
    ohe = load_object("ohe.joblib")
    model = load_object("model.joblib")

    fitted = {"num_imputer": num_imputer,
              "scaler": scaler,
              "cat_imputer": cat_imputer,
              "ohe": ohe}

    X_prepared = transform_features(
        input_data,
        numeric_cols,
        categorical_cols, fitted)
    
    preds = model.predict(X_prepared)

    return np.array(preds)