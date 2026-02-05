# house_prices/train.py
from typing import Dict
import pandas as pd
import numpy as np
import os
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from .preprocess import (
    get_feature_lists,
    fit_preprocessors,      
    transform_features,     
    save_object
)

MODELS_DIR = os.path.join(
    os.path.dirname(__file__), "..", "models")
os.makedirs(
    MODELS_DIR, exist_ok=True)


def _split_data(df: pd.DataFrame, target: str = "SalePrice"):
    """Split dataframe into X and y and train/test (no leakage)."""
    X = df.drop(columns=[target])
    y = df[target].values
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42)
    return (X_train.reset_index(drop=True),
            X_val.reset_index(drop=True), y_train, y_val)


def _train_model(X: pd.DataFrame, y: np.ndarray):
    """Train and return a fitted model."""
    model = Ridge(random_state=42)
    model.fit(X, y)
    return model


def build_model(data: pd.DataFrame) -> Dict[str, float]:
    """
    Orchestrate training:
      - splits data
      - fits preprocessors on train
      - transforms train/val
      - trains model
      - persists model and preprocessors
    Returns performance dict {'rmse': float}.
    """
    X_train, X_val, y_train, y_val = _split_data(data)
    numeric_cols, categorical_cols = get_feature_lists(
        pd.concat([X_train, X_val]), target="")
    fitted = fit_preprocessors(
        X_train, numeric_cols, categorical_cols)

    X_train_p = transform_features(
        X_train, numeric_cols, categorical_cols, fitted)
    X_val_p = transform_features(
        X_val, numeric_cols, categorical_cols, fitted)
    model = _train_model(X_train_p, y_train)
    save_object(fitted["num_imputer"], "num_imputer.joblib")
    save_object(fitted["scaler"], "scaler.joblib")
    save_object(fitted["cat_imputer"], "cat_imputer.joblib")
    save_object(fitted["ohe"], "ohe.joblib")
    save_object(numeric_cols, "numeric_cols.joblib")
    save_object(categorical_cols, "categorical_cols.joblib")
    save_object(model, "model.joblib")

    rmse = float(np.sqrt(
        mean_squared_error(y_val,
                           model.predict(X_val_p))))
    return {"rmse": rmse}