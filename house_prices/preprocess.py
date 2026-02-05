# house_prices/preprocess.py
from typing import Dict, Any, List, Tuple
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

MODELS_DIR = os.path.join(
    os.path.dirname(__file__), "..", "models")
os.makedirs(
    MODELS_DIR, exist_ok=True)


def get_feature_lists(
    df: pd.DataFrame, target: str = "SalePrice"
) -> Tuple[List[str], List[str]]:
    """
    Return numeric and categorical
    feature lists (deterministic order).
    """
    numeric = df.select_dtypes(include=["number"]).columns.tolist()
    if target in numeric:
        numeric = [c for c in numeric if c != target]
    categorical = df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()
    return numeric, categorical


def fit_preprocessors(
    train_df: pd.DataFrame,
    numeric_cols: List[str],
    categorical_cols: List[str]
) -> Dict[str, Any]:
    """
    Fit imputers, scaler and encoder
    on training DataFrame and return them.
    """
    num_imputer = SimpleImputer(strategy="median")
    num_imputed_data = num_imputer.fit_transform(train_df[numeric_cols])

    scaler = StandardScaler()
    scaler.fit(num_imputed_data)

    cat_imputer = SimpleImputer(strategy="most_frequent")
    cat_imputed_data = cat_imputer.fit_transform(train_df[categorical_cols].astype(str))

    try:
        ohe = OneHotEncoder(
            sparse_output=False, handle_unknown="ignore")
    except TypeError:
        ohe = OneHotEncoder(
            sparse=False, handle_unknown="ignore")
    ohe.fit(cat_imputed_data)

    return {"num_imputer": num_imputer,
            "scaler": scaler,
            "cat_imputer": cat_imputer,
            "ohe": ohe}


def transform_features(df: pd.DataFrame,
                       numeric_cols: List[str],
                       categorical_cols: List[str],
                       fitted: Dict[str, Any]) -> pd.DataFrame:
    """
    Transform DataFrame using fitted preprocessors
    and return a DataFrame with deterministic column order.
    """
    num_imputer = fitted["num_imputer"]
    scaler = fitted["scaler"]
    cat_imputer = fitted["cat_imputer"]
    ohe = fitted["ohe"]

    num_arr = scaler.transform(
        num_imputer.transform(df[numeric_cols]))
    cat_arr = ohe.transform(
        cat_imputer.transform(df[categorical_cols].astype(str)))
    cat_cols = list(
        ohe.get_feature_names_out(categorical_cols))
    cols = list(numeric_cols) + cat_cols
    arr = np.hstack([num_arr, cat_arr])
    return pd.DataFrame(
        arr, columns=cols, index=df.index)


def save_object(obj: Any, fname: str) -> None:
    """Save object to models folder."""
    joblib.dump(obj, os.path.join(MODELS_DIR, fname))


def load_object(fname: str) -> Any:
    """Load object from models folder."""
    return joblib.load(os.path.join(MODELS_DIR, fname))