"""Preprocessing pipeline (kept inside the model so predict-time == train-time)."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from . import config


def zeros_to_nan(X: pd.DataFrame) -> pd.DataFrame:
    """Treat physiologically impossible zeros as missing values."""
    X = X.copy()
    for col in config.ZERO_MEANS_MISSING:
        X[col] = X[col].replace(0, np.nan)
    return X


def build_preprocessor() -> Pipeline:
    numeric = SimpleImputer(strategy="median", add_indicator=True)  # indicator keeps "was missing" signal
    categorical = OneHotEncoder(handle_unknown="ignore")

    column_tf = ColumnTransformer(
        transformers=[
            ("num", numeric, config.NUMERIC_FEATURES),
            ("cat", categorical, config.CATEGORICAL_FEATURES),
            ("bin", "passthrough", config.BINARY_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("clean", FunctionTransformer(zeros_to_nan, feature_names_out="one-to-one")),
        ("columns", column_tf),
    ])
