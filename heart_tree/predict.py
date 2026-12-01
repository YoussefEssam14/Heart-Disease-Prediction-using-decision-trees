"""Inference on new patients."""
import pandas as pd

from . import config, data, model


def predict_df(pipeline, df: pd.DataFrame) -> pd.DataFrame:
    data.validate(df)
    X = df[config.FEATURES]
    out = df.copy()
    out["probability"] = pipeline.predict_proba(X)[:, 1].round(3)
    out["prediction"] = pipeline.predict(X)
    return out


def predict_csv(model_path, csv_path) -> pd.DataFrame:
    return predict_df(model.load(model_path), pd.read_csv(csv_path))
