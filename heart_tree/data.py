""" Loading , validating and splitting the data"""
import pandas as pd
from sklearn.model_selection import train_test_split
from pandas import DataFrame
from . import config

def load_data(data_path:str) -> DataFrame:
    df = pd.read_csv(data_path)
    validate(df,require_target = True)
    return df

def validate(df:DataFrame,require_target:bool=False):
    required = list(config.FEATURES) + ([config.TARGET] if require_target else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing Required Columns {missing}")
    
    for col , allowed in config.ALLOWED_CATEGORIES.items():
        bad = set(df[col].dropna().unique()) - allowed
        if bad:
            raise ValueError(f"Column : {col} has unexpected values : {sorted(bad)}")

def split_xy(df:DataFrame):
    return df[config.FEATURES].copy() , df[config.TARGET].copy()


def train_test(df : DataFrame):
    X, y = split_xy(df)
    return train_test_split(
        X,
        y,
        test_size = config.TEST_SIZE,
        random_state = config.RANDOM_SEED,
        stratify = y
    )