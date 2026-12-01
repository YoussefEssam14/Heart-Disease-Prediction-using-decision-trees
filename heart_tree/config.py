from pathlib import Path

RANDOM_SEED = 42
TEST_SIZE = 0.2

# CV folds are the number of parts the training data is split into during cross validation 
# Each fold is used as a validation set exactly once, and the model is trained n times
# How it works ?
# 1. Split the training data into k folds
# 2. For each fold i:
#    a. Train the model on the remaining k-1 folds
#    b. Evaluate the model on fold i
# 3. Average the evaluation metrics across all k folds
CV_FOLDS = 5

TARGET = "HeartDisease"


NUMERIC_FEATURES = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
CATEGORICAL_FEATURES = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
BINARY_FEATURES = ["FastingBS"]


FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES
ZERO_MEANS_MISSING = ["RestingBP", "Cholesterol"]

# Allowed values, used for validation.
ALLOWED_CATEGORIES = {
    "Sex": {"M", "F"},
    "ChestPainType": {"TA", "ATA", "NAP", "ASY"},
    "RestingECG": {"Normal", "ST", "LVH"},
    "ExerciseAngina": {"Y", "N"},
    "ST_Slope": {"Up", "Flat", "Down"},
}

MODEL_NAMES = ["tree", "rf", "xgb"] 

# PARAM_GRID is the list of hyperparameter values that GridSearchCV tries when tuning the decision tree.
#  Hyperparameters are settings you choose before training, as opposed to what the tree learns from the data.
#  The search tries every combination, scores each one with cross-validation, and keeps the best.
PARAM_GRIDS = {
    "tree": {
        "clf__criterion": ["gini", "entropy"],
        "clf__max_depth": [2, 3, 4, 5, 6, None],
        "clf__min_samples_leaf": [1, 5, 10, 20],
        "clf__ccp_alpha": [0.0, 0.005, 0.01, 0.02],
    },
    "rf": {
        "clf__n_estimators": [100, 300],
        "clf__max_depth": [4, 8, 16, None],
        "clf__min_samples_split": [2, 10, 30],
    },
    "xgb": {
        "clf__n_estimators": [100, 300],
        "clf__max_depth": [2, 3, 4, 6],
        "clf__learning_rate": [0.03, 0.1, 0.3],
    },
}
OUTPUT_DIR = Path("outputs")

def model_filename(name: str) -> str:
    return f"heart_{name}.joblib"

# --- paths ---
DATASET_URL = "https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction"
DATASET_PATH = Path("data/heart.csv")
ALL_DATA_PATHS = [
    DATASET_PATH,
    OUTPUT_DIR / "oof.csv",
    OUTPUT_DIR / "test_predictions.csv",
]