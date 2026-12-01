# Heart Disease Prediction -- Decision Tree / Random Forest / XGBoost App


## Setup
    pip install -r requirements.txt
    # put heart.csv from Kaggle in this folder

## Train one model (tree | rf | xgb)
    python main.py train --data heart.csv --model xgb
    python main.py train --data heart.csv --model tree --scoring recall

## Compare all three on the same split
    python main.py compare --data heart.csv


Outputs go to `outputs/<model>/`: model, metrics.json, feature_importance.csv/png, confusion_matrix.png
(plus tree_rules.txt and tree.png for the single decision tree). `compare` also writes `outputs/comparison.csv`.

## Predict
    python main.py predict --model-file outputs/xgb/heart_xgb.joblib --input new_patients.csv --output preds.csv
The input CSV needs the 11 feature columns (no HeartDisease).


## Layout
| File | Role |
|---|---|
| `config.py` | columns, paths, one hyperparameter grid per model |
| `data.py` | load, validate, split |
| `preprocessing.py` | zero→NaN, imputation (+missing flag), one-hot |
| `model.py` | model factory (tree/rf/xgb), GridSearchCV, save/load |
| `evaluate.py` | metrics, rules, plots, importances |
| `train.py` / `predict.py` | train, compare and predict workflows |
| `main.py` | CLI |



## Notes
- `Cholesterol == 0` (172 rows) and `RestingBP == 0` mean "not recorded", so they are imputed and a missing-indicator column is added.
- Preprocessing lives inside the sklearn Pipeline so training and inference can't drift apart.
- Tree depth and pruning (`ccp_alpha`) are tuned to limit overfitting on this small dataset.
- Not a medical device; for learning/research only.
