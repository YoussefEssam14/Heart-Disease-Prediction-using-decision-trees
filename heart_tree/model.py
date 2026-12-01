import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from . import config
from .preprocessing import build_preprocessor


def make_estimator(name:str,**params):
    rs = config.RANDOM_SEED
    if name == "tree":
        return DecisionTreeClassifier(random_state=rs,**params)
    if name == "rf":
        return RandomForestClassifier(random_state=rs,n_jobs = 1,**params)
    if name == "xgb":
        return XGBClassifier(random_state=rs,n_jobs=1,eval_metric="logloss",**params)
    raise ValueError(f"Unknown model: {name}")


def build_pipeline(model_name:str,**model_params) -> Pipeline:
    return Pipeline(
        [
            ("prep",build_preprocessor()),
            ("clf",make_estimator(model_name,**model_params))
        ]
    )

def tune(X_train,y_train,name:str="tree",scoring:str="roc_auc") -> GridSearchCV:
    cv = StratifiedKFold(n_splits=config.CV_FOLDS,shuffle=True,random_state=config.RANDOM_SEED)
    search = GridSearchCV(
        estimator=build_pipeline(name),
        param_grid=config.PARAM_GRIDS[name],
        scoring=scoring,
        cv=cv,
        n_jobs=-1,
        refit=True
    )
    return search.fit(X_train,y_train)

def feature_names(pipeline: Pipeline) -> list[str]:
    names = pipeline.named_steps["prep"].get_feature_names_out()
    return [n.split("__", 1)[-1] for n in names]

def is_single_tree(pipeline: Pipeline) -> bool:
    return isinstance(pipeline.named_steps["clf"], DecisionTreeClassifier)
def save(pipeline: Pipeline, path) -> None:
    joblib.dump(pipeline, path)


def load(path) -> Pipeline:
    return joblib.load(path)
