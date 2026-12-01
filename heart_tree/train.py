"""Training workflows: train one model, or compare all of them."""
import json
from pathlib import Path

import pandas as pd

from . import config, data, evaluate, model


def run(data_path, out_dir=config.OUTPUT_DIR, model_name: str = "tree",
        scoring: str = "roc_auc") -> dict:
    out_dir = Path(out_dir) / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    df = data.load_data(data_path)
    X_train, X_test, y_train, y_test = data.train_test(df)

    search = model.tune(X_train, y_train, model_name, scoring)
    best = search.best_estimator_

    results = {
        "model": model_name,
        "best_params": search.best_params_,
        f"cv_{scoring}": search.best_score_,
        "test_metrics": evaluate.compute_metrics(best, X_test, y_test),
    }

    model.save(best, out_dir / config.model_filename(model_name))
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2, default=str))
    evaluate.importances(best).to_csv(out_dir / "feature_importance.csv", index=False)
    if model.is_single_tree(best):
        (out_dir / "tree_rules.txt").write_text(evaluate.tree_rules(best))
    evaluate.save_plots(best, X_test, y_test, out_dir)

    results["report"] = evaluate.text_report(best, X_test, y_test)
    results["out_dir"] = out_dir
    return results
def compare(data_path, out_dir=config.OUTPUT_DIR, scoring: str = "roc_auc") -> pd.DataFrame:
    """Train every model on the same split and return a comparison table."""
    rows = []
    for name in config.MODEL_NAMES:
        res = run(data_path, out_dir, name, scoring)
        rows.append({"model": name, f"cv_{scoring}": res[f"cv_{scoring}"], **res["test_metrics"]})
    table = pd.DataFrame(rows).set_index("model").round(4)
    table.to_csv(Path(out_dir) / "comparison.csv")
    return table
