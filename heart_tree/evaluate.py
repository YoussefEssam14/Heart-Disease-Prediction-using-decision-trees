"""Metrics, tree text/plots, feature importances."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.tree import export_text, plot_tree

from .model import feature_names, is_single_tree


def compute_metrics(pipeline, X, y) -> dict:
    pred = pipeline.predict(X)
    proba = pipeline.predict_proba(X)[:, 1]
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred),
        "recall": recall_score(y, pred),   # sensitivity: key for medical screening
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
    }


def text_report(pipeline, X, y) -> str:
    return classification_report(y, pipeline.predict(X), target_names=["Normal", "HeartDisease"])


def importances(pipeline) -> pd.DataFrame:
    clf = pipeline.named_steps["clf"]
    return (pd.DataFrame({"feature": feature_names(pipeline), "importance": clf.feature_importances_})
            .sort_values("importance", ascending=False).reset_index(drop=True))


def tree_rules(pipeline, max_depth: int = 4) -> str:
    clf = pipeline.named_steps["clf"]
    return export_text(clf, feature_names=feature_names(pipeline), max_depth=max_depth)


def save_plots(pipeline, X_test, y_test, out_dir) -> None:
    ConfusionMatrixDisplay.from_predictions(y_test, pipeline.predict(X_test), cmap="Blues")
    plt.title("Confusion matrix (test set)")
    plt.savefig(out_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    imp = importances(pipeline).head(10).iloc[::-1]
    plt.figure(figsize=(7, 4))
    plt.barh(imp["feature"], imp["importance"])
    plt.title("Top feature importances")
    plt.savefig(out_dir / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()

    if is_single_tree(pipeline):  # a forest / boosted model has no single tree to draw
        clf = pipeline.named_steps["clf"]
        plt.figure(figsize=(18, 9))
        plot_tree(clf, feature_names=feature_names(pipeline), class_names=["Normal", "Disease"],
                  filled=True, rounded=True, max_depth=3, fontsize=8)
        plt.savefig(out_dir / "tree.png", dpi=150, bbox_inches="tight")
        plt.close()
