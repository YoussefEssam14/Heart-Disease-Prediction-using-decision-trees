"""CLI entry point.

  python main.py train   --data heart.csv --model xgb      (tree | rf | xgb)
  python main.py compare --data heart.csv                  (all three, one table)
  python main.py predict --model-file outputs/xgb/heart_xgb.joblib --input new_patients.csv
"""
import argparse
from pathlib import Path

from heart_tree import config, predict, train


def main() -> None:
    p = argparse.ArgumentParser(description="Heart disease tree-model app")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="tune, evaluate and save one model")
    t.add_argument("--data", required=True, type=Path)
    t.add_argument("--model", choices=config.MODEL_NAMES, default="tree")
    t.add_argument("--out", default=config.OUTPUT_DIR, type=Path)
    t.add_argument("--scoring", default="roc_auc", help="roc_auc, recall, f1, accuracy...")

    c = sub.add_parser("compare", help="train tree, rf and xgb and compare them")
    c.add_argument("--data", required=True, type=Path)
    c.add_argument("--out", default=config.OUTPUT_DIR, type=Path)
    c.add_argument("--scoring", default="roc_auc")

    r = sub.add_parser("predict", help="score new patients from a CSV")
    r.add_argument("--model-file", required=True, type=Path)
    r.add_argument("--input", required=True, type=Path)
    r.add_argument("--output", type=Path, help="optional CSV to write predictions to")

    args = p.parse_args()

    if args.cmd == "train":
        res = train.run(args.data, args.out, args.model, args.scoring)
        print("Best params:", res["best_params"])
        print(f"CV {args.scoring}:", round(res[f"cv_{args.scoring}"], 4))
        print("Test metrics:", {k: round(v, 4) for k, v in res["test_metrics"].items()})
        print(res["report"])
        print(f"Artifacts saved to {res['out_dir']}/")
    elif args.cmd == "compare":
        print(train.compare(args.data, args.out, args.scoring).to_string())
        print(f"\nPer-model artifacts and comparison.csv saved to {args.out}/")
    else:
        out = predict.predict_csv(args.model_file, args.input)
        if args.output:
            out.to_csv(args.output, index=False)
            print(f"Wrote {args.output}")
        else:
            print(out.to_string(index=False))


if __name__ == "__main__":
    main()
