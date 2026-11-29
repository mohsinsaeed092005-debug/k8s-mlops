"""Export the production Iris random forest as a small Vercel-friendly JSON file."""

import argparse
import json
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "models" / "iris_vercel_forest.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=ROOT / "models" / "iris_best_model.joblib",
        help="Local scikit-learn Pipeline; ignored when --model-uri is supplied.",
    )
    parser.add_argument(
        "--model-uri",
        help="Optional MLflow model URI, for example models:/iris-model@production.",
    )
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5000")
    args = parser.parse_args()

    if args.model_uri:
        import mlflow
        import mlflow.sklearn

        mlflow.set_tracking_uri(args.tracking_uri)
        model = mlflow.sklearn.load_model(args.model_uri)
        source = args.model_uri
    else:
        model = joblib.load(args.model_path)
        source = str(args.model_path.relative_to(ROOT)) if args.model_path.is_relative_to(ROOT) else str(args.model_path)

    estimator = model.steps[-1][1] if hasattr(model, "steps") else model
    if not hasattr(estimator, "estimators_") or not hasattr(estimator, "classes_"):
        raise SystemExit("The selected model is not a fitted RandomForestClassifier pipeline.")

    trees = []
    for classifier in estimator.estimators_:
        tree = classifier.tree_
        trees.append(
            {
                "left": tree.children_left.tolist(),
                "right": tree.children_right.tolist(),
                "feature": tree.feature.tolist(),
                "threshold": tree.threshold.tolist(),
                "values": [node[0].tolist() for node in tree.value],
            }
        )

    try:
        from pipeline.features import FEATURE_COLUMNS
    except ImportError:
        FEATURE_COLUMNS = [
            "sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)",
            "sepal area (cm^2)", "petal area (cm^2)", "sepal ratio", "petal ratio",
            "total length (cm)", "total width (cm)",
        ]

    payload = {
        "source": source,
        "algorithm": type(estimator).__name__,
        "classes": estimator.classes_.tolist(),
        "features": FEATURE_COLUMNS,
        "trees": trees,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Exported {len(trees)} trees from {source} to {args.output}")


if __name__ == "__main__":
    main()
