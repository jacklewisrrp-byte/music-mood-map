"""Log all result files to MLflow (local SQLite store)."""
import json

import mlflow

from src.data import RESULTS, ROOT


def flatten(obj, prefix=""):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from flatten(value, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(obj, (int, float)):
        yield prefix, float(obj)
    elif isinstance(obj, list) and all(isinstance(v, (int, float)) for v in obj):
        for i, value in enumerate(obj):
            yield f"{prefix}.{i}", float(value)


def main():
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("music-mood-map")
    for path in sorted(RESULTS.glob("*.json")):
        with mlflow.start_run(run_name=path.stem):
            mlflow.log_param("seeds", "0-4")
            mlflow.log_metrics(dict(flatten(json.loads(path.read_text()))))
            mlflow.log_artifact(str(path))


if __name__ == "__main__":
    main()
