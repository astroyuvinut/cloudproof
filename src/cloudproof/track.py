import argparse
import json
from pathlib import Path

import mlflow

from cloudproof.paths import data_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy finished training reports into an MLflow database.")
    parser.add_argument("--runs", type=Path, default=data_dir() / "runs")
    args = parser.parse_args()

    mlflow.set_tracking_uri(f"sqlite:///{(args.runs / 'mlflow.db').resolve().as_posix()}")
    for folder in sorted(path for path in args.runs.iterdir() if path.is_dir()):
        mlflow.set_experiment(folder.name)
        known = {run.info.run_name for run in mlflow.search_runs(output_format="list")}
        for path in sorted(folder.glob("*.json")):
            report = json.loads(path.read_text())
            if "config" not in report or report["name"] in known:
                continue
            with mlflow.start_run(run_name=report["name"]):
                mlflow.log_params(report["config"])
                mlflow.log_metrics({key: report[key] for key in ("valid_mean_iou", "seconds", "peak_memory_mb", "parameters")})
                for level, score in report["valid_iou"].items():
                    mlflow.log_metric("valid_iou_by_cloud", score, step=int(level))


if __name__ == "__main__":
    main()
