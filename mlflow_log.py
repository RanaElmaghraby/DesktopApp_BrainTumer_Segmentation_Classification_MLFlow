import json
import mlflow
import pandas as pd
import onnx

from pathlib import Path

root = Path(__file__).parent
config = json.load(open(root / "runs.json", encoding="utf-8"))

mlflow.set_tracking_uri(config["tracking_uri"])
mlflow.set_experiment(config["experiment_name"])

# Log each model
for name, run in config["runs"].items():

    with mlflow.start_run(run_name=name):

        mlflow.log_params(run["params"])

        for csv in [config["overall_metrics_csv"],
                    config["per_class_metrics_csv"]]:

            path = root / "artifacts" / csv

            if not path.exists():
                continue

            df = pd.read_csv(path)

            for col in df.columns:
                prefix = next(
                    (p for p in run["metric_prefixes"]
                     if col.lower().replace(" ", "").startswith(
                         p.lower().replace(" ", ""))),
                    None
                )

                if not prefix:
                    continue

                metric = col.lower().replace(" ", "")[
                    len(prefix.replace(" ", "")):
                ]

                for i, row in df.iterrows():
                    value = pd.to_numeric(row[col], errors="coerce")

                    if pd.isna(value):
                        continue

                    if "Class" in df.columns:
                        cls = str(row["Class"]).lower()

                        if metric == "accuracy":
                            if i == 0:
                                mlflow.log_metric("accuracy", float(value))
                        else:
                            mlflow.log_metric(
                                f"{cls}_{metric}", float(value)
                            )
                    else:
                        mlflow.log_metric(metric, float(value))

        # Save models and curves
        for file in run["model_files"]:
            path = root / "models" / file

            if path.exists():
                mlflow.log_artifact(str(path), "models")

                if path.suffix == ".onnx":
                    mlflow.onnx.log_model(
                        onnx_model=onnx.load(
                            str(path), load_external_data=True
                        ),
                        name="onnx_model",
                        save_as_external_data=True
                    )

        for pattern in run["curve_patterns"]:
            for path in (root / "artifacts").glob(pattern):
                mlflow.log_artifact(str(path), "curves")


# Comparison
with mlflow.start_run(run_name="Models_Comparison"):

    for file in config["comparison_files"]:
        path = root / "artifacts" / file

        if path.exists():
            mlflow.log_artifact(str(path))

print("Done!")