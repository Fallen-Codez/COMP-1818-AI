"""Export trained K-means artifacts for the static GitHub Pages app."""

import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEB_ROOT = Path(__file__).resolve().parent
FIELDS = ("oat_107", "oat_176")
STAGES = ("baseline", "tuned")
FEATURES = ("ndvi", "ndmi")


def build_field_data(rows, artifact, field, stage):
    model = artifact["model"]
    scaler = artifact.get("scaler")
    values = [[row[name] for name in FEATURES] for row in rows]
    model_values = scaler.transform(values) if scaler is not None else values
    labels = model.predict(model_values)

    clusters = []
    for label in range(model.n_clusters):
        members = [
            row for row, prediction in zip(rows, labels) if int(prediction) == label
        ]
        if not members:
            raise ValueError(f"{field} {stage} model contains an empty cluster {label}")
        clusters.append(
            {
                "id": label,
                "count": len(members),
                "ndvi_mean": sum(row["ndvi"] for row in members) / len(members),
                "ndmi_mean": sum(row["ndmi"] for row in members) / len(members),
            }
        )

    return {
        "field": field,
        "model": stage,
        "pixels": len(rows),
        "clusters": clusters,
        "points": [
            {
                "ndvi": row["ndvi"],
                "ndmi": row["ndmi"],
                "cluster": int(label),
            }
            for row, label in zip(rows, labels)
        ],
        "centers": [
            [float(value) for value in center]
            for center in model.cluster_centers_
        ],
        "scaler": {
            "mean": [float(value) for value in scaler.mean_]
            if scaler is not None
            else [0, 0],
            "scale": [float(value) for value in scaler.scale_]
            if scaler is not None
            else [1, 1],
        },
    }


def build():
    try:
        import joblib
    except ImportError as exc:
        raise RuntimeError(
            "Static export needs joblib and scikit-learn. Install the "
            "project requirements before building."
        ) from exc

    result = {}
    for field in FIELDS:
        feature_path = PROJECT_ROOT / "data" / "gold_features" / f"{field}_gold.csv"
        with feature_path.open(newline="", encoding="utf-8") as feature_file:
            rows = [
                {name: float(row[name]) for name in FEATURES}
                for row in csv.DictReader(feature_file)
            ]
        if not rows:
            raise ValueError(f"No feature rows found for {field}: {feature_path}")

        result[field] = {}
        for stage in STAGES:
            model_path = (
                PROJECT_ROOT / "models" / field / f"kmeans_{stage}.joblib"
            )
            artifact = joblib.load(model_path)
            if not isinstance(artifact, dict) or "model" not in artifact:
                raise ValueError(f"Unexpected trained model format: {model_path}")
            result[field][stage] = build_field_data(
                rows, artifact, field, stage
            )

    output = WEB_ROOT / "data" / "fields.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    print(f"Exported trained field models to {output}")


if __name__ == "__main__":
    build()
