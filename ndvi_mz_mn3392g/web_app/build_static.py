"""Export trained clustering models for the static GitHub Pages app."""

import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEB_ROOT = Path(__file__).resolve().parent
FIELDS = ("oat_107", "oat_176")
STAGES = ("baseline", "tuned")
ALGORITHMS = ("kmeans", "fcm", "gmm")
SCHEMA_VERSION = 1


def to_lists(values):
    if hasattr(values, "tolist"):
        return values.tolist()
    if isinstance(values, (list, tuple)):
        return [to_lists(value) for value in values]
    return float(values)


def build_field_data(rows, labels, artifact, field, algorithm, stage):
    if len(rows) != len(labels):
        raise ValueError(
            f"{field} {algorithm} {stage} has {len(labels)} labels for "
            f"{len(rows)} field pixels"
        )
    model = artifact.get("model") if artifact else None
    scaler = artifact.get("scaler") if artifact else None
    prediction = {"kind": "comparison-only"}

    if algorithm == "kmeans":
        if model is None:
            raise ValueError(f"Missing trained K-means model for {field} {stage}")
        centers = to_lists(model.cluster_centers_)
        cluster_count = len(centers)
        prediction = {
            "kind": "nearest",
            "centers": centers,
            "scaler": {
                "mean": to_lists(scaler.mean_) if scaler is not None else [0, 0],
                "scale": to_lists(scaler.scale_) if scaler is not None else [1, 1],
            },
        }
    else:
        cluster_count = max(labels) + 1

    clusters = []
    for label in range(cluster_count):
        members = [row for row, cluster in zip(rows, labels) if cluster == label]
        if not members:
            raise ValueError(f"{field} {algorithm} {stage} has an empty cluster {label}")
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
        "algorithm": algorithm,
        "model": stage,
        "pixels": len(rows),
        "clusters": clusters,
        "points": [
            {
                "ndvi": row["ndvi"],
                "ndmi": row["ndmi"],
                "row": row["row"],
                "col": row["col"],
                "cluster": label,
            }
            for row, label in zip(rows, labels)
        ],
        "prediction": prediction,
    }


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as feature_file:
        return [
            {
                "ndvi": float(row["ndvi"]),
                "ndmi": float(row["ndmi"]),
                "row": int(row["row"]),
                "col": int(row["col"]),
            }
            for row in csv.DictReader(feature_file)
        ]


def read_assignments(path, field):
    assignments = {}
    with path.open(newline="", encoding="utf-8") as assignment_file:
        for assignment in csv.DictReader(assignment_file):
            if assignment["field"] != field:
                continue
            key = (assignment["model"], int(assignment["row"]), int(assignment["col"]))
            assignments[key] = int(assignment["cluster"])
    return assignments


def build():
    try:
        import joblib
    except ImportError as exc:
        raise RuntimeError(
            "Static export needs joblib and scikit-learn. Install the "
            "project requirements before building."
        ) from exc

    result = {"schema_version": SCHEMA_VERSION}
    for field in FIELDS:
        rows = read_rows(
            PROJECT_ROOT / "data" / "gold_features" / f"{field}_gold.csv"
        )
        if not rows:
            raise ValueError(f"No feature rows found for {field}")

        assignment_path = PROJECT_ROOT / "outputs" / field / "10_clustered_pixels.csv"
        assignments = read_assignments(assignment_path, field)

        result[field] = {}
        for algorithm in ALGORITHMS:
            result[field][algorithm] = {}
            for stage in STAGES:
                model_name = f"{algorithm}_{stage}"
                labels = [
                    assignments[(model_name, row["row"], row["col"])]
                    for row in rows
                ]
                artifact = None
                if algorithm == "kmeans":
                    model_path = (
                        PROJECT_ROOT
                        / "models"
                        / field
                        / f"kmeans_{stage}.joblib"
                    )
                    artifact = joblib.load(model_path)
                    if not isinstance(artifact, dict) or "model" not in artifact:
                        raise ValueError(f"Unexpected trained model format: {model_path}")
                    scaler = artifact.get("scaler")
                    values = [[row["ndvi"], row["ndmi"]] for row in rows]
                    model_values = scaler.transform(values) if scaler is not None else values
                    model_labels = [int(label) for label in artifact["model"].predict(model_values)]
                    if model_labels != labels:
                        raise ValueError(
                            f"Saved {field} {stage} K-means model disagrees with "
                            "the checked-in cluster assignments"
                        )
                result[field][algorithm][stage] = build_field_data(
                    rows, labels, artifact, field, algorithm, stage
                )

    output = WEB_ROOT / "data" / "fields.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    print(f"Exported trained model results to {output}")


if __name__ == "__main__":
    build()
