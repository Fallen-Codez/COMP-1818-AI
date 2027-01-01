"""Serve the Crop Cluster Explorer and its trained-model prediction API."""

import argparse
import csv
import json
import math
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEB_ROOT = Path(__file__).resolve().parent
FIELDS = ("oat_107", "oat_176")
STAGES = ("baseline", "tuned")
FEATURES = ("ndvi", "ndmi")


class ClusterExplorer:
    """Load the bundled K-means models and expose field summaries/predictions."""

    def __init__(self):
        static_data = WEB_ROOT / "data" / "fields.json"
        try:
            with static_data.open(encoding="utf-8") as data_file:
                metadata = json.load(data_file)
                schema_version = (
                    metadata.get("schema_version")
                    if isinstance(metadata, dict)
                    else None
                )
        except (OSError, json.JSONDecodeError):
            schema_version = None
        if schema_version != 1:
            if __package__:
                from .build_static import build
            else:
                from build_static import build

            build()

        try:
            import joblib
        except ImportError as exc:
            raise RuntimeError(
                "Web app dependencies are missing. Install "
                "ndvi_mz_mn3392g/requirements.txt first."
            ) from exc

        self.models = {}
        self.fields = {}
        self.summaries = {}
        for field in FIELDS:
            path = PROJECT_ROOT / "data" / "gold_features" / f"{field}_gold.csv"
            with path.open(newline="", encoding="utf-8") as feature_file:
                reader = csv.DictReader(feature_file)
                rows = [
                    {
                        "ndvi": float(row["ndvi"]),
                        "ndmi": float(row["ndmi"]),
                    }
                    for row in reader
                ]
            if not rows:
                raise ValueError(f"No feature rows found for {field}: {path}")
            self.fields[field] = rows

            for stage in STAGES:
                model_path = (
                    PROJECT_ROOT / "models" / field / f"kmeans_{stage}.joblib"
                )
                if not model_path.is_file():
                    raise FileNotFoundError(
                        f"Missing trained model {model_path}. Run main.py first."
                    )
                artifact = joblib.load(model_path)
                if not isinstance(artifact, dict) or "model" not in artifact:
                    raise ValueError(f"Unexpected trained model format: {model_path}")
                self.models[field, stage] = artifact

    def _predictions(self, field, stage, values):
        artifact = self.models[field, stage]
        model_values = values
        scaler = artifact.get("scaler")
        if scaler is not None:
            model_values = scaler.transform(values)
        return artifact["model"].predict(model_values)

    def summary(self, field, stage):
        cached = self.summaries.get((field, stage))
        if cached is not None:
            return cached
        rows = self.fields[field]
        labels = self._predictions(
            field, stage, [[row[name] for name in FEATURES] for row in rows]
        )
        groups = defaultdict(list)
        for row, label in zip(rows, labels):
            groups[int(label)].append(row)

        clusters = []
        for label in sorted(groups):
            members = groups[label]
            clusters.append(
                {
                    "id": label,
                    "count": len(members),
                    "ndvi_mean": sum(row["ndvi"] for row in members) / len(members),
                    "ndmi_mean": sum(row["ndmi"] for row in members) / len(members),
                }
            )

        stride = max(1, math.ceil(len(rows) / 500))
        points = [
            {"ndvi": row["ndvi"], "ndmi": row["ndmi"], "cluster": int(labels[index])}
            for index, row in enumerate(rows)
            if index % stride == 0
        ]
        summary = {"field": field, "model": stage, "pixels": len(rows),
                   "clusters": clusters, "points": points}
        self.summaries[field, stage] = summary
        return summary

    def predict(self, field, stage, ndvi, ndmi):
        label = int(self._predictions(field, stage, [[ndvi, ndmi]])[0])
        profile = next(
            cluster for cluster in self.summary(field, stage)["clusters"]
            if cluster["id"] == label
        )
        return {"cluster": label, "profile": profile}


def valid_choice(value, choices, name):
    if value not in choices:
        raise ValueError(f"Choose a valid {name}.")
    return value


def parse_features(payload):
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object.")
    values = []
    for name in FEATURES:
        value = payload.get(name)
        if isinstance(value, bool):
            raise ValueError(f"{name.upper()} must be a number between -1 and 1.")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{name.upper()} must be a number between -1 and 1."
            ) from exc
        if not math.isfinite(number) or not -1 <= number <= 1:
            raise ValueError(f"{name.upper()} must be a number between -1 and 1.")
        values.append(number)
    return values


def create_handler(explorer):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, body, content_type="application/json; charset=utf-8"):
            encoded = body if isinstance(body, bytes) else body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(encoded)

        def _json(self, status, body):
            self._send(status, json.dumps(body, allow_nan=False))

        def _choices(self, query):
            field = valid_choice(
                query.get("field", [None])[0], FIELDS, "study field"
            )
            stage = valid_choice(
                query.get("model", [None])[0], STAGES, "model"
            )
            return field, stage

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/api/field":
                try:
                    field, stage = self._choices(parse_qs(parsed.query))
                    self._json(200, explorer.summary(field, stage))
                except ValueError as exc:
                    self._json(400, {"error": str(exc)})
                return

            if parsed.path == "/data/fields.json":
                path = WEB_ROOT / "data" / "fields.json"
                if path.is_file():
                    self._send(
                        200, path.read_bytes(), "application/json; charset=utf-8"
                    )
                else:
                    self._json(404, {"error": "Static field data has not been built."})
                return

            asset = "index.html" if parsed.path == "/" else parsed.path.lstrip("/")
            if asset not in {"index.html", "app.js", "styles.css"}:
                self._json(404, {"error": "Not found."})
                return
            path = WEB_ROOT / asset
            content_type = {
                ".html": "text/html; charset=utf-8",
                ".js": "text/javascript; charset=utf-8",
                ".css": "text/css; charset=utf-8",
            }[path.suffix]
            self._send(200, path.read_bytes(), content_type)

        def do_POST(self):
            if urlparse(self.path).path != "/api/predict":
                self._json(404, {"error": "Not found."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 4096:
                    raise ValueError("Request body must be between 1 and 4096 bytes.")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("Expected a JSON object.")
                field = valid_choice(payload.get("field"), FIELDS, "study field")
                stage = valid_choice(payload.get("model"), STAGES, "model")
                ndvi, ndmi = parse_features(payload)
                self._json(
                    200, explorer.predict(field, stage, ndvi, ndmi)
                )
            except (ValueError, json.JSONDecodeError) as exc:
                self._json(400, {"error": str(exc)})

        def log_message(self, fmt, *args):
            print(f"{self.address_string()} - {fmt % args}")

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    explorer = ClusterExplorer()
    server = ThreadingHTTPServer((args.host, args.port), create_handler(explorer))
    print(f"Crop Cluster Explorer listening on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
