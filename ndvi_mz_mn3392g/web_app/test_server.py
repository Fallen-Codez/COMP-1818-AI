import json
import unittest
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from ndvi_mz_mn3392g.web_app.server import (
    ClusterExplorer,
    create_handler,
    parse_features,
)
from ndvi_mz_mn3392g.web_app.build_static import (
    PROJECT_ROOT,
    build_field_data,
    read_assignments,
)


class ThresholdModel:
    n_clusters = 2
    cluster_centers_ = [[0.2, -0.1], [0.8, 0.2]]

    def predict(self, values):
        return [int(row[0] >= 0.5) for row in values]


class ThresholdScaler:
    mean_ = [0.5, 0]
    scale_ = [0.25, 0.5]

    def transform(self, values):
        return [
            [(row[0] - self.mean_[0]) / self.scale_[0],
             (row[1] - self.mean_[1]) / self.scale_[1]]
            for row in values
        ]


class ClusterExplorerTests(unittest.TestCase):
    def make_explorer(self):
        explorer = ClusterExplorer.__new__(ClusterExplorer)
        explorer.fields = {
            "oat_107": [
                {"ndvi": 0.2, "ndmi": -0.1},
                {"ndvi": 0.8, "ndmi": 0.2},
            ]
        }
        explorer.models = {
            ("oat_107", "tuned"): {"model": ThresholdModel(), "scaler": None}
        }
        explorer.summaries = {}
        return explorer

    def test_summary_and_prediction_use_model_clusters(self):
        explorer = self.make_explorer()

        summary = explorer.summary("oat_107", "tuned")
        self.assertEqual(summary["pixels"], 2)
        self.assertEqual([cluster["count"] for cluster in summary["clusters"]], [1, 1])
        self.assertEqual(summary["points"][1]["cluster"], 1)
        self.assertIs(explorer.summary("oat_107", "tuned"), summary)
        self.assertEqual(explorer.predict("oat_107", "tuned", 0.9, 0.1)["cluster"], 1)

    def test_feature_values_must_be_finite_and_in_range(self):
        self.assertEqual(parse_features({"ndvi": "0.5", "ndmi": -0.25}), [0.5, -0.25])
        for payload in (
            {"ndvi": 1.1, "ndmi": 0},
            {"ndvi": float("nan"), "ndmi": 0},
            {"ndvi": True, "ndmi": 0},
            {"ndvi": "not-a-number", "ndmi": 0},
        ):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                parse_features(payload)

    def test_feature_payload_must_be_an_object(self):
        with self.assertRaises(ValueError):
            parse_features([])

    def test_static_export_preserves_trained_centers_and_scaler(self):
        rows = [
            {"ndvi": 0.2, "ndmi": -0.1, "row": 2, "col": 4},
            {"ndvi": 0.8, "ndmi": 0.2, "row": 3, "col": 5},
        ]
        data = build_field_data(
            rows,
            [0, 1],
            {"model": ThresholdModel(), "scaler": ThresholdScaler()},
            "oat_107",
            "kmeans",
            "tuned",
        )

        self.assertEqual(data["pixels"], 2)
        self.assertEqual([cluster["count"] for cluster in data["clusters"]], [1, 1])
        self.assertEqual(data["points"][1]["cluster"], 1)
        self.assertEqual(data["points"][1]["row"], 3)
        self.assertEqual(data["prediction"]["centers"], ThresholdModel.cluster_centers_)
        self.assertEqual(data["prediction"]["scaler"]["mean"], ThresholdScaler.mean_)

    def test_other_algorithms_keep_saved_assignments_for_map_comparison(self):
        rows = [
            {"ndvi": 0.2, "ndmi": -0.1, "row": 2, "col": 4},
            {"ndvi": 0.8, "ndmi": 0.2, "row": 3, "col": 5},
        ]
        data = build_field_data(
            rows, [0, 1], None, "oat_107", "gmm", "baseline"
        )

        self.assertEqual(data["prediction"]["kind"], "comparison-only")
        self.assertEqual([point["cluster"] for point in data["points"]], [0, 1])

    def test_checked_in_assignments_include_before_and_after_for_each_model(self):
        assignments = read_assignments(
            PROJECT_ROOT / "outputs" / "oat_107" / "10_clustered_pixels.csv",
            "oat_107",
        )
        for algorithm in ("kmeans", "fcm", "gmm"):
            for stage, expected_zones in (("baseline", 4), ("tuned", 3)):
                labels = [
                    label for (model, _, _), label in assignments.items()
                    if model == f"{algorithm}_{stage}"
                ]
                self.assertGreater(len(labels), 0)
                self.assertEqual(set(labels), set(range(expected_zones)))


class ExplorerHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.explorer = ClusterExplorer.__new__(ClusterExplorer)
        cls.explorer.fields = {
            "oat_107": [
                {"ndvi": 0.2, "ndmi": -0.1},
                {"ndvi": 0.8, "ndmi": 0.2},
            ]
        }
        cls.explorer.models = {
            ("oat_107", "tuned"): {"model": ThresholdModel(), "scaler": None}
        }
        cls.explorer.summaries = {}
        cls.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), create_handler(cls.explorer)
        )
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def test_serves_field_summary_and_static_page(self):
        with urlopen(f"{self.base_url}/api/field?field=oat_107&model=tuned") as response:
            summary = json.load(response)
        self.assertEqual(summary["pixels"], 2)
        with urlopen(self.base_url) as response:
            self.assertIn("Crop Cluster Explorer", response.read().decode())

    def test_prediction_and_invalid_payload(self):
        body = json.dumps(
            {"field": "oat_107", "model": "tuned", "ndvi": 0.8, "ndmi": 0.2}
        ).encode()
        request = Request(
            f"{self.base_url}/api/predict",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request) as response:
            self.assertEqual(json.load(response)["cluster"], 1)

        request = Request(
            f"{self.base_url}/api/predict",
            data=b"[]",
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(HTTPError) as error:
            urlopen(request)
        self.assertEqual(error.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
