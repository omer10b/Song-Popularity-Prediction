import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from song_popularity.data import FEATURES, load_tracks
from song_popularity.model import train_and_evaluate


def example_tracks() -> pd.DataFrame:
    """Produce synthetic tracks with both labels and a single missing value."""
    sequence = np.arange(30)
    frame = pd.DataFrame({feature: (sequence + offset).astype(float) for offset, feature in enumerate(FEATURES)})
    frame.loc[3, "energy"] = np.nan
    return frame.assign(liked=sequence % 2)


class PipelineTests(unittest.TestCase):
    def test_knn_imputes_from_the_training_rows(self) -> None:
        frame = example_tracks()
        features, labels = frame.loc[:, list(FEATURES)], frame["liked"]
        training, _, _, _ = train_test_split(features, labels, test_size=0.4, random_state=1, stratify=labels)
        model, report = train_and_evaluate(
            features, labels, model="knn", seed=1, test_size=0.4, neighbors=5, max_depth=3,
        )
        np.testing.assert_allclose(model.named_steps["impute"].statistics_, training.mean())
        self.assertEqual(report["test_rows"], 12)
        self.assertIn("majority_baseline_accuracy", report)

    def test_missing_headers_and_invalid_labels_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tracks.csv"
            frame = example_tracks()
            frame.drop(columns="tempo").to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "missing columns: tempo"):
                load_tracks(path, labeled=True)
            frame.loc[0, "liked"] = 2
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "liked=0 and liked=1"):
                load_tracks(path, labeled=True)

    def test_loader_rejects_nonfinite_track_features(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tracks.csv"
            frame = example_tracks()
            frame.loc[0, "energy"] = np.inf
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "finite"):
                load_tracks(path, labeled=False)

    def test_train_and_predict_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, unseen, artifact = root / "tracks.csv", root / "new_tracks.csv", root / "model.joblib"
            tracks = example_tracks()
            tracks.to_csv(data, index=False)
            tracks.loc[:2, list(FEATURES)].to_csv(unseen, index=False)
            training = self.run_cli("train", "--csv", str(data), "--model-out", str(artifact))
            self.assertEqual(training.returncode, 0, training.stderr)
            self.assertEqual(json.loads(training.stdout)["model"], "random-forest")
            prediction = self.run_cli("predict", "--csv", str(unseen), "--artifact", str(artifact))
            self.assertEqual(prediction.returncode, 0, prediction.stderr)
            labels = json.loads(prediction.stdout)["liked"]
            self.assertEqual(len(labels), 3)
            self.assertTrue(set(labels).issubset({0, 1}))

    @staticmethod
    def run_cli(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "song_popularity", *args], capture_output=True, text=True, check=False,
        )
