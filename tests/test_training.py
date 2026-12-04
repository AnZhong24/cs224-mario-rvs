"""One recorded stage exercises forks, positive filtering, and both matched controls."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from rvs.training import fit


class TrainingRegression(unittest.TestCase):
    def test_each_learner_reproduces_archived_specialist(self):
        corpus = Path(__file__).resolve().parents[1] / "datasets/seed-3601.zip"
        with ZipFile(corpus) as archive:
            stage = json.loads(archive.read("manifest.json"))["1-1"]
            for method in ("rvs", "bc", "double_q"):
                with self.subTest(method=method):
                    model = fit(archive, stage["shards"], method)
                    self.assertEqual(sha256(model).hexdigest(), stage["models"][method])
