"""Check training exposure, paired budgets and frozen native replays without an emulator."""

import json
import unittest
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


class HeldoutEvidence(unittest.TestCase):
    def test_matched_source_records_and_final_replays(self):
        rows = json.loads((ROOT / "evidence/heldout-learning.json").read_text())
        by_key = {(r["seed"], r["cap"], r["method"]): r for r in rows}
        self.assertEqual(len(by_key), 33)
        with (
            ZipFile(ROOT / "datasets/heldout-training.zip") as training,
            ZipFile(ROOT / "evidence/controlled-episodes.zip") as archive,
        ):
            for row in rows:
                seed, method = row["seed"], row["method"]
                matched = by_key[seed, row["cap"], "double_q"]
                self.assertEqual(row["shards"], matched["shards"])
                self.assertEqual(row["steps_used"], matched["steps_used"])
                self.assertLessEqual(row["steps_used"], row["cap"])
                self.assertEqual(set(row["levels"]), {"3-2", "8-1"})
                for shard in row["shards"]:
                    self.assertNotIn("3-2", shard)
                    self.assertNotIn("8-1", shard)
                for level, episodes in row["levels"].items():
                    self.assertEqual([e["delay"] for e in episodes], list(range(0, 31, 3)))
                    if row["cap"] != 50000:
                        continue
                    models = json.loads(training.read(f"{seed}/models.json"))
                    self.assertEqual(row["model_sha256"], models[method])
                    previous = json.loads(archive.read(f"{seed}_{method}_{level}_test.json"))[
                        "episodes"
                    ]
                    self.assertEqual(
                        [(e["trace"], e["flag"], e["steps"]) for e in episodes],
                        [(e["trace"], e["success"], e["steps"]) for e in previous],
                    )
