"""Recompute the headline comparison and ablation from registered episode records."""

import json
from pathlib import Path
from zipfile import ZipFile

DATA = Path("evidence")


def main():
    cases = json.loads((DATA / "confirmation-registration.json").read_text())["cases"]
    summary = json.loads((DATA / "confirmation-summary.json").read_text())
    with ZipFile(DATA / "confirmation-episodes.zip") as records:
        for arm, results in summary["arms"].items():
            seeds = (0,) if arm == "supplied" else (3601, 3602, 3603)
            for condition, expected in results.items():
                clean = condition.endswith("_clean")
                levels = expected["by_level"]
                for stage, total in levels.items():
                    flags = 0
                    for seed in seeds:
                        row = json.loads(records.read(f"{seed}_{stage}_{arm}.json"))
                        episodes = [e for e in row["episodes"] if (e["miss"] is None) == clean]
                        assigned = [
                            (delay, None if clean else press) for delay, press in cases[stage]
                        ]
                        assert [(e["delay"], e["miss"]) for e in episodes] == assigned
                        flags += sum(e["flag"] for e in episodes)
                    assert flags == total
                assert sum(levels.values()) == expected["flags"]
                assert expected["attempts"] == sum(len(cases[lv]) for lv in levels) * len(seeds)
                print(f"{arm:12} {condition:16} {expected['flags']:4}/{expected['attempts']}")


if __name__ == "__main__":
    main()
