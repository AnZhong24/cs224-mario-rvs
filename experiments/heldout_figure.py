"""Validate paired learning curves, plot both metrics and typeset final seed means."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.heldout import BUDGETS, SEEDS, STAGES, select_data

METHODS = {"rvs": ("RvS", "#00665e", "o"), "double_q": ("Fitted double Q", "#b74b21", "x")}


def render(path, destination):
    records = json.loads(path.read_text())
    index = {(r["seed"], r["cap"], r["method"]): r for r in records}
    expected = {(s, c, m) for s in SEEDS for c in BUDGETS for m in METHODS}
    expected |= {(s, BUDGETS[-1], "bc") for s in SEEDS}
    assert len(records) == len(index) and set(index) == expected
    with (
        ZipFile("datasets/heldout-training.zip") as data,
        ZipFile("evidence/controlled-episodes.zip") as prior,
    ):
        for (seed, cap, method), row in index.items():
            cost, shards = select_data(data, seed, cap)
            assert cost == row["steps_used"] <= cap and list(shards) == row["shards"]
            assert set(row["levels"]) == set(STAGES)
            for level, eps in row["levels"].items():
                assert [e["delay"] for e in eps] == list(range(0, 31, 3))
                assert all(e["distance"] >= 0 and e["flag"] in (0, 1) for e in eps)
                if cap == BUDGETS[-1]:
                    orig = json.loads(prior.read(f"{seed}_{method}_{level}_test.json"))["episodes"]
                    assert [(e["trace"], e["steps"], e["flag"]) for e in eps] == [
                        (e["trace"], e["steps"], e["success"]) for e in orig
                    ]
    destination.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(8.1, 4.0), layout="constrained", sharex=True)
    final = []
    for i, level in enumerate(STAGES):
        for j, metric in enumerate(("distance", "flag")):
            ax = axes[i, j]
            for method, (label, color, marker) in METHODS.items():
                series = [
                    [mean(e[metric] for e in index[s, c, method]["levels"][level]) for c in BUDGETS]
                    for s in SEEDS
                ]
                scale = 100 if metric == "flag" else 1
                for seed_series in series:
                    ax.plot(
                        [c / 1000 for c in BUDGETS],
                        [v * scale for v in seed_series],
                        color=color,
                        lw=0.8,
                        alpha=0.35,
                    )
                average = [mean(point) * scale for point in zip(*series, strict=True)]
                ax.plot(
                    [c / 1000 for c in BUDGETS],
                    average,
                    color=color,
                    lw=1.8,
                    marker=marker,
                    mfc="none",
                    label=label,
                    ms=7,
                )
            ax.set_title(
                f"{level}   {'Maximum x-distance' if metric == 'distance' else 'Level completion'}",
                loc="left",
                fontsize=10,
            )
            ax.set_ylabel("pixels" if metric == "distance" else "percent")
            if metric == "flag":
                ax.set_ylim(-4, 104)
                ax.set_yticks([0, 50, 100])
            ax.set_xticks([c / 1000 for c in BUDGETS])
            if i == 1:
                ax.set_xlabel("Training step cap (thousands)")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.2)
        for method, label in (("rvs", "RvS"), ("double_q", "Fitted double Q"), ("bc", "Cloning")):
            eps = [index[s, BUDGETS[-1], method]["levels"][level] for s in SEEDS]
            ds = [mean(e["distance"] for e in seed) for seed in eps]
            final.append(
                f"{level} & {label} & "
                + " & ".join(f"{x:.1f}" for x in ds)
                + f" & {mean(ds):.1f} $\\pm$ {stdev(ds):.1f} & {sum(e['flag'] for seed in eps for e in seed)}/33 "
                + r"\\"
            )
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.savefig(destination / "heldout-curve.pdf")
    plt.close(fig)
    (destination / "heldout-table.tex").write_text("\n".join(final) + "\n")
    print("\n".join(final))
    print(
        "Clears across all measured budgets:",
        Counter(
            {
                m: sum(
                    e["flag"]
                    for r in records
                    if r["method"] == m
                    for eps in r["levels"].values()
                    for e in eps
                )
                for m in METHODS
            }
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, default=Path("evidence/heldout-learning.json"))
    p.add_argument("--output", type=Path, default=Path("reports/source"))
    args = p.parse_args()
    render(args.records, args.output)
