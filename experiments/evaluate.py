"""Replay the registered clean or missed-button starts on standalone Mario stages."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from baseline.mario_env import StageTracker, make_env
from rvs.routing import RosterPlayer


def episode(env, player, delay, missed):
    obs, info = env.reset(seed=835000 + delay)
    tracker = StageTracker(info)
    tracker.update(info)
    player.reset()
    presses = 0
    for tick in range(1400):
        action = 0 if tick < delay else player.act(obs)
        if action:
            presses += 1
            if presses == missed:
                action = 0
        obs, _, end, cut, info = env.step(action)
        tracker.update(info)
        if end or cut or tracker.cleared:
            break
    return {
        "delay": delay,
        "miss": missed,
        "flag": int(bool(tracker.cleared)),
        "steps": tick + 1,
    }


def evaluate_stage(item, checkpoint, fixed_stage, condition):
    stage, cases = item
    player = RosterPlayer(checkpoint, active_identification=not fixed_stage)
    env = make_env(stage, one_stage=True, actions=player.actions, shaped=False)
    try:
        return stage, [
            episode(env, player, delay, press if condition == "missed" else None)
            for delay, press in cases
        ]
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("build/rvs-3601.pt"))
    cases = json.loads(Path("evidence/confirmation-registration.json").read_text())["cases"]
    parser.add_argument("--stage", choices=cases)
    parser.add_argument("--condition", choices=("clean", "missed"), default="clean")
    parser.add_argument(
        "--fixed-stage",
        action="store_true",
        help="Keep the initial stage choice after the probe.",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, help="Write per-episode JSON.")
    args = parser.parse_args()
    selected = {args.stage: cases[args.stage]} if args.stage else cases
    run = partial(
        evaluate_stage,
        checkpoint=args.model,
        fixed_stage=args.fixed_stage,
        condition=args.condition,
    )
    with ProcessPoolExecutor(args.workers) as pool:
        rows = dict(pool.map(run, selected.items()))
    flags = sum(r["flag"] for stage in rows.values() for r in stage)
    count = sum(map(len, rows.values()))
    print(f"{flags}/{count} clears ({flags / count:.1%})")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=2) + "\n")
