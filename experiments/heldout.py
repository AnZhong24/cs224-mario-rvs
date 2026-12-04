"""Paired offline learning curves on 3-2 and 8-1 with identical collection budgets."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
from zipfile import ZipFile

from baseline.mario_env import StageTracker, make_env
from rvs.policy import load_policy
from rvs.training import fit

ORDER = ("single_1-1", "single_1-2", "single_2-1", "single_4-1", "single_5-1", "game_1-1")
BUDGETS = (4000, 12000, 18000, 25000, 50000)
SEEDS = (1301, 1302, 1303)
STAGES = ("3-2", "8-1")


def select_data(archive, seed, cap):
    shards = {}
    spent = 0
    for name in ORDER:
        key = f"{seed}/{name}"
        record = json.loads(archive.read(key + ".json"))
        search = sum(item["calls"] for item in record["search"])
        cost = search + record["anchor"] + record["solved_actions"] + record["decisions"]
        if spent + cost > cap:
            break
        spent += cost
        shards[key + ".npz"] = record["sha256"]
    return spent, shards


def play(env, policy, delay):
    obs, info = env.reset(seed=69000 + delay)
    tracker = StageTracker(info)
    tracker.update(info)
    start = tracker.max_x
    furthest = start
    policy.reset()
    trace = bytearray()
    for tick in range(1400):
        action = 0 if tick < delay else policy.act(obs)
        trace.append(action)
        obs, _, end, cut, info = env.step(action)
        tracker.update(info)
        furthest = max(furthest, tracker.max_x)
        if end or cut or tracker.cleared:
            break
    return dict(
        delay=delay,
        distance=furthest - start,
        flag=int(bool(tracker.cleared)),
        steps=len(trace),
        trace=sha256(trace).hexdigest(),
    )


def run(task):
    seed, cap, method = task
    with ZipFile("datasets/heldout-training.zip") as archive:
        spent, shards = select_data(archive, seed, cap)
        model = fit(archive, shards, method)
        digest = sha256(model).hexdigest()
        if cap == BUDGETS[-1]:
            expected = json.loads(archive.read(f"{seed}/models.json"))[method]
            assert digest == expected, (seed, method, digest, expected)
    policy = load_policy(BytesIO(model))
    levels = {}
    for stage in STAGES:
        env = make_env(stage, one_stage=True, actions=policy.actions, shaped=False)
        try:
            levels[stage] = [play(env, policy, delay) for delay in range(0, 31, 3)]
        finally:
            env.close()
    return dict(
        seed=seed,
        cap=cap,
        steps_used=spent,
        method=method,
        shards=list(shards),
        model_sha256=digest,
        levels=levels,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("build/heldout.json"))
    args = parser.parse_args()
    tasks = list(product(SEEDS, BUDGETS, ("rvs", "double_q")))
    tasks.extend((seed, BUDGETS[-1], "bc") for seed in SEEDS)
    with ProcessPoolExecutor(args.workers) as pool:
        records = list(pool.map(run, tasks))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(records, indent=2) + "\n")
