"""Relearn visual identification probes from the original candidate routes and emulator."""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from hashlib import blake2b
from io import BytesIO
from zipfile import ZipFile

import numpy as np

from baseline.mario_env import make_env
from rvs.policy import ACTIONS


def fingerprint(obs):
    return blake2b(np.ascontiguousarray(obs), digest_size=16).digest()


def score(screens, steps):
    counts = Counter(map(fingerprint, screens))
    probabilities = np.array(list(counts.values())) / len(screens)
    return round(float(-sum(probabilities * np.log2(probabilities))), 8), -steps


def select_probe(candidates, seed):
    with ExitStack() as cleanup:
        envs, snapshots, starts = [], [], []
        for level, route in candidates.items():
            env = make_env(level, one_stage=True, actions=ACTIONS, shaped=False)
            cleanup.callback(env.close)
            obs, _ = env.reset(seed=seed)
            for _ in range(route["release"]):
                obs, _, end, cut, _ = env.step(0)
                if end or cut:
                    raise ValueError(f"Training release on {level} ended early")
            envs.append(env)
            snapshots.append(env.snapshot())
            starts.append(obs.copy())
        best = score(starts, 0)
        prefix, references = [], starts
        for route in candidates.values():
            for env, snapshot in zip(envs, snapshots, strict=True):
                env.restore(snapshot)
            for step, button in enumerate(route["buttons"], 1):
                outcomes = [env.step(button) for env in envs]
                if any(end or cut or info.get("flag_get") for _, _, end, cut, info in outcomes):
                    break
                screens = [result[0] for result in outcomes]
                rank = score(screens, step)
                if rank > best:
                    best, prefix = rank, route["buttons"][:step]
                    references = [s.copy() for s in screens]
                if len(set(map(fingerprint, screens))) == len(screens):
                    break
    return (
        np.array(prefix, dtype=np.uint8),
        np.stack(references),
        np.array(list(map(fingerprint, starts)), dtype="V16"),
    )


def verify_probes(seed):
    with ZipFile(f"datasets/seed-{seed}.zip") as archive:
        inputs = json.loads(archive.read("probe_inputs.json"))
        with np.load(BytesIO(archive.read("identify.npz"))) as expected:
            for group, cases in inputs.items():
                for phase_index, routes in enumerate(cases.values()):
                    outputs = select_probe(routes, seed)
                    for key, result in zip(("p", "r", "s"), outputs, strict=True):
                        np.testing.assert_array_equal(
                            result, expected[f"{key}{group}_{phase_index}"]
                        )
    print(f"All 18 probes, starting frames and reference screens match seed {seed}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", choices=(3601, 3602, 3603), type=int, default=3601)
    verify_probes(parser.parse_args().seed)
