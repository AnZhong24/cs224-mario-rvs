"""Primitive-button player fitted on positive and negative Mario trajectories."""

import hashlib
from collections import deque

import numpy as np

ACTIONS = [
    ["NOOP"],
    ["right"],
    ["right", "A"],
    ["right", "B"],
    ["right", "A", "B"],
    ["A"],
    ["left"],
    ["down"],
]


def state_key(frame, history):
    return hashlib.blake2b(b"".join(history) + frame, digest_size=16).digest()


class Player:
    actions = ACTIONS

    def __init__(self, data):
        keys, frames = data["keys"], data["frames"]
        self.keys = {k.tobytes(): i for i, k in enumerate(keys)}
        self.buttons = data["buttons"]
        self.anchors = {k.tobytes() for k in data["anchors"]}
        self.entrances = {k.tobytes() for k in data["entrances"]}
        representatives = data["representatives"]
        self.seen = {frames[i].tobytes(): j for j, i in enumerate(representatives)}
        self.fallback = self.buttons[representatives]
        features = data["features"][representatives].astype(np.float32)
        features -= features.mean(axis=1, keepdims=True)
        self.features = features
        self.norms = np.einsum("ij,ij->i", features, features)
        self.reset()

    def reset(self):
        self.history = deque(maxlen=4)
        self.waiting = True
        self.waits = 0
        self.exact = self.queries = 0

    def act(self, obs):
        frame = hashlib.blake2b(np.ascontiguousarray(obs), digest_size=16).digest()
        if self.waiting:
            if frame in self.entrances and frame not in self.anchors and self.waits < 90:
                self.waits += 1
                return 0
            self.waiting = False
        state = self.keys.get(state_key(frame, self.history))
        self.queries += 1
        if state is not None:
            action = int(self.buttons[state])
            self.exact += 1
        else:
            idx = self.seen.get(frame)
            if idx is None:
                patch = (
                    obs[[1, 3], 8:]
                    .reshape(2, 14, 4, 21, 4)
                    .mean((2, 4))
                    .round()
                    .astype(np.float32)
                    .ravel()
                )
                patch -= patch.mean()
                idx = int(np.argmin(self.norms - 2 * (self.features @ patch)))
            action = int(self.fallback[idx])
        self.history.append(frame + bytes([action]))
        return action


def load_policy(path):
    with np.load(path, allow_pickle=False) as d:
        return Player(d)
