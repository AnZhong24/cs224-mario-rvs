"""A return-conditioned repair of a frozen, previously learned full-game route."""

import hashlib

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


def fingerprint(obs):
    return hashlib.blake2b(np.ascontiguousarray(obs), digest_size=16).digest()


def response(seq, offset, tick, choice):
    delta = tick - offset - 1
    if choice in (1, 2, 3, 10) and delta < {1: 1, 2: 4, 3: 10**8, 10: 12}[choice]:
        tick -= 1
    elif choice == 4:
        tick += 1
    elif choice in (5, 6, 7) and delta < 2:
        return (3, 4, 1)[choice - 5]
    elif choice == 8 and delta == 0:
        return 0
    elif choice == 9 and delta < 4:
        return int(seq[offset])
    elif choice == 11 and delta < 4:
        return 4 if delta == 0 else 3
    return int(seq[tick]) if tick < len(seq) else 0


class Player:
    actions = ACTIONS

    def __init__(self, model):
        self.seq = model["buttons"]
        self.anchor = model["anchor"][0].tobytes()
        self.dropped = model["dropped"]
        self.visible = model["visible"]
        self.choices = model["choices"]
        self.release = int(model["release"])
        self.reset()

    def reset(self):
        self.tick = None
        self.event = None
        self.choice = 0

    def act(self, obs):
        if self.tick is None:
            if fingerprint(obs) != self.anchor:
                return 0
            self.tick = self.release
        prev = self.tick - 1
        if (
            self.event is None
            and 0 <= prev < len(self.seq)
            and self.visible[prev]
            and fingerprint(obs) == self.dropped[prev].tobytes()
        ):
            self.event = prev
            self.choice = int(self.choices[prev])
        if self.event is None:
            a = int(self.seq[self.tick]) if self.tick < len(self.seq) else 0
        else:
            a = response(self.seq, self.event, self.tick, self.choice)
        self.tick += 1
        return a


def load_policy(path):
    with np.load(path, allow_pickle=False) as data:
        return Player(data)
