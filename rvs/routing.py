"""Route entrance observations to the stage specialists fitted for one training seed."""

from collections import deque
from hashlib import blake2b
from io import BytesIO
from zipfile import ZipFile

import numpy as np

from .policy import ACTIONS, Player


class RosterPlayer:
    actions = ACTIONS

    def __init__(self, path, *, active_identification=True):
        self.path = path
        self.active_identification = active_identification
        self.entrances = {}
        self.probe_banks = {}
        self.specialists = {}
        with ZipFile(path) as archive:
            with np.load(BytesIO(archive.read("routing.npz"))) as data:
                self.templates = data["templates"].astype(np.float32)
                for frame, stage in zip(data["frames"], data["levels"], strict=True):
                    self.entrances.setdefault(frame.tobytes(), []).append(int(stage))
            if "identify.npz" in archive.namelist():
                with np.load(BytesIO(archive.read("identify.npz"))) as data:
                    for group, members in enumerate(data["groups"]):
                        stages = [int(value) for value in members if value >= 0]
                        bank = {}
                        for phase in range(int(data["nphases"])):
                            probe = (
                                bytes(data[f"p{group}_{phase}"]),
                                data[f"r{group}_{phase}"],
                                stages,
                            )
                            for frame in data[f"s{group}_{phase}"]:
                                bank.setdefault(frame.tobytes(), probe)
                        for stage in stages:
                            self.probe_banks[stage] = bank
        self.reset()

    def reset(self):
        self.player = None
        self.initial_stage = None
        self.probe = None
        self.tick = 0
        self.wait = 0
        self.history = deque(maxlen=4)

    def entrance_stage(self, key, obs):
        candidates = self.entrances.get(key) or list(range(len(self.templates)))
        if len(candidates) == 1:
            return candidates[0]
        errors = np.square(self.templates[candidates] - obs[-1]).mean((1, 2))
        return candidates[int(errors.argmin())]

    def act(self, obs):
        if self.player is not None:
            return self.player.act(obs)
        frame = blake2b(np.ascontiguousarray(obs), digest_size=16).digest()
        if self.initial_stage is None:
            self.initial_stage = self.entrance_stage(frame, obs)
        stage = self.initial_stage
        bank = self.probe_banks.get(stage)
        if bank is not None:
            if self.probe is None:
                self.probe = bank.get(frame)
                if self.probe is None and self.wait < 90:
                    self.wait += 1
                    return 0
            if self.probe is not None:
                prefix, references, stages = self.probe
                if self.tick < len(prefix):
                    button = prefix[self.tick]
                    self.tick += 1
                    self.history.append(frame + bytes([button]))
                    return button
                if self.active_identification:
                    error = np.square(references.astype(np.float32) - obs).mean((1, 2, 3))
                    stage = stages[int(error.argmin())]
        if stage not in self.specialists:
            with (
                ZipFile(self.path) as archive,
                np.load(BytesIO(archive.read(f"{stage}.npz"))) as data,
            ):
                self.specialists[stage] = Player(data)
        self.player = self.specialists[stage]
        self.player.reset()
        if bank is not None:
            self.player.waiting = False
            self.player.history.extend(self.history)
        return self.player.act(obs)


def load_policy(path):
    return RosterPlayer(path)
