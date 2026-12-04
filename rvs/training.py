"""Fit discrete RvS, behavior cloning, or fitted double Q on the same histories."""

from collections import deque
from hashlib import sha256
from io import BytesIO

import numpy as np

from .policy import ACTIONS, state_key


def transitions(archive, shards):
    """Restore the parent's four-step history before reading each forked trajectory."""
    indices, frames, features, arcs = {}, [], [], []
    entrances, anchors = set(), set()
    for name, digest in sorted(shards.items()):
        raw = archive.read(name)
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Training shard failed its checksum: {name}")
        with np.load(BytesIO(raw), allow_pickle=False) as shard:
            entrances.update(shard["entrance"].tolist())
            anchors.update(shard["anchor"].tolist())
            observations, buttons = shard["key"], shard["action"]
            rewards, patches = shard["reward"], shard["feature"]
            forks = {}
            for episode, (start, end) in enumerate(shard["episodes"]):
                # Two alternatives branch from the demonstrated trajectory every 32 steps.
                origin = (episode - 1) // 2 * 32 if episode else 0
                if episode and observations[start] != observations[origin]:
                    raise ValueError(f"Inconsistent branch in {name}, episode {episode}")
                history = deque(forks[origin] if episode else (), maxlen=4)
                states = []
                for t in range(start, end):
                    if episode == 0 and t % 32 == 0:
                        forks[t] = tuple(history)
                    frame = observations[t].tobytes()
                    key = state_key(frame, history)
                    if key not in indices:
                        indices[key] = len(frames)
                        frames.append(frame)
                        features.append(patches[t])
                    states.append(indices[key])
                    history.append(frame + bytes([buttons[t]]))
                returns = np.cumsum(rewards[start:end][::-1])[::-1]
                for offset, (state, successor) in enumerate(
                    zip(states, states[1:] + [-1], strict=True)
                ):
                    time = start + offset
                    arcs.append(
                        (
                            state,
                            int(buttons[time]),
                            float(rewards[time]),
                            successor,
                            returns[offset] >= 1,
                        )
                    )
    return (
        list(indices),
        frames,
        np.asarray(features),
        arcs,
        sorted(anchors),
        sorted(entrances),
    )


def double_q_scores(counts, pairs, rewards, successors, gamma=0.997):
    """Select successor actions online and evaluate them with the lagged target."""
    supported = counts > 0
    values = np.where(supported, 0.0, -np.inf)
    target = values.copy()
    alive = successors >= 0
    next_states = successors[alive]
    for update in range(1, 20001):
        labels = rewards.copy()
        labels[alive] += gamma * target[next_states, values.argmax(axis=1)[next_states]]
        totals = np.bincount(pairs, weights=labels, minlength=counts.size).reshape(counts.shape)
        values = totals / np.maximum(counts, 1)
        values[~supported] = -np.inf
        if update % 4 == 0:
            change = np.max(np.abs(values[supported] - target[supported]))
            target = values.copy()
            if change < 1e-9:
                return values
    raise RuntimeError("Fitted double Q did not converge")


def fit(archive, shards, method):
    keys, frames, features, arcs, anchors, entrances = transitions(archive, shards)
    states, actions, rewards, successors, successful = map(np.asarray, zip(*arcs, strict=True))
    shape = (len(keys), len(ACTIONS))
    pairs = states * len(ACTIONS) + actions
    counts = np.bincount(pairs, minlength=np.prod(shape)).reshape(shape)
    support = counts
    if method == "rvs":
        support = np.bincount(pairs, weights=successful, minlength=counts.size).reshape(shape)
        # The published player falls back to cloning on stages with no successful data.
        if not support.any():
            support = counts
        scores = support
    elif method == "bc":
        scores = counts
    elif method == "double_q":
        scores = double_q_scores(counts, pairs, rewards, successors)
    else:
        raise ValueError(f"Unknown learner: {method}")
    keep = np.flatnonzero(support.sum(axis=1) > 0)
    representatives = {}
    for index, state in enumerate(keep):
        frame = frames[state]
        quality = int(support[state].max())
        if frame not in representatives or quality > representatives[frame][0]:
            representatives[frame] = (quality, index)
    out = BytesIO()
    np.savez_compressed(
        out,
        keys=np.array([keys[i] for i in keep], dtype="V16"),
        frames=np.array([frames[i] for i in keep], dtype="V16"),
        features=features[keep],
        buttons=scores[keep].argmax(1).astype(np.uint8),
        representatives=np.array([i for _, i in representatives.values()]),
        anchors=np.array(anchors, dtype="V16"),
        entrances=np.array(entrances, dtype="V16"),
    )
    return out.getvalue()
