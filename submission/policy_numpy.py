"""Pure-NumPy forward pass of our PPO-trained actor network (Stable-Baselines3 MlpPolicy, Tanh layers).

observation (112 values) -> 10 values: 6 task preferences, the HOLD preference, speed, turn, climb.
This is the network's deterministic output (the mean of the learned policy), clipped to [-1, 1].
There are no hand-written rules: the official adapter then picks the pending task with the
highest preference (or HOLD) and passes speed / turn / climb to the drone.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_params(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(path)) as data:
        return {key: data[key].astype(np.float32) for key in data.files}


def policy_action(params: dict[str, np.ndarray], observation: np.ndarray) -> np.ndarray:
    hidden = np.asarray(observation, dtype=np.float32).reshape(-1)
    layer = 0
    while f"W{layer}" in params:
        hidden = np.tanh(hidden @ params[f"W{layer}"] + params[f"b{layer}"])
        layer += 1
    mean = hidden @ params["Wa"] + params["ba"]
    return np.clip(mean, -1.0, 1.0).astype(np.float32)
