"""Pure-NumPy forward pass of our PPO-trained actor network (Stable-Baselines3 MlpPolicy, Tanh layers).

Input = the official 112-value V2 observation, plus (for networks trained with them) 3 extra
numbers read directly from the same observation: the drone's own altitude and x / y position,
scaled to [-1, 1]. The official encoding clips altitude at 10 m and leaves out x / y, and the map
edge is a hard failure, so the network gets them as plain inputs. They are inputs, not rules.

Output = 10 values: 6 task preferences, the HOLD preference, speed, turn, climb. This is the
network's deterministic output (the mean of the learned policy), clipped to [-1, 1]. There are no
hand-written rules: the official adapter then picks the pending task with the highest preference
(or HOLD) and passes speed / turn / climb to the drone.

This file is used both in training (rl/env.py imports extra_features) and in the submission, so the
inputs are computed by the same code in both places.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

OFFICIAL_INPUTS = 112
EXTRA_INPUTS = 3
MAP_SIZE_X = 240.0     # configs/public_eval.yaml simulation.map_size_x
MAP_SIZE_Y = 180.0     # configs/public_eval.yaml simulation.map_size_y
MAX_ALTITUDE = 25.0    # configs/public_eval.yaml simulation.drone.max_altitude


def extra_features(observation: Mapping[str, Any]) -> np.ndarray:
    """Altitude, x and y of the drone, each scaled to [-1, 1] (from the participant observation)."""
    x, y, z = (float(v) for v in observation["drone"]["position"])
    values = np.asarray(
        [2.0 * z / MAX_ALTITUDE - 1.0, 2.0 * x / MAP_SIZE_X - 1.0, 2.0 * y / MAP_SIZE_Y - 1.0],
        dtype=np.float32,
    )
    return np.clip(values, -1.0, 1.0)


def load_params(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(path)) as data:
        return {key: data[key].astype(np.float32) for key in data.files}


def input_size(params: dict[str, np.ndarray]) -> int:
    return int(params["W0"].shape[0])


def policy_action(params: dict[str, np.ndarray], observation: np.ndarray) -> np.ndarray:
    hidden = np.asarray(observation, dtype=np.float32).reshape(-1)
    layer = 0
    while f"W{layer}" in params:
        hidden = np.tanh(hidden @ params[f"W{layer}"] + params[f"b{layer}"])
        layer += 1
    mean = hidden @ params["Wa"] + params["ba"]
    return np.clip(mean, -1.0, 1.0).astype(np.float32)
