"""Pure-NumPy forward pass of the progressive network (column 1 = Agent v8, column 2 = new), PPO-trained.

Used by the submission (agent.py). Mirrors rl/progressive.py; weights exported from PyTorch
(rl/progressive.py check_export compares them).

  column 1 = Agent v8's network (115 -> 256 -> 256 -> 10, Tanh), the very same computation as v8's
             submission (policy_numpy.policy_action before its final clip)
  column 2 = learned encoder (LiDAR, task blocks [+ attention], drone state, lateral connections from
             column 1's two hidden layers) -> GRU memory (reset to zero at every new episode) -> 10 values
  output   = clip(column 1 + column 2, -1, 1): 6 task preferences, HOLD, speed, turn, climb.
The official adapter then picks the pending task with the highest preference and passes the commands on.
There is no hand-written navigation, task-selection, battery or safety rule anywhere.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

N_RAYS = 32
N_TASKS = 6
TASK_FEATURES = 11
TASKS_START = 43
OFFICIAL_INPUTS = 112
EXTRA_INPUTS = 3
INPUTS = OFFICIAL_INPUTS + EXTRA_INPUTS
MAP_SIZE_X = 240.0     # configs/public_eval.yaml simulation.map_size_x
MAP_SIZE_Y = 180.0     # configs/public_eval.yaml simulation.map_size_y
MAX_ALTITUDE = 25.0    # configs/public_eval.yaml simulation.drone.max_altitude


def extra_features(observation: Mapping[str, Any]) -> np.ndarray:
    """Altitude, x and y of the drone from the participant observation, each scaled to [-1, 1]."""
    x, y, z = (float(v) for v in observation["drone"]["position"])
    values = np.asarray(
        [2.0 * z / MAX_ALTITUDE - 1.0, 2.0 * x / MAP_SIZE_X - 1.0, 2.0 * y / MAP_SIZE_Y - 1.0],
        dtype=np.float32,
    )
    return np.clip(values, -1.0, 1.0)


def _linear(p: Mapping[str, np.ndarray], name: str, x: np.ndarray) -> np.ndarray:
    return x @ p[name + ".weight"].T + p[name + ".bias"]


def _circular_conv(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, stride: int) -> np.ndarray:
    """Same as torch.nn.Conv1d(padding=K//2, padding_mode='circular'). x: (N, Cin, L)."""
    n, c_in, length = x.shape
    c_out, _, k = weight.shape
    pad = k // 2
    l_out = (length + 2 * pad - k) // stride + 1
    index = (np.arange(l_out)[:, None] * stride + np.arange(k)[None, :] - pad) % length
    patches = x[:, :, index].transpose(0, 2, 1, 3).reshape(n, l_out, c_in * k)
    out = patches @ weight.reshape(c_out, c_in * k).T + bias
    return out.transpose(0, 2, 1)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def base_forward(p: Mapping[str, np.ndarray], obs: np.ndarray):
    """Column 1 = Agent v8: identical operations to v8's policy_numpy.policy_action (before its clip).
    Returns the 10 means and both hidden layers (for the lateral connections). Computed one observation
    VECTOR at a time, like v8's submission: a 1-row matrix product can round differently (~1e-7)."""
    means, h1s, h2s = [], [], []
    for row in obs:
        h1 = np.tanh(row @ p["W0"] + p["b0"])
        h2 = np.tanh(h1 @ p["W1"] + p["b1"])
        means.append(h2 @ p["Wa"] + p["ba"])
        h1s.append(h1)
        h2s.append(h2)
    return np.stack(means), np.stack(h1s), np.stack(h2s)


def encode(p, cfg, obs, h1, h2, prefix: str, lidar_kind: str, attention: bool) -> np.ndarray:
    lidar = obs[:, :N_RAYS]
    tasks = obs[:, TASKS_START:TASKS_START + N_TASKS * TASK_FEATURES].reshape(-1, N_TASKS, TASK_FEATURES)
    drone = np.concatenate([obs[:, 32:43], obs[:, 109:115]], axis=1)
    if lidar_kind == "conv":
        x = np.maximum(_circular_conv(lidar[:, None, :], p[prefix + "l1.weight"], p[prefix + "l1.bias"], 1), 0.0)
        x = np.maximum(_circular_conv(x, p[prefix + "l2.weight"], p[prefix + "l2.bias"], 2), 0.0)
        lid = np.tanh(_linear(p, prefix + "l3", x.reshape(x.shape[0], -1)))
    else:
        lid = np.tanh(_linear(p, prefix + "l3", lidar))
    t = np.tanh(_linear(p, prefix + "t2", np.tanh(_linear(p, prefix + "t1", tasks))))
    if attention:
        n, m, d = t.shape
        heads = int(cfg["heads"])
        dh = d // heads
        q, k, v = _linear(p, prefix + "qkv", t).reshape(n, m, 3, heads, dh).transpose(2, 0, 3, 1, 4)
        scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(np.float32(dh))
        scores = scores - scores.max(axis=-1, keepdims=True)
        weights = np.exp(scores)
        weights = weights / weights.sum(axis=-1, keepdims=True)
        o = (weights @ v).transpose(0, 2, 1, 3).reshape(n, m, d)
        e = t + _linear(p, prefix + "o", o)
        e = e + np.tanh(_linear(p, prefix + "ff", e))
    else:
        e = t
    parts = [lid, e.mean(axis=1), e.max(axis=1), np.tanh(_linear(p, prefix + "d1", drone))]
    if int(cfg["lateral"]):
        parts += [np.tanh(_linear(p, prefix + "u1", h1)), np.tanh(_linear(p, prefix + "u2", h2))]
    return np.tanh(_linear(p, prefix + "fuse", np.concatenate(parts, axis=1)))


def memory(p, kind: str, x: np.ndarray, h: np.ndarray, prefix: str) -> np.ndarray:
    """torch.nn.GRUCell (gate order r, z, n), or a plain tanh layer."""
    if kind != "gru":
        return np.tanh(_linear(p, prefix + "rnn", x))
    gi = x @ p[prefix + "rnn.weight_ih"].T + p[prefix + "rnn.bias_ih"]
    gh = h @ p[prefix + "rnn.weight_hh"].T + p[prefix + "rnn.bias_hh"]
    size = h.shape[1]
    r = _sigmoid(gi[:, :size] + gh[:, :size])
    z = _sigmoid(gi[:, size:2 * size] + gh[:, size:2 * size])
    n = np.tanh(gi[:, 2 * size:] + r * gh[:, 2 * size:])
    return (1.0 - z) * n + z * h


def actor_step(p, cfg, obs: np.ndarray, h: np.ndarray):
    """One deterministic step for a batch: returns (10 action values in [-1, 1], column-2 output, memory)."""
    base_mean, h1, h2 = base_forward(p, obs)
    x = encode(p, cfg, obs, h1, h2, "col.enc.", cfg["lidar"], bool(cfg["attention"]))
    h_new = memory(p, cfg["rnn"], x, h, "col.").astype(np.float32)
    delta = _linear(p, "r2", np.tanh(_linear(p, "r1", h_new)))
    mean = base_mean + delta
    return np.clip(mean, -1.0, 1.0).astype(np.float32), delta, h_new


def load(path: str | Path):
    with np.load(Path(path)) as data:
        cfg = json.loads(str(data["__config__"]))
        params = {key: data[key].astype(np.float32) for key in data.files if key != "__config__"}
    return params, cfg


class ProgressivePolicy:
    """Stateful deterministic policy: call reset() at the start of every episode."""

    def __init__(self, path: str | Path) -> None:
        self.params, self.cfg = load(path)
        self.h = np.zeros((1, int(self.cfg["hidden"])), dtype=np.float32)

    def reset(self) -> None:
        self.h = np.zeros_like(self.h)

    def act(self, vector: np.ndarray) -> np.ndarray:
        obs = np.asarray(vector, dtype=np.float32).reshape(1, INPUTS)
        action, _, self.h = actor_step(self.params, self.cfg, obs, self.h)
        return action[0]
