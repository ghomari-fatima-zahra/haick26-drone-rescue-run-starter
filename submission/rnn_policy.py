"""Pure-NumPy forward pass of the rl2 recurrent attention actor (trained with PPO, reinforcement learning).

This file is used in two places with the same code:
  * the submission (agent.py) runs RecurrentPolicy: the network alone chooses the task (or HOLD)
    and the speed / turn / climb commands. There is no hand-written navigation or safety rule.
  * training (rl2/env.py) imports extra_features, so the inputs are built identically.

Network (mirrors rl2/model.py, weights exported from PyTorch):
  LiDAR (32 rays)  -> 2 circular 1D convolutions -> 64
  6 task blocks    -> shared task encoder -> self-attention between tasks -> 6 task embeddings
  drone state      -> 64
  fusion -> GRU memory (hidden state kept between steps, reset at every new episode)
  task head: one score per task embedding + HOLD, masked by the official "pending" flag
  control head: speed / turn / climb from the memory + the embedding of the selected task
                (a Beta distribution per command in training)
Deterministic inference: the highest-scoring available choice and the mean of each control distribution.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

N_RAYS = 32
N_TASKS = 6
TASK_FEATURES = 11
PENDING_INDEX = 6          # inside one task block: 1.0 if the task is still pending
OFFICIAL_INPUTS = 112
EXTRA_INPUTS = 3
INPUTS = OFFICIAL_INPUTS + EXTRA_INPUTS
TASKS_START = 43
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
    patches = x[:, :, index]                                   # (N, Cin, Lout, K)
    patches = patches.transpose(0, 2, 1, 3).reshape(n, l_out, c_in * k)
    out = patches @ weight.reshape(c_out, c_in * k).T + bias   # (N, Lout, Cout)
    return out.transpose(0, 2, 1)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def encode(p: Mapping[str, np.ndarray], cfg: Mapping[str, Any], obs: np.ndarray, prefix: str):
    """obs (N, 115) -> fused features (N, H) and task embeddings (N, 6, D)."""
    lidar = obs[:, :N_RAYS]
    tasks = obs[:, TASKS_START:TASKS_START + N_TASKS * TASK_FEATURES].reshape(-1, N_TASKS, TASK_FEATURES)
    drone = np.concatenate([obs[:, 32:43], obs[:, 109:115]], axis=1)
    if cfg["lidar"] == "conv":
        x = np.maximum(_circular_conv(lidar[:, None, :], p[prefix + "l1.weight"], p[prefix + "l1.bias"], 1), 0.0)
        x = np.maximum(_circular_conv(x, p[prefix + "l2.weight"], p[prefix + "l2.bias"], 2), 0.0)
        lid = np.tanh(_linear(p, prefix + "l3", x.reshape(x.shape[0], -1)))
    else:
        lid = np.tanh(_linear(p, prefix + "l3", lidar))
    t = np.tanh(_linear(p, prefix + "t2", np.tanh(_linear(p, prefix + "t1", tasks))))
    if cfg["attention"]:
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
    ctx = np.concatenate([e.mean(axis=1), e.max(axis=1)], axis=1)
    dr = np.tanh(_linear(p, prefix + "d1", drone))
    fused = np.tanh(_linear(p, prefix + "fuse", np.concatenate([lid, ctx, dr], axis=1)))
    return fused, e


def recurrent(p: Mapping[str, np.ndarray], cfg: Mapping[str, Any], x: np.ndarray, h: np.ndarray,
              prefix: str) -> np.ndarray:
    """torch.nn.GRUCell (gate order r, z, n), or a plain tanh layer for the feedforward variant."""
    if cfg["rnn"] != "gru":
        return np.tanh(_linear(p, prefix + "rnn", x))
    gi = x @ p[prefix + "rnn.weight_ih"].T + p[prefix + "rnn.bias_ih"]
    gh = h @ p[prefix + "rnn.weight_hh"].T + p[prefix + "rnn.bias_hh"]
    size = h.shape[1]
    r = _sigmoid(gi[:, :size] + gh[:, :size])
    z = _sigmoid(gi[:, size:2 * size] + gh[:, size:2 * size])
    n = np.tanh(gi[:, 2 * size:] + r * gh[:, 2 * size:])
    return (1.0 - z) * n + z * h


def actor_step(p: Mapping[str, np.ndarray], cfg: Mapping[str, Any], obs: np.ndarray, h: np.ndarray):
    """One deterministic step for a batch. Returns (choice index 0..6, controls in [-1, 1], new hidden)."""
    fused, e = encode(p, cfg, obs, "actor.enc.")
    h_new = recurrent(p, cfg, fused, h, "actor.")
    n = obs.shape[0]
    e_all = np.concatenate([e, np.broadcast_to(p["hold"], (n, 1, e.shape[2]))], axis=1)       # (N, 7, D)
    joint = np.concatenate([np.broadcast_to(h_new[:, None, :], (n, N_TASKS + 1, h_new.shape[1])), e_all], axis=2)
    logits = _linear(p, "s2", np.tanh(_linear(p, "s1", joint)))[..., 0]                      # (N, 7)
    pending = obs[:, TASKS_START + PENDING_INDEX:TASKS_START + N_TASKS * TASK_FEATURES:TASK_FEATURES] > 0.5
    mask = np.concatenate([pending, np.ones((n, 1), dtype=bool)], axis=1)
    logits = np.where(mask, logits, -np.inf)
    choice = np.argmax(logits, axis=1)
    if cfg["cond_control"]:
        control_in = np.concatenate([h_new, e_all[np.arange(n), choice]], axis=1)
    else:
        control_in = h_new
    raw = _linear(p, "c2", np.tanh(_linear(p, "c1", control_in)))
    ab = 1.0 + np.logaddexp(0.0, raw)                       # softplus: Beta parameters alpha, beta >= 1
    alpha, beta = ab[:, :3], ab[:, 3:]
    return choice, 2.0 * alpha / (alpha + beta) - 1.0, h_new  # command = 2 * (Beta mean) - 1


def to_env_action(choice: int, controls: np.ndarray) -> np.ndarray:
    """10 official action values: +1 for the chosen task slot (or HOLD), -1 elsewhere, then the 3 commands.
    The official decoder picks the highest available preference, which is exactly the network's choice."""
    action = -np.ones(N_TASKS + 1 + 3, dtype=np.float32)
    action[int(choice)] = 1.0
    action[N_TASKS + 1:] = np.clip(controls, -1.0, 1.0)
    return action


def load(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with np.load(Path(path)) as data:
        cfg = json.loads(str(data["__config__"]))
        params = {key: data[key].astype(np.float32) for key in data.files if key != "__config__"}
    return params, cfg


class RecurrentPolicy:
    """Stateful deterministic policy: call reset() at the start of every episode."""

    def __init__(self, path: str | Path) -> None:
        self.params, self.cfg = load(path)
        self.h = np.zeros((1, int(self.cfg["hidden"])), dtype=np.float32)

    def reset(self) -> None:
        self.h = np.zeros_like(self.h)

    def act(self, vector: np.ndarray) -> np.ndarray:
        obs = np.asarray(vector, dtype=np.float32).reshape(1, INPUTS)
        choice, controls, self.h = actor_step(self.params, self.cfg, obs, self.h)
        self.h = self.h.astype(np.float32)
        return to_env_action(int(choice[0]), controls[0])
