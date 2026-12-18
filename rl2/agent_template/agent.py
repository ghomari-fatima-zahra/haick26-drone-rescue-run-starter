"""HAICK26 Rescue Run submission: a recurrent neural-network policy trained with PPO (reinforcement learning).

The network alone decides everything: which pending task to select (or HOLD) and the speed, turn and
climb commands. Its memory (GRU hidden state) starts at zero in every episode. There is no hand-written
navigation, task-selection, battery or safety rule. Inference is pure NumPy (rnn_policy.py).

The official TrainingV2ActionAdapter builds the official observation vector and converts the network's
10 output values to the official action; it only converts. The network also reads the drone's own
altitude and x / y position from the same participant observation (rnn_policy.extra_features).
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np

from rescue_run.env.training_v2_adapter import TrainingV2ActionAdapter

HERE = Path(__file__).resolve().parent
_NAME = "rnn_policy_" + hashlib.sha1(str(HERE).encode("utf-8")).hexdigest()[:12]
_SPEC = importlib.util.spec_from_file_location(_NAME, HERE / "rnn_policy.py")
_POLICY = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_POLICY)


class Agent:
    def __init__(self, config: dict[str, Any]) -> None:
        self.network = _POLICY.RecurrentPolicy(HERE / "weights" / "policy.npz")
        self._observation: dict[str, Any] | None = None

        def policy(vector: np.ndarray) -> np.ndarray:
            full = np.concatenate([vector, _POLICY.extra_features(self._observation)])
            return self.network.act(full)

        self.adapter = TrainingV2ActionAdapter(policy, config)

    def reset(self) -> None:
        self.adapter.reset()
        self.network.reset()

    def act(self, observation: dict[str, Any]) -> dict[str, Any]:
        self._observation = observation
        return self.adapter.act(observation)
