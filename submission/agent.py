"""HAICK26 Rescue Run submission: a neural-network policy trained with PPO (reinforcement learning).

The network alone decides everything. It outputs 6 task preferences + HOLD (the official adapter
selects the pending task with the highest preference) and the speed, turn and climb commands.
There is no hand-written navigation, task-selection or safety rule. Inference is pure NumPy.

The network's input is the official V2 observation vector (built by the official adapter), plus,
for networks trained with them, the drone's own altitude and x / y position from the same
observation (policy_numpy.extra_features).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from rescue_run.env.training_v2_adapter import TrainingV2ActionAdapter

from policy_numpy import OFFICIAL_INPUTS, extra_features, input_size, load_params, policy_action

HERE = Path(__file__).resolve().parent


class Agent:
    def __init__(self, config: dict[str, Any]) -> None:
        params = load_params(HERE / "best_weights" / "policy.npz")
        use_extra = input_size(params) > OFFICIAL_INPUTS
        self._observation: dict[str, Any] | None = None

        def policy(vector: np.ndarray) -> np.ndarray:
            if use_extra:
                vector = np.concatenate([vector, extra_features(self._observation)])
            return policy_action(params, vector)

        self.adapter = TrainingV2ActionAdapter(policy, config)

    def reset(self) -> None:
        self.adapter.reset()

    def act(self, observation: dict[str, Any]) -> dict[str, Any]:
        self._observation = observation
        return self.adapter.act(observation)
