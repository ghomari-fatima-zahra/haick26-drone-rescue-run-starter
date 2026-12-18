"""HAICK26 Rescue Run submission: a neural-network policy trained with PPO (reinforcement learning).

The network alone decides everything. It outputs 6 task preferences + HOLD (the official adapter
selects the pending task with the highest preference) and the speed, turn and climb commands.
There is no hand-written navigation, task-selection or safety rule. Inference is pure NumPy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rescue_run.env.training_v2_adapter import TrainingV2ActionAdapter

from policy_numpy import load_params, policy_action

HERE = Path(__file__).resolve().parent


class Agent:
    def __init__(self, config: dict[str, Any]) -> None:
        params = load_params(HERE / "best_weights" / "policy.npz")
        self.adapter = TrainingV2ActionAdapter(lambda observation: policy_action(params, observation), config)

    def reset(self) -> None:
        self.adapter.reset()

    def act(self, observation: dict[str, Any]) -> dict[str, Any]:
        return self.adapter.act(observation)
