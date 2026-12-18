"""Turn a trained Stable-Baselines3 PPO model into a complete submission folder (NumPy weights).

    agent.py + policy_numpy.py   (copied from rl/agent_template/)
    best_weights/policy.npz      (the actor network: W0, b0, W1, b1, ..., Wa, ba)
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

TEMPLATE = Path(__file__).resolve().parent / "agent_template"
TEMPLATE_FILES = ("agent.py", "policy_numpy.py")


def actor_params(model) -> dict[str, np.ndarray]:
    import torch.nn as nn

    layers = [m for m in model.policy.mlp_extractor.policy_net if isinstance(m, nn.Linear)]
    activations = [m for m in model.policy.mlp_extractor.policy_net if not isinstance(m, nn.Linear)]
    if not all(isinstance(m, nn.Tanh) for m in activations):
        raise ValueError("policy_numpy.py expects Tanh activations")
    params: dict[str, np.ndarray] = {}
    for i, layer in enumerate(layers):
        params[f"W{i}"] = layer.weight.detach().cpu().numpy().T.astype(np.float32)
        params[f"b{i}"] = layer.bias.detach().cpu().numpy().astype(np.float32)
    params["Wa"] = model.policy.action_net.weight.detach().cpu().numpy().T.astype(np.float32)
    params["ba"] = model.policy.action_net.bias.detach().cpu().numpy().astype(np.float32)
    return params


def build_agent_dir(model, destination: Path) -> Path:
    destination = Path(destination)
    (destination / "best_weights").mkdir(parents=True, exist_ok=True)
    for name in TEMPLATE_FILES:
        shutil.copy2(TEMPLATE / name, destination / name)
    np.savez(destination / "best_weights" / "policy.npz", **actor_params(model))
    return destination


def max_export_error(model, samples: int = 512, seed: int = 0) -> float:
    """Largest difference between SB3's deterministic action and our NumPy copy, on random inputs."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_policy_numpy_check", TEMPLATE / "policy_numpy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    params = actor_params(model)
    rng = np.random.default_rng(seed)
    inputs = int(model.observation_space.shape[0])
    observations = rng.uniform(-1.0, 1.0, size=(samples, inputs)).astype(np.float32)
    reference, _ = model.predict(observations, deterministic=True)
    ours = np.stack([module.policy_action(params, o) for o in observations])
    return float(np.max(np.abs(np.clip(reference, -1, 1) - ours)))
