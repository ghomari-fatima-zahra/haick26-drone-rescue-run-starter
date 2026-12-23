"""Export the rl2 actor to a submission folder (NumPy weights) and check NumPy == PyTorch.

    <dir>/agent.py              (copied from rl2/agent_template/)
    <dir>/rnn_policy.py         (copied from rl2/agent_template/)
    <dir>/weights/policy.npz    (actor weights + network settings)
"""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np

TEMPLATE = Path(__file__).resolve().parent / "agent_template"
TEMPLATE_FILES = ("agent.py", "rnn_policy.py")


def _numpy_module():
    spec = importlib.util.spec_from_file_location("_rl2_rnn_policy_check", TEMPLATE / "rnn_policy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def actor_arrays(model) -> dict[str, np.ndarray]:
    arrays = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.actor_state_dict().items()}
    arrays["__config__"] = np.array(json.dumps(model.c.to_dict()))
    return arrays


def build_agent_dir(model, destination: Path) -> Path:
    destination = Path(destination)
    (destination / "weights").mkdir(parents=True, exist_ok=True)
    for name in TEMPLATE_FILES:
        shutil.copy2(TEMPLATE / name, destination / name)
    np.savez(destination / "weights" / "policy.npz", **actor_arrays(model))
    return destination


def check_export(model, steps: int = 200, batch: int = 4, seed: int = 0) -> dict[str, float]:
    """Run PyTorch (deterministic act) and NumPy side by side on random observation sequences, with
    episode resets in the middle. Returns the largest differences in controls and hidden state, and
    the number of task choices that differ."""
    import torch

    from rl2.model import env_actions

    module = _numpy_module()
    arrays = actor_arrays(model)
    cfg = json.loads(str(arrays.pop("__config__")))
    params = {k: v for k, v in arrays.items()}
    rng = np.random.default_rng(seed)
    ha_t = model.zero_state(batch)
    h_np = np.zeros((batch, cfg["hidden"]), dtype=np.float32)
    worst_control = worst_hidden = 0.0
    choice_mismatch = 0
    for t in range(steps):
        obs = rng.uniform(-1.0, 1.0, size=(batch, 115)).astype(np.float32)
        # realistic pending flags (0 or 1)
        obs[:, 43 + 6:43 + 66:11] = (rng.random((batch, 6)) < 0.6).astype(np.float32)
        if t % 70 == 0:  # new episodes: memory back to zero in both
            ha_t = model.zero_state(batch)
            h_np = np.zeros_like(h_np)
        k, x, _, ha_t = model.act(torch.from_numpy(obs), ha_t, deterministic=True)
        torch_actions = env_actions(k.numpy(), x.numpy())
        choice, controls, h_np = module.actor_step(params, cfg, obs, h_np)
        h_np = h_np.astype(np.float32)
        choice_mismatch += int((choice != k.numpy()).sum())
        worst_control = max(worst_control, float(np.abs(torch_actions[:, 7:] - controls).max()))
        worst_hidden = max(worst_hidden, float(np.abs(ha_t.numpy() - h_np).max()))
    return {"control": worst_control, "hidden": worst_hidden, "choice_mismatch": choice_mismatch}
