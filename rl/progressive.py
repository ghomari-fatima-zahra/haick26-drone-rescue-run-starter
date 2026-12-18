"""Progressive neural network for Rescue Run: Agent v8 (frozen column 1) + a new learned column 2.

Idea (Rusu et al. 2016, "Progressive Neural Networks"): never retrain the old network. Freeze it (it can
never be forgotten), add a NEW column next to it, and give the new column "lateral connections" that read
the old column's hidden layers. Only the new column learns, by reinforcement learning (PPO).

    observation (115)
       |
       |-- COLUMN 1 = Agent v8, frozen (115 -> 256 -> 256 -> 10, Tanh; PPO weights copied exactly)
       |        h1 (256) ---------------------------------------.  lateral connections
       |        h2 (256) ------------------------------------.  |  (read only: no gradient into v8)
       |        v8 action means (10) ---------------.        |  |
       |                                             |        v  v
       |-- COLUMN 2 (new, trained by PPO only):      |   lateral adapters 256 -> 64 (x2)
       |      LiDAR 32 rays  -> circular Conv1d x2 -> 64   (or a plain layer: --lidar mlp)
       |      6 task blocks  -> shared task encoder -> multi-head self-attention between tasks (optional)
       |      drone state 17 -> 64
       |      fusion -> GRU memory 128 (or a plain tanh layer: --rnn none) -> 128 -> 10
       |                                    (LAST LAYER STARTS AT EXACTLY ZERO)
       |                                             |
    action means = v8 means + column-2 output   (added BEFORE any clipping)

So at the start the policy IS Agent v8, bit for bit. PPO samples u ~ Normal(means, std) with v8's learned
per-action std; the environment gets clip(u, -1, 1), exactly as Stable-Baselines3 did for v8, and
log pi(u) is the Gaussian log-density of the unclipped u. Deterministic action = clip(means, -1, 1).

The critic (separate, fresh) uses the same layout without attention + v8's hidden layers (read only) +
its own GRU. It never acts; it only predicts how the flight will end, for training.

rl/progressive_template/progressive_policy.py is the NumPy copy of the actor; check_export() compares them.
"""

from __future__ import annotations

import importlib.util
import io
import json
import math
import shutil
import zipfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_TASKS = 6
TASK_FEATURES = 11
TASKS_START = 43
INPUTS = 115
DRONE_INPUTS = 17
ACTIONS = 10
BASE_HIDDEN = 256
TEMPLATE = Path(__file__).resolve().parent / "progressive_template"
TEMPLATE_FILES = ("agent.py", "progressive_policy.py")


@dataclass
class ColumnConfig:
    rnn: str = "gru"            # "gru" (memory) or "none" (feedforward column)
    hidden: int = 128
    task_dim: int = 32
    heads: int = 2
    attention: bool = True      # multi-head self-attention between the 6 task blocks
    lidar: str = "conv"         # "conv" (circular 1D CNN) or "mlp"
    lidar_channels: int = 8
    lateral: int = 64           # size of each lateral adapter from v8's hidden layers (0 = off)
    critic_rnn: str = "gru"

    def to_dict(self) -> dict:
        return asdict(self)


def split_obs(obs: torch.Tensor):
    lidar = obs[:, :32]
    tasks = obs[:, TASKS_START:TASKS_START + N_TASKS * TASK_FEATURES].reshape(-1, N_TASKS, TASK_FEATURES)
    drone = torch.cat([obs[:, 32:43], obs[:, 109:115]], dim=1)
    return lidar, tasks, drone


# ---------------------------------------------------------------------------------------------------------
class Column1(nn.Module):
    """Agent v8's actor, same layout as SB3 MlpPolicy policy_net + action_net."""

    def __init__(self) -> None:
        super().__init__()
        self.l0 = nn.Linear(INPUTS, BASE_HIDDEN)
        self.l1 = nn.Linear(BASE_HIDDEN, BASE_HIDDEN)
        self.out = nn.Linear(BASE_HIDDEN, ACTIONS)

    def forward(self, obs: torch.Tensor):
        h1 = torch.tanh(self.l0(obs))
        h2 = torch.tanh(self.l1(h1))
        return self.out(h2), torch.cat([h1, h2], dim=1)


def load_sb3_actor(path: str | Path) -> dict[str, torch.Tensor]:
    """Actor tensors straight from a Stable-Baselines3 PPO .zip (its policy.pth)."""
    with zipfile.ZipFile(path) as z:
        state = torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu", weights_only=True)
    return {
        "l0.weight": state["mlp_extractor.policy_net.0.weight"], "l0.bias": state["mlp_extractor.policy_net.0.bias"],
        "l1.weight": state["mlp_extractor.policy_net.2.weight"], "l1.bias": state["mlp_extractor.policy_net.2.bias"],
        "out.weight": state["action_net.weight"], "out.bias": state["action_net.bias"],
        "log_std": state["log_std"],
    }


class Encoder(nn.Module):
    def __init__(self, c: ColumnConfig, attention: bool) -> None:
        super().__init__()
        self.c = c
        self.attention = attention
        d = c.task_dim
        if c.lidar == "conv":
            ch = c.lidar_channels
            self.l1 = nn.Conv1d(1, ch, 5, padding=2, padding_mode="circular")
            self.l2 = nn.Conv1d(ch, ch, 5, stride=2, padding=2, padding_mode="circular")
            self.l3 = nn.Linear(ch * 16, 64)
        else:
            self.l3 = nn.Linear(32, 64)
        self.t1 = nn.Linear(TASK_FEATURES, d)
        self.t2 = nn.Linear(d, d)
        if attention:
            self.qkv = nn.Linear(d, 3 * d)
            self.o = nn.Linear(d, d)
            self.ff = nn.Linear(d, d)
        self.d1 = nn.Linear(DRONE_INPUTS, 64)
        if c.lateral:
            self.u1 = nn.Linear(BASE_HIDDEN, c.lateral)   # lateral adapter from v8's 1st hidden layer
            self.u2 = nn.Linear(BASE_HIDDEN, c.lateral)   # lateral adapter from v8's 2nd hidden layer
        self.fuse = nn.Linear(64 + 2 * d + 64 + 2 * c.lateral, c.hidden)

    def forward(self, obs: torch.Tensor, lateral: torch.Tensor) -> torch.Tensor:
        c = self.c
        lidar, tasks, drone = split_obs(obs)
        if c.lidar == "conv":
            x = F.relu(self.l2(F.relu(self.l1(lidar[:, None, :]))))
            lid = torch.tanh(self.l3(x.flatten(1)))
        else:
            lid = torch.tanh(self.l3(lidar))
        t = torch.tanh(self.t2(torch.tanh(self.t1(tasks))))
        if self.attention:
            n, m, d = t.shape
            dh = d // c.heads
            q, k, v = self.qkv(t).view(n, m, 3, c.heads, dh).permute(2, 0, 3, 1, 4)
            o = F.scaled_dot_product_attention(q, k, v)
            e = t + self.o(o.transpose(1, 2).reshape(n, m, d))
            e = e + torch.tanh(self.ff(e))
        else:
            e = t
        parts = [lid, e.mean(dim=1), e.max(dim=1).values, torch.tanh(self.d1(drone))]
        if c.lateral:
            parts += [torch.tanh(self.u1(lateral[:, :BASE_HIDDEN])), torch.tanh(self.u2(lateral[:, BASE_HIDDEN:]))]
        return torch.tanh(self.fuse(torch.cat(parts, dim=1)))


class Core(nn.Module):
    """Encoder + memory (GRU, or a plain tanh layer)."""

    def __init__(self, c: ColumnConfig, attention: bool, rnn: str) -> None:
        super().__init__()
        self.kind = rnn
        self.enc = Encoder(c, attention)
        self.rnn = nn.GRUCell(c.hidden, c.hidden) if rnn == "gru" else nn.Linear(c.hidden, c.hidden)

    def step(self, obs, lateral, h):
        x = self.enc(obs, lateral)
        return self.rnn(x, h) if self.kind == "gru" else torch.tanh(self.rnn(x))

    def sequence(self, obs, lateral, h0, starts, chunk: int = 0):
        """obs (B, L, 115), lateral (B*L, 512), h0 (B, H) memory before the first step, starts (B, L) = 1
        where a new episode begins (memory set to zero before that step). Returns outputs (B*L, H), memory
        after the last step and (if chunk) the memory before every chunk-th step (B, L // chunk, H)."""
        b, length = obs.shape[:2]
        x = self.enc(obs.reshape(b * length, -1), lateral)
        if self.kind != "gru":
            saved = torch.stack([h0] * (length // chunk), 1) if chunk else None
            return torch.tanh(self.rnn(x)), h0, saved
        x = x.view(b, length, -1)
        keep = 1.0 - starts
        h, outs, saved = h0, [], []
        for t in range(length):
            if chunk and t % chunk == 0:
                saved.append(h)
            h = self.rnn(x[:, t], h * keep[:, t, None])
            outs.append(h)
        return torch.stack(outs, 1).reshape(b * length, -1), h, (torch.stack(saved, 1) if chunk else None)


def _init(module: nn.Module, gain: float) -> None:
    if isinstance(module, (nn.Linear, nn.Conv1d)):
        nn.init.orthogonal_(module.weight, gain)
        nn.init.zeros_(module.bias)


class ProgressiveActorCritic(nn.Module):
    def __init__(self, c: ColumnConfig) -> None:
        super().__init__()
        self.c = c
        self.base = Column1()
        self.log_std = nn.Parameter(torch.zeros(ACTIONS))
        self.col = Core(c, c.attention, c.rnn)
        self.r1 = nn.Linear(c.hidden, 128)
        self.r2 = nn.Linear(128, ACTIONS)
        self.critic = Core(replace(c, lidar="mlp"), False, c.critic_rnn)
        self.v1 = nn.Linear(c.hidden, 128)
        self.v2 = nn.Linear(128, 1)
        for core in (self.col, self.critic):
            for m in core.enc.modules():
                _init(m, math.sqrt(2.0) if m is not core.enc.fuse else 1.0)
        _init(self.r1, math.sqrt(2.0))
        nn.init.zeros_(self.r2.weight)          # column 2 starts at EXACTLY zero: the policy is Agent v8
        nn.init.zeros_(self.r2.bias)
        _init(self.v1, math.sqrt(2.0))
        _init(self.v2, 1.0)
        self.base_frozen = True

    # ---- weights --------------------------------------------------------------------------------------
    def load_base(self, sb3_zip: str | Path) -> None:
        t = load_sb3_actor(sb3_zip)
        with torch.no_grad():
            self.log_std.copy_(t.pop("log_std"))
        self.base.load_state_dict(t)

    def set_base_trainable(self, trainable: bool) -> None:
        self.base_frozen = not trainable
        for p in self.base.parameters():
            p.requires_grad_(trainable)

    def column_parameters(self) -> list[nn.Parameter]:
        return list(self.col.parameters()) + list(self.r1.parameters()) + list(self.r2.parameters())

    def critic_parameters(self) -> list[nn.Parameter]:
        return list(self.critic.parameters()) + list(self.v1.parameters()) + list(self.v2.parameters())

    def zero_state(self, n: int) -> torch.Tensor:
        return torch.zeros(n, self.c.hidden)

    # ---- pieces ---------------------------------------------------------------------------------------
    def base_forward(self, obs: torch.Tensor):
        if self.base_frozen:
            with torch.no_grad():
                return self.base(obs)
        return self.base(obs)

    def column_head(self, h: torch.Tensor) -> torch.Tensor:
        return self.r2(torch.tanh(self.r1(h)))

    def value_head(self, h: torch.Tensor) -> torch.Tensor:
        return self.v2(torch.tanh(self.v1(h))).squeeze(-1)

    # ---- acting -----------------------------------------------------------------------------------------
    @torch.no_grad()
    def act(self, obs: torch.Tensor, ha: torch.Tensor, deterministic: bool = False):
        """Returns u (unclipped sample, or the mean), log pi(u), new memory, column-2 output."""
        base_mean, lateral = self.base(obs)
        ha2 = self.col.step(obs, lateral, ha)
        delta = self.column_head(ha2)
        mean = base_mean + delta
        std = self.log_std.exp().expand_as(mean)
        u = mean if deterministic else mean + std * torch.randn_like(mean)
        logp = torch.distributions.Normal(mean, std).log_prob(u).sum(dim=1)
        return u, logp, ha2, delta

    @torch.no_grad()
    def critic_rollout(self, obs: torch.Tensor, hc0: torch.Tensor, starts: torch.Tensor, chunk: int):
        """Values of a whole rollout in one pass. obs (E, T, 115)."""
        e, t = obs.shape[:2]
        _, lateral = self.base(obs.reshape(e * t, -1))
        out, h_last, saved = self.critic.sequence(obs, lateral, hc0, starts, chunk)
        return self.value_head(out).view(e, t), h_last, saved

    @torch.no_grad()
    def value(self, obs: torch.Tensor, hc: torch.Tensor) -> torch.Tensor:
        _, lateral = self.base(obs)
        return self.value_head(self.critic.step(obs, lateral, hc))

    # ---- learning (sequences) -----------------------------------------------------------------------------
    def evaluate(self, obs, ha0, hc0, starts, u):
        """obs (B, L, 115), u (B*L, 10). Returns log pi(u), entropy, value, column-2 output."""
        b, length = obs.shape[:2]
        base_mean, lateral = self.base_forward(obs.reshape(b * length, -1))
        lateral = lateral.detach()
        out, _, _ = self.col.sequence(obs, lateral, ha0, starts)
        delta = self.column_head(out)
        mean = base_mean + delta
        dist = torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean))
        hc, _, _ = self.critic.sequence(obs, lateral, hc0, starts)
        return dist.log_prob(u).sum(dim=1), dist.entropy().sum(dim=1), self.value_head(hc), delta

    def actor_state_dict(self) -> dict[str, torch.Tensor]:
        keep = ("base.", "col.", "r1.", "r2.")
        return {k: v for k, v in self.state_dict().items() if k.startswith(keep)}


# ---- export to the NumPy submission ------------------------------------------------------------------------
def numpy_params(model: ProgressiveActorCritic) -> dict[str, np.ndarray]:
    """Submission weights. Column 1 is stored in v8's policy_numpy layout (W = in x out), so its NumPy
    forward is the very same computation as Agent v8's submission."""
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.actor_state_dict().items()}
    # .T without a copy keeps the same memory layout (column-major) as v8's file from rl/export.py:
    # NumPy's matrix product can round differently for another layout.
    out = {
        "W0": sd.pop("base.l0.weight").T, "b0": sd.pop("base.l0.bias"),
        "W1": sd.pop("base.l1.weight").T, "b1": sd.pop("base.l1.bias"),
        "Wa": sd.pop("base.out.weight").T, "ba": sd.pop("base.out.bias"),
    }
    out.update(sd)
    out["__config__"] = np.array(json.dumps(model.c.to_dict()))
    return out


def numpy_module():
    spec = importlib.util.spec_from_file_location("_progressive_policy_check", TEMPLATE / "progressive_policy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_agent_dir(model: ProgressiveActorCritic, destination: Path) -> Path:
    destination = Path(destination)
    (destination / "weights").mkdir(parents=True, exist_ok=True)
    for name in TEMPLATE_FILES:
        shutil.copy2(TEMPLATE / name, destination / name)
    np.savez(destination / "weights" / "policy.npz", **numpy_params(model))
    return destination


def check_export(model: ProgressiveActorCritic, steps: int = 150, batch: int = 4, seed: int = 0) -> dict:
    """PyTorch (deterministic) vs NumPy on random observation sequences with episode resets."""
    module = numpy_module()
    arrays = numpy_params(model)
    cfg = json.loads(str(arrays.pop("__config__")))
    rng = np.random.default_rng(seed)
    ha = model.zero_state(batch)
    h_np = np.zeros((batch, cfg["hidden"]), dtype=np.float32)
    worst_action = worst_hidden = 0.0
    for t in range(steps):
        obs = rng.uniform(-1.0, 1.0, size=(batch, INPUTS)).astype(np.float32)
        obs[:, TASKS_START + 6:TASKS_START + 66:11] = (rng.random((batch, 6)) < 0.6).astype(np.float32)
        if t % 60 == 0:
            ha = model.zero_state(batch)
            h_np = np.zeros_like(h_np)
        u, _, ha, _ = model.act(torch.from_numpy(obs), ha, deterministic=True)
        action, _, h_np = module.actor_step(arrays, cfg, obs, h_np)
        worst_action = max(worst_action, float(np.abs(np.clip(u.numpy(), -1, 1) - action).max()))
        worst_hidden = max(worst_hidden, float(np.abs(ha.numpy() - h_np).max()))
    return {"action": worst_action, "hidden": worst_hidden}
