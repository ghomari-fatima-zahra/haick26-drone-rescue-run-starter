"""Recurrent, attention-based, goal-conditioned actor-critic (PyTorch, training only).

Actor and critic are two separate networks (no shared weights):

  LiDAR (32 rays)   -> circular Conv1d x2 -> 64          (keeps the direction of every ray)
  6 task blocks     -> shared task encoder (11 -> D -> D) -> self-attention between the 6 tasks
                       -> 6 task embeddings; context = mean + max over tasks
  drone state (17)  -> 64   (own state 10, time left, previous command 3, altitude / x / y)
  fusion -> H -> GRUCell(H) memory   (or a plain tanh layer: feedforward variant)
The critic uses the same layout without the attention layer (cheaper; it only predicts returns).

Actor heads (one policy, trained end-to-end by PPO):
  task head:    score_i = MLP([h, e_i]) for the 6 tasks and a learned HOLD embedding;
                masked categorical over the available choices (official "pending" flag only).
  control head: MLP([h, e_k]) where e_k is the embedding of the SAMPLED choice k -> for speed, turn and
                climb a Beta(alpha, beta) distribution (alpha, beta >= 1) on [0, 1], command = 2x - 1.
                Bounded by construction, exact entropy; deterministic command = 2 * mean - 1.
  log pi(action) = log p(k) + sum log Beta(x | alpha(k), beta(k)).
Critic: V = MLP(h_critic).

rl2/agent_template/rnn_policy.py is the NumPy copy of the actor (rl2/export.py checks they agree).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

N_TASKS = 6
TASK_FEATURES = 11
PENDING_INDEX = 6
TASKS_START = 43
INPUTS = 115
DRONE_INPUTS = 17
N_CHOICES = N_TASKS + 1
X_EPS = 1e-6


@dataclass
class NetConfig:
    rnn: str = "gru"            # "gru" or "none" (feedforward variant)
    hidden: int = 128
    task_dim: int = 64
    heads: int = 2
    attention: bool = True
    lidar: str = "conv"         # "conv" (circular) or "mlp"
    lidar_channels: int = 8
    cond_control: bool = True   # control head sees the embedding of the selected task
    dist: str = "beta"

    def to_dict(self) -> dict:
        return asdict(self)


def split_obs(obs: torch.Tensor):
    lidar = obs[:, :32]
    tasks = obs[:, TASKS_START:TASKS_START + N_TASKS * TASK_FEATURES].reshape(-1, N_TASKS, TASK_FEATURES)
    drone = torch.cat([obs[:, 32:43], obs[:, 109:115]], dim=1)
    return lidar, tasks, drone


def choice_mask(obs: torch.Tensor) -> torch.Tensor:
    """(N, 7) bool: pending tasks (official flag in the observation) + HOLD (always available)."""
    pending = obs[:, TASKS_START + PENDING_INDEX:TASKS_START + N_TASKS * TASK_FEATURES:TASK_FEATURES] > 0.5
    return torch.cat([pending, torch.ones_like(pending[:, :1])], dim=1)


class Encoder(nn.Module):
    def __init__(self, c: NetConfig) -> None:
        super().__init__()
        self.c = c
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
        if c.attention:
            self.qkv = nn.Linear(d, 3 * d)
            self.o = nn.Linear(d, d)
            self.ff = nn.Linear(d, d)
        self.d1 = nn.Linear(DRONE_INPUTS, 64)
        self.fuse = nn.Linear(64 + 2 * d + 64, c.hidden)

    def forward(self, obs: torch.Tensor):
        c = self.c
        lidar, tasks, drone = split_obs(obs)
        if c.lidar == "conv":
            x = F.relu(self.l1(lidar[:, None, :]))
            x = F.relu(self.l2(x))
            lid = torch.tanh(self.l3(x.flatten(1)))
        else:
            lid = torch.tanh(self.l3(lidar))
        t = torch.tanh(self.t2(torch.tanh(self.t1(tasks))))
        if c.attention:
            n, m, d = t.shape
            dh = d // c.heads
            q, k, v = self.qkv(t).view(n, m, 3, c.heads, dh).permute(2, 0, 3, 1, 4)
            o = F.scaled_dot_product_attention(q, k, v)          # softmax(q k^T / sqrt(dh)) v
            e = t + self.o(o.transpose(1, 2).reshape(n, m, d))
            e = e + torch.tanh(self.ff(e))
        else:
            e = t
        ctx = torch.cat([e.mean(dim=1), e.max(dim=1).values], dim=1)
        dr = torch.tanh(self.d1(drone))
        fused = torch.tanh(self.fuse(torch.cat([lid, ctx, dr], dim=1)))
        return fused, e


class Core(nn.Module):
    """Encoder + memory."""

    def __init__(self, c: NetConfig) -> None:
        super().__init__()
        self.c = c
        self.enc = Encoder(c)
        self.rnn = nn.GRUCell(c.hidden, c.hidden) if c.rnn == "gru" else nn.Linear(c.hidden, c.hidden)

    def memory(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return self.rnn(x, h) if self.c.rnn == "gru" else torch.tanh(self.rnn(x))

    def step(self, obs: torch.Tensor, h: torch.Tensor):
        fused, e = self.enc(obs)
        return self.memory(fused, h), e

    def sequence(self, obs: torch.Tensor, h0: torch.Tensor, starts: torch.Tensor, chunk: int = 0):
        """obs (B, L, 115), h0 (B, H) = memory before the first step, starts (B, L) = 1 where a new
        episode begins (memory reset to zero before that step).
        Returns outputs (B*L, H), task embeddings (B*L, 6, D), memory after the last step, and (if chunk)
        the memory before every chunk-th step (B, L // chunk, H), before the reset mask."""
        b, length = obs.shape[:2]
        fused, e = self.enc(obs.reshape(b * length, -1))
        keep = 1.0 - starts
        saved = []
        if self.c.rnn != "gru":
            out = torch.tanh(self.rnn(fused))
            if chunk:
                saved = [h0] * (length // chunk)
            return out, e, h0, (torch.stack(saved, 1) if chunk else None)
        fused = fused.view(b, length, -1)
        h = h0
        outs = []
        for t in range(length):
            if chunk and t % chunk == 0:
                saved.append(h)
            h = self.rnn(fused[:, t], h * keep[:, t, None])
            outs.append(h)
        return torch.stack(outs, dim=1).reshape(b * length, -1), e, h, (torch.stack(saved, 1) if chunk else None)


def _init(module: nn.Module, gain: float) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain)
        nn.init.zeros_(module.bias)


class ActorCritic(nn.Module):
    def __init__(self, c: NetConfig) -> None:
        super().__init__()
        self.c = c
        h, d = c.hidden, c.task_dim
        self.actor = Core(c)
        self.critic = Core(replace(c, attention=False))
        for core in (self.actor, self.critic):
            for m in core.enc.modules():
                _init(m, math.sqrt(2.0) if m is not core.enc.fuse else 1.0)
        self.s1 = nn.Linear(h + d, 64)
        self.s2 = nn.Linear(64, 1)
        self.hold = nn.Parameter(0.1 * torch.randn(d))
        self.c1 = nn.Linear(h + d if c.cond_control else h, 128)
        self.c2 = nn.Linear(128, 6)   # (alpha, beta) raw values for speed, turn, climb
        self.v1 = nn.Linear(h, 128)
        self.v2 = nn.Linear(128, 1)
        _init(self.s1, math.sqrt(2.0))
        _init(self.s2, 0.01)
        _init(self.c1, math.sqrt(2.0))
        _init(self.c2, 0.01)
        _init(self.v1, math.sqrt(2.0))
        _init(self.v2, 1.0)

    # ---- pieces ---------------------------------------------------------------------------------
    def task_logits(self, h: torch.Tensor, e: torch.Tensor, mask: torch.Tensor):
        n = h.shape[0]
        e_all = torch.cat([e, self.hold.expand(n, 1, -1)], dim=1)                 # (N, 7, D)
        joint = torch.cat([h[:, None, :].expand(-1, N_CHOICES, -1), e_all], dim=2)
        logits = self.s2(torch.tanh(self.s1(joint))).squeeze(-1)
        return logits.masked_fill(~mask, -1e9), e_all

    def control_params(self, h: torch.Tensor, e_all: torch.Tensor, k: torch.Tensor):
        if self.c.cond_control:
            x = torch.cat([h, e_all[torch.arange(h.shape[0]), k]], dim=1)
        else:
            x = h
        raw = self.c2(torch.tanh(self.c1(x)))
        ab = 1.0 + F.softplus(raw)
        return ab[:, :3], ab[:, 3:]                                                 # alpha, beta

    def value_head(self, hc: torch.Tensor) -> torch.Tensor:
        return self.v2(torch.tanh(self.v1(hc))).squeeze(-1)

    def zero_state(self, n: int) -> torch.Tensor:
        return torch.zeros(n, self.c.hidden)

    # ---- acting (rollouts: actor only) ------------------------------------------------------------
    @torch.no_grad()
    def act(self, obs: torch.Tensor, ha: torch.Tensor, deterministic: bool = False):
        """Returns choice k, x in (0, 1)^3 (command = 2x - 1), joint log-prob, new actor memory."""
        ha2, e = self.actor.step(obs, ha)
        logits, e_all = self.task_logits(ha2, e, choice_mask(obs))
        log_p = torch.log_softmax(logits, dim=1)
        k = logits.argmax(dim=1) if deterministic else torch.multinomial(log_p.exp(), 1).squeeze(1)
        alpha, beta = self.control_params(ha2, e_all, k)
        dist = torch.distributions.Beta(alpha, beta)
        x = alpha / (alpha + beta) if deterministic else dist.sample().clamp(X_EPS, 1.0 - X_EPS)
        logp = log_p.gather(1, k[:, None]).squeeze(1) + dist.log_prob(x).sum(dim=1)
        return k, x, logp, ha2

    @torch.no_grad()
    def critic_rollout(self, obs: torch.Tensor, hc0: torch.Tensor, starts: torch.Tensor, chunk: int):
        """Values for a whole rollout in one pass. obs (E, T, 115). Returns values (E, T), memory after the
        last step, memory at every chunk start (E, T // chunk, H)."""
        out, _, h_last, saved = self.critic.sequence(obs, hc0, starts, chunk)
        return self.value_head(out).view(obs.shape[0], obs.shape[1]), h_last, saved

    @torch.no_grad()
    def value(self, obs: torch.Tensor, hc: torch.Tensor) -> torch.Tensor:
        hc2, _ = self.critic.step(obs, hc)
        return self.value_head(hc2)

    # ---- learning (sequences) ------------------------------------------------------------------------
    def evaluate(self, obs, ha0, hc0, starts, k, x):
        """obs (B, L, 115); k (B*L,), x (B*L, 3). Returns log pi, task entropy, control entropy, value."""
        ha, e, _, _ = self.actor.sequence(obs, ha0, starts)
        hc, _, _, _ = self.critic.sequence(obs, hc0, starts)
        flat = obs.reshape(-1, obs.shape[-1])
        logits, e_all = self.task_logits(ha, e, choice_mask(flat))
        log_p = torch.log_softmax(logits, dim=1)
        task_entropy = -(log_p.exp() * log_p).sum(dim=1)
        alpha, beta = self.control_params(ha, e_all, k)
        dist = torch.distributions.Beta(alpha, beta)
        logp = log_p.gather(1, k[:, None]).squeeze(1) + dist.log_prob(x).sum(dim=1)
        return logp, task_entropy, dist.entropy().sum(dim=1), self.value_head(hc)

    def actor_state_dict(self) -> dict[str, torch.Tensor]:
        """Only what the submission needs (actor network, task head, control head)."""
        keep = ("actor.", "s1.", "s2.", "hold", "c1.", "c2.")
        return {k: v for k, v in self.state_dict().items() if k.startswith(keep)}

    def critic_parameters(self) -> list[nn.Parameter]:
        return list(self.critic.parameters()) + list(self.v1.parameters()) + list(self.v2.parameters())


def env_actions(k, x):
    """Batch of official 10-value actions (NumPy): +1 for the chosen slot, -1 elsewhere, 2x - 1."""
    import numpy as np

    k = np.asarray(k)
    actions = -np.ones((k.shape[0], N_CHOICES + 3), dtype=np.float32)
    actions[np.arange(k.shape[0]), k] = 1.0
    actions[:, N_CHOICES:] = np.clip(2.0 * np.asarray(x, dtype=np.float32) - 1.0, -1.0, 1.0)
    return actions
