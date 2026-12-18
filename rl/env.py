"""Training environment for our PPO policy: the official V2 environment + a "warmer / colder" reward.

Training only. The submission never imports this file.

Why: the official reward (DroneRescueTrainingV2Env) adds up to exactly -J over a flight, but it
arrives late. A beginner drone almost never reaches a 5 m site circle, so PPO has almost nothing to
learn from. We add potential-based reward shaping:

    reward = official reward + scale * (Phi(after the step) - Phi(before the step))

Phi ("how good is the situation", higher is better) only looks at the current state:
  * the distance from the drone to a "guide site": the nearest unserved site, where optional sites
    count OPTIONAL_OFFSET meters farther (so mandatory sites come first unless an optional one is
    much closer). This distance changes smoothly while the drone moves (no jumps);
  * a fixed value for every site that is not served yet (mandatory sites count double);
    sites marked "failed" after a crash still count as not served, so crashing never pays;
  * the damage of the drone (more damage is worse).

Because the extra reward is a difference of Phi, any loop (fly away and come back) earns exactly
zero in total: the policy cannot farm it. It only makes progress visible step by step.
Phi does not depend on the site the network selects: a first version did, and the random early
selections (78% of steps changed the site) drowned the steering signal in noise.
The network still makes every decision: which site to select (or HOLD), and speed, turn and climb.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import gymnasium as gym
import numpy as np

import tools.fast_sim  # noqa: F401  (bit-identical LiDAR, about 9x faster; training only)
from rescue_run.env.gym_training_v2 import DroneRescueTrainingV2Env

DIFFICULTIES = ("easy", "medium", "hard")

# Only these step-info keys travel back to the trainer (smaller messages between processes).
_INFO_KEYS = (
    "official_reward",
    "shaping_reward",
    "training_score",
    "feasible",
    "episode_status",
    "coverage_p",
    "mandatory_progress",
    "energy_consumed",
    "distance_3d",
    "map_seed",
    "difficulty",
    "n_served",
    "n_mandatory_served",
    "shaping_return",
    "n_named",
)


@dataclass(frozen=True)
class Shaping:
    """Settings of the extra reward. scale = 0 gives the pure official reward."""

    scale: float = 1.0                 # multiplies the whole extra reward
    per_meter: float = 0.0015          # reward per meter of progress toward the guide site
    optional_offset: float = 30.0      # optional sites count this many meters farther
    site_value: float = 0.5            # value of serving an optional site
    mandatory_site_value: float = 1.0  # value of serving a mandatory site
    damage_weight: float = 1.0         # cost per unit of damage (body + mean of front/side/rear)
    name_bonus: float = 0.0            # bonus when a site is served while the network has it selected


def potential(observation: Mapping[str, Any], shaping: Shaping) -> float:
    """Phi of one raw simulator observation (higher is better). Uses the current state only."""
    distance = 0.0  # when every site is served
    unserved_value = 0.0
    first = True
    for task in observation["mission"]["deliveries"]:
        if task["status"] == "served":
            continue
        unserved_value += shaping.mandatory_site_value if task["mandatory"] else shaping.site_value
        rx, ry = task["relative_position"]
        d = math.hypot(float(rx), float(ry)) + (0.0 if task["mandatory"] else shaping.optional_offset)
        distance = d if first else min(distance, d)
        first = False
    damage = observation["drone"]["damage"]
    damage_level = float(damage["body"]) + (
        float(damage["front"]) + float(damage["side"]) + float(damage["rear"])
    ) / 3.0
    return -(shaping.per_meter * distance + unserved_value + shaping.damage_weight * damage_level)


def _served_ids(observation: Mapping[str, Any]) -> set[int]:
    return {int(task["id"]) for task in observation["mission"]["deliveries"] if task["status"] == "served"}


def _normalize_mix(mix: Sequence[float]) -> np.ndarray:
    values = np.asarray(mix, dtype=np.float64).reshape(-1)
    if values.size != len(DIFFICULTIES) or np.any(values < 0) or values.sum() <= 0:
        raise ValueError(f"difficulty mix must be 3 non-negative numbers, got {mix}")
    return values / values.sum()


class ShapedRescueEnv(gym.Wrapper):
    """Official V2 training env + extra reward + choice of map difficulty at each reset."""

    def __init__(
        self,
        env: DroneRescueTrainingV2Env,
        shaping: Shaping = Shaping(),
        difficulty_mix: Sequence[float] = (1.0, 1.0, 1.0),
        seed: int | None = None,
    ) -> None:
        super().__init__(env)
        self.shaping = shaping
        self.difficulty_mix = _normalize_mix(difficulty_mix)
        self._rng = np.random.default_rng(seed)
        self._phi = 0.0
        self._served: set[int] = set()
        self._shaping_return = 0.0
        self._named = 0
        self._named_any = 0

    # Called by the trainer through VecEnv.env_method(...)
    def set_difficulty_mix(self, mix: Sequence[float]) -> None:
        self.difficulty_mix = _normalize_mix(mix)

    def set_shaping_scale(self, scale: float) -> None:
        self.shaping = dataclasses.replace(self.shaping, scale=float(scale))

    def _raw(self) -> Mapping[str, Any]:
        return self.env.unwrapped._obs

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        options = dict(options or {})
        if "map_seed" not in options and "difficulty" not in options:
            options["difficulty"] = DIFFICULTIES[int(self._rng.choice(len(DIFFICULTIES), p=self.difficulty_mix))]
        observation, info = self.env.reset(seed=seed, options=options)
        self._phi = potential(self._raw(), self.shaping)
        self._served = _served_ids(self._raw())
        self._shaping_return = 0.0
        self._named = 0
        self._named_any = 0
        return observation, info

    def step(self, action: Any):
        observation, reward, terminated, truncated, info = self.env.step(action)
        raw = self._raw()
        phi = potential(raw, self.shaping)
        extra = self.shaping.scale * (phi - self._phi)
        self._phi = phi
        served = _served_ids(raw)
        if self.shaping.name_bonus and info.get("policy_task_id") in served - self._served:
            # "Name your delivery": the network had selected the site it just served. Each site can
            # be served once, and the bonus is the same for every site: it does not change the route.
            extra += self.shaping.scale * self.shaping.name_bonus
            self._named += 1
        if info.get("policy_task_id") in served - self._served:
            self._named_any += 1
        self._served = served
        self._shaping_return += extra
        info["official_reward"] = float(reward)
        info["shaping_reward"] = float(extra)
        if terminated or truncated:
            deliveries = raw["mission"]["deliveries"]
            info["n_served"] = sum(1 for task in deliveries if task["status"] == "served")
            info["n_mandatory_served"] = sum(
                1 for task in deliveries if task["status"] == "served" and task["mandatory"]
            )
            info["shaping_return"] = float(self._shaping_return)
            info["n_named"] = self._named_any  # deliveries where the served site was the selected one
        # The 120 s limit is part of the task (time left is in the observation): a real end, not a cut.
        if truncated:
            terminated, truncated = True, False
        slim = {key: info[key] for key in _INFO_KEYS if key in info}
        return observation, float(reward) + float(extra), bool(terminated), bool(truncated), slim


def make_env(
    split: str = "train",
    *,
    rank: int = 0,
    seed: int = 0,
    difficulty_mix: Sequence[float] = (1.0, 1.0, 1.0),
    **shaping_settings: float,
) -> ShapedRescueEnv:
    """One training environment. Used by the trainer (one per worker process) and by the checks."""
    base = DroneRescueTrainingV2Env(split=split)
    return ShapedRescueEnv(
        base,
        Shaping(**shaping_settings),
        difficulty_mix=difficulty_mix,
        seed=seed * 1000 + rank,
    )
