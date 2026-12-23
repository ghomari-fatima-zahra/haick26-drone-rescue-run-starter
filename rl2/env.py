"""Strict pure-RL training environment (training only: the submission never imports this file).

The official V2 environment (DroneRescueTrainingV2Env) with only these training-side changes:

1. Reward: one of two clean versions of the OFFICIAL objective. No hint, no bonus, no map knowledge.
   * "official": the official V2 training reward, unchanged (sums to -J over an episode).
   * "jnow":     after every step the official scorer answers "if the flight ended now, what would J
                 be?" The reward is how much that number improved. It sums to exactly 2 - J, so it is
                 the official reward plus the potential -J_now (Ng et al. 1999): the same best policy,
                 paid at the moment a site is served or feasibility is won or lost.
2. Maps: the official generator with random seeds 100,000+ (75% of flights) and the 75 official training
   maps (25%). Validation, sample and held-out seeds are all below 100,000, so they are never trained on.
   The difficulty mix (easy / medium / hard) is the only curriculum.
3. Inputs: the official 112 values + the drone's own altitude, x and y from the participant observation
   (rl2/agent_template/rnn_policy.extra_features: the same code the submission runs).
4. The 120 s time limit is a real end of the task (time left is an input), so it is marked terminal.

5. Optional TRAINING GUIDANCE (hint=..., 2026-12-18 evening, user decision; the rules allow guidance in the
   training reward, only the submitted policy must be learned): the tested potential hint of rl/env.py
   (Shaping, legacy mode Phi(after) - Phi(before)): remaining tour through the mandatory sites measured AROUND
   tall buildings (geodesic, from the episode's own map: training reward only, never an input), then the
   nearest optional site, 0.1 per optional site, battery, damage, altitude, name bonus. hint=None = pure J-now.

Episode statistics for monitoring only (never part of the reward) are returned in `info` at the end.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

import tools.fast_sim  # noqa: F401  (bit-identical LiDAR, ~9x faster; local training and scoring only)
from rescue_run.env.gym_training_v2 import OBSERVATION_DIM, DroneRescueTrainingV2Env
from rescue_run.eval.scoring import score as official_score
from rescue_run.world.generator import MapGenerationError

_TEMPLATE = Path(__file__).resolve().parent / "agent_template"
if str(_TEMPLATE) not in sys.path:
    sys.path.insert(0, str(_TEMPLATE))
from rnn_policy import EXTRA_INPUTS, extra_features  # noqa: E402  (shared with the submission)

DIFFICULTIES = ("easy", "medium", "hard")
OFFICIAL_TRAIN_SEEDS = {
    "easy": tuple(range(1000, 1025)),
    "medium": tuple(range(2000, 2025)),
    "hard": tuple(range(3000, 3025)),
}
RANDOM_SEED_RANGE = (100_000, 10_000_000)
INPUTS = OBSERVATION_DIM + EXTRA_INPUTS

# The proven v4/v6/v13 guidance (rl/env.py Shaping): tour 0.004/m around tall buildings, nearest optional
# 0.001/m, 0.1 per optional site, battery 0.5, damage 0.5, altitude 0.3, name bonus 0.1.
HINT_PRESETS = {"v13": dict(per_meter=0.004, optional_per_meter=0.001, optional_site_value=0.1, battery_weight=0.5,
                            damage_weight=0.5, altitude_weight=0.3, name_bonus=0.1, geodesic=True),
                # "low": v13 with a weaker push to fly high (altitude 0.3 -> 0.1): climbing to ~22 m costs ~0.17
                # battery (~0.026 J); the official J then decides how high it is worth flying.
                "low": dict(per_meter=0.004, optional_per_meter=0.001, optional_site_value=0.1, battery_weight=0.5,
                            damage_weight=0.5, altitude_weight=0.1, name_bonus=0.1, geodesic=True)}


def j_now(base: DroneRescueTrainingV2Env) -> float:
    """Official J if the flight ended now (official metric and scorer functions)."""
    state = base._episode_state()
    return float(official_score(base._episode_metrics(state), base._score_config))


class PureRLEnv(gym.Wrapper):
    def __init__(self, env: DroneRescueTrainingV2Env, reward_mode: str = "jnow",
                 difficulty_mix: Sequence[float] = (1.0, 0.0, 0.0), seed: int = 0,
                 official_share: float = 0.25, hint: dict | None = None) -> None:
        super().__init__(env)
        self.shaping = None
        if hint:
            from rl.env import Shaping
            self.shaping = Shaping(reward_mode="jnow", **hint)
        self._geo = None
        self._phi = 0.0
        self._hint = 0.0
        if reward_mode not in ("jnow", "official"):
            raise ValueError(f"unknown reward_mode {reward_mode!r}")
        self.reward_mode = reward_mode
        self.official_share = float(official_share)
        self._rng = np.random.default_rng(seed)
        self.set_difficulty_mix(difficulty_mix)
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(INPUTS,), dtype=np.float32)
        self._j = 2.0

    def set_difficulty_mix(self, mix: Sequence[float]) -> None:
        values = np.asarray(mix, dtype=np.float64)
        if values.shape != (3,) or values.min() < 0 or values.sum() <= 0:
            raise ValueError(f"difficulty mix must be 3 non-negative numbers, got {mix}")
        self.difficulty_mix = values / values.sum()

    def _raw(self):
        return self.env.unwrapped._obs

    def _observe(self, vector: np.ndarray) -> np.ndarray:
        return np.concatenate([vector, extra_features(self._raw())]).astype(np.float32)

    def _pick_seed(self, difficulty: str) -> int:
        if self._rng.random() < self.official_share:
            pool = OFFICIAL_TRAIN_SEEDS[difficulty]
            return int(pool[int(self._rng.integers(len(pool)))])
        return int(self._rng.integers(*RANDOM_SEED_RANGE))

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        options = dict(options or {})
        if "map_seed" in options:
            observation, info = self.env.reset(seed=seed, options=options)
        else:
            difficulty = options.get("difficulty") or DIFFICULTIES[
                int(self._rng.choice(3, p=self.difficulty_mix))]
            for attempt in range(20):
                map_seed = self._pick_seed(difficulty) if attempt < 19 else OFFICIAL_TRAIN_SEEDS[difficulty][0]
                try:
                    observation, info = self.env.reset(
                        seed=seed, options={"map_seed": map_seed, "difficulty": difficulty})
                    break
                except MapGenerationError:
                    continue
        self._j = j_now(self.env.unwrapped)
        if self.shaping is not None:
            from rl.env import from_world, potential
            raw = self._raw()
            self._geo = from_world(self.env.unwrapped._episode_state().world, raw) if self.shaping.geodesic else None
            self._phi = potential(raw, self.shaping, self._geo)
        self._hint = 0.0
        self._return = 0.0
        self._steps = 0
        self._speed_sum = 0.0
        self._altitude_sum = 0.0
        self._still = 0
        self._switches = 0
        self._last_choice = None
        self._named = 0
        self._last_service_time = 0.0
        self._served = {int(t["id"]) for t in self._raw()["mission"]["deliveries"] if t["status"] == "served"}
        return self._observe(observation), info

    def step(self, action: Any):
        observation, official_reward, terminated, truncated, info = self.env.step(action)
        done = bool(terminated or truncated)
        if self.reward_mode == "jnow":
            j_after = float(info["training_score"]) if done else j_now(self.env.unwrapped)
            reward = self._j - j_after
            self._j = j_after
        else:
            reward = float(official_reward)
        if self.shaping is not None:
            from rl.env import hint_reward
            raw_now = self._raw()
            served_now = {int(t["id"]) for t in raw_now["mission"]["deliveries"] if t["status"] == "served"}
            part, name, self._phi = hint_reward(self.shaping, self._phi, raw_now, done,
                                                done and bool(info.get("feasible", False)),
                                                served_now - self._served, info.get("policy_task_id"), self._geo)
            reward += part + name
            self._hint += part + name
        self._return += reward

        # ---- monitoring only -------------------------------------------------------------------------
        raw = self._raw()
        drone = raw["drone"]
        speed = math.hypot(float(drone["velocity"][0]), float(drone["velocity"][1]))
        self._steps += 1
        self._speed_sum += speed
        self._altitude_sum += float(drone["position"][2])
        self._still += speed < 0.5
        choice = info.get("policy_task_id")
        if self._steps > 1 and choice != self._last_choice:
            self._switches += 1
        self._last_choice = choice
        served = {int(t["id"]) for t in raw["mission"]["deliveries"] if t["status"] == "served"}
        new = served - self._served
        if new:
            self._named += int(choice in new)
            self._last_service_time = float(raw["mission"].get("elapsed_time", self._steps * 0.1))
        self._served = served
        out: dict[str, Any] = {}
        if done:
            deliveries = raw["mission"]["deliveries"]
            elapsed = float(raw["mission"].get("elapsed_time", self._steps * 0.1))
            out = {
                "J": float(info["training_score"]),
                "feasible": bool(info["feasible"]),
                "status": str(info.get("episode_status", "?")),
                "difficulty": str(info.get("difficulty", "?")),
                "map_seed": int(info.get("map_seed", -1)),
                "return": float(self._return),
                "hint": float(self._hint),
                "served": len(served),
                "mandatory": sum(1 for t in deliveries if t["status"] == "served" and t["mandatory"]),
                "coverage": float(info.get("coverage_p", 0.0)),
                "named": self._named,
                "switches": self._switches,
                "still": self._still / self._steps,
                "speed": self._speed_sum / self._steps,
                "altitude": self._altitude_sum / self._steps,
                "battery_used": float(info.get("energy_consumed", 0.0)),
                "distance": float(info.get("distance_3d", 0.0)),
                "t_end": elapsed,
                "after_last": elapsed - self._last_service_time if served else elapsed,
            }
        return self._observe(observation), float(reward), done, out


def make_env(rank: int = 0, seed: int = 0, reward_mode: str = "jnow",
             difficulty_mix: Sequence[float] = (1.0, 0.0, 0.0), official_share: float = 0.25,
             hint: dict | None = None) -> PureRLEnv:
    base = DroneRescueTrainingV2Env(split="train")
    return PureRLEnv(base, reward_mode=reward_mode, difficulty_mix=difficulty_mix,
                     seed=seed * 100_003 + rank, official_share=official_share, hint=hint)
