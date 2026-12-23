"""Training environment for our PPO policy (training only: the submission never imports this file).

The official V2 environment (DroneRescueTrainingV2Env) with three training-only changes:

1. "J now" reward: the official score, paid at the right moment.
   After every step we ask the official scorer: "if the flight ended right now, what would J be?"
   The reward is how much that number improved during the step. So serving a mandatory site pays
   at once, becoming feasible (both mandatory sites) pays at once, and losing feasibility (crash or
   empty battery after both mandatory sites) costs at once. The undiscounted base reward totals
   2.0 - J over a flight. Discounting and the hints below can change what PPO optimizes.
   Why: the official training reward pays most of J in one lump at the end of the flight, where
   the discount hides it, while a crash is punished immediately. Our first policies learned to
   avoid crashes at any price: 1 m/s, 0.1 m altitude, one site served (rl/diagnose.py, 03:20).

2. A "warmer / colder" hint (potential-based shaping). Phi(state), higher is better:
   * the remaining tour through the unserved mandatory sites (shorter is better, best order);
   * distance to the nearest unserved optional site after both mandatory deliveries.
     A positive optional_cap limits this penalty in reward units. Set it below optional_site_value
     so switching to a distant next site cannot cancel the bonus for the delivery just made.
   * a small value for every optional site not served yet;
   * damage (more is worse);
   * altitude (higher is better, up to the 25 m ceiling: most buildings are lower than that);
   * v5 ("full route"): the first two items become one: the best route through the unserved mandatory
     sites, then on through every unserved optional site (optional meters weigh optional_per_meter);
   * low-battery warning (from v8): below battery_reserve, reserve_weight per full reserve spent;
   * survival margin (from v9): margin = battery - (battery needed to hover until the time limit).
     Hovering still drains 0.0031/s (x 1 + 1.5 body damage), so a drone with less than that left will
     run dry even if it stops. Below margin_buffer, margin_weight per full buffer lost. Hovering keeps
     the margin constant (no cost); flying fast with too little battery costs at once;
   * battery left (from v4): before feasibility the "J now" reward ignores energy, and an empty battery
     only hurts much later; v3 wasted battery climbing up and down and 20% of flights ran dry.
   Legacy mode (v2-v9): the extra reward is Phi(after) - Phi(before). It adds up to
   Phi(end) - Phi(start), so a loop earns nothing, but the END state still counts: PPO maximized
   "2 - J + Phi(end)". Phi(end) pays 0.25 per optional site served (+0.1 name bonus), about 5x the
   real J value (~0.067), and ignores an empty battery, so v7 traded feasibility for sites
   (step 13.3M -> 17.0M: hint +0.07, sites 3.8 -> 4.2, feasible 88% -> 73%, J 0.54 -> 0.65).
   Invariant mode (from v10, after Ng et al. 1999): the extra reward is gamma * Phi(after) - Phi(before).
   When a flight ends FEASIBLE (both mandatory sites, no hard failure), Phi(end) = 0: the hint is paid
   back, and the discounted total is -Phi(start) for every feasible flight. So among feasible
   flights the hint still says "warmer / colder" at each step but cannot change which one is best:
   only the real J decides (optional sites, battery, time, distance). A failed or infeasible flight
   keeps Phi(end) <= 0 (no payback): with a payback for every ending, a young policy learned to fly
   off the map within 3 minutes (the payback is +2 at once, before the critic can predict it).
   Phi is never positive (battery and altitude count what is missing), so no ending earns extra.
   gamma must be PPO's gamma (rl/train.py passes it). v10 uses gamma = 1: with gamma < 1 and Phi < 0,
   every step alive pays (1 - gamma) |Phi|, so hovering without delivering would earn up to ~1.8.
   gamma = 1 also lets PPO see a late empty battery at full size (0.995 shrank it ~7x at 40 s).
   Phi does not depend on the selected site.
   Geodesic mode (v11 with full_route; v13 with the v3-v6 mandatory tour + nearest optional site):
   route lengths go AROUND buildings of 24 m or more (the ceiling is 25 m, so the drone cannot fly
   over them), from the official map of the episode (rl/geodesic.py). Why: version 8 failed 16 of 115
   maps (0.24 of its mean J 0.557), mostly hard maps where the straight-line hint punished every step
   around a tall building; the drone pushed into the wall and stopped (maps 9205, 6003, 22012).
   Only the reward reads the map; the network never sees it.
   Why v13 returns to legacy mode with gamma 0.995 (12:25): with gamma = 1 a site served at 100 s is
   worth as much as one served at 10 s, and J ignores time on failed flights, so a young policy has
   no reason to hurry. v10 and v12 (gamma 1) needed 2-3x more steps than v3 (gamma 0.995) for the
   same J and flew slower (4.7 vs 5.8 m/s). Invariant mode needs gamma = 1, so v13 uses the v4/v6
   legacy settings, which improved steadily to 0.56; v7's over-valued optional sites (0.25 + 0.1)
   caused the late decline.

3. Many maps: besides the 75 official training maps, the official generator builds maps from random
   seeds (100,000 and up; val and sample seeds are 4000-9209), so the policy cannot memorize maps.

Network input = the official 112 values + 3 extra values (own altitude, x, y), computed by
rl/agent_template/policy_numpy.extra_features: the same code the submission runs.
The network makes every decision: which site to select (or HOLD), and speed, turn and climb.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

import tools.fast_sim  # noqa: F401  (bit-identical LiDAR, about 9x faster; training only)
from rescue_run.common.config import DroneConfig
from rescue_run.env.gym_training_v2 import OBSERVATION_DIM, DroneRescueTrainingV2Env
from rescue_run.eval.scoring import score as official_score
from rescue_run.world.generator import MapGenerationError, generate_map
from rl.geodesic import GeoMap, from_world

_TEMPLATE = Path(__file__).resolve().parent / "agent_template"
if str(_TEMPLATE) not in sys.path:
    sys.path.insert(0, str(_TEMPLATE))
from policy_numpy import EXTRA_INPUTS, extra_features  # noqa: E402  (shared with the submission)

DIFFICULTIES = ("easy", "medium", "hard")
OFFICIAL_TRAIN_SEEDS = {
    "easy": tuple(range(1000, 1025)),
    "medium": tuple(range(2000, 2025)),
    "hard": tuple(range(3000, 3025)),
}
RANDOM_SEED_RANGE = (100_000, 10_000_000)
# Seeds used only for scoring (official val/sample 9xxx, holdout 2xxxx/3xxxx, fresh 4xxxx/5xxxx): never trained on.
EVAL_SEED_RANGE = (9_000, 100_000)
INPUTS = OBSERVATION_DIM + EXTRA_INPUTS
_DRONE = DroneConfig()  # official battery constants (same values as configs/public_eval.yaml)

# Only these step-info keys travel back to the trainer (smaller messages between processes).
_INFO_KEYS = (
    "base_reward",
    "shaping_reward",
    "name_reward",
    "training_score",
    "feasible",
    "episode_status",
    "map_seed",
    "difficulty",
    "n_served",
    "n_mandatory_served",
    "n_named",
    "mean_speed",
    "mean_altitude",
    "shaping_return",
    "geo_fallbacks",
)


@dataclass(frozen=True)
class Shaping:
    """Training reward settings. reward_mode "official" + scale 0 gives the pure official reward."""

    reward_mode: str = "jnow"           # "jnow" (official J, paid when earned) or "official"
    scale: float = 1.0                  # multiplies the whole warmer / colder hint
    per_meter: float = 0.004            # per meter of shorter remaining tour through mandatory sites
    optional_per_meter: float = 0.001   # after both mandatory sites: per meter closer to an optional site
    optional_site_value: float = 0.1    # for each optional site served
    damage_weight: float = 0.5          # per unit of damage (body + mean of front / side / rear)
    altitude_weight: float = 0.3        # for flying high, linear up to altitude_cap
    altitude_cap: float = 25.0          # the official ceiling
    battery_weight: float = 0.0         # per unit of battery left (0.5 from v4: wasted battery costs at once)
    reserve_weight: float = 0.0         # v8: extra cost for going below the battery reserve
    battery_reserve: float = 0.15       # battery level below which the reserve cost applies
    margin_weight: float = 0.0          # v9: cost for a small survival margin (battery left - hover need)
    margin_buffer: float = 0.08         # survival margin below which the margin cost applies
    full_route: bool = False            # v5: the route hint goes on through all optional sites (see route_length)
    name_bonus: float = 0.1             # when a site is served while the network has it selected
    optional_cap: float = 0.0           # nearest optional distance penalty only. 0 keeps the linear hint
    invariant: bool = False             # v10: gamma * Phi(after) - Phi(before), Phi = 0 at the end
    gamma: float = 1.0                  # invariant mode only: must equal PPO's gamma
    name_penalty: float = 0.0           # v10: cost when a site is served while the network selected another
                                        # (0 when it names its sites: unlike name_bonus, no extra value per site)
    geodesic: bool = False              # v11/v13: route distances go AROUND buildings >= 24 m (rl/geodesic.py)

    def __post_init__(self) -> None:
        if not math.isfinite(self.optional_cap) or self.optional_cap < 0.0:
            raise ValueError("optional_cap must be finite and non-negative")
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        if self.name_penalty < 0.0 or self.name_bonus < 0.0:
            raise ValueError("name_bonus and name_penalty must be non-negative")


def tour_length(points: Sequence[tuple[float, float]]) -> float:
    """Shortest path from the drone (at 0, 0) through all points, in the best order."""
    if not points:
        return 0.0
    best = math.inf
    for order in itertools.permutations(points):
        x = y = total = 0.0
        for px, py in order:
            total += math.hypot(px - x, py - y)
            x, y = px, py
        best = min(best, total)
    return best


def _tour_from(start: tuple[float, float], points: Sequence[tuple[float, float]]) -> tuple[float, tuple[float, float]]:
    """Shortest path from start through all points; returns (length, end point)."""
    if not points:
        return 0.0, start
    best, end = math.inf, start
    for order in itertools.permutations(points):
        x, y = start
        total = 0.0
        for px, py in order:
            total += math.hypot(px - x, py - y)
            x, y = px, py
        if total < best:
            best, end = total, (x, y)
    return best, end


def route_length(mandatory: Sequence[tuple[float, float]], optional: Sequence[tuple[float, float]],
                 per_meter: float, optional_per_meter: float) -> float:
    """Weighted length of the best route: the drone (0, 0) -> every mandatory site -> every optional site.

    Serving a site never makes this jump: the route simply continues from the site just served."""
    best = math.inf
    for order in itertools.permutations(mandatory) if mandatory else [()]:
        x = y = 0.0
        length = 0.0
        for px, py in order:
            length += math.hypot(px - x, py - y)
            x, y = px, py
        rest, _ = _tour_from((x, y), optional)
        best = min(best, per_meter * length + optional_per_meter * rest)
    return best


def geo_route_length(geo: GeoMap, drone_xy: tuple[float, float], mandatory: Sequence[int],
                     optional: Sequence[int], per_meter: float, optional_per_meter: float) -> float:
    """route_length with path lengths around tall buildings: drone -> every unserved mandatory site ->
    every unserved optional site, best order. Serving a site does not make it jump (the route continues
    from the site just served)."""
    x, y = drone_xy
    first = {task_id: geo.at(task_id, x, y) for task_id in (*mandatory, *optional)}

    def leg(previous: int | None, task_id: int) -> float:
        return first[task_id] if previous is None else geo.between[(previous, task_id)]

    rest_from: dict[int | None, float] = {}
    best = math.inf
    for order in itertools.permutations(mandatory) if mandatory else [()]:
        length, previous = 0.0, None
        for task_id in order:
            length += leg(previous, task_id)
            previous = task_id
        if previous not in rest_from:
            rest = math.inf if optional else 0.0
            for tail in itertools.permutations(optional):
                total, last = 0.0, previous
                for task_id in tail:
                    total += leg(last, task_id)
                    last = task_id
                rest = min(rest, total)
            rest_from[previous] = rest
        best = min(best, per_meter * length + optional_per_meter * rest_from[previous])
    return best


def potential(observation: Mapping[str, Any], shaping: Shaping, geo: GeoMap | None = None) -> float:
    """Phi of one raw simulator observation (higher is better). Uses the current state only.
    geo: the episode's distances around tall buildings (geodesic mode); None = straight lines."""
    mandatory: list[tuple[float, float]] = []
    optional: list[tuple[float, float]] = []
    mandatory_ids: list[int] = []
    optional_ids: list[int] = []
    for task in observation["mission"]["deliveries"]:
        if task["status"] == "served":
            continue
        rx, ry = task["relative_position"]
        (mandatory if task["mandatory"] else optional).append((float(rx), float(ry)))
        (mandatory_ids if task["mandatory"] else optional_ids).append(int(task["id"]))
    if shaping.full_route and shaping.geodesic and geo is not None:
        px, py = observation["drone"]["position"][:2]
        phi = -geo_route_length(geo, (float(px), float(py)), mandatory_ids, optional_ids,
                                shaping.per_meter, shaping.optional_per_meter)
    elif shaping.geodesic and geo is not None:
        # v3-v6 hint (mandatory tour, then nearest optional site) with paths around tall buildings.
        px, py = (float(v) for v in observation["drone"]["position"][:2])
        phi = -geo_route_length(geo, (px, py), mandatory_ids, [], shaping.per_meter, 0.0)
        if not mandatory_ids and optional_ids:
            penalty = shaping.optional_per_meter * min(geo.at(task_id, px, py) for task_id in optional_ids)
            if shaping.optional_cap > 0.0:
                penalty = shaping.optional_cap * math.tanh(penalty / shaping.optional_cap)
            phi -= penalty
    elif shaping.full_route:
        phi = -route_length(mandatory, optional, shaping.per_meter, shaping.optional_per_meter)
    else:
        phi = -shaping.per_meter * tour_length(mandatory)
        if not mandatory and optional:
            penalty = shaping.optional_per_meter * min(math.hypot(px, py) for px, py in optional)
            if shaping.optional_cap > 0.0:
                # Keep the local slope near a site and limit the jump when the nearest site changes.
                penalty = shaping.optional_cap * math.tanh(penalty / shaping.optional_cap)
            phi -= penalty
    phi -= shaping.optional_site_value * len(optional)
    drone = observation["drone"]
    damage = drone["damage"]
    phi -= shaping.damage_weight * (
        float(damage["body"]) + (float(damage["front"]) + float(damage["side"]) + float(damage["rear"])) / 3.0
    )
    battery = float(drone["battery"])
    # Battery and altitude count what is missing, so Phi is never positive (only differences matter
    # in legacy mode; in invariant mode no ending can earn extra).
    phi -= shaping.battery_weight * (1.0 - battery)
    if shaping.reserve_weight:
        phi -= shaping.reserve_weight * max(0.0, shaping.battery_reserve - battery) / shaping.battery_reserve
    if shaping.margin_weight:
        phi -= shaping.margin_weight * max(0.0, shaping.margin_buffer - survival_margin(observation)) / shaping.margin_buffer
    altitude = min(max(float(drone["position"][2]), 0.0), shaping.altitude_cap)
    phi -= shaping.altitude_weight * (1.0 - altitude / shaping.altitude_cap)
    return phi


def hint_reward(
    shaping: Shaping,
    phi_before: float,
    raw_after: Mapping[str, Any],
    done: bool,
    feasible: bool,
    newly_served: set[int],
    selected: Any,
    geo: GeoMap | None = None,
) -> tuple[float, float, float]:
    """The hint for one step: (potential part, name part, Phi to remember for the next step).

    Legacy: Phi(after) - Phi(before). Invariant: gamma * Phi(after) - Phi(before); a flight that ends
    feasible gets Phi(end) = 0 (discounted total = -Phi(start) for every feasible flight), any other
    ending keeps Phi(end) <= 0. geo: distances around tall buildings for this map (geodesic mode)."""
    if shaping.invariant:
        if not done:
            phi_after = potential(raw_after, shaping, geo)
        elif feasible:
            phi_after = 0.0
        else:
            phi_after = min(0.0, potential(raw_after, shaping, geo))
        part = shaping.gamma * phi_after - phi_before
    else:
        phi_after = potential(raw_after, shaping, geo)
        part = phi_after - phi_before
    named = 1 if selected in newly_served else 0
    name = shaping.name_bonus * named - shaping.name_penalty * (len(newly_served) - named)
    return shaping.scale * part, shaping.scale * name, phi_after


def survival_margin(observation: Mapping[str, Any]) -> float:
    """Battery left minus the battery needed to hover (speed 0) until the time limit."""
    drone = observation["drone"]
    hover_rate = _DRONE.battery_base_drain * (1.0 + float(drone["damage"]["body"]) * _DRONE.battery_damage_penalty)
    return float(drone["battery"]) - hover_rate * float(observation["mission"]["remaining_time"])


def j_now(base: DroneRescueTrainingV2Env) -> float:
    """Official J if the flight ended now (official metric and scorer functions, training config)."""
    state = base._episode_state()
    return float(official_score(base._episode_metrics(state), base._score_config))


def _served_ids(observation: Mapping[str, Any]) -> set[int]:
    return {int(task["id"]) for task in observation["mission"]["deliveries"] if task["status"] == "served"}


def _normalize_mix(mix: Sequence[float]) -> np.ndarray:
    values = np.asarray(mix, dtype=np.float64).reshape(-1)
    if values.size != len(DIFFICULTIES) or np.any(values < 0) or values.sum() <= 0:
        raise ValueError(f"difficulty mix must be 3 non-negative numbers, got {mix}")
    return values / values.sum()


class ShapedRescueEnv(gym.Wrapper):
    """Official V2 training env + "J now" reward + warmer / colder hint + many maps + 3 extra inputs."""

    def __init__(
        self,
        env: DroneRescueTrainingV2Env,
        shaping: Shaping = Shaping(),
        difficulty_mix: Sequence[float] = (1.0, 1.0, 1.0),
        seed: int | None = None,
        official_share: float = 0.25,
    ) -> None:
        super().__init__(env)
        if shaping.reward_mode not in ("jnow", "official"):
            raise ValueError(f"unknown reward_mode {shaping.reward_mode!r}")
        self.shaping = shaping
        self.difficulty_mix = _normalize_mix(difficulty_mix)
        self.official_share = float(official_share)
        self._rng = np.random.default_rng(seed)
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(INPUTS,), dtype=np.float32)
        self._j = 2.0
        self._phi = 0.0
        self._geo: GeoMap | None = None
        self._geo_fallbacks = 0
        self._served: set[int] = set()
        self._shaping_return = 0.0
        self._named = 0
        self._steps = 0
        self._speed_sum = 0.0
        self._altitude_sum = 0.0
        self._replay: list[tuple[int, str]] = []
        self.replay_share = 0.0

    # Called by the trainer through VecEnv.env_method(...)
    def set_replay(self, pairs: Sequence[tuple[int, str]], share: float) -> None:
        """Failed-map replay: with probability `share` a reset draws one of these (map_seed, difficulty)
        training maps instead of a new one. Only the map choice changes; the reward does not."""
        clean = [(int(s), str(d)) for s, d in pairs]
        for s, d in clean:
            if EVAL_SEED_RANGE[0] <= s < EVAL_SEED_RANGE[1] or d not in DIFFICULTIES:
                raise ValueError(f"replay map ({s}, {d}) is not a training map")
        self._replay = clean
        self.replay_share = float(share)

    def set_difficulty_mix(self, mix: Sequence[float]) -> None:
        self.difficulty_mix = _normalize_mix(mix)

    def set_shaping_scale(self, scale: float) -> None:
        self.shaping = dataclasses.replace(self.shaping, scale=float(scale))

    def _raw(self) -> Mapping[str, Any]:
        return self.env.unwrapped._obs

    def _observe(self, vector: np.ndarray) -> np.ndarray:
        return np.concatenate([vector, extra_features(self._raw())]).astype(np.float32)

    def _pick_seed(self, difficulty: str) -> int:
        if self._rng.random() < self.official_share:
            pool = OFFICIAL_TRAIN_SEEDS[difficulty]
            return int(pool[int(self._rng.integers(len(pool)))])
        return int(self._rng.integers(*RANDOM_SEED_RANGE))

    def _reset_replay(self, seed: int | None):
        map_seed, difficulty = self._replay[int(self._rng.integers(len(self._replay)))]
        try:
            return self.env.reset(seed=seed, options={"map_seed": map_seed, "difficulty": difficulty})
        except MapGenerationError:
            return None  # fall back to the normal draw

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        options = dict(options or {})
        replayed = None
        if ("map_seed" not in options and "difficulty" not in options and self.replay_share > 0
                and self._replay and self._rng.random() < self.replay_share):
            replayed = self._reset_replay(seed)
        if "map_seed" in options:
            observation, info = self.env.reset(seed=seed, options=options)
        elif replayed is not None:
            observation, info = replayed
        else:
            difficulty = options.get("difficulty") or DIFFICULTIES[
                int(self._rng.choice(len(DIFFICULTIES), p=self.difficulty_mix))
            ]
            for attempt in range(20):
                map_seed = self._pick_seed(difficulty) if attempt < 19 else OFFICIAL_TRAIN_SEEDS[difficulty][0]
                try:
                    observation, info = self.env.reset(
                        seed=seed, options={"map_seed": map_seed, "difficulty": difficulty}
                    )
                    break
                except MapGenerationError:
                    continue
        raw = self._raw()
        self._j = j_now(self.env.unwrapped)
        self._geo = None
        if self.shaping.geodesic:
            # The official map of this episode (simulator state, training reward only: never an input).
            self._geo = from_world(self.env.unwrapped._episode_state().world, raw)
            if self._geo is None:
                self._geo_fallbacks += 1  # sites did not match: this episode uses straight lines
        self._phi = potential(raw, self.shaping, self._geo)
        self._served = _served_ids(raw)
        self._shaping_return = 0.0
        self._named = 0
        self._steps = 0
        self._speed_sum = 0.0
        self._altitude_sum = 0.0
        return self._observe(observation), info

    def step(self, action: Any):
        observation, official_reward, terminated, truncated, info = self.env.step(action)
        raw = self._raw()
        done = bool(terminated or truncated)
        if self.shaping.reward_mode == "jnow":
            j_after = float(info["training_score"]) if done else j_now(self.env.unwrapped)
            base_reward = self._j - j_after
            self._j = j_after
        else:
            base_reward = float(official_reward)

        served = _served_ids(raw)
        newly_served = served - self._served
        selected = info.get("policy_task_id")
        # "Name your delivery": did the network have the site it just served selected?
        feasible = done and bool(info.get("feasible", False))
        part, name, self._phi = hint_reward(self.shaping, self._phi, raw, done, feasible, newly_served, selected,
                                            self._geo)
        extra = part + name
        if selected in newly_served:
            self._named += 1
        self._served = served
        self._shaping_return += extra

        drone = raw["drone"]
        self._steps += 1
        self._speed_sum += math.hypot(float(drone["velocity"][0]), float(drone["velocity"][1]))
        self._altitude_sum += float(drone["position"][2])
        info["base_reward"] = float(base_reward)
        info["shaping_reward"] = float(extra)
        info["name_reward"] = float(name)
        if done:
            deliveries = raw["mission"]["deliveries"]
            info["n_served"] = sum(1 for task in deliveries if task["status"] == "served")
            info["n_mandatory_served"] = sum(
                1 for task in deliveries if task["status"] == "served" and task["mandatory"]
            )
            info["n_named"] = self._named
            info["mean_speed"] = self._speed_sum / self._steps
            info["mean_altitude"] = self._altitude_sum / self._steps
            info["shaping_return"] = float(self._shaping_return)
            info["geo_fallbacks"] = self._geo_fallbacks
        # The 120 s limit is part of the task (time left is in the observation): a real end, not a cut.
        if truncated:
            terminated, truncated = True, False
        slim = {key: info[key] for key in _INFO_KEYS if key in info}
        return self._observe(observation), float(base_reward + extra), bool(terminated), bool(truncated), slim


def make_env(
    split: str = "train",
    *,
    rank: int = 0,
    seed: int = 0,
    difficulty_mix: Sequence[float] = (1.0, 1.0, 1.0),
    official_share: float = 0.25,
    **shaping_settings: Any,
) -> ShapedRescueEnv:
    """One training environment. Used by the trainer (one per worker slot) and by the checks."""
    base = DroneRescueTrainingV2Env(split=split)
    return ShapedRescueEnv(
        base,
        Shaping(**shaping_settings),
        difficulty_mix=difficulty_mix,
        seed=seed * 1000 + rank,
        official_share=official_share,
    )
