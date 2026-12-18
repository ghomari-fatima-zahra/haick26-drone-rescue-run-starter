"""Training-speed patch: vectorized LiDAR that returns the same readings as the official one.

The official ``LidarSensor.measure`` tests 32 rays against every obstacle in pure
Python, which is ~90% of simulator time. This module replaces it, in the current
process only, with a NumPy version that uses the same slab formulas, the same
operation order and ``math.cos``/``math.sin`` per ray, so results match exactly.

Never ship this in the submission ZIP: the official evaluator uses its own code.
Use it only for training and our own local scoring:

    import tools.fast_sim  # noqa: F401  (patches on import)

Check equivalence with:  python tools/fast_sim.py
"""

from __future__ import annotations

import math

import numpy as np

from rescue_run.world import sensing as _sensing

_ORIGINAL_MEASURE = _sensing.LidarSensor.measure
_STORE: dict[int, tuple[object, tuple[np.ndarray, ...]]] = {}


def _obstacle_arrays(world_map):
    """Cache obstacle bounds per world object (a world does not change during an episode)."""
    key = id(world_map)
    hit = _STORE.get(key)
    if hit is not None and hit[0] is world_map:
        return hit[1]
    obstacles = list(world_map.obstacles)
    x0 = np.array([o.x_min for o in obstacles], dtype=np.float64)
    x1 = np.array([o.x_max for o in obstacles], dtype=np.float64)
    y0 = np.array([o.y_min for o in obstacles], dtype=np.float64)
    y1 = np.array([o.y_max for o in obstacles], dtype=np.float64)
    base = np.array([getattr(o, "base_z", 0.0) for o in obstacles], dtype=np.float64)
    top = np.array([getattr(o, "top_z", o.height) for o in obstacles], dtype=np.float64)
    arrays = (np.minimum(x0, x1), np.maximum(x0, x1), np.minimum(y0, y1), np.maximum(y0, y1), base, top)
    if len(_STORE) > 64:
        _STORE.clear()
    _STORE[key] = (world_map, arrays)
    return arrays


def fast_measure(self, world_map, position, yaw, *, max_range=None):
    if hasattr(position, "x") and hasattr(position, "y") and hasattr(position, "z"):
        px, py, pz = float(position.x), float(position.y), float(position.z)
    else:
        px, py, pz = float(position[0]), float(position[1]), float(position[2])
    yaw_rad = float(yaw)
    num_rays = self.config.num_rays
    configured_max_range = float(self.config.max_range)
    if max_range is None:
        max_range = configured_max_range
    else:
        max_range = float(max_range)
        if not math.isfinite(max_range) or max_range <= 0.0 or max_range > configured_max_range + 1e-9:
            raise ValueError(
                "Effective LiDAR range must be finite, positive, and no greater than the configured maximum."
            )
        max_range = min(max_range, configured_max_range)

    distances = np.full(num_rays, max_range, dtype=np.float64)
    bx0, bx1, by0, by1, base, top = _obstacle_arrays(world_map)
    keep = (base <= pz) & (pz < top)
    if keep.any():
        bx0, bx1, by0, by1 = bx0[keep], bx1[keep], by0[keep], by1[keep]
        angle_step = (2.0 * math.pi) / num_rays
        angles = [yaw_rad + i * angle_step for i in range(num_rays)]
        dx = np.array([math.cos(a) for a in angles], dtype=np.float64)[:, None]
        dy = np.array([math.sin(a) for a in angles], dtype=np.float64)[:, None]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            par_x = np.abs(dx) < 1e-12
            inv_dx = np.where(par_x, 1.0, 1.0 / np.where(par_x, 1.0, dx))
            t1 = (bx0[None, :] - px) * inv_dx
            t2 = (bx1[None, :] - px) * inv_dx
            tx_min = np.where(par_x, -np.inf, np.minimum(t1, t2))
            tx_max = np.where(par_x, np.inf, np.maximum(t1, t2))
            miss_x = par_x & ((px < bx0[None, :]) | (px > bx1[None, :]))

            par_y = np.abs(dy) < 1e-12
            inv_dy = np.where(par_y, 1.0, 1.0 / np.where(par_y, 1.0, dy))
            t1 = (by0[None, :] - py) * inv_dy
            t2 = (by1[None, :] - py) * inv_dy
            ty_min = np.where(par_y, -np.inf, np.minimum(t1, t2))
            ty_max = np.where(par_y, np.inf, np.maximum(t1, t2))
            miss_y = par_y & ((py < by0[None, :]) | (py > by1[None, :]))

            t_enter = np.maximum(tx_min, ty_min)
            t_exit = np.minimum(tx_max, ty_max)
            miss = miss_x | miss_y | (t_enter > t_exit) | (t_exit <= 0.0)
            hit = np.maximum(0.0, t_enter)
            hit = np.where(miss | (hit > max_range), np.inf, hit)
        distances = np.minimum(distances, hit.min(axis=1))

    if self.config.noise_std > 0.0:
        noise = self.rng.normal(0.0, self.config.noise_std, size=num_rays)
        distances = np.clip(distances + noise, 0.0, max_range)
    return distances


def enable() -> None:
    _sensing.LidarSensor.measure = fast_measure


def disable() -> None:
    _sensing.LidarSensor.measure = _ORIGINAL_MEASURE


enable()


def _self_check(n_maps: int = 12, n_points: int = 400) -> None:
    """Compare fast and official readings at random poses on train maps of every difficulty."""
    import random

    from rescue_run.bench.splits import load_split
    from rescue_run.env.control_env import ControlEnvironment, PassthroughController  # noqa: F401
    from rescue_run.env.gym_training_v2 import DroneRescueTrainingV2Env

    env = DroneRescueTrainingV2Env(split="train")
    pool = load_split("train")
    rng = random.Random(0)
    worst = 0.0
    checked = 0
    for seed, diff in rng.sample(pool, n_maps):
        env.reset(seed=0, options={"map_seed": seed, "difficulty": diff})
        world = env._episode_state().world
        sensor = env._env._env._lidar
        for _ in range(n_points):
            pos = (rng.uniform(0, world.size_x), rng.uniform(0, world.size_y), rng.uniform(0, 25))
            yaw = rng.choice([rng.uniform(-math.pi, math.pi), 0.0, math.pi / 2, -math.pi / 2, math.pi])
            rng_max = rng.choice([None, rng.uniform(3.0, 30.0)])
            a = _ORIGINAL_MEASURE(sensor, world, pos, yaw, max_range=rng_max)
            b = fast_measure(sensor, world, pos, yaw, max_range=rng_max)
            worst = max(worst, float(np.max(np.abs(a - b))))
            checked += 1
    print(f"checked {checked} poses on {n_maps} maps; largest difference = {worst!r}")
    if worst != 0.0:
        raise SystemExit("MISMATCH: fast LiDAR differs from the official one")
    print("OK: fast LiDAR is bit-identical to the official LiDAR")


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    _self_check()
