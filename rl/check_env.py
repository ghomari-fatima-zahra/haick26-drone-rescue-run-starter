"""Step 3 check: does our extra reward behave as designed? No training, about 1 minute.

    .venv/Scripts/python rl/check_env.py

Part A feeds hand-made situations to potential() and checks each rule.
Part B flies 4 random-action flights on the real simulator and checks that
  * the official part of the reward still adds up to exactly -J, and
  * the extra part adds up to Phi(end) - Phi(start) (nothing can be farmed).
There is no scripted pilot here: only hand-made situations and random actions.
"""

from __future__ import annotations

import math
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from rl.env import Shaping, make_env, potential  # noqa: E402

S = Shaping()


def situation(distances=(50.0, 120.0, 60.0, 130.0, 140.0, 150.0), status=("pending",) * 6,
              damage=0.0, target=None):
    """A fake raw observation: 6 sites (ids 1-6, sites 1 and 2 mandatory) east of the drone."""
    deliveries = []
    for slot, task_id in enumerate(range(1, 7)):
        deliveries.append({
            "id": task_id,
            "status": status[slot],
            "mandatory": task_id in (1, 2),
            "relative_position": (distances[slot], 0.0),
        })
    return {
        "mission": {"current_target": target, "deliveries": deliveries},
        "drone": {"damage": {"front": damage, "side": damage, "rear": damage, "body": damage}},
    }


def closer(site_1_distance):
    return situation((site_1_distance, 120.0, 60.0, 130.0, 140.0, 150.0))


def part_a() -> bool:
    served1 = ("served",) + ("pending",) * 5
    served3 = ("pending", "pending", "served", "pending", "pending", "pending")
    failed = ("failed",) * 6
    checks = [
        ("Closer to the guide site is better (mandatory site 1: 50 m -> 40 m)",
         potential(closer(40), S) > potential(closer(50), S)),
        ("Mandatory first: site 1 (mandatory, 70-80 m) guides, not the nearer site 3 (optional, 60 m)",
         math.isclose(potential(closer(70), S) - potential(closer(80), S), 10 * S.per_meter)),
        ("Serving the guide site pays, even though the next guide site is farther",
         potential(situation((4.0, 120.0, 60.0, 130.0, 140.0, 150.0), served1), S)
         > potential(situation((4.0, 120.0, 60.0, 130.0, 140.0, 150.0)), S)),
        ("Serving an optional site on the way pays",
         potential(situation(status=served3), S) > potential(situation(), S)),
        ("A crash (all sites marked failed) never pays",
         potential(situation(status=failed, damage=1.0), S) < potential(situation(), S)),
        ("More damage is worse",
         potential(situation(damage=0.2), S) < potential(situation(damage=0.0), S)),
        ("The selected site (or HOLD) does not change the extra reward",
         potential(situation(target=4), S) == potential(situation(target=None), S)),
        ("A loop (50 m -> 40 m -> 50 m) earns exactly zero",
         math.isclose(
             (potential(closer(40), S) - potential(closer(50), S))
             + (potential(closer(50), S) - potential(closer(40), S)), 0.0, abs_tol=1e-12)),
    ]
    print("Part A: the rules of the extra reward")
    for text, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {text}")
    gain = potential(closer(40), S) - potential(closer(50), S)
    near = (4.0, 120.0, 60.0, 130.0, 140.0, 150.0)
    serve = potential(situation(near, served1), S) - potential(situation(near), S)
    print(f"  For scale: 10 m closer = {gain:+.4f}, serving a mandatory site = {serve:+.4f}")
    return all(ok for _, ok in checks)


def part_b(flights: int = 4) -> bool:
    print("\nPart B: random-action flights on the real simulator (easy training maps)")
    env = make_env("train", rank=0, seed=0, difficulty_mix=(1, 0, 0))
    rng = np.random.default_rng(0)
    print(f"  {'Map':>5} | {'End':<16} | {'Served':>6} | {'J':>6} | {'Official sum':>12} | "
          f"{'Extra sum':>9} | {'Steps':>5} | {'Steps/s':>7}")
    all_ok = True
    info_sizes = []
    for k in range(flights):
        seed = 1000 + k
        env.reset(options={"map_seed": seed, "difficulty": "easy"})
        phi_start = potential(env.unwrapped._obs, env.shaping)
        official = extra = 0.0
        steps = 0
        t0 = time.time()
        done = False
        while not done:
            action = rng.uniform(-1.0, 1.0, size=10).astype(np.float32)
            _, reward, terminated, truncated, info = env.step(action)
            official += info["official_reward"]
            extra += info["shaping_reward"]
            if not math.isclose(reward, info["official_reward"] + info["shaping_reward"], abs_tol=1e-9):
                all_ok = False
            info_sizes.append(len(pickle.dumps(info)))
            steps += 1
            done = terminated or truncated
        rate = steps / max(time.time() - t0, 1e-9)
        phi_end = potential(env.unwrapped._obs, env.shaping)
        j = info["training_score"]
        ok_official = math.isclose(official, -j, abs_tol=1e-6)
        ok_extra = math.isclose(extra, env.shaping.scale * (phi_end - phi_start), abs_tol=1e-6)
        all_ok = all_ok and ok_official and ok_extra and not truncated
        print(f"  {seed:>5} | {info['episode_status']:<16} | {info['n_served']:>6} | {j:6.3f} | "
              f"{official:12.4f} | {extra:9.4f} | {steps:>5} | {rate:7.0f}"
              f"{'' if ok_official else '  <- official sum is not -J!'}"
              f"{'' if ok_extra else '  <- extra sum is not Phi(end)-Phi(start)!'}")
    env.close()
    print(f"  Official reward adds up to -J on every flight: {'PASS' if all_ok else 'FAIL'}")
    print(f"  Extra reward adds up to Phi(end) - Phi(start), and time limit ends as 'terminated': "
          f"{'PASS' if all_ok else 'FAIL'}")
    print(f"  Size of one step's info message: {max(info_sizes)} bytes at most")
    return all_ok


if __name__ == "__main__":
    ok = part_a() & part_b()
    print("\nSTEP 3 CHECK:", "PASSED" if ok else "FAILED")
    raise SystemExit(0 if ok else 1)
