"""Check the training reward and inputs (rl/env.py). No training, about 1 minute.

    .venv/Scripts/python rl/check_env.py

Part A feeds hand-made situations to potential() and checks each rule of the hint.
Part B flies random-action flights on the real simulator (official and generated maps) and checks:
  * the "J now" reward adds up to exactly 2.0 - J (so the policy still minimizes the official J),
  * the hint adds up to Phi(end) - Phi(start) plus the name bonuses (nothing can be farmed),
  * the time limit ends as "terminated", and every input stays in [-1, 1].
Part C checks that the submission code (official adapter + policy_numpy.extra_features) builds
exactly the same network input as training, step by step.
There is no scripted pilot here: only hand-made situations and random actions.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from rl.env import INPUTS, Shaping, make_env, potential, survival_margin, tour_length  # noqa: E402
from policy_numpy import extra_features  # noqa: E402  (rl.env put rl/agent_template on the path)
from rescue_run.env.training_v2_adapter import TrainingV2ActionAdapter  # noqa: E402

S = Shaping(battery_weight=0.5)
F = Shaping(battery_weight=0.5, full_route=True, optional_per_meter=0.003)
Rw = Shaping(battery_weight=0.25, reserve_weight=1.0)
Mw = Shaping(battery_weight=0.25, margin_weight=1.0)
S2 = Shaping(battery_weight=0.25)
_P = ((50.0, 0.0), (120.0, 0.0), (60.0, 0.0), (130.0, 0.0), (140.0, 0.0), (150.0, 0.0))
ROUTE_CASES = [  # (positions, status after the serve, index of the site just served); drone 4.9 m from it
    (((4.9, 0.0), (70.0, 0.0), (10.0, 0.0), (80.0, 0.0), (90.0, 0.0), (100.0, 0.0)), ("served",) + ("pending",) * 5, 0),
    (((-60.0, 0.0), (4.9, 0.0), (10.0, 30.0), (20.0, 0.0), (30.0, 0.0), (40.0, 0.0)), ("served", "served") + ("pending",) * 4, 1),
    (((-60.0, 0.0), (-50.0, 0.0), (4.9, 0.0), (20.0, 0.0), (30.0, 0.0), (40.0, 0.0)), ("served",) * 3 + ("pending",) * 3, 2),
]


def route_jump_ok(positions, status_after, k) -> bool:
    """Phi after serving site k minus Phi just before = the optional-site value (or 0), up to 5 m of route."""
    status_before = tuple("pending" if i == k else v for i, v in enumerate(status_after))
    jump = potential(situation(positions, status_after), F) - potential(situation(positions, status_before), F)
    expected = F.optional_site_value if k >= 2 else 0.0
    return abs(jump - expected) <= 5.0 * max(F.per_meter, F.optional_per_meter) + 1e-9
MANDATORY = (1, 2)


def situation(positions=((50.0, 0.0), (120.0, 0.0), (60.0, 0.0), (130.0, 0.0), (140.0, 0.0), (150.0, 0.0)),
              status=("pending",) * 6, damage=0.0, target=None, altitude=5.0, battery=0.8, remaining=60.0):
    """A fake raw observation: 6 sites (ids 1-6; sites 1 and 2 are mandatory)."""
    deliveries = [
        {"id": task_id, "status": status[slot], "mandatory": task_id in MANDATORY,
         "relative_position": positions[slot]}
        for slot, task_id in enumerate(range(1, 7))
    ]
    return {
        "mission": {"current_target": target, "deliveries": deliveries, "remaining_time": remaining},
        "drone": {"position": (20.0, 90.0, altitude), "battery": battery,
                  "damage": {"front": damage, "side": damage, "rear": damage, "body": damage}},
    }


def moved(dx):
    """The same map seen from a drone that moved dx meters east (all sites dx closer)."""
    base = ((50.0, 0.0), (120.0, 0.0), (60.0, 0.0), (130.0, 0.0), (140.0, 0.0), (150.0, 0.0))
    return situation(tuple((x - dx, y) for x, y in base))


def part_a() -> bool:
    p = lambda obs: potential(obs, S)  # noqa: E731
    near_1 = ((4.9, 0.0), (120.0, 0.0), (60.0, 0.0), (130.0, 0.0), (140.0, 0.0), (150.0, 0.0))
    served_1 = ("served",) + ("pending",) * 5
    served_3 = ("pending", "pending", "served", "pending", "pending", "pending")
    checks = [
        ("Flying toward the mandatory sites is better (10 m east)", p(moved(10)) > p(moved(0))),
        ("10 m closer earns exactly 10 x per_meter", math.isclose(p(moved(10)) - p(moved(0)), 10 * S.per_meter)),
        ("Serving a mandatory site does not cost hint points (the tour continues from there)",
         abs(p(situation(near_1, served_1)) - p(situation(near_1))) <= 5.0 * S.per_meter + 1e-9),
        ("The best order is used (site 30 m behind + site 40 m ahead: tour = 100 m, not 110 m)",
         math.isclose(tour_length([(-30.0, 0.0), (40.0, 0.0)]), 100.0)),
        ("Serving an optional site pays", p(situation(status=served_3)) > p(situation())),
        ("Flying higher is better (5 m -> 20 m)", p(situation(altitude=20.0)) > p(situation(altitude=5.0))),
        ("No altitude reward above the 25 m ceiling", p(situation(altitude=30.0)) == p(situation(altitude=25.0))),
        ("A crash (all sites marked failed, damaged) never pays",
         p(situation(status=("failed",) * 6, damage=1.0)) < p(situation())),
        ("More damage is worse", p(situation(damage=0.2)) < p(situation(damage=0.0))),
        ("Using battery is worse", p(situation(battery=0.7)) < p(situation(battery=0.8))),
        ("Low-battery warning: below 15% battery costs much more per unit",
         (potential(situation(battery=0.05), Rw) - potential(situation(battery=0.10), Rw))
         < 3 * (potential(situation(battery=0.70), Rw) - potential(situation(battery=0.75), Rw))),
        ("Survival margin: 0.30 battery with 60 s left and no damage = 0.30 - 0.0031 x 60 = 0.114",
         math.isclose(survival_margin(situation(battery=0.30, remaining=60.0)), 0.30 - 0.0031 * 60.0)),
        ("Survival margin: no cost with plenty of battery", math.isclose(
            potential(situation(battery=0.8, remaining=60.0), Mw) - potential(situation(battery=0.8, remaining=60.0), S2),
            0.0, abs_tol=1e-12)),
        ("Survival margin: 0.20 battery with 90 s left (cannot hover to the end) costs more than with 30 s left",
         potential(situation(battery=0.20, remaining=90.0), Mw) < potential(situation(battery=0.20, remaining=30.0), Mw)),
        ("Survival margin: damage raises the hover need, so the same battery is worse",
         survival_margin(situation(battery=0.3, remaining=60.0, damage=0.4))
         < survival_margin(situation(battery=0.3, remaining=60.0))),
        ("Survival margin: hovering 1 s (battery -0.0031, time -1 s) keeps the hint unchanged", math.isclose(
            potential(situation(battery=0.15, remaining=59.0), Mw) - potential(situation(battery=0.1531, remaining=60.0), Mw),
            0.25 * -0.0031, abs_tol=1e-9)),
        ("Full route: serving a site (mandatory or optional) never makes the route hint jump",
         all(route_jump_ok(pos, st, k) for pos, st, k in ROUTE_CASES)),
        ("Full route: flying 10 m toward the first site earns 10 x per_meter", math.isclose(
            potential(moved(10), F) - potential(moved(0), F), 10 * F.per_meter)),
        ("The selected site (or HOLD) does not change the hint", p(situation(target=4)) == p(situation(target=None))),
        ("A loop (10 m east then back) earns exactly zero",
         math.isclose((p(moved(10)) - p(moved(0))) + (p(moved(0)) - p(moved(10))), 0.0, abs_tol=1e-12)),
    ]
    print("Part A: the rules of the warmer / colder hint")
    for text, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {text}")
    print(f"  For scale: 10 m closer = {p(moved(10)) - p(moved(0)):+.4f}, climbing 5 m -> 20 m = "
          f"{p(situation(altitude=20.0)) - p(situation(altitude=5.0)):+.4f}, one optional site = "
          f"{p(situation(status=served_3)) - p(situation()):+.4f}")
    print("  (The official part pays about +0.375 for the first mandatory site and about +1.1 for the second.)")
    return all(ok for _, ok in checks)


def part_b_and_c(flights=((1000, "easy"), (1001, "easy"), (None, "medium"), (None, "hard"))) -> bool:
    print("\nPart B + C: random-action flights on the real simulator")
    env = make_env("train", rank=0, seed=0, difficulty_mix=(1, 1, 1), official_share=0.0, battery_weight=0.5)
    rng = np.random.default_rng(0)
    print(f"  {'Map':>8} | {'End':<16} | {'Served':>6} | {'J':>6} | {'J-now sum':>9} | {'Hint sum':>8} | "
          f"{'Inputs':>6} | {'Same as submission':>18} | {'Steps/s':>7}")
    all_ok = True
    for map_seed, difficulty in flights:
        options = {"difficulty": difficulty} if map_seed is None else {"map_seed": map_seed, "difficulty": difficulty}
        observation, _ = env.reset(options=options)
        raw = env.unwrapped._obs
        phi_start = potential(raw, env.shaping)
        action = np.zeros(10, dtype=np.float32)
        captured: list[np.ndarray] = []
        adapter = TrainingV2ActionAdapter(lambda vector: (captured.append(vector), action)[1], {})
        base_sum = hint_sum = 0.0
        named = 0
        same = True
        in_range = True
        steps = 0
        t0 = time.time()
        done = False
        while not done:
            action = rng.uniform(-1.0, 1.0, size=10).astype(np.float32)
            action[9] = abs(action[9])  # random, but climbing, so flights also visit high altitudes
            adapter.act(env.unwrapped._obs)  # what the submission would feed the network now
            submission_input = np.concatenate([captured[-1], extra_features(env.unwrapped._obs)])
            same = same and observation.shape == (INPUTS,) and np.array_equal(submission_input, observation)
            observation, reward, terminated, truncated, info = env.step(action)
            in_range = in_range and bool(np.all(np.abs(observation) <= 1.0))
            base_sum += info["base_reward"]
            hint_sum += info["shaping_reward"]
            all_ok = all_ok and math.isclose(reward, info["base_reward"] + info["shaping_reward"], abs_tol=1e-9)
            steps += 1
            done = terminated or truncated
        rate = steps / max(time.time() - t0, 1e-9)
        named = info["n_named"]
        phi_end = potential(env.unwrapped._obs, env.shaping)
        j = info["training_score"]
        ok_base = math.isclose(base_sum, 2.0 - j, abs_tol=1e-6)
        ok_hint = math.isclose(hint_sum, env.shaping.scale * (phi_end - phi_start + named * env.shaping.name_bonus),
                               abs_tol=1e-6)
        all_ok = all_ok and ok_base and ok_hint and same and in_range and not truncated
        label = f"{info['map_seed']}"
        print(f"  {label:>8} | {info['episode_status']:<16} | {info['n_served']:>6} | {j:6.3f} | {base_sum:9.4f} | "
              f"{hint_sum:8.4f} | {'OK' if in_range else 'OUT':>6} | {'YES' if same else 'NO':>18} | {rate:7.0f}"
              f"{'' if ok_base else '  <- J-now sum is not 2 - J!'}"
              f"{'' if ok_hint else '  <- hint sum is not Phi(end)-Phi(start)!'}")
    env.close()
    print(f"  All flights: J-now reward = 2 - J, hint = Phi(end) - Phi(start), inputs in [-1, 1], "
          f"submission input identical: {'PASS' if all_ok else 'FAIL'}")
    return all_ok


if __name__ == "__main__":
    ok = part_a() & part_b_and_c()
    print("\nREWARD + INPUT CHECK:", "PASSED" if ok else "FAILED")
    raise SystemExit(0 if ok else 1)
