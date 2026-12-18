"""Check the training reward and inputs (rl/env.py). No training, about 1 minute.

    .venv/Scripts/python rl/check_env.py

Part A feeds hand-made situations to potential() and checks each rule of the hint.
Part A2 checks the fixed hint (from v10, "invariant" mode): whatever the flight does, its discounted
hint total is the same number (-Phi(start)), so the hint can guide learning but never change which
flight is best. Only the real J decides.
Part B flies random-action flights on the real simulator (official and generated maps) and checks:
  * the undiscounted "J now" base reward adds up to exactly 2.0 - J,
  * legacy mode: the hint adds up to Phi(end) - Phi(start) (plus the name terms),
  * invariant mode: the discounted hint adds up to exactly -Phi(start) (plus the name terms),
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

from rl.env import INPUTS, Shaping, hint_reward, make_env, potential, survival_margin, tour_length  # noqa: E402
from rl.geodesic import GeoMap  # noqa: E402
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
    # Isolate the change in reward when a delivery moves the nearest optional site from 5 to 100 m.
    linear = Shaping(optional_per_meter=0.004, optional_site_value=0.25)
    capped = Shaping(optional_per_meter=0.004, optional_site_value=0.25, optional_cap=0.15)
    positions = _P[:4] + ((5.0, 0.0), (100.0, 0.0))
    before = situation(positions, ("served",) * 4 + ("pending",) * 2)
    after = situation(positions, ("served",) * 5 + ("pending",))
    closer = situation(positions[:5] + ((90.0, 0.0),), ("served",) * 5 + ("pending",))
    checks = [
        ("Flying toward the mandatory sites is better (10 m east)", p(moved(10)) > p(moved(0))),
        ("10 m closer earns exactly 10 x per_meter", math.isclose(p(moved(10)) - p(moved(0)), 10 * S.per_meter)),
        ("Serving a mandatory site does not cost hint points (the tour continues from there)",
         abs(p(situation(near_1, served_1)) - p(situation(near_1))) <= 5.0 * S.per_meter + 1e-9),
        ("The best order is used (site 30 m behind + site 40 m ahead: tour = 100 m, not 110 m)",
         math.isclose(tour_length([(-30.0, 0.0), (40.0, 0.0)]), 100.0)),
        ("Serving an optional site pays", p(situation(status=served_3)) > p(situation())),
        ("Zero cap preserves the old optional reward of 0.25 - 0.004 x 95 = -0.13",
         math.isclose(potential(after, linear) - potential(before, linear), -0.13)),
        ("With the cap, a distant next site cannot wipe out the delivery bonus",
         potential(after, capped) - potential(before, capped) >= capped.optional_site_value - capped.optional_cap),
        ("The capped hint still rewards getting closer to a distant optional site",
         potential(closer, capped) > potential(after, capped)),
        ("The cap leaves mandatory routing unchanged",
         potential(situation(), capped) == potential(situation(), linear)),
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


# The hint of the fresh v10 run (keep in step with the v10 command in CLAUDE.md). gamma = 1: with
# gamma < 1 and Phi < 0 every step alive pays (1 - gamma) |Phi|, so hovering without delivering
# anything would earn up to ~1.8 (gamma 0.999), as much as trying and failing.
V10 = dict(invariant=True, gamma=1.0, full_route=True, per_meter=0.004, optional_per_meter=0.004,
           optional_site_value=0.1, battery_weight=0.25, name_bonus=0.0, name_penalty=0.02)


def discounted_hint(shaping: Shaping, states, feasible: bool) -> float:
    """Discounted hint total of a made-up flight (raw observations; the last one ends the flight)."""
    phi = potential(states[0], shaping)
    total = 0.0
    for t, obs in enumerate(states[1:]):
        part, _, phi = hint_reward(shaping, phi, obs, t == len(states) - 2, feasible, set(), None)
        total += shaping.gamma ** t * part
    return total


def part_a2() -> bool:
    V = Shaping(**V10)
    L = Shaping(**{**V10, "invariant": False})
    both = ("served", "served") + ("pending",) * 4
    # Two different feasible flights from the same start: the second one also serves optional site 3
    # (the one 60 m away) and ends lower, with less battery.
    feasible_1 = [moved(0), moved(10), situation(_P, both, altitude=20.0, battery=0.70)]
    feasible_2 = [moved(0), moved(10), situation(_P, both, altitude=20.0, battery=0.70),
                  situation(_P, both[:2] + ("served",) + both[3:], altitude=12.0, battery=0.55)]
    crash = [moved(0), situation(damage=0.3, battery=0.79), situation(status=("failed",) * 6, damage=1.0, battery=0.78)]
    early_exit = [moved(0), moved(1)]  # flies off the map at the first step
    # The problem found in v7: an optional delivery while the next optional site is 95 m further away.
    positions = _P[:4] + ((5.0, 0.0), (100.0, 0.0))
    before = situation(positions, ("served",) * 4 + ("pending",) * 2)
    after = situation(positions, ("served",) * 5 + ("pending",))
    phi_before = potential(before, V)
    serve_part, _, _ = hint_reward(V, phi_before, after, False, False, {5}, None)
    end_part, _, end_phi = hint_reward(V, phi_before, after, True, True, set(), None)
    fail_part, _, _ = hint_reward(V, phi_before, after, True, False, set(), None)
    _, named_part, _ = hint_reward(V, phi_before, after, False, False, {5}, 5)
    _, unnamed_part, _ = hint_reward(V, phi_before, after, False, False, {5}, 6)
    legacy_part, _, _ = hint_reward(L, phi_before, after, False, False, set(), None)
    start = -potential(moved(0), V)
    samples = [moved(0), before, after, situation(altitude=30.0, battery=1.0), situation(status=("served",) * 6,
               altitude=25.0, battery=1.0), situation(status=("failed",) * 6, damage=1.0, battery=0.0, altitude=0.0)]
    checks = [
        ("Phi is never positive (so no flight can earn a payback by ending early)",
         max(potential(s, V) for s in samples) <= 0.0),
        ("A feasible flight's discounted hint total is exactly -Phi(start)",
         math.isclose(discounted_hint(V, feasible_1, True), start, abs_tol=1e-12)),
        ("Another feasible flight (one more optional site, lower, less battery) gets the same total: "
         "among feasible flights only J decides",
         math.isclose(discounted_hint(V, feasible_2, True), start, abs_tol=1e-12)),
        ("A crash gets less hint than any feasible flight",
         discounted_hint(V, crash, False) < start - 1.0),
        ("Flying off the map at once earns about nothing (no payback for ending early)",
         abs(discounted_hint(V, early_exit, False)) < 0.01),
        ("Hovering 1,200 steps without becoming feasible earns no hint (no bonus for just staying alive)",
         math.isclose(discounted_hint(V, [moved(0)] * 1201, False), 0.0, abs_tol=1e-9)),
        ("A feasible end pays back the potential (the end state itself earns no hint)",
         math.isclose(end_part, -phi_before, abs_tol=1e-12) and end_phi == 0.0),
        ("A failed or infeasible end pays nothing back",
         math.isclose(fail_part, V.gamma * potential(after, V) - phi_before, abs_tol=1e-12)),
        ("An optional delivery with the next site 95 m away gets a positive hint at once (no jump)",
         serve_part > 0.0),
        ("Name terms: serving the selected site costs nothing", named_part == 0.0),
        ("Name terms: serving a site the network did not select costs name_penalty",
         math.isclose(unnamed_part, -V.name_penalty)),
        ("Legacy mode is unchanged: Phi(after) - Phi(before)",
         math.isclose(legacy_part, potential(after, L) - phi_before, abs_tol=1e-12)),
    ]
    print("\nPart A2: the fixed hint guides learning but can never change which flight is best")
    for text, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {text}")
    print(f"  For scale: that optional delivery now earns {serve_part:+.4f} at once "
          f"(v7 nearest-site hint, 0.004/m and 0.25 per site: -0.13)")
    return all(ok for _, ok in checks)


# v11 = v10 + route lengths around tall buildings (keep in step with the v11 command in CLAUDE.md).
V11 = {**V10, "geodesic": True}
# v12 = v11 + survival-margin warning (paid back like the rest of the hint when the flight ends feasible).
V12 = {**V11, "margin_weight": 0.5, "margin_buffer": 0.08}
# v13 = the v4/v6 legacy hint (gamma 0.995, mandatory tour + nearest optional) with paths around tall buildings.
V13 = dict(invariant=False, gamma=0.995, full_route=False, geodesic=True, per_meter=0.004, optional_per_meter=0.001,
           optional_site_value=0.1, battery_weight=0.5, name_bonus=0.1, name_penalty=0.0)
# A made-up 240 x 180 m map: sites 1, 2 mandatory, 3-6 optional (absolute positions).
_SITES = {1: (120.0, 90.0), 2: (200.0, 60.0), 3: (40.0, 30.0), 4: (40.0, 160.0), 5: (160.0, 150.0), 6: (215.0, 20.0)}


def geo_situation(drone_xy, status=("pending",) * 6):
    """A fake raw observation for the made-up map, drone at drone_xy (20 m up, 80% battery)."""
    dx, dy = drone_xy
    deliveries = [{"id": i, "status": status[i - 1], "mandatory": i in MANDATORY,
                   "relative_position": (x - dx, y - dy)} for i, (x, y) in _SITES.items()]
    return {"mission": {"current_target": None, "deliveries": deliveries, "remaining_time": 60.0},
            "drone": {"position": (dx, dy, 20.0), "battery": 0.8,
                      "damage": {"front": 0.0, "side": 0.0, "rear": 0.0, "body": 0.0}}}


def part_a3() -> bool:
    """Geodesic hint (v11): distances go around buildings of 24 m or more, not through them."""
    G = Shaping(**V11)
    tall = GeoMap([(80.0, 84.0, 40.0, 140.0, 28.0)], 240.0, 180.0, _SITES)  # 100 m wall, 28 m high
    low = GeoMap([(80.0, 84.0, 40.0, 140.0, 20.0)], 240.0, 180.0, _SITES)   # same wall, 20 m: fly over it
    middle, end = (70.0, 90.0), (70.0, 135.0)  # pressed on the wall's middle / near its end
    straight = lambda xy: potential(geo_situation(xy), G)  # noqa: E731  (no map: straight lines)
    around = lambda xy, geo=tall: potential(geo_situation(xy), G, geo)  # noqa: E731
    jumps_ok = True
    for k, status in ((1, ("served",) + ("pending",) * 5), (3, ("served", "served", "served") + ("pending",) * 3)):
        sx, sy = _SITES[k]
        edge = (sx - 4.9, sy)  # inside site k's delivery circle
        before = potential(geo_situation(edge, tuple("pending" if i == k else s for i, s in enumerate(status, 1))), G, tall)
        after = potential(geo_situation(edge, status), G, tall)
        expected = G.optional_site_value if k not in MANDATORY else 0.0
        jumps_ok &= abs(after - before - expected) <= 8.0 * G.per_meter  # 4.9 m + grid interpolation
    # The official maps: every site is found on the map, and paths are never much shorter than straight lines.
    env = make_env("train", rank=0, seed=0, official_share=0.0, **V11)
    maps_ok, longer, t0 = True, [], time.time()
    for map_seed, difficulty in ((1000, "easy"), (2000, "medium"), (3000, "hard"), (3007, "hard"), (9205, "hard"),
                                 (None, "easy"), (None, "medium"), (None, "hard")):
        options = {"difficulty": difficulty} if map_seed is None else {"map_seed": map_seed, "difficulty": difficulty}
        env.reset(options=options)
        geo, raw = env._geo, env.unwrapped._obs
        if geo is None:
            maps_ok = False
            continue
        px, py = raw["drone"]["position"][:2]
        for task in raw["mission"]["deliveries"]:
            line = max(0.0, math.hypot(*task["relative_position"]) - 5.0)
            path = geo.at(int(task["id"]), float(px), float(py))
            maps_ok &= math.isfinite(path) and path >= 0.9 * line - 2.0
            longer.append(path / max(line, 1.0))
    seconds = (time.time() - t0) / 8
    env.close()
    T = Shaping(**V13)  # v13: mandatory tour + nearest optional site, around tall buildings
    tour = lambda xy, geo=tall: potential(geo_situation(xy), T, geo)  # noqa: E731
    tour_straight = lambda xy: potential(geo_situation(xy), T)  # noqa: E731
    both_served = ("served", "served") + ("pending",) * 4
    near_optional = potential(geo_situation((44.0, 150.0), both_served), T, tall)  # 11 m from site 4
    far_optional = potential(geo_situation((120.0, 90.0), both_served), T, tall)
    checks = [
        ("Straight lines (old hint): pressed on the wall's middle looks warmer than its end (the trap)",
         straight(middle) > straight(end)),
        ("Around tall buildings (v11): the wall's end is warmer, so going around is rewarded",
         around(end) > around(middle)),
        ("v13 tour hint: same trap with straight lines, fixed around tall buildings",
         tour_straight(middle) > tour_straight(end) and tour(end) > tour(middle)),
        ("v13 tour hint: after both mandatory sites, closer to an optional site is warmer",
         near_optional > far_optional),
        ("A 20 m wall does not count (the drone can fly over it): same as straight lines within 10%",
         abs(around(middle, low) - straight(middle)) <= 0.1 * abs(straight(middle))),
        ("Serving a site does not make the route jump (only the optional-site value)", jumps_ok),
        ("Official and generated maps: every site found, path >= straight line, all finite", maps_ok),
    ]
    print("\nPart A3: the v11 hint measures routes around buildings of 24 m or more")
    for text, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {text}")
    print(f"  Wall example: route hint middle {around(middle):.3f} vs end {around(end):.3f} "
          f"(straight lines: {straight(middle):.3f} vs {straight(end):.3f})")
    print(f"  8 maps: start-to-site path / straight line = {min(longer):.2f} to {max(longer):.2f}; "
          f"{seconds:.2f} s per map reset (map + distance fields)")
    return all(ok for _, ok in checks)


def part_b_and_c(shaping: dict, title: str,
                 flights=((1000, "easy"), (1001, "easy"), (None, "medium"), (None, "hard"))) -> bool:
    print(f"\nPart B + C ({title}): random-action flights on the real simulator")
    env = make_env("train", rank=0, seed=0, difficulty_mix=(1, 1, 1), official_share=0.0, **shaping)
    rng = np.random.default_rng(0)
    print(f"  {'Map':>8} | {'End':<16} | {'Served':>6} | {'J':>6} | {'J-now sum':>9} | {'Hint sum':>8} | "
          f"{'Inputs':>6} | {'Same as submission':>18} | {'Steps/s':>7}")
    all_ok = True
    for map_seed, difficulty in flights:
        options = {"difficulty": difficulty} if map_seed is None else {"map_seed": map_seed, "difficulty": difficulty}
        observation, _ = env.reset(options=options)
        raw = env.unwrapped._obs
        phi_start = potential(raw, env.shaping, env._geo)
        action = np.zeros(10, dtype=np.float32)
        captured: list[np.ndarray] = []
        adapter = TrainingV2ActionAdapter(lambda vector: (captured.append(vector), action)[1], {})
        base_sum = hint_sum = name_sum = discounted = 0.0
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
            name_sum += info["name_reward"]
            discounted += env.shaping.gamma ** steps * (info["shaping_reward"] - info["name_reward"])
            all_ok = all_ok and math.isclose(reward, info["base_reward"] + info["shaping_reward"], abs_tol=1e-9)
            steps += 1
            done = terminated or truncated
        rate = steps / max(time.time() - t0, 1e-9)
        phi_end = potential(env.unwrapped._obs, env.shaping, env._geo)
        j = info["training_score"]
        ok_base = math.isclose(base_sum, 2.0 - j, abs_tol=1e-6)
        if env.shaping.invariant:
            shown = discounted
            kept = 0.0 if info["feasible"] else env.shaping.gamma ** steps * min(0.0, phi_end)
            ok_hint = math.isclose(discounted, env.shaping.scale * (kept - phi_start), abs_tol=1e-6)
            why = "discounted hint sum is not -Phi(start) (feasible) / gamma^T Phi(end) - Phi(start) (not)"
        else:
            shown = hint_sum
            ok_hint = math.isclose(hint_sum - name_sum, env.shaping.scale * (phi_end - phi_start), abs_tol=1e-6)
            why = "hint sum is not Phi(end)-Phi(start)"
        all_ok = all_ok and ok_base and ok_hint and same and in_range and not truncated
        label = f"{info['map_seed']}"
        print(f"  {label:>8} | {info['episode_status']:<16} | {info['n_served']:>6} | {j:6.3f} | {base_sum:9.4f} | "
              f"{shown:8.4f} | {'OK' if in_range else 'OUT':>6} | {'YES' if same else 'NO':>18} | {rate:7.0f}"
              f"{'' if ok_base else '  <- J-now sum is not 2 - J!'}"
              f"{'' if ok_hint else f'  <- {why}!'}")
    env.close()
    rule = ("discounted hint = -Phi(start) if feasible, else gamma^T Phi(end) - Phi(start)"
            if env.shaping.invariant else "hint = Phi(end) - Phi(start)")
    print(f"  All flights: J-now reward = 2 - J, {rule}, inputs in [-1, 1], "
          f"submission input identical: {'PASS' if all_ok else 'FAIL'}")
    return all_ok


if __name__ == "__main__":
    ok = part_a() & part_a2() & part_a3()
    ok &= part_b_and_c(dict(battery_weight=0.5), "legacy hint", flights=((1000, "easy"), (None, "hard")))
    ok &= part_b_and_c(V10, "fixed hint, v10 settings")
    ok &= part_b_and_c(V11, "v11: fixed hint + routes around tall buildings",
                       flights=((1000, "easy"), (None, "medium"), (3000, "hard"), (None, "hard")))
    ok &= part_b_and_c(V12, "v12: v11 + survival-margin warning", flights=((1001, "easy"), (3001, "hard")))
    ok &= part_b_and_c(V13, "v13: v4/v6 legacy hint around tall buildings, gamma 0.995",
                       flights=((1002, "easy"), (2002, "medium"), (3002, "hard")))
    print("\nREWARD + INPUT CHECK:", "PASSED" if ok else "FAILED")
    raise SystemExit(0 if ok else 1)
