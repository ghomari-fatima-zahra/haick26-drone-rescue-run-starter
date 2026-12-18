"""Watch a trained policy fly and print what it does (training/analysis tool, never submitted).

For each map: final status, sites served (mandatory/optional), mean speed, altitude, number of
bumps (damage increases), battery left, and how close the drone got to each mandatory site.

Usage:
    .venv/Scripts/python rl/diagnose.py submission --maps 9000 9001 9100 9200
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rl" / "agent_template"))

import numpy as np  # noqa: E402

import tools.fast_sim  # noqa: E402,F401  (bit-identical fast LiDAR)
from rescue_run.env.gym_training_v2 import DroneRescueTrainingV2Env  # noqa: E402
from policy_numpy import OFFICIAL_INPUTS, extra_features, input_size, load_params, policy_action  # noqa: E402

DIFF = {9000: "easy", 9100: "medium", 9200: "hard", 1000: "easy", 2000: "medium", 3000: "hard",
        4000: "easy", 5000: "medium", 6000: "hard", 20000: "easy", 21000: "medium", 22000: "hard", 30000: "easy", 31000: "medium", 32000: "hard"}


def difficulty_of(seed: int) -> str:
    base = max(b for b in DIFF if b <= seed)
    return DIFF[base]


def fly(params, seed: int) -> dict:
    env = DroneRescueTrainingV2Env(split="train")
    obs, _ = env.reset(options={"map_seed": seed, "difficulty": difficulty_of(seed)})
    speeds, alts, bumps, served_at = [], [], 0, {}
    last_damage = 0.0
    mand_min = {}
    status = "?"
    step = 0
    while True:
        x = obs if input_size(params) == OFFICIAL_INPUTS else np.concatenate([obs, extra_features(env.unwrapped._obs)])
        action = policy_action(params, x)
        obs, reward, term, trunc, info = env.step(action)
        step += 1
        raw = env.unwrapped._obs
        d = raw["drone"]
        vx, vy, _ = d["velocity"]
        speeds.append(math.hypot(vx, vy))
        alts.append(d["position"][2])
        dmg = sum(d["damage"].values())
        if dmg > last_damage + 1e-9:
            bumps += 1
        last_damage = dmg
        for t in raw["mission"]["deliveries"]:
            if t["status"] == "served" and t["id"] not in served_at:
                served_at[t["id"]] = (round(step / 10, 1), "M" if t["mandatory"] else "o")
            if t["mandatory"]:
                dist = math.hypot(*t["relative_position"])
                mand_min[t["id"]] = min(mand_min.get(t["id"], 1e9), dist)
        if term or trunc:
            status = info.get("episode_status", "?")
            break
    n_m = sum(1 for v in served_at.values() if v[1] == "M")
    return dict(
        seed=seed, status=status, J=info.get("training_score"), feasible=info.get("feasible"),
        served=f"{n_m}M+{len(served_at) - n_m}o", t=round(step / 10, 1),
        speed=round(float(np.mean(speeds)), 1), alt=round(float(np.mean(alts)), 1),
        alt_max=round(float(np.max(alts)), 1), bumps=bumps, battery=round(d["battery"], 2),
        mand_min=[round(v) for v in mand_min.values()], served_at=sorted(served_at.values()),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("agent_dir")
    parser.add_argument("--maps", type=int, nargs="+", default=[9000, 9001, 9002, 9100, 9101, 9200, 9201])
    args = parser.parse_args()
    params = load_params(Path(args.agent_dir) / "best_weights" / "policy.npz")
    for seed in args.maps:
        print(fly(params, seed), flush=True)


if __name__ == "__main__":
    main()
