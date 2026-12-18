"""Score an agent folder on one map with the OFFICIAL evaluation path, plus diagnostics.

run_job() runs exactly the steps of evaluate_local.evaluate_one (same environment, same checks on the
agent's output, official evaluate_episode + score_episode), and also returns coverage, deliveries,
battery, distance, time, task switches and stationary time. Only the LiDAR is the bit-identical NumPy
version (tools/fast_sim.py), for speed. rl2/tests.py checks that J equals evaluate_one's J.

Seed sets: val (30), sample (25), holdout (60, 20000-22019) = the 115 selection maps;
holdout2 (60, 30000-32019) and holdout3 (60, 40000-42019) are confirmation sets.
"""

from __future__ import annotations

import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_CONFIG = None
_AGENTS: dict[str, object] = {}


def _held_out(base: int) -> list[tuple[int, str]]:
    return ([(base + i, "easy") for i in range(20)] + [(base + 1000 + i, "medium") for i in range(20)]
            + [(base + 2000 + i, "hard") for i in range(20)])


HELD_OUT = {"holdout": _held_out(20000), "holdout2": _held_out(30000), "holdout3": _held_out(40000)}


def seed_sets(names: str) -> list[tuple[int, str]]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import evaluate_local as ev

    pairs: list[tuple[int, str]] = []
    for name in (n.strip() for n in names.split(",") if n.strip()):
        if name.startswith("fresh_"):
            from rl.evaluate import eval_seeds        # fresh_select / fresh_check / fresh_confirm(2)
            pairs += eval_seeds(name)
            continue
        pairs += HELD_OUT[name] if name in HELD_OUT else ev.public_seeds(name)
    return pairs


def run_job(agent_file: str, seed: int, difficulty: str) -> dict:
    global _CONFIG
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import tools.fast_sim  # noqa: F401
    import evaluate_local as ev
    from rescue_run.common.config import DroneConfig, LidarConfig, SimulationConfig
    from rescue_run.env.control_env import ControlEnvironment, PassthroughController
    from rescue_run.env.environment import Environment
    from rescue_run.eval.evaluator import evaluate_episode
    from rescue_run.eval.records import episode_record_from_info
    from rescue_run.eval.scoring import metrics_from_evaluation, score_episode

    if _CONFIG is None:
        _CONFIG = ev.read_config()
    raw, mission_config = _CONFIG
    t0 = time.time()
    row = dict(seed=seed, difficulty=difficulty)
    try:
        agent_class = _AGENTS.get(agent_file)
        if agent_class is None:
            agent_class = _AGENTS[agent_file] = ev.load_agent(Path(agent_file))
        # ---- identical to evaluate_local.evaluate_one -------------------------------------------------
        sim = dict(raw["simulation"])
        drone = DroneConfig(**sim.pop("drone"))
        lidar = LidarConfig(**sim.pop("lidar"))
        sim["difficulty"] = difficulty
        sim["drone"] = drone
        sim["lidar"] = lidar
        env_config = SimulationConfig(**sim)
        base_env = Environment(config=env_config, mission_config=mission_config)
        env = ControlEnvironment(base_env, PassthroughController(hold_altitude=False))
        observation, _ = env.reset(seed=seed)
        agent = agent_class(ev.make_participant_config(raw, difficulty))
        if hasattr(agent, "reset"):
            agent.reset()
        terminated = truncated = False
        decisions = 0
        max_decisions = math.ceil(env_config.max_episode_time / env_config.agent_decision_interval) + 2
        switches = still = 0
        last_task = "start"
        act_seconds = 0.0
        while not (terminated or truncated):
            if decisions >= max_decisions:
                raise RuntimeError("episode exceeded the safety decision limit")
            ta = time.perf_counter()
            action = agent.act(observation)
            act_seconds = max(act_seconds, time.perf_counter() - ta)
            if not isinstance(action, dict) or action.get("type") != "control":
                raise ValueError("V2 submissions must return a direct-control action")
            command = action.get("command")
            if not isinstance(command, (list, tuple)) or len(command) != 3:
                raise ValueError("command must be [speed, turn, climb]")
            if any(not isinstance(v, (int, float)) or not math.isfinite(float(v)) or not -1 <= float(v) <= 1
                   for v in command):
                raise ValueError("command values must be finite and in [-1, 1]")
            task_id = action.get("task_id")
            if task_id is not None and (isinstance(task_id, bool) or not isinstance(task_id, int)):
                raise ValueError("task_id must be an integer or None")
            if last_task != "start" and task_id != last_task:
                switches += 1
            last_task = task_id
            observation, _, terminated, truncated, _ = env.step(action)
            vx, vy = observation["drone"]["velocity"][:2]
            still += math.hypot(float(vx), float(vy)) < 0.5
            decisions += 1
        record = episode_record_from_info(env.get_info())
        result = evaluate_episode(record, warn_on_discrepancy=False)
        score = float(score_episode(record, result))
        # ---- diagnostics --------------------------------------------------------------------------------
        metrics = metrics_from_evaluation(record, result)
        mandatory_total = sum(1 for t in record.tasks if t.mandatory)
        times = [d.time for d in result.deliveries]
        row.update(
            status=result.status, feasible=bool(result.feasible), J=score, error="",
            served=len(result.served_task_ids), mandatory=sum(1 for d in result.deliveries if d.mandatory),
            mandatory_total=mandatory_total, coverage=float(metrics.cp), battery_used=float(metrics.e),
            distance=float(metrics.d3d), t_end=float(result.t_end), t_mand=metrics.t_m,
            after_last=float(result.t_end - max(times)) if times else float(result.t_end),
            switches=switches, still=still / max(decisions, 1), decisions=decisions,
            max_act_ms=round(act_seconds * 1000, 2),
        )
    except Exception as exc:  # an agent error counts as the official failure score
        row.update(status="EXECUTION_ERROR", feasible=False, J=2.0, error=f"{type(exc).__name__}: {exc}",
                   served=0, mandatory=0, mandatory_total=2, coverage=0.0, battery_used=0.0, distance=0.0,
                   t_end=0.0, t_mand=None, after_last=0.0, switches=0, still=0.0, decisions=0, max_act_ms=0.0)
    row["seconds"] = round(time.time() - t0, 1)
    return row


def summarize(rows: list[dict]) -> dict:
    js = [r["J"] for r in rows]
    n = len(rows)
    out: dict = {
        "maps": n,
        "mean_J": statistics.fmean(js),
        "median_J": statistics.median(js),
        "worst_J": max(js),
        "feasible": sum(r["feasible"] for r in rows) / n,
        "full": sum(r["served"] == 6 for r in rows) / n,
        "mandatory_done": sum(r["mandatory"] >= r["mandatory_total"] for r in rows) / n,
        "coverage": statistics.fmean(r["coverage"] for r in rows),
        "deliveries": statistics.fmean(r["served"] for r in rows),
        "battery_fail": sum(r["status"] == "BATTERY_DEPLETED" for r in rows) / n,
        "out_of_bounds": sum(r["status"] == "OUT_OF_BOUNDS" for r in rows) / n,
        "destroyed": sum(r["status"] in ("COLLISION", "DRONE_DESTROYED") for r in rows) / n,
        "battery_used": statistics.fmean(r["battery_used"] for r in rows),
        "distance": statistics.fmean(r["distance"] for r in rows),
        "t_end": statistics.fmean(r["t_end"] for r in rows),
        "still": statistics.fmean(r["still"] for r in rows),
        "switches": statistics.fmean(r["switches"] for r in rows),
        "after_last": statistics.fmean(r["after_last"] for r in rows),
        "max_act_ms": max(r["max_act_ms"] for r in rows),
        "errors": sum(1 for r in rows if r["error"]),
    }
    for d in ("easy", "medium", "hard"):
        sub = [r for r in rows if r["difficulty"] == d]
        if sub:
            out[f"J_{d}"] = statistics.fmean(r["J"] for r in sub)
            out[f"feasible_{d}"] = sum(r["feasible"] for r in sub) / len(sub)
    statuses: dict[str, int] = {}
    for r in rows:
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
    out["statuses"] = statuses
    return out
