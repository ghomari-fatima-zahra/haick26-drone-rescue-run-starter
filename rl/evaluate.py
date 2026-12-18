"""Score a submission folder on one map with the official evaluate_one + scorer (runs inside a worker).

Only the LiDAR is swapped for the bit-identical NumPy version (tools/fast_sim.py), which the training
worker has already loaded. The trainer spreads the 30 validation maps over its workers (rl/vec.py).
"""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_CONFIG = None
_AGENTS: dict[str, object] = {}


def run_job(agent_file: str, seed: int, difficulty: str, detailed: bool = False) -> dict:
    if detailed:
        return run_job_detailed(agent_file, seed, difficulty)
    global _CONFIG
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import tools.fast_sim  # noqa: F401  (patch LiDAR; already loaded in training workers)
    import evaluate_local as ev

    if _CONFIG is None:
        _CONFIG = ev.read_config()
    t0 = time.time()
    try:
        agent_class = _AGENTS.get(agent_file)
        if agent_class is None:
            agent_class = _AGENTS[agent_file] = ev.load_agent(Path(agent_file))
        ok, score, status = ev.evaluate_one(agent_class, _CONFIG[0], _CONFIG[1], seed, difficulty)
        error = ""
    except Exception as exc:  # an agent error counts as the official failure score
        ok, score, status, error = False, 2.0, "EXECUTION_ERROR", f"{type(exc).__name__}: {exc}"
    return dict(seed=seed, difficulty=difficulty, status=status, feasible=bool(ok), J=float(score),
                seconds=round(time.time() - t0, 1), error=error)


def eval_seeds(names: str = "val") -> list[tuple[int, str]]:
    """Seeds of one or more public sets, e.g. "val" (30 maps) or "val,sample" (55 maps)."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import evaluate_local as ev

    pairs: list[tuple[int, str]] = []
    for name in (n.strip() for n in names.split(",")):
        own = {"holdout": HOLDOUT, "holdout2": HOLDOUT2, "fresh_select": FRESH_SELECT, "fresh_confirm": FRESH_CONFIRM,
               "fresh_confirm2": FRESH_CONFIRM2, "fresh_check": FRESH_CHECK}
        pairs += own[name] if name in own else ev.public_seeds(name)
    return pairs


# Our own held-out maps: official generator, seeds never used for training (training uses the 75 train
# seeds and random seeds >= 100,000) nor for choosing checkpoints. Used only for the final choice.
HOLDOUT = ([(20000 + i, "easy") for i in range(20)] + [(21000 + i, "medium") for i in range(20)]
           + [(22000 + i, "hard") for i in range(20)])


def val_seeds() -> list[tuple[int, str]]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import evaluate_local as ev

    return ev.public_seeds("val")


def summarize(rows: list[dict]) -> dict:
    summary: dict = {
        "mean_J": statistics.fmean(r["J"] for r in rows),
        "feasible": sum(r["feasible"] for r in rows) / len(rows),
        "errors": sum(1 for r in rows if r["error"]),
    }
    for d in ("easy", "medium", "hard"):
        sub = [r for r in rows if r["difficulty"] == d]
        if sub:
            summary[f"J_{d}"] = statistics.fmean(r["J"] for r in sub)
            summary[f"feasible_{d}"] = sum(r["feasible"] for r in sub) / len(sub)
    statuses: dict[str, int] = {}
    for r in rows:
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
    summary["statuses"] = statuses
    return summary
# A second held-out set, never used for training or for choosing checkpoints: final confirmation only.
HOLDOUT2 = ([(30000 + i, "easy") for i in range(20)] + [(31000 + i, "medium") for i in range(20)]
            + [(32000 + i, "hard") for i in range(20)])

# Fresh sets (2026-12-18): 300 maps each, never trained on (training draws 1000-3024 and >= 100,000).
# fresh_select chooses checkpoints; fresh_confirm is used ONCE, for the final yes/no against v8.
FRESH_SELECT = ([(40000 + i, "easy") for i in range(100)] + [(41000 + i, "medium") for i in range(100)]
                + [(42000 + i, "hard") for i in range(100)])
FRESH_CONFIRM = ([(50000 + i, "easy") for i in range(100)] + [(51000 + i, "medium") for i in range(100)]
                 + [(52000 + i, "hard") for i in range(100)])
# A second one-time confirmation set (overnight chain, rl/chain.py), never looked at before its final check.
FRESH_CONFIRM2 = ([(60000 + i, "easy") for i in range(100)] + [(61000 + i, "medium") for i in range(100)]
                  + [(62000 + i, "hard") for i in range(100)])
# Second opinion for the overnight chain (rl/chain.py): a stage that won on fresh_select must also beat the
# best so far here, so a lucky fresh_select score cannot be kept.
FRESH_CHECK = ([(70000 + i, "easy") for i in range(100)] + [(71000 + i, "medium") for i in range(100)]
               + [(72000 + i, "hard") for i in range(100)])


# ---- detailed scoring (rl/train_progressive.py) -----------------------------------------------------------
def run_job_detailed(agent_file: str, seed: int, difficulty: str) -> dict:
    """The exact steps of evaluate_local.evaluate_one (same environment, same checks on the agent's output,
    official evaluate_episode + score_episode), plus diagnostics: coverage, deliveries, battery, distance,
    end time, target switches, stationary time and the slowest decision."""
    global _CONFIG
    import math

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
        sim = dict(raw["simulation"])
        drone = DroneConfig(**sim.pop("drone"))
        lidar = LidarConfig(**sim.pop("lidar"))
        sim["difficulty"] = difficulty
        sim["drone"] = drone
        sim["lidar"] = lidar
        env_config = SimulationConfig(**sim)
        env = ControlEnvironment(Environment(config=env_config, mission_config=mission_config),
                                 PassthroughController(hold_altitude=False))
        observation, _ = env.reset(seed=seed)
        agent = agent_class(ev.make_participant_config(raw, difficulty))
        if hasattr(agent, "reset"):
            agent.reset()
        terminated = truncated = False
        decisions = switches = still = 0
        max_decisions = math.ceil(env_config.max_episode_time / env_config.agent_decision_interval) + 2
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
        metrics = metrics_from_evaluation(record, result)
        times = [d.time for d in result.deliveries]
        row.update(
            status=result.status, feasible=bool(result.feasible), J=score, error="",
            served=len(result.served_task_ids), mandatory=sum(1 for d in result.deliveries if d.mandatory),
            mandatory_total=sum(1 for t in record.tasks if t.mandatory), coverage=float(metrics.cp),
            battery_used=float(metrics.e), distance=float(metrics.d3d), t_end=float(result.t_end),
            after_last=float(result.t_end - max(times)) if times else float(result.t_end),
            switches=switches, still=still / max(decisions, 1), decisions=decisions,
            max_act_ms=round(act_seconds * 1000, 2),
        )
    except Exception as exc:  # an agent error counts as the official failure score
        row.update(status="EXECUTION_ERROR", feasible=False, J=2.0, error=f"{type(exc).__name__}: {exc}",
                   served=0, mandatory=0, mandatory_total=2, coverage=0.0, battery_used=0.0, distance=0.0,
                   t_end=0.0, after_last=0.0, switches=0, still=0.0, decisions=0, max_act_ms=0.0)
    row["seconds"] = round(time.time() - t0, 1)
    return row


def summarize_detailed(rows: list[dict]) -> dict:
    n = len(rows)
    out = summarize(rows)
    out.update({
        "maps": n,
        "coverage": statistics.fmean(r["coverage"] for r in rows),
        "deliveries": statistics.fmean(r["served"] for r in rows),
        "full": sum(r["served"] == 6 for r in rows),
        "mandatory_done": sum(r["mandatory"] >= r["mandatory_total"] for r in rows) / n,
        "battery_fail": sum(r["status"] == "BATTERY_DEPLETED" for r in rows),
        "out_of_bounds": sum(r["status"] == "OUT_OF_BOUNDS" for r in rows),
        "destroyed": sum(r["status"] in ("COLLISION", "DRONE_DESTROYED") for r in rows),
        "battery_used": statistics.fmean(r["battery_used"] for r in rows),
        "distance": statistics.fmean(r["distance"] for r in rows),
        "t_end": statistics.fmean(r["t_end"] for r in rows),
        "still": statistics.fmean(r["still"] for r in rows),
        "switches": statistics.fmean(r["switches"] for r in rows),
        "after_last": statistics.fmean(r["after_last"] for r in rows),
        "max_act_ms": max(r["max_act_ms"] for r in rows),
    })
    return out
