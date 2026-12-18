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


def run_job(agent_file: str, seed: int, difficulty: str) -> dict:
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
        pairs += HOLDOUT if name == "holdout" else HOLDOUT2 if name == "holdout2" else ev.public_seeds(name)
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
