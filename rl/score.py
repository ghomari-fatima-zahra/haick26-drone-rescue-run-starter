"""Score agent folders on public / held-out maps with the official evaluate_one (fast LiDAR), in parallel.

    .venv/Scripts/python rl/score.py dist/rescue_run_v5 runs/v4/agents/step_X --sets holdout --procs 4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _job(args):
    from rl.evaluate import run_job
    return run_job(*args)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("agents", nargs="+")
    parser.add_argument("--sets", default="holdout")
    parser.add_argument("--procs", type=int, default=4)
    args = parser.parse_args()
    from rl.evaluate import eval_seeds, summarize

    seeds = eval_seeds(args.sets)
    with get_context("spawn").Pool(args.procs) as pool:
        for agent in args.agents:
            agent_file = str(Path(agent).resolve() / "agent.py")
            rows = pool.map(_job, [(agent_file, s, d) for s, d in seeds])
            summary = summarize(rows)
            print(json.dumps({"agent": agent, "sets": args.sets, "maps": len(rows),
                              **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary.items()}}),
                  flush=True)


if __name__ == "__main__":
    main()
